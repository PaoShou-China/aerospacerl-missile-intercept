"""Shared Ground-Truth Evaluation, Trajectory Logging, and Manifest Utilities.

Strictly enforces the env.reset_idx spy contract (matching eval_missile_scenarios.py)
so every baseline, ablation, and SC-APR run reports exact substep min miss distance
broken down by maneuver type (straight / weave / barrel).
"""

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from algorithms.baselines.baselines import (
    MissileAPNBaseline,
    MissilePPNBaseline,
    MissileTPNBaseline,
)
from algorithms.residual.residual_env import ResidualVecEnv
from algorithms.train_utils import RslVecEnv
from environments.missile.env import MissileInterceptEnv
from sc_apr_wrapper import SCAPRVecEnv

TYPE_NAMES = ("straight", "weave", "barrel")
BENCHMARK_COMMIT = "165388cbb51d6339e2d4b8523c56257a37332375"
BENCHMARK_REPO = "https://github.com/PaoShou-China/aerospace-rl-benchmark"


def _reset_env_rng(env):
    if hasattr(env.plant, "rng") and hasattr(env.plant.rng, "counter"):
        env.plant.rng.counter.zero_()
    if env._sensor is not None and getattr(env._sensor, "rng", None) is not None:
        if hasattr(env._sensor.rng, "counter"):
            env._sensor.rng.counter.zero_()
    env._dr_counter = 0


def load_policy_from_dir(run_dir, env):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    ckpt_direct = run_dir / "checkpoint.pt"
    if ckpt_direct.exists():
        ckpt = ckpt_direct
    else:
        ckpts = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        if not ckpts:
            raise FileNotFoundError(f"No checkpoint.pt or model_*.pt found in {run_dir}")
        ckpt = ckpts[-1]
    init_std = cfg.get("actor", {}).get("distribution_cfg", {}).get("init_std")
    if isinstance(init_std, list):
        cfg["actor"]["distribution_cfg"]["init_std"] = torch.tensor(init_std)
    runner = OnPolicyRunner(
        RslVecEnv(env),
        cfg,
        log_dir=str(run_dir / "_eval_tb"),
        device=str(env.device),
    )
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=str(env.device))
    return policy, ckpt


def eval_policy_on_env(
    base_env,
    wrapped_env,
    act_fn,
    *,
    seed=101,
    max_episodes=256,
    is_classical=False,
    classical_ctrl=None,
    record_trajectories=False,
):
    """Evaluate any controller/policy on base_env using reset_idx spy."""
    torch.manual_seed(seed)
    _reset_env_rng(base_env)
    obs = wrapped_env.reset()
    if is_classical and classical_ctrl is not None:
        classical_ctrl.reset_idx(base_env.reset_buf)

    num_envs = base_env.num_envs
    d = base_env.device
    ep_steps = torch.zeros(num_envs, device=d, dtype=torch.float32)
    ep_sat_steps = torch.zeros(num_envs, device=d, dtype=torch.float32)
    ep_du_sum = torch.zeros(num_envs, device=d, dtype=torch.float32)
    ep_lock_loss = torch.zeros(num_envs, device=d, dtype=torch.float32)
    prev_act = torch.zeros((num_envs, base_env.num_actions), device=d, dtype=torch.float32)

    rec = {
        "t_type": [],
        "kill": [],
        "min_dist": [],
        "term_speed": [],
        "sim_time": [],
        "sat_frac": [],
        "mean_du": [],
        "lock_loss_frac": [],
    }

    # Optional trajectory logging for first replica of each maneuver type (0, 1, 2)
    traj_idx = {}
    traj_data = {}
    if record_trajectories:
        t_init = base_env.t_type.cpu().tolist()
        for tid in (0, 1, 2):
            for i, tv in enumerate(t_init):
                if tv == tid:
                    traj_idx[tid] = i
                    traj_data[TYPE_NAMES[tid]] = {
                        "t": [], "p_m": [], "p_t": [], "speed": [],
                        "u": [], "los_raw": [], "dist": [],
                        "gate": [], "n_eff": [], "killed": None, "min_dist": None,
                    }
                    break
        traj_done = {tid: False for tid in traj_idx}

    orig_reset = base_env.reset_idx

    def spy(mask, nonempty=None):
        if mask.any():
            m = mask
            _, _, v, _ = base_env.plant.state()
            spd = v.norm(dim=-1)[m].to(torch.float32).clone()
            st = ep_steps[m].clamp_min(1.0)
            rec["t_type"].append(base_env.t_type[m].clone())
            rec["kill"].append(base_env.complete[m].clone())
            rec["min_dist"].append(base_env.min_distance[m].to(torch.float32).clone())
            rec["term_speed"].append(spd)
            rec["sim_time"].append(base_env.sim_time[m].to(torch.float32).clone())
            rec["sat_frac"].append((ep_sat_steps[m] / st).clone())
            rec["mean_du"].append((ep_du_sum[m] / st).clone())
            rec["lock_loss_frac"].append((ep_lock_loss[m] / st).clone())

            if record_trajectories:
                for tid, ridx in traj_idx.items():
                    if not traj_done[tid] and bool(m[ridx]):
                        traj_done[tid] = True
                        traj_data[TYPE_NAMES[tid]]["killed"] = bool(base_env.complete[ridx])
                        traj_data[TYPE_NAMES[tid]]["min_dist"] = round(float(base_env.min_distance[ridx]), 2)

            ep_steps.masked_fill_(m, 0.0)
            ep_sat_steps.masked_fill_(m, 0.0)
            ep_du_sum.masked_fill_(m, 0.0)
            ep_lock_loss.masked_fill_(m, 0.0)
            prev_act.masked_fill_(m[:, None], 0.0)
        orig_reset(mask, nonempty=nonempty)

    base_env.reset_idx = spy
    try:
        for _ in range(3000):
            with torch.no_grad():
                act = act_fn(obs)
            if record_trajectories:
                pm, _, vm, _ = base_env.plant.state()
                raw_o = base_env.obs_buf
            obs, _, term, trunc, _ = wrapped_env.step(act)
            if is_classical and classical_ctrl is not None:
                classical_ctrl.reset_idx(base_env.reset_buf)

            if hasattr(wrapped_env, "last_applied"):
                applied = wrapped_env.last_applied
            else:
                applied = act.clamp(-1.0, 1.0)

            if record_trajectories:
                for tid, ridx in traj_idx.items():
                    if not traj_done[tid]:
                        td = traj_data[TYPE_NAMES[tid]]
                        td["t"].append(round(float(base_env.sim_time[ridx]), 4))
                        td["p_m"].append([round(float(x), 2) for x in pm[ridx].cpu()])
                        td["p_t"].append([round(float(x), 2) for x in base_env.target_pos[ridx].cpu()])
                        td["speed"].append(round(float(vm[ridx].norm()), 2))
                        td["u"].append([round(float(x), 4) for x in applied[ridx].cpu()])
                        td["los_raw"].append([round(float(x), 5) for x in raw_o[ridx, 29:32].cpu()])
                        td["dist"].append(round(float(base_env.dist[ridx]), 2))
                        if hasattr(wrapped_env, "last_gate"):
                            td["gate"].append([round(float(x), 4) for x in wrapped_env.last_gate[ridx].cpu()])
                            td["n_eff"].append(round(float(wrapped_env.last_n_eff[ridx]), 3))

            sat = (applied[:, 1:3].abs() >= 0.98).any(dim=-1).to(torch.float32)
            du = (applied - prev_act).norm(dim=-1)
            du = torch.where(ep_steps > 0, du, torch.zeros_like(du))
            ep_steps += 1.0
            ep_sat_steps += sat
            ep_du_sum += du
            ep_lock_loss += (~base_env.seeker_lock).to(torch.float32)
            prev_act.copy_(applied)

            if sum(int(x.numel()) for x in rec["t_type"]) >= max_episodes:
                break
    finally:
        base_env.reset_idx = orig_reset

    cat = {k: torch.cat(v).cpu() for k, v in rec.items()}

    def summarize(sel=None):
        idx = slice(None) if sel is None else sel
        n = int(cat["t_type"][idx].numel())
        if n == 0:
            return {"episodes": 0}
        kills = cat["kill"][idx].to(torch.float64)
        md = cat["min_dist"][idx].to(torch.float64)
        spd = cat["term_speed"][idx].to(torch.float64)
        tm = cat["sim_time"][idx].to(torch.float64)
        sf = cat["sat_frac"][idx].to(torch.float64)
        du = cat["mean_du"][idx].to(torch.float64)
        ll = cat["lock_loss_frac"][idx].to(torch.float64)
        return {
            "episodes": n,
            "sr": round(float(kills.mean()), 4),
            "miss_med_m": round(float(md.median()), 2),
            "miss_p90_m": round(float(torch.quantile(md, 0.90)), 2),
            "term_speed_mps": round(float(spd.mean()), 1),
            "flight_time_s": round(float(tm.mean()), 2),
            "sat_frac": round(float(sf.mean()), 4),
            "mean_du": round(float(du.mean()), 4),
            "lock_loss_frac": round(float(ll.mean()), 4),
        }

    out = {"overall": summarize(), "by_type": {}}
    for t_id, name in enumerate(TYPE_NAMES):
        out["by_type"][name] = summarize(cat["t_type"] == t_id)
    if record_trajectories:
        out["trajectories"] = traj_data
    return out


def write_manifest(
    out_dir,
    *,
    experiment_id,
    run_id,
    evidence_type,
    algorithm,
    method_variant,
    training_seeds,
    evaluation_seeds,
    start_iso,
    end_iso,
    wall_s,
    transitions=0,
    hyperparameters=None,
    metrics_path=None,
    checkpoint_path=None,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_bytes = json.dumps(hyperparameters or {}, sort_keys=True).encode()
    manifest = {
        "project_id": "AEROSPACE-RL-MISSILE-01",
        "experiment_id": experiment_id,
        "run_id": run_id,
        "evidence_type": evidence_type,
        "status": "Completed",
        "failure_reason": None,
        "start_time": start_iso,
        "end_time": end_iso,
        "protocol_version": "1.0",
        "benchmark_repo": BENCHMARK_REPO,
        "benchmark_commit": BENCHMARK_COMMIT,
        "research_commit": "local-working-tree",
        "config_path": str(out_dir / "config.json"),
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest()[:16],
        "algorithm": algorithm,
        "method_variant": method_variant,
        "hyperparameters": hyperparameters or {},
        "training_seeds": list(training_seeds),
        "evaluation_seeds": list(evaluation_seeds),
        "hardware": {
            "cpu": platform.processor() or "x86_64",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "ram_gb": 16,
        },
        "software": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "framework": f"PyTorch {torch.__version__}",
        },
        "cost": {
            "training_transitions": int(transitions),
            "wall_clock_seconds": round(float(wall_s), 2),
        },
        "artifacts": {
            "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
            "checkpoint_sha256": None,
            "raw_data_path": None,
            "metrics_path": str(metrics_path) if metrics_path else None,
            "log_path": None,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
