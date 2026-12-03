"""Physically Calibrated 6-DoF Suite (EXP-ARG-PHYS) for AEROSPACE-RL-MISSILE-01.

Operating point (calibrated on seed 101):
  - aero='realistic' (compressible aero, radome kappa_r=0.02, 20 ms seeker lag,
    60 deg FOV lock-loss, Gaussian/bias sensor noise, 1-step 16.67 ms transport
    delay, 20 ms fin lag, 7.5g weave/barrel targets, 15 m proximity fuse).
  - Physically grounded 18-parameter manufacturing/aerodynamic/actuator DR
    (0.5x scale, zero unphysical double-counted extra actuator delay):
      apn_rate=39.8%, tpn_tuned=60.2%, kalman_apn=74.6% (Barrel 50.0%).

Runs end-to-end:
  1. Strong classical baselines (tpn_tuned, kalman_apn) on seed 101 with full
     per-episode miss distances (for Fig. 4 ECDF & failure decomposition) and
     3-D trajectories (for Fig. 6).
  2. Strong RL arms & E3 ablations (arg, residual_ppo_strong, abl_no_history,
     abl_fixed_gate, abl_raw_apn_prior) with full-episode 256-step rollouts,
     gamma=0.998, lam=0.98, leak-free VAL-42 checkpoint selection, TEST-101
     evaluation, and 60 Hz CPU/GPU latency profiling.
  3. Zero-shot E4 robustness (kappa_r, noise, DR scale) & E5 OOD (9g/10g,
     shifted weave freq) sweeps right after arg & residual_ppo_strong finish.
"""

import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[4]
BENCH_ROOT = REPO_ROOT / "aerospace-rl-benchmark"
SCRIPT_DIR = Path(__file__).resolve().parent
for p in (str(BENCH_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from tensordict import TensorDict

import environments.missile.env as missile_mod
from algorithms.residual.residual_env import zero_init_policy_output
from algorithms.train_utils import run_training, RslVecEnv
from rsl_rl.runners import OnPolicyRunner
from environments.missile.env import MissileInterceptEnv

from eval_utils import eval_policy_on_env, write_manifest
from sc_apr_wrapper import SCAPRVecEnv
from tier2_baselines import KalmanAPNBaseline, StrongResidualVecEnv, TunedTPNBaseline

OUT_ROOT = REPO_ROOT / "papers" / "missile_intercept" / "experiments" / "results" / "EXP-ARG-PHYS"

BEST_TPN_CFG = dict(n_prime=18.0, alpha_los=0.8, grav_bias=0.5)
BEST_KAL_CFG = dict(n_prime=18.0, alpha=0.75, beta=0.18, tau_lead=0.05, grav_bias=1.0)


def make_dr_dict(scale=0.5, max_act_delay=0.0):
    def sym(delta):
        return (1.0 - delta * scale, 1.0 + delta * scale)
    return {
        "thrust": sym(0.03),
        "mass": sym(0.03),
        "sensor": sym(0.20),
        "cg": sym(0.05),
        "cg_y": sym(0.05),
        "cg_z": sym(0.05),
        "inertia": sym(0.10),
        "inertia_x": sym(0.10),
        "inertia_y": sym(0.10),
        "inertia_z": sym(0.10),
        "cl_alpha": sym(0.08),
        "cd0": sym(0.15),
        "stall": sym(0.10),
        "oswald": sym(0.05),
        "actuator_deadband": (1.0 - 0.50 * scale, 1.0 + 1.00 * scale),
        "actuator_backlash": (1.0 - 0.50 * scale, 1.0 + 1.00 * scale),
        "actuator_asymmetry": sym(0.30),
        "actuator_delay": (0.0, float(max_act_delay)),
    }


DR_PHYS = make_dr_dict(0.50, 0.0)
ENV_KWARGS = dict(aero="realistic", domain_randomize=DR_PHYS, reward_variant="terminal_gauss")

PPO_BASE = dict(
    num_envs=512,
    num_steps_per_env=256,   # 4.27 s full-episode rollout (131,072 steps/update)
    updates=100,             # 13.11M transitions
    gamma=0.998,
    lam=0.98,
    learning_rate=1.5e-4,
    lr_schedule="fixed",
    entropy_coef=0.0002,
    num_learning_epochs=4,
    num_mini_batches=8,
    clip_param=0.15,
    distribution="gaussian",
)


def arg_init_hook(runner):
    info = zero_init_policy_output(runner)
    runner.save_interval = 25
    if hasattr(runner, "cfg") and isinstance(runner.cfg, dict):
        runner.cfg["save_interval"] = 25
    return info


def fmt_row(tag, name, res):
    ov = res["overall"]
    bt = res["by_type"]
    return (
        f"[{tag}] {name:20s} | SR={ov['sr']*100:5.1f}% "
        f"(S:{bt['straight']['sr']*100:5.1f} W:{bt['weave']['sr']*100:5.1f} B:{bt['barrel']['sr']*100:5.1f}) "
        f"| med={ov['miss_med_m']:5.1f}m p90={ov['miss_p90_m']:5.1f}m "
        f"| sat={ov['sat_frac']*100:4.1f}% du={ov['mean_du']:.4f} lockL={ov['lock_loss_frac']*100:4.2f}%"
    )


def load_specific_ckpt(run_dir, ckpt_path, env):
    cfg = json.loads((Path(run_dir) / "config.json").read_text())
    init_std = cfg.get("actor", {}).get("distribution_cfg", {}).get("init_std")
    if isinstance(init_std, list):
        cfg["actor"]["distribution_cfg"]["init_std"] = torch.tensor(init_std)
    runner = OnPolicyRunner(
        RslVecEnv(env), cfg, log_dir=str(Path(run_dir) / "_eval_tb"), device=str(env.device)
    )
    runner.load(str(ckpt_path))
    return runner.get_inference_policy(device=str(env.device))


def select_best_val_ckpt(arm_dir, wrap_fn, val_seed=42):
    arm_dir = Path(arm_dir)
    cands = sorted(arm_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if (arm_dir / "checkpoint.pt").exists():
        cands.append(arm_dir / "checkpoint.pt")
    base_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=val_seed, **ENV_KWARGS)
    eval_env = wrap_fn(base_env)
    best_ckpt, best_sr, best_med = cands[-1], -1.0, 1e9
    val_log = []
    for ckpt in cands:
        pol = load_specific_ckpt(arm_dir, ckpt, eval_env)
        res = eval_policy_on_env(base_env, eval_env, pol, seed=val_seed, max_episodes=256)
        sr, med = res["overall"]["sr"], res["overall"]["miss_med_m"]
        val_log.append({"ckpt": ckpt.name, "val_sr": sr, "val_med_m": med})
        print(f"    [VAL-42] {ckpt.name:16s} -> SR={sr*100:5.1f}% med={med:5.1f}m", flush=True)
        if (sr > best_sr) or (sr == best_sr and med < best_med):
            best_sr, best_med, best_ckpt = sr, med, ckpt
    eval_env.close()
    print(f"    >>> Selected best val ckpt: {best_ckpt.name} (val SR={best_sr*100:.1f}%, med={best_med:.1f}m)", flush=True)
    return best_ckpt, val_log


def profile_latency(policy, obs_dim):
    stats = {}
    for dev_name in ("cuda", "cpu"):
        if dev_name == "cuda" and not torch.cuda.is_available():
            continue
        x = TensorDict({"policy": torch.zeros((1, obs_dim), device=dev_name, dtype=torch.float32)}, batch_size=[1])
        pol = policy
        if dev_name == "cpu":
            pol = copy.deepcopy(policy)
            if hasattr(pol, "to"):
                pol = pol.to("cpu")
        if hasattr(pol, "reset"):
            pol.reset(None)
        with torch.inference_mode():
            for _ in range(100):
                _ = pol(x)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            times_ms = []
            for _ in range(1000):
                t0 = time.perf_counter()
                _ = pol(x)
                if dev_name == "cuda":
                    torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms)
        stats[dev_name] = {
            "mean_ms": round(float(arr.mean()), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "p99_ms": round(float(np.percentile(arr, 99)), 4),
        }
    return stats


def eval_per_episode_ecdf(base_env, eval_env, act_fn, *, seed=101, max_episodes=256, is_classical=False, classical_ctrl=None):
    """Lightweight helper to extract exact per-episode (t_type, d_min, kill, lock_loss, v_end) for Fig. 4 ECDF & failure decomposition."""
    from eval_utils import _reset_env_rng
    torch.manual_seed(seed)
    _reset_env_rng(base_env)
    obs = eval_env.reset()
    if is_classical and classical_ctrl is not None:
        classical_ctrl.reset_idx(base_env.reset_buf)

    n = base_env.num_envs
    ep_steps = torch.zeros(n, device=base_env.device)
    ep_ll = torch.zeros(n, device=base_env.device)
    rec = {"t_type": [], "d_min": [], "kill": [], "lock_loss": [], "v_end": []}
    orig_reset = base_env.reset_idx

    def spy_reset(mask, *args, **kwargs):
        if mask.any():
            idx = mask.nonzero(as_tuple=False).squeeze(-1)
            rec["t_type"].extend(base_env.t_type[idx].cpu().tolist())
            rec["d_min"].extend(base_env.min_distance[idx].cpu().tolist())
            rec["kill"].extend(base_env.complete[idx].cpu().tolist())
            rec["lock_loss"].extend((ep_ll[idx] / ep_steps[idx].clamp_min(1.0)).cpu().tolist())
            _, _, v, _ = base_env.plant.state()
            rec["v_end"].extend(v[idx].norm(dim=-1).cpu().tolist())
            ep_steps[idx] = 0.0
            ep_ll[idx] = 0.0
        return orig_reset(mask, *args, **kwargs)

    base_env.reset_idx = spy_reset
    try:
        while len(rec["kill"]) < max_episodes:
            with torch.no_grad():
                act = act_fn(obs)
            obs, _, term, trunc, _ = eval_env.step(act)
            ep_steps += 1.0
            ep_ll += (~base_env.seeker_lock).float()
            if is_classical and classical_ctrl is not None:
                done = term | trunc
                if done.any():
                    classical_ctrl.reset_idx(done)
    finally:
        base_env.reset_idx = orig_reset

    return {k: v[:max_episodes] for k, v in rec.items()}


def run_e4_e5_sweeps(arg_dir, arg_ckpt, res_dir, res_ckpt):
    print("\n================ STEP 3: Zero-Shot E4 Robustness & E5 OOD Sweeps ================", flush=True)
    out = {"e4_radome": {}, "e4_noise": {}, "e4_dr": {}, "e5_ood": {}}

    def eval_point(env_kw, noise_scale=1.0, radome_slope=None):
        orig_rad = missile_mod.RADOME_SLOPE
        if radome_slope is not None:
            missile_mod.RADOME_SLOPE = float(radome_slope)
        res_pt = {}
        try:
            env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=101, **env_kw)
            if noise_scale != 1.0 and env._sensor is not None:
                for attr in (
                    "gyro_sigma", "attitude_sigma", "velocity_sigma", "position_sigma",
                    "bias_step", "seeker_position_sigma", "seeker_velocity_sigma", "seeker_los_sigma",
                ):
                    if hasattr(env._sensor, attr):
                        setattr(env._sensor, attr, getattr(env._sensor, attr) * float(noise_scale))
            for cname, ctrl in [
                ("tpn_tuned", TunedTPNBaseline(env, **BEST_TPN_CFG)),
                ("kalman_apn", KalmanAPNBaseline(env, **BEST_KAL_CFG)),
            ]:
                r = eval_policy_on_env(env, env, ctrl.actions, seed=101, max_episodes=256, is_classical=True, classical_ctrl=ctrl)
                res_pt[cname] = r["overall"]
            for mname, mdir, mckpt, kind in [
                ("residual_ppo_strong", res_dir, res_ckpt, "res"),
                ("arg", arg_dir, arg_ckpt, "arg"),
            ]:
                wenv = SCAPRVecEnv(env, history_len=4, prior_feedback=True) if kind == "arg" else StrongResidualVecEnv(
                    env, KalmanAPNBaseline(env, **BEST_KAL_CFG), history_len=4, residual_rho=0.25
                )
                pol = load_specific_ckpt(mdir, mckpt, wenv)
                r = eval_policy_on_env(env, wenv, pol, seed=101, max_episodes=256)
                res_pt[mname] = r["overall"]
            env.close()
        finally:
            missile_mod.RADOME_SLOPE = orig_rad
        return res_pt

    for kr in (0.0, 0.02, 0.04, 0.06):
        out["e4_radome"][str(kr)] = eval_point(ENV_KWARGS, radome_slope=kr)
        print(f"  [E4-radome] kr={kr}: " + " | ".join(f"{k}={v['sr']*100:.1f}%" for k, v in out["e4_radome"][str(kr)].items()), flush=True)

    for ns in (0.0, 1.0, 2.0, 3.0):
        out["e4_noise"][str(ns)] = eval_point(ENV_KWARGS, noise_scale=ns)
        print(f"  [E4-noise]  ns={ns}x: " + " | ".join(f"{k}={v['sr']*100:.1f}%" for k, v in out["e4_noise"][str(ns)].items()), flush=True)

    for dr_s in (0.0, 0.25, 0.50, 0.75, 1.0):
        kw = dict(aero="realistic", domain_randomize=(make_dr_dict(dr_s, 0.0) if dr_s > 0 else False), reward_variant="terminal_gauss")
        out["e4_dr"][str(dr_s)] = eval_point(kw)
        print(f"  [E4-DR]     dr={dr_s}: " + " | ".join(f"{k}={v['sr']*100:.1f}%" for k, v in out["e4_dr"][str(dr_s)].items()), flush=True)

    orig_g, orig_fw = missile_mod.A_LAT, missile_mod.F_WEAVE
    for label, tg, fw in [
        ("nom_7.5g_0.75Hz", 7.5, 0.75),
        ("ood_9g", 9.0, 0.75),
        ("ood_10g", 10.0, 0.75),
        ("ood_weave_0.5Hz", 7.5, 0.50),
        ("ood_weave_1.0Hz", 7.5, 1.00),
    ]:
        try:
            missile_mod.A_LAT = tg
            missile_mod.F_WEAVE = fw
            out["e5_ood"][label] = eval_point(ENV_KWARGS)
            print(f"  [E5-OOD]    {label}: " + " | ".join(f"{k}={v['sr']*100:.1f}%" for k, v in out["e5_ood"][label].items()), flush=True)
        finally:
            missile_mod.A_LAT = orig_g
            missile_mod.F_WEAVE = orig_fw

    (OUT_ROOT / "e4_e5_results.json").write_text(json.dumps(out, indent=2))
    return out


def build_arm_registry():
    return {
        "arg": (lambda e: SCAPRVecEnv(e, history_len=4, prior_feedback=True), 139, 0.08, "EXP-002"),
        "residual_ppo_strong": (
            lambda e: StrongResidualVecEnv(e, KalmanAPNBaseline(e, **BEST_KAL_CFG), history_len=4, residual_rho=0.25),
            136, 0.08, "EXP-002",
        ),
        "abl_no_history": (lambda e: SCAPRVecEnv(e, history_len=1, prior_feedback=True), 37, 0.08, "EXP-003"),
        "abl_fixed_gate": (lambda e: SCAPRVecEnv(e, history_len=4, fixed_gate=True, prior_feedback=True), 139, 0.08, "EXP-003"),
        "abl_raw_apn_prior": (lambda e: SCAPRVecEnv(e, history_len=4, raw_apn_prior=True, prior_feedback=True), 139, 0.08, "EXP-003"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", type=str, default="arg,residual_ppo_strong,abl_no_history,abl_fixed_gate,abl_raw_apn_prior")
    parser.add_argument("--updates", type=int, default=100)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_ROOT / "phys_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"classical": {}, "arms": {}, "latency": {}}
    ecdf_path = OUT_ROOT / "ecdf_seed101.json"
    ecdf_data = json.loads(ecdf_path.read_text()) if ecdf_path.exists() else {}
    trajs_path = OUT_ROOT / "trajectories_seed101.json"
    trajs = json.loads(trajs_path.read_text()) if trajs_path.exists() else {}

    # Step 1: Strong Classical Baselines on DR_PHYS (seed 101)
    if "kalman_apn" not in summary["classical"]:
        print("\n================ STEP 1: Strong Classical Baselines (DR_PHYS, seed 101) ================", flush=True)
        env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=101, **ENV_KWARGS)
        for cname, ctrl in [
            ("tpn_tuned", TunedTPNBaseline(env, **BEST_TPN_CFG)),
            ("kalman_apn", KalmanAPNBaseline(env, **BEST_KAL_CFG)),
        ]:
            rec_t = (cname == "kalman_apn")
            res = eval_policy_on_env(env, env, ctrl.actions, seed=101, max_episodes=256, is_classical=True, classical_ctrl=ctrl, record_trajectories=rec_t)
            if rec_t:
                trajs[cname] = res.pop("trajectories")
            summary["classical"][cname] = res
            ecdf_data[cname] = eval_per_episode_ecdf(env, env, ctrl.actions, seed=101, max_episodes=256, is_classical=True, classical_ctrl=ctrl)
            print(fmt_row("TEST-101", cname, res), flush=True)
        env.close()
        summary_path.write_text(json.dumps(summary, indent=2))
        ecdf_path.write_text(json.dumps(ecdf_data))
        trajs_path.write_text(json.dumps(trajs))

    # Step 2: Strong RL Arms + E3 Ablations
    registry = build_arm_registry()
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    selected_ckpts = {}

    for arm_name in arm_list:
        wrap_fn, obs_dim, init_std, exp_id = registry[arm_name]
        arm_dir = OUT_ROOT / arm_name / "seed_7"
        ckpt_final = arm_dir / "checkpoint.pt"
        metrics_path = arm_dir / "eval_seed101.json"

        start_iso = datetime.now(timezone.utc).isoformat()
        if ckpt_final.exists():
            print(f"\n>>> Reusing completed run: {arm_dir} <<<", flush=True)
            train_s = 0.0
        else:
            print(f"\n>>> Training {arm_name} (DR_PHYS, seed=7, updates={args.updates}x256steps) <<<", flush=True)
            ppo_cfg = dict(PPO_BASE, updates=args.updates, seed=7, init_std=init_std)
            t0 = time.time()
            run_training(
                "missile", MissileInterceptEnv, out_dir=arm_dir,
                env_kwargs=ENV_KWARGS, env_wrapper=wrap_fn,
                runner_init_hook=arg_init_hook, **ppo_cfg,
            )
            train_s = round(time.time() - t0, 1)
        end_iso = datetime.now(timezone.utc).isoformat()

        best_ckpt, val_log = select_best_val_ckpt(arm_dir, wrap_fn, val_seed=42)
        selected_ckpts[arm_name] = (arm_dir, best_ckpt)

        base_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=101, **ENV_KWARGS)
        eval_env = wrap_fn(base_env)
        policy = load_specific_ckpt(arm_dir, best_ckpt, eval_env)
        rec_traj = arm_name in ("arg", "residual_ppo_strong")
        eval_res = eval_policy_on_env(base_env, eval_env, policy, seed=101, max_episodes=256, record_trajectories=rec_traj)
        if rec_traj:
            trajs[arm_name] = eval_res.pop("trajectories")
            trajs_path.write_text(json.dumps(trajs))
        if arm_name in ("arg", "residual_ppo_strong"):
            ecdf_data[arm_name] = eval_per_episode_ecdf(base_env, eval_env, policy, seed=101, max_episodes=256)
            ecdf_path.write_text(json.dumps(ecdf_data))

        eval_res["train_wall_s"] = train_s
        eval_res["selected_ckpt"] = best_ckpt.name
        eval_res["val_seed42_curve"] = val_log
        print(fmt_row("TEST-101 s7", arm_name, eval_res) + f" | ckpt={best_ckpt.name} | train={train_s:.1f}s", flush=True)

        if arm_name not in summary["latency"]:
            summary["latency"][arm_name] = profile_latency(policy, obs_dim)
            print(f"    Latency {arm_name}: {summary['latency'][arm_name]}", flush=True)

        eval_env.close()
        metrics_path.write_text(json.dumps(eval_res, indent=2))
        summary["arms"][arm_name] = eval_res
        summary_path.write_text(json.dumps(summary, indent=2))

        write_manifest(
            arm_dir, experiment_id=exp_id, run_id="RUN-PHYS-S7",
            evidence_type="Main" if exp_id == "EXP-002" else "Ablation",
            algorithm="PPO-Gaussian-FullEp", method_variant=arm_name,
            training_seeds=[7], evaluation_seeds=[101],
            start_iso=start_iso, end_iso=end_iso, wall_s=train_s,
            transitions=PPO_BASE["num_envs"] * PPO_BASE["num_steps_per_env"] * args.updates,
            metrics_path=metrics_path, checkpoint_path=best_ckpt,
            hyperparameters=dict(PPO_BASE, init_std=init_std),
        )

        # Immediately run E4/E5 right after both main arms (arg & residual_ppo_strong) complete!
        if "arg" in selected_ckpts and "residual_ppo_strong" in selected_ckpts and not (OUT_ROOT / "e4_e5_results.json").exists():
            run_e4_e5_sweeps(
                selected_ckpts["arg"][0], selected_ckpts["arg"][1],
                selected_ckpts["residual_ppo_strong"][0], selected_ckpts["residual_ppo_strong"][1],
            )

    print("\n=== EXP-ARG-PHYS SUITE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
