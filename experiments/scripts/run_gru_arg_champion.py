"""Recurrent GRU-ARG Champion Training & Evaluation (EXP-GRU-ARG) for AEROSPACE-RL-MISSILE-01.

Upgrades M2 from a 67 ms short-horizon MLP to a 128-dim Recurrent GRU operating
on the 44-dim observer-augmented causal feature stream:
    psi_t = [o_t (34), lam_hat_t (3), lam_dot_t (3), L_t (1), u_prior_{t-1} (3)]
Uses OnPolicyRunner directly with rsl_rl.models.RNNModel (GRU-128), periodic
checkpointing every 25 updates, and leak-free validation selection on seed 42.
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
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

from algorithms.residual.residual_env import zero_init_policy_output
from algorithms.train_utils import RslVecEnv, build_cfg
from rsl_rl.runners import OnPolicyRunner
from environments.missile.env import MissileInterceptEnv

from eval_utils import TYPE_NAMES, _reset_env_rng
from run_missile_phys_suite import DR_PHYS, fmt_row, profile_latency
from sc_apr_wrapper import SCAPRVecEnv

OUT_ROOT = REPO_ROOT / "papers" / "missile_intercept" / "experiments" / "results" / "EXP-GRU-ZEM"
ENV_KWARGS = dict(aero="realistic", domain_randomize=DR_PHYS, reward_variant="zem")


def make_gru_env(base_env):
    return SCAPRVecEnv(
        base_env,
        history_len=1,
        gate_amp=0.50,
        residual_scale=0.50,
        prior_feedback=True,
        observer_features=True,
    )


def make_gru_cfg(seed, updates, rnn_hidden=128, init_std=0.08, lr=2.0e-4):
    cfg = build_cfg(
        num_steps_per_env=256,
        gamma=0.998,
        lam=0.98,
        learning_rate=lr,
        lr_schedule="fixed",
        entropy_coef=0.0002,
        num_learning_epochs=4,
        num_mini_batches=8,
        clip_param=0.15,
        distribution="gaussian",
        init_std=init_std,
    )
    cfg["seed"] = int(seed)
    cfg["max_iterations"] = int(updates)
    cfg["save_interval"] = 25
    cfg["actor"]["class_name"] = "RNNModel"
    cfg["actor"]["hidden_dims"] = [128]
    cfg["actor"]["rnn_type"] = "gru"
    cfg["actor"]["rnn_hidden_dim"] = rnn_hidden
    cfg["actor"]["rnn_num_layers"] = 1
    cfg["critic"]["class_name"] = "RNNModel"
    cfg["critic"]["hidden_dims"] = [128]
    cfg["critic"]["rnn_type"] = "gru"
    cfg["critic"]["rnn_hidden_dim"] = rnn_hidden
    cfg["critic"]["rnn_num_layers"] = 1
    return cfg


def eval_rnn_on_env(base_env, eval_env, policy, *, seed=101, max_episodes=256):
    """Ground-truth env.reset_idx spy evaluation with proper RNN hidden-state reset on done."""
    torch.manual_seed(seed)
    _reset_env_rng(base_env)
    obs = eval_env.reset()
    if hasattr(policy, "reset"):
        policy.reset(None)

    n = base_env.num_envs
    ep_steps = torch.zeros(n, device=base_env.device)
    ep_sat = torch.zeros(n, device=base_env.device)
    ep_du = torch.zeros(n, device=base_env.device)
    ep_ll = torch.zeros(n, device=base_env.device)
    prev_u = torch.zeros((n, 3), device=base_env.device)
    has_prev = torch.zeros(n, device=base_env.device, dtype=torch.bool)

    rec = {
        "t_type": [], "kill": [], "d_min": [], "v_end": [],
        "t_flight": [], "sat": [], "du": [], "lock_loss": [],
    }
    orig_reset = base_env.reset_idx

    def spy_reset(mask, *args, **kwargs):
        if mask.any():
            idx = mask.nonzero(as_tuple=False).squeeze(-1)
            steps = ep_steps[idx].clamp_min(1.0)
            _, _, v, _ = base_env.plant.state()
            rec["t_type"].extend(base_env.t_type[idx].cpu().tolist())
            rec["kill"].extend(base_env.complete[idx].cpu().tolist())
            rec["d_min"].extend(base_env.min_distance[idx].cpu().tolist())
            rec["v_end"].extend(v[idx].norm(dim=-1).cpu().tolist())
            rec["t_flight"].extend((steps / 60.0).cpu().tolist())
            rec["sat"].extend((ep_sat[idx] / steps).cpu().tolist())
            rec["du"].extend((ep_du[idx] / (steps - 1.0).clamp_min(1.0)).cpu().tolist())
            rec["lock_loss"].extend((ep_ll[idx] / steps).cpu().tolist())
            ep_steps[idx] = 0.0
            ep_sat[idx] = 0.0
            ep_du[idx] = 0.0
            ep_ll[idx] = 0.0
            has_prev[idx] = False
        return orig_reset(mask, *args, **kwargs)

    base_env.reset_idx = spy_reset
    try:
        while len(rec["kill"]) < max_episodes:
            with torch.no_grad():
                act = policy(obs)
            obs, _, term, trunc, _ = eval_env.step(act)
            u_app = eval_env.last_applied
            ep_steps += 1.0
            ep_sat += (u_app[:, 1:3].abs().max(dim=-1).values >= 0.99).float()
            du_step = (u_app - prev_u).norm(dim=-1)
            ep_du += torch.where(has_prev, du_step, torch.zeros_like(du_step))
            prev_u.copy_(u_app)
            has_prev.fill_(True)
            ep_ll += (~base_env.seeker_lock).float()
            done = term | trunc
            if done.any() and hasattr(policy, "reset"):
                policy.reset(done)
    finally:
        base_env.reset_idx = orig_reset

    for k in rec:
        rec[k] = rec[k][:max_episodes]

    def agg_slice(idxs):
        if not idxs:
            return {"episodes": 0, "sr": 0.0, "miss_med_m": 0.0, "miss_p90_m": 0.0,
                    "term_speed_mps": 0.0, "flight_time_s": 0.0, "sat_frac": 0.0, "mean_du": 0.0, "lock_loss_frac": 0.0}
        d = np.array([rec["d_min"][i] for i in idxs])
        return {
            "episodes": len(idxs),
            "sr": round(float(np.mean([rec["kill"][i] for i in idxs])), 4),
            "miss_med_m": round(float(np.median(d)), 2),
            "miss_p90_m": round(float(np.percentile(d, 90)), 2),
            "term_speed_mps": round(float(np.mean([rec["v_end"][i] for i in idxs])), 1),
            "flight_time_s": round(float(np.mean([rec["t_flight"][i] for i in idxs])), 2),
            "sat_frac": round(float(np.mean([rec["sat"][i] for i in idxs])), 4),
            "mean_du": round(float(np.mean([rec["du"][i] for i in idxs])), 4),
            "lock_loss_frac": round(float(np.mean([rec["lock_loss"][i] for i in idxs])), 4),
        }

    all_idx = list(range(len(rec["kill"])))
    by_type = {tname: agg_slice([i for i in all_idx if rec["t_type"][i] == tid]) for tid, tname in enumerate(TYPE_NAMES)}
    return {"overall": agg_slice(all_idx), "by_type": by_type}, rec


def load_rnn_ckpt(run_dir, ckpt_path, env):
    cfg = json.loads((Path(run_dir) / "config.json").read_text())
    runner = OnPolicyRunner(RslVecEnv(env), cfg, log_dir=str(Path(run_dir) / "_eval_tb"), device=str(env.device))
    runner.load(str(ckpt_path))
    return runner.get_inference_policy(device=str(env.device))


def select_best_val_rnn(arm_dir, val_seed=42):
    arm_dir = Path(arm_dir)
    cands = sorted(arm_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if (arm_dir / "checkpoint.pt").exists():
        cands.append(arm_dir / "checkpoint.pt")
    base_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=val_seed, **ENV_KWARGS)
    wenv = make_gru_env(base_env)
    best_ckpt, best_sr, best_med = cands[-1], -1.0, 1e9
    val_log = []
    for ckpt in cands:
        pol = load_rnn_ckpt(arm_dir, ckpt, wenv)
        res, _ = eval_rnn_on_env(base_env, wenv, pol, seed=val_seed, max_episodes=256)
        sr, med = res["overall"]["sr"], res["overall"]["miss_med_m"]
        val_log.append({"ckpt": ckpt.name, "val_sr": sr, "val_med_m": med})
        print(f"    [VAL-42] {ckpt.name:16s} -> SR={sr*100:5.1f}% med={med:5.1f}m", flush=True)
        if (sr > best_sr) or (sr == best_sr and med < best_med):
            best_sr, best_med, best_ckpt = sr, med, ckpt
    wenv.close()
    print(f"    >>> Selected best val ckpt: {best_ckpt.name} (val SR={best_sr*100:.1f}%, med={best_med:.1f}m)", flush=True)
    return best_ckpt, val_log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="7,13,21")
    parser.add_argument("--updates", type=int, default=150)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--rnn-hidden", type=int, default=128)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_ROOT / "gru_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"seeds": {}, "aggregate": {}}
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    for seed in seeds:
        skey = f"seed_{seed}"
        arm_dir = OUT_ROOT / f"gru_arg_s{seed}"
        if skey in summary["seeds"]:
            print(f"[SKIP] {skey} already completed.", flush=True)
            continue
        if arm_dir.exists():
            shutil.rmtree(arm_dir)
        arm_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n>>> Training Recurrent GRU-ARG (hid={args.rnn_hidden}, obs=44, seed={seed}, updates={args.updates}) <<<", flush=True)
        t0 = time.time()
        torch.manual_seed(seed)
        base_env = MissileInterceptEnv(num_envs=args.num_envs, backend="gpu", seed=seed, **ENV_KWARGS)
        wenv = make_gru_env(base_env)
        cfg = make_gru_cfg(seed=seed, updates=args.updates, rnn_hidden=args.rnn_hidden, init_std=0.08, lr=2.0e-4)
        (arm_dir / "config.json").write_text(json.dumps(cfg, indent=2))

        runner = OnPolicyRunner(RslVecEnv(wenv), cfg, log_dir=str(arm_dir), device=str(base_env.device))
        zero_init_policy_output(runner)

        # Warmup-cosine LR over chunks of 25 updates so checkpoints save every 25 updates!
        lr_peak, lr_end, warmup = 2.0e-4, 3.0e-5, 10
        done_u = 0
        while done_u < args.updates:
            chunk = min(25, args.updates - done_u)
            step_mid = done_u + 0.5 * chunk
            if step_mid < warmup:
                lr_now = lr_end + (lr_peak - lr_end) * (step_mid / max(warmup, 1))
            else:
                prog = min((step_mid - warmup) / max(args.updates - warmup, 1), 1.0)
                lr_now = lr_end + 0.5 * (lr_peak - lr_end) * (1.0 + math.cos(math.pi * prog))
            runner.alg.learning_rate = lr_now
            for pg in runner.alg.optimizer.param_groups:
                pg["lr"] = lr_now
            runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=(done_u == 0))
            done_u += chunk
            runner.save(str(arm_dir / f"model_{done_u}.pt"))

        runner.save(str(arm_dir / "checkpoint.pt"))
        wenv.close()
        wall_s = round(time.time() - t0, 1)

        best_ckpt, val_log = select_best_val_rnn(arm_dir, val_seed=42)
        base_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=101, **ENV_KWARGS)
        wenv = make_gru_env(base_env)
        pol = load_rnn_ckpt(arm_dir, best_ckpt, wenv)
        res, raw_rec = eval_rnn_on_env(base_env, wenv, pol, seed=101, max_episodes=256)
        wenv.close()

        res["train_wall_s"] = wall_s
        res["selected_ckpt"] = best_ckpt.name
        res["val_seed42_curve"] = val_log
        if seed == seeds[0]:
            if hasattr(pol, "reset"):
                pol.reset(None)
            res["latency"] = profile_latency(pol, 44)
            (OUT_ROOT / f"ecdf_s{seed}.json").write_text(json.dumps({
                "t_type": raw_rec["t_type"], "d_min": raw_rec["d_min"], "kill": raw_rec["kill"]
            }))

        summary["seeds"][skey] = res
        print(fmt_row(f"TEST-101 s{seed}", "gru_arg", res) + f" | ckpt={best_ckpt.name} | train={wall_s}s", flush=True)

        all_ov = [v["overall"] for v in summary["seeds"].values()]
        all_bt = [v["by_type"] for v in summary["seeds"].values()]
        agg = {"n_seeds": len(all_ov)}
        for k in ("sr", "miss_med_m", "miss_p90_m", "term_speed_mps", "sat_frac", "mean_du"):
            vals = [x[k] for x in all_ov]
            agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4)}
        for tname in ("straight", "weave", "barrel"):
            vals = [x[tname]["sr"] for x in all_bt]
            agg[f"sr_{tname}"] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4)}
        summary["aggregate"] = agg
        summary_path.write_text(json.dumps(summary, indent=2))

    print("\n=== EXP-GRU-ARG AGGREGATE ===", flush=True)
    print(json.dumps(summary["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
