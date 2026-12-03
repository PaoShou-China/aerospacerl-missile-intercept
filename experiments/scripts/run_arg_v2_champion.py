"""ARG-v2 Champion Suite (EXP-ARG-V2): Observer-Augmented Compact State + Cosine LR + Sigma Annealing.

Strictly causal, zero privileged state, zero reward modification:
  - M1: Lock-aware alpha-beta Kalman-Lead PN prior (alpha=0.75, beta=0.18, tau_lead=50 ms, N_0=18).
  - M2: Observer-augmented compact causal state psi_t = [o_t, (diffs if H>1), lam_hat_t, lam_dot_t, L_t, u_prior_{t-1}]
        (44 dims for H=1, 78 dims for H=2), directly exposing M1's noise-filtered LOS rate & derivative.
  - M3: Orthogonal 4-dim Gaussian action [a_res(3), a_gate(1)] with rho=0.50, delta_g=0.50.
  - Optimization: 180 full-episode updates (23.6M transitions), warmup-cosine LR (2.0e-4 -> 2.0e-5),
        sigma annealing (0.08 -> 0.03) for high-precision endgame Straight/Weave + aggressive Barrel capture.
"""

import argparse
import json
import os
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
from algorithms.train_utils import run_training
from environments.missile.env import MissileInterceptEnv

from eval_utils import eval_policy_on_env
from run_missile_phys_suite import (
    ENV_KWARGS,
    eval_per_episode_ecdf,
    fmt_row,
    load_specific_ckpt,
    profile_latency,
    select_best_val_ckpt,
)
from sc_apr_wrapper import SCAPRVecEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--seeds", type=str, default="7,13,21")
    parser.add_argument("--updates", type=int, default=180)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--tag", type=str, default="arg_v2_h1")
    args = parser.parse_args()

    out_root = REPO_ROOT / "papers" / "missile_intercept" / "experiments" / "results" / f"EXP-{args.tag.upper()}"
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "v2_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"config": vars(args), "seeds": {}, "aggregate": {}}

    obs_dim = 34 * args.history_len + 10  # +3 lam_hat +3 lam_dot +1 lock +3 u_prior

    def make_env(base_env):
        return SCAPRVecEnv(
            base_env,
            history_len=args.history_len,
            gate_amp=0.50,
            residual_scale=0.50,
            prior_feedback=True,
            observer_features=True,
        )

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    for seed in seeds:
        skey = f"seed_{seed}"
        arm_dir = out_root / f"{args.tag}_s{seed}"
        if skey in summary["seeds"]:
            print(f"[SKIP] {skey} already completed.", flush=True)
            continue

        print(f"\n>>> Training {args.tag} (H={args.history_len}, obs_dim={obs_dim}, seed={seed}, updates={args.updates}) <<<", flush=True)
        t0 = time.time()
        run_training(
            task="missile",
            env_cls=MissileInterceptEnv,
            num_envs=args.num_envs,
            updates=args.updates,
            seed=seed,
            backend="gpu",
            out_dir=arm_dir,
            env_kwargs=ENV_KWARGS,
            env_wrapper=make_env,
            lr_cosine=True,
            learning_rate=2.0e-4,
            learning_rate_end=2.0e-5,
            lr_warmup_updates=10,
            sigma_anneal_to=0.03,
            runner_init_hook=zero_init_policy_output,
            num_steps_per_env=256,
            gamma=0.998,
            lam=0.98,
            lr_schedule="fixed",
            entropy_coef=0.0002,
            num_learning_epochs=4,
            num_mini_batches=8,
            clip_param=0.15,
            distribution="gaussian",
            init_std=0.08,
        )
        wall_s = round(time.time() - t0, 1)

        best_ckpt, val_log = select_best_val_ckpt(arm_dir, make_env, val_seed=42)
        base_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=101, **ENV_KWARGS)
        wenv = make_env(base_env)
        pol = load_specific_ckpt(arm_dir, best_ckpt, wenv)
        res = eval_policy_on_env(base_env, wenv, pol, seed=101, max_episodes=256)
        ecdf = eval_per_episode_ecdf(base_env, wenv, pol, seed=101, max_episodes=256)
        wenv.close()

        res["train_wall_s"] = wall_s
        res["selected_ckpt"] = best_ckpt.name
        res["val_seed42_curve"] = val_log
        if seed == seeds[0]:
            res["latency"] = profile_latency(pol, obs_dim)
            (out_root / f"ecdf_s{seed}.json").write_text(json.dumps(ecdf))

        summary["seeds"][skey] = res
        print(fmt_row(f"TEST-101 s{seed}", args.tag, res) + f" | train={wall_s}s", flush=True)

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

    print(f"\n=== {args.tag} AGGREGATE ===", flush=True)
    print(json.dumps(summary["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
