"""Matched 3-Seed Evaluation for Fixed-Gate R-PPO (seeds 13, 21) on DR_PHYS.

Uses identical wrapper, PPO hyperparameters, and seed-101 deterministic eval
protocol as EXP-ARG-PHYS seed 7 so Table III reports matched 3-seed {7, 13, 21}
mean +- std for both Fixed-Gate R-PPO and ARG.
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

from algorithms.residual.residual_env import zero_init_policy_output
from algorithms.train_utils import run_training
from environments.missile.env import MissileInterceptEnv

from eval_utils import eval_policy_on_env
from run_missile_phys_suite import BEST_KAL_CFG, ENV_KWARGS, fmt_row, load_specific_ckpt
from tier2_baselines import KalmanAPNBaseline, StrongResidualVecEnv

OUT_ROOT = REPO_ROOT / "papers" / "missile_intercept" / "experiments" / "results" / "EXP-RPPO-MSEED"


def make_rppo_env(base_env):
    return StrongResidualVecEnv(
        base_env,
        KalmanAPNBaseline(base_env, **BEST_KAL_CFG),
        history_len=4,
        residual_rho=0.25,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="13,21")
    parser.add_argument("--updates", type=int, default=100)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_ROOT / "rppo_mseed_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"seeds": {}}

    # Include verified seed 7 from EXP-ARG-PHYS for 3-seed aggregate
    s7_path = REPO_ROOT / "papers" / "missile_intercept" / "experiments" / "results" / "EXP-ARG-PHYS" / "phys_summary.json"
    if s7_path.exists() and "seed_7" not in summary["seeds"]:
        summary["seeds"]["seed_7"] = json.loads(s7_path.read_text())["arms"]["residual_ppo_strong"]

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    for seed in seeds:
        skey = f"seed_{seed}"
        arm_dir = OUT_ROOT / f"rppo_s{seed}"
        if skey in summary["seeds"]:
            print(f"[SKIP] {skey} already completed.", flush=True)
            continue

        print(f"\n>>> Training Fixed-Gate R-PPO (DR_PHYS, seed={seed}, updates={args.updates}) <<<", flush=True)
        t0 = time.time()
        run_training(
            task="missile",
            env_cls=MissileInterceptEnv,
            num_envs=512,
            updates=args.updates,
            seed=seed,
            backend="gpu",
            out_dir=arm_dir,
            env_kwargs=ENV_KWARGS,
            env_wrapper=make_rppo_env,
            learning_rate=1.5e-4,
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

        base_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=101, **ENV_KWARGS)
        wenv = make_rppo_env(base_env)
        pol = load_specific_ckpt(arm_dir, arm_dir / "checkpoint.pt", wenv)
        res = eval_policy_on_env(base_env, wenv, pol, seed=101, max_episodes=256)
        wenv.close()

        res["train_wall_s"] = wall_s
        summary["seeds"][skey] = res
        print(fmt_row(f"TEST-101 s{seed}", "residual_ppo_strong", res) + f" | train={wall_s}s", flush=True)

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

    print("\n=== FIXED-GATE R-PPO 3-SEED AGGREGATE ===", flush=True)
    print(json.dumps(summary["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
