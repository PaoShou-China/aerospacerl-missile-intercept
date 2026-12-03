"""Phase 3: Unmodified-Reward (terminal_gauss) Gaussian RL Suite for AEROSPACE-RL-MISSILE-01.

Key scientific fixes validated from Phase 1-2 diagnostics:
  1. Uses unmodified benchmark reward_variant='terminal_gauss' (smooth proximity-fuse
     payoff +100*exp(-(d_min/R_kill)^2)) with ZERO wrapper reward hacking or effort
     penalties (which drove commands passive in Phase 2).
  2. Identity-centered adaptive prior gate g = 1 + 0.5*tanh(a_g) in [0.5, 1.5] and
     N_eff in [10, 26] centered at N_0=18.0 so SC-APR initializes identically to the
     25.0% Kalman-Lead prior at iteration 0.
  3. Strong-only non-strawman comparison:
       - sc_apr_v3         (Proposed: Kalman-Lead prior + H=4 + adaptive gate & N_eff)
       - residual_ppo_v3   (Strong baseline: H=4 fixed-gate residual on Kalman-APN)
       - abl_no_history    (E3 ablation: H=1 single-frame SC-APR)
       - abl_fixed_gate    (E3 ablation: g=1, N=18 fixed-gate SC-APR)
       - abl_raw_apn_prior (E3 ablation: raw legacy APN prior inside SC-APR)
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

from algorithms.residual.residual_env import zero_init_policy_output
from algorithms.train_utils import run_training
from environments.missile.env import MissileInterceptEnv

from eval_utils import eval_policy_on_env, load_policy_from_dir, write_manifest
from sc_apr_wrapper import SCAPRVecEnv
from tier2_baselines import KalmanAPNBaseline, StrongResidualVecEnv

OUT_ROOT = REPO_ROOT / "papers" / "missile_intercept" / "experiments" / "results" / "EXP-ARG-FINAL"

ENV_KWARGS = dict(aero="realistic", domain_randomize=True, reward_variant="terminal_gauss")
BEST_KAL_CFG = dict(n_prime=18.0, alpha=0.75, beta=0.18, tau_lead=0.05, grav_bias=1.0)

PPO_BASE = dict(
    num_envs=512,
    num_steps_per_env=64,
    updates=600,
    learning_rate=1.5e-4,
    lr_schedule="fixed",
    entropy_coef=0.0005,
    num_learning_epochs=4,
    num_mini_batches=4,
    clip_param=0.2,
    distribution="gaussian",
)


def fmt_row(tag, name, res):
    ov = res["overall"]
    bt = res["by_type"]
    return (
        f"[{tag}] {name:20s} | SR={ov['sr']*100:5.1f}% "
        f"(S:{bt['straight']['sr']*100:5.1f} W:{bt['weave']['sr']*100:5.1f} B:{bt['barrel']['sr']*100:5.1f}) "
        f"| med={ov['miss_med_m']:5.1f}m p90={ov['miss_p90_m']:5.1f}m "
        f"| sat={ov['sat_frac']*100:4.1f}% du={ov['mean_du']:.4f} lockL={ov['lock_loss_frac']*100:4.2f}%"
    )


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


def build_arm_registry():
    return {
        "arg": (
            lambda e: SCAPRVecEnv(e, history_len=4, prior_feedback=True),
            139,
            0.10,
            "EXP-002",
        ),
        "residual_ppo_strong": (
            lambda e: StrongResidualVecEnv(
                e, KalmanAPNBaseline(e, **BEST_KAL_CFG), history_len=4, residual_rho=0.25
            ),
            136,
            0.10,
            "EXP-002",
        ),
        "abl_no_history": (
            lambda e: SCAPRVecEnv(e, history_len=1, prior_feedback=True),
            37,
            0.10,
            "EXP-003",
        ),
        "abl_fixed_gate": (
            lambda e: SCAPRVecEnv(e, history_len=4, fixed_gate=True, prior_feedback=True),
            139,
            0.10,
            "EXP-003",
        ),
        "abl_raw_apn_prior": (
            lambda e: SCAPRVecEnv(e, history_len=4, raw_apn_prior=True, prior_feedback=True),
            139,
            0.10,
            "EXP-003",
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arms",
        type=str,
        default="arg,residual_ppo_strong,abl_no_history,abl_fixed_gate,abl_raw_apn_prior",
    )
    parser.add_argument("--seeds", type=str, default="7")
    parser.add_argument("--updates", type=int, default=600)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    registry = build_arm_registry()
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    summary_path = OUT_ROOT / "phase3_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"arms": {}, "latency": {}}
    trajs_path = OUT_ROOT / "trajectories_seed101.json"
    trajs = json.loads(trajs_path.read_text()) if trajs_path.exists() else {}

    for arm_name in arm_list:
        wrap_fn, obs_dim, init_std, exp_id = registry[arm_name]
        summary["arms"].setdefault(arm_name, {})

        for seed in seed_list:
            arm_dir = OUT_ROOT / arm_name / f"seed_{seed}"
            ckpt_path = arm_dir / "checkpoint.pt"
            metrics_path = arm_dir / "eval_seed101.json"

            start_iso = datetime.now(timezone.utc).isoformat()
            if ckpt_path.exists():
                print(f"\n>>> Reusing existing checkpoint: {ckpt_path} <<<", flush=True)
                train_s = 0.0
                if (arm_dir / "run.json").exists():
                    try:
                        train_s = float(json.loads((arm_dir / "run.json").read_text()).get("wall_s", 0.0))
                    except Exception:
                        train_s = 0.0
            else:
                print(
                    f"\n>>> Training {arm_name} (seed={seed}, updates={args.updates}, "
                    f"reward=terminal_gauss, dist=gaussian, init_std={init_std}) <<<",
                    flush=True,
                )
                ppo_cfg = dict(PPO_BASE, updates=args.updates, seed=seed, init_std=init_std)
                t0 = time.time()
                run_training(
                    "missile",
                    MissileInterceptEnv,
                    out_dir=arm_dir,
                    env_kwargs=ENV_KWARGS,
                    env_wrapper=wrap_fn,
                    runner_init_hook=zero_init_policy_output,
                    **ppo_cfg,
                )
                train_s = round(time.time() - t0, 1)
            end_iso = datetime.now(timezone.utc).isoformat()

            base_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=101, **ENV_KWARGS)
            eval_env = wrap_fn(base_env)
            policy, ckpt = load_policy_from_dir(arm_dir, eval_env)
            rec_traj = (seed == 7) and (arm_name in ("arg", "residual_ppo_strong"))
            eval_res = eval_policy_on_env(
                base_env, eval_env, policy, seed=101, max_episodes=256, record_trajectories=rec_traj
            )
            if rec_traj:
                trajs[arm_name] = eval_res.pop("trajectories")
                trajs_path.write_text(json.dumps(trajs))
            eval_res["train_wall_s"] = train_s
            eval_res["checkpoint"] = ckpt.name
            print(fmt_row(f"TEST-101 s{seed}", arm_name, eval_res) + f" | train={train_s:.1f}s", flush=True)

            if arm_name not in summary["latency"]:
                try:
                    summary["latency"][arm_name] = profile_latency(policy, obs_dim)
                    print(f"    Latency {arm_name}: {summary['latency'][arm_name]}", flush=True)
                except Exception as exc:
                    summary["latency"][arm_name] = {"error": str(exc)}

            eval_env.close()
            metrics_path.write_text(json.dumps(eval_res, indent=2))
            summary["arms"][arm_name][f"seed_{seed}"] = eval_res
            summary_path.write_text(json.dumps(summary, indent=2))

            write_manifest(
                arm_dir,
                experiment_id=exp_id,
                run_id=f"RUN-P3-S{seed}",
                evidence_type="Main" if exp_id == "EXP-002" else "Ablation",
                algorithm="PPO-Gaussian",
                method_variant=arm_name,
                training_seeds=[seed],
                evaluation_seeds=[101],
                start_iso=start_iso,
                end_iso=end_iso,
                wall_s=train_s,
                transitions=PPO_BASE["num_envs"] * PPO_BASE["num_steps_per_env"] * args.updates,
                metrics_path=metrics_path,
                checkpoint_path=ckpt_path,
                hyperparameters=dict(PPO_BASE, init_std=init_std, env_kwargs=ENV_KWARGS),
            )

    print("\n=== PHASE 3 RL SUITE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
