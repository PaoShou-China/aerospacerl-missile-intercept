"""Full-Episode (256-step) Adaptive Residual Guidance (ARG) Suite for AEROSPACE-RL-MISSILE-01.

Fixes the 64-step rollout-truncation credit bottleneck:
  - num_steps_per_env=256 (4.27 s > 3.88 s mean flight time -> full launch-to-impact
    episodes in every rollout, eliminating critic bootstrap bias across the 1.21 s
    airframe incidence lag and cutting 18-DR gradient variance by 4x).
  - gamma=0.998, lam=0.98 for clean long-horizon credit propagation.
  - Periodic checkpoint saving every 20 updates (runner.save_interval=20), selecting
    the best checkpoint strictly on validation seed 42 (identical to Tier-2 classical
    tuning), then evaluating ONCE on held-out test seed 101 (256 paired episodes).
  - Strong-only non-strawman comparison:
      arg, residual_ppo_strong, abl_no_history, abl_fixed_gate, abl_raw_apn_prior.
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
from algorithms.train_utils import run_training, RslVecEnv
from rsl_rl.runners import OnPolicyRunner
from environments.missile.env import MissileInterceptEnv

from eval_utils import eval_policy_on_env, write_manifest
from sc_apr_wrapper import SCAPRVecEnv
from tier2_baselines import KalmanAPNBaseline, StrongResidualVecEnv

OUT_ROOT = REPO_ROOT / "papers" / "missile_intercept" / "experiments" / "results" / "EXP-ARG-FULL"

ENV_KWARGS = dict(aero="realistic", domain_randomize=True, reward_variant="terminal_gauss")
BEST_KAL_CFG = dict(n_prime=18.0, alpha=0.75, beta=0.18, tau_lead=0.05, grav_bias=1.0)

PPO_BASE = dict(
    num_envs=512,
    num_steps_per_env=256,   # 4.27 s full-episode rollout (131,072 steps/update)
    updates=120,             # 15.73M transitions (~20 min/arm on RTX 3090)
    gamma=0.998,
    lam=0.98,
    learning_rate=1.0e-4,
    lr_schedule="fixed",
    entropy_coef=0.0002,
    num_learning_epochs=4,
    num_mini_batches=8,
    clip_param=0.15,
    distribution="gaussian",
)


def arg_init_hook(runner):
    info = zero_init_policy_output(runner)
    runner.save_interval = 20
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
    """Select best checkpoint strictly on validation seed 42 (leak-free)."""
    arm_dir = Path(arm_dir)
    cands = sorted(arm_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if (arm_dir / "checkpoint.pt").exists():
        cands.append(arm_dir / "checkpoint.pt")
    if not cands:
        raise FileNotFoundError(f"No checkpoints in {arm_dir}")

    base_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=val_seed, **ENV_KWARGS)
    eval_env = wrap_fn(base_env)
    best_ckpt, best_sr, best_med = cands[-1], -1.0, 1e9
    val_log = []
    for ckpt in cands:
        pol = load_specific_ckpt(arm_dir, ckpt, eval_env)
        res = eval_policy_on_env(base_env, eval_env, pol, seed=val_seed, max_episodes=256)
        sr = res["overall"]["sr"]
        med = res["overall"]["miss_med_m"]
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
            0.08,
            "EXP-002",
        ),
        "residual_ppo_strong": (
            lambda e: StrongResidualVecEnv(
                e, KalmanAPNBaseline(e, **BEST_KAL_CFG), history_len=4, residual_rho=0.25
            ),
            136,
            0.08,
            "EXP-002",
        ),
        "abl_no_history": (
            lambda e: SCAPRVecEnv(e, history_len=1, prior_feedback=True),
            37,
            0.08,
            "EXP-003",
        ),
        "abl_fixed_gate": (
            lambda e: SCAPRVecEnv(e, history_len=4, fixed_gate=True, prior_feedback=True),
            139,
            0.08,
            "EXP-003",
        ),
        "abl_raw_apn_prior": (
            lambda e: SCAPRVecEnv(e, history_len=4, raw_apn_prior=True, prior_feedback=True),
            139,
            0.08,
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
    parser.add_argument("--updates", type=int, default=120)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    registry = build_arm_registry()
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    summary_path = OUT_ROOT / "arg_full_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"arms": {}, "latency": {}}
    trajs_path = OUT_ROOT / "trajectories_seed101.json"
    trajs = json.loads(trajs_path.read_text()) if trajs_path.exists() else {}

    for arm_name in arm_list:
        wrap_fn, obs_dim, init_std, exp_id = registry[arm_name]
        summary["arms"].setdefault(arm_name, {})

        for seed in seed_list:
            arm_dir = OUT_ROOT / arm_name / f"seed_{seed}"
            ckpt_final = arm_dir / "checkpoint.pt"
            metrics_path = arm_dir / "eval_seed101.json"

            start_iso = datetime.now(timezone.utc).isoformat()
            if ckpt_final.exists():
                print(f"\n>>> Reusing completed run: {arm_dir} <<<", flush=True)
                train_s = 0.0
                if (arm_dir / "run.json").exists():
                    try:
                        train_s = float(json.loads((arm_dir / "run.json").read_text()).get("wall_s", 0.0))
                    except Exception:
                        train_s = 0.0
            else:
                print(
                    f"\n>>> Training {arm_name} (seed={seed}, updates={args.updates}x256steps, "
                    f"gamma=0.998, dist=gaussian, init_std={init_std}) <<<",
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
                    runner_init_hook=arg_init_hook,
                    **ppo_cfg,
                )
                train_s = round(time.time() - t0, 1)
            end_iso = datetime.now(timezone.utc).isoformat()

            # Leak-free validation selection on seed 42
            best_ckpt, val_log = select_best_val_ckpt(arm_dir, wrap_fn, val_seed=42)

            # Final held-out test on seed 101 (256 paired episodes)
            base_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=101, **ENV_KWARGS)
            eval_env = wrap_fn(base_env)
            policy = load_specific_ckpt(arm_dir, best_ckpt, eval_env)
            rec_traj = (seed == 7) and (arm_name in ("arg", "residual_ppo_strong"))
            eval_res = eval_policy_on_env(
                base_env, eval_env, policy, seed=101, max_episodes=256, record_trajectories=rec_traj
            )
            if rec_traj:
                trajs[arm_name] = eval_res.pop("trajectories")
                trajs_path.write_text(json.dumps(trajs))
            eval_res["train_wall_s"] = train_s
            eval_res["selected_ckpt"] = best_ckpt.name
            eval_res["val_seed42_curve"] = val_log
            print(fmt_row(f"TEST-101 s{seed}", arm_name, eval_res) + f" | ckpt={best_ckpt.name} | train={train_s:.1f}s", flush=True)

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
                run_id=f"RUN-FULL-S{seed}",
                evidence_type="Main" if exp_id == "EXP-002" else "Ablation",
                algorithm="PPO-Gaussian-FullEp",
                method_variant=arm_name,
                training_seeds=[seed],
                evaluation_seeds=[101],
                start_iso=start_iso,
                end_iso=end_iso,
                wall_s=train_s,
                transitions=PPO_BASE["num_envs"] * PPO_BASE["num_steps_per_env"] * args.updates,
                metrics_path=metrics_path,
                checkpoint_path=best_ckpt,
                hyperparameters=dict(PPO_BASE, init_std=init_std, env_kwargs=ENV_KWARGS),
            )

    print("\n=== EXP-ARG-FULL COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
