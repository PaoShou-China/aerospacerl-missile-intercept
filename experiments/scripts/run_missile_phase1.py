"""Phase-1 Remote GPU Experiment Runner (Tier-2 Tuning + Strong Non-Strawman RL Comparison).

Runs on remote Linux RTX 3090 inside tmux:
  1. EXP-001a : Validation grid search (seed 42, realistic+DR) for Tier-2 classical
                baselines tpn_tuned and kalman_apn; paired held-out test (seed 101)
                of all 4 classical baselines (apn_rate, tpn, tpn_tuned, kalman_apn).
  2. EXP-002-PILOT : Matched-budget 1-seed (seed 7, 300 updates, 512 envs = 9.83M steps)
                     training of 4 key RL arms on realistic+DR:
                       - ppo_scratch         (H=1, 34-dim)
                       - ppo_hist            (H=4, 136-dim causal diff basis)
                       - residual_ppo_strong (H=4, fixed residual rho=0.5 on best Tier-2)
                       - sc_apr              (H=4, M1+M2+M3 adaptive gate & N_eff)
                     Paired held-out test (seed 101, 256 eps) via env.reset_idx spy +
                     representative 3-D trajectory & gate logging.
  3. EXP-006-LATENCY : 60 Hz (16.67 ms budget) CPU (batch=1) and GPU inference profiling.

Outputs saved to papers/missile_intercept/experiments/results/EXP-PHASE1/.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_WORKSPACE = _SCRIPT_DIR.parents[3]  # AerospaceRLBenchmark
_REPO = _WORKSPACE / "aerospace-rl-benchmark"
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_SCRIPT_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from algorithms.baselines.baselines import (  # noqa: E402
    MissileAPNBaseline,
    MissileTPNBaseline,
)
from algorithms.residual.residual_env import zero_init_policy_output  # noqa: E402
from algorithms.train_utils import run_training  # noqa: E402
from environments.missile.env import MissileInterceptEnv  # noqa: E402
from eval_utils import (  # noqa: E402
    eval_policy_on_env,
    load_policy_from_dir,
    write_manifest,
)
from sc_apr_wrapper import SCAPRVecEnv  # noqa: E402
from tier2_baselines import (  # noqa: E402
    HistoryPPOVecEnv,
    KalmanAPNBaseline,
    StrongResidualVecEnv,
    TunedTPNBaseline,
)

OUT_ROOT = _SCRIPT_DIR.parent / "results" / "EXP-PHASE1"
ENV_KWARGS = {"aero": "realistic", "reward_variant": "terminal_gauss"}

PPO_SHARED = dict(
    num_envs=512,
    updates=300,
    seed=7,
    backend="gpu",
    resume=False,
    clean=True,
    algo="ppo",
    num_steps_per_env=64,
    lr_schedule="fixed",
    learning_rate=3e-4,
    gamma=0.995,
    lam=0.95,
    entropy_coef=0.003,
    init_std=0.5,
    num_learning_epochs=5,
    clip_param=0.2,
    value_loss_coef=1.0,
    desired_kl=0.01,
)


def fmt_row(tag, name, res):
    ov = res["overall"]
    bt = res["by_type"]
    return (
        f"[{tag:12s}] {name:20s} | SR={ov['sr']*100:5.1f}% "
        f"(S:{bt['straight']['sr']*100:5.1f}% W:{bt['weave']['sr']*100:5.1f}% B:{bt['barrel']['sr']*100:5.1f}%) | "
        f"med={ov['miss_med_m']:6.1f}m P90={ov['miss_p90_m']:6.1f}m | "
        f"V={ov['term_speed_mps']:5.1f} sat={ov['sat_frac']*100:5.1f}% du={ov['mean_du']:.3f}"
    )


def run_tier2_tuning():
    print("\n================ STEP 1: Tier-2 Classical Validation Tuning (seed 42) ================", flush=True)
    val_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=42, **ENV_KWARGS)

    best_tpn_cfg, best_tpn_sr = None, -1.0
    tpn_grid = []
    for n_p in (8.0, 12.0, 15.0, 18.0):
        for alpha in (0.35, 0.55, 0.80):
            for gb in (0.5, 1.0):
                ctrl = TunedTPNBaseline(val_env, n_prime=n_p, alpha_los=alpha, grav_bias=gb)
                res = eval_policy_on_env(
                    val_env, val_env, ctrl.actions,
                    seed=42, max_episodes=256, is_classical=True, classical_ctrl=ctrl,
                )
                sr = res["overall"]["sr"]
                rec = {"n_prime": n_p, "alpha_los": alpha, "grav_bias": gb, "val_sr": sr, "med_m": res["overall"]["miss_med_m"]}
                tpn_grid.append(rec)
                if sr > best_tpn_sr:
                    best_tpn_sr = sr
                    best_tpn_cfg = {"n_prime": n_p, "alpha_los": alpha, "grav_bias": gb}
    print(f"Best tpn_tuned (val seed 42): {best_tpn_cfg} -> SR={best_tpn_sr*100:.1f}%", flush=True)

    best_kal_cfg, best_kal_sr = None, -1.0
    kal_grid = []
    for n_p in (10.0, 14.0, 18.0):
        for alpha, beta in ((0.45, 0.06), (0.60, 0.12), (0.75, 0.18)):
            for tau_l in (0.02, 0.05):
                ctrl = KalmanAPNBaseline(val_env, n_prime=n_p, alpha=alpha, beta=beta, tau_lead=tau_l, grav_bias=1.0)
                res = eval_policy_on_env(
                    val_env, val_env, ctrl.actions,
                    seed=42, max_episodes=256, is_classical=True, classical_ctrl=ctrl,
                )
                sr = res["overall"]["sr"]
                rec = {"n_prime": n_p, "alpha": alpha, "beta": beta, "tau_lead": tau_l, "val_sr": sr, "med_m": res["overall"]["miss_med_m"]}
                kal_grid.append(rec)
                if sr > best_kal_sr:
                    best_kal_sr = sr
                    best_kal_cfg = {"n_prime": n_p, "alpha": alpha, "beta": beta, "tau_lead": tau_l, "grav_bias": 1.0}
    print(f"Best kalman_apn (val seed 42): {best_kal_cfg} -> SR={best_kal_sr*100:.1f}%", flush=True)
    val_env.close()

    # Held-out test evaluation (seed 101) of all 4 classical baselines
    print("\n--- Held-out Test (seed 101, 256 paired eps) for Classical Baselines ---", flush=True)
    test_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=101, **ENV_KWARGS)
    classical_test = {}
    trajs = {}
    for cname, ctrl in [
        ("apn_rate", MissileAPNBaseline(test_env)),
        ("tpn", MissileTPNBaseline(test_env)),
        ("tpn_tuned", TunedTPNBaseline(test_env, **best_tpn_cfg)),
        ("kalman_apn", KalmanAPNBaseline(test_env, **best_kal_cfg)),
    ]:
        rec_traj = cname in ("apn_rate", "kalman_apn")
        res = eval_policy_on_env(
            test_env, test_env, ctrl.actions,
            seed=101, max_episodes=256, is_classical=True, classical_ctrl=ctrl,
            record_trajectories=rec_traj,
        )
        if rec_traj:
            trajs[cname] = res.pop("trajectories")
        classical_test[cname] = res
        print(fmt_row("TEST-101", cname, res), flush=True)
    test_env.close()

    return {
        "best_tpn_cfg": best_tpn_cfg,
        "best_kal_cfg": best_kal_cfg,
        "tpn_grid": tpn_grid,
        "kal_grid": kal_grid,
        "test_seed101": classical_test,
    }, trajs


def profile_latency(policy, obs_dim, device):
    """Benchmark 60 Hz (16.67 ms) single-step inference latency (batch=1) on GPU and CPU."""
    stats = {}
    for dev_name in ("cuda", "cpu"):
        if dev_name == "cuda" and not torch.cuda.is_available():
            continue
        x = TensorDict({"policy": torch.zeros((1, obs_dim), device=dev_name, dtype=torch.float32)}, batch_size=[1])
        # Move policy cleanly on a copy or in place for timing
        pol = policy
        if dev_name == "cpu":
            import copy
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


def main():
    t_all = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    tier2_path = OUT_ROOT / "tier2_classical_results.json"
    trajs_path = OUT_ROOT / "trajectories_seed101.json"
    trajs = json.loads(trajs_path.read_text()) if trajs_path.exists() else {}

    if tier2_path.exists():
        print("\n================ STEP 1: Reusing existing tier2_classical_results.json ================", flush=True)
        tier2_res = json.loads(tier2_path.read_text())
        best_kal_cfg = tier2_res["best_kal_cfg"]
        if "kalman_apn" not in trajs:
            env_test = MissileInterceptEnv(num_envs=256, backend="gpu", seed=101, **ENV_KWARGS)
            ctrl_k = KalmanAPNBaseline(env_test, **best_kal_cfg)
            res_k = eval_policy_on_env(
                env_test, env_test, ctrl_k.actions, seed=101, max_episodes=256,
                is_classical=True, classical_ctrl=ctrl_k, record_trajectories=True,
            )
            trajs["kalman_apn"] = res_k.pop("trajectories")
            env_test.close()
    else:
        tier2_res, trajs = run_tier2_tuning()
        best_kal_cfg = tier2_res["best_kal_cfg"]
        tier2_path.write_text(json.dumps(tier2_res, indent=2))

    print("\n================ STEP 2: Strong RL Arms (seed 7, 300 updates = 9.83M steps) ================", flush=True)
    arms = [
        ("ppo_scratch", None, 34),
        ("ppo_hist", lambda e: HistoryPPOVecEnv(e, history_len=4), 136),
        (
            "residual_ppo_strong",
            lambda e: StrongResidualVecEnv(
                e, KalmanAPNBaseline(e, **best_kal_cfg), history_len=4, residual_rho=0.5
            ),
            136,
        ),
        ("sc_apr", lambda e: SCAPRVecEnv(e, history_len=4, alpha_los=0.35), 136),
    ]

    rl_results = {}
    latency_results = {}

    for arm_name, wrapper_fn, obs_dim in arms:
        arm_dir = OUT_ROOT / arm_name / "seed_7"
        ckpt_path = arm_dir / "checkpoint.pt"
        metrics_path = arm_dir / "eval_seed101.json"

        start_iso = datetime.now(timezone.utc).isoformat()
        if ckpt_path.exists():
            print(f"\n>>> Reusing existing checkpoint for {arm_name}: {ckpt_path} <<<", flush=True)
            train_s = 0.0
            if (arm_dir / "run.json").exists():
                try:
                    train_s = float(json.loads((arm_dir / "run.json").read_text()).get("wall_s", 0.0))
                except Exception:
                    train_s = 0.0
        else:
            print(f"\n>>> Training {arm_name} (seed 7, {PPO_SHARED['updates']} updates) <<<", flush=True)
            t_arm = time.time()
            run_training(
                "missile",
                MissileInterceptEnv,
                out_dir=arm_dir,
                env_kwargs=ENV_KWARGS,
                env_wrapper=wrapper_fn,
                runner_init_hook=zero_init_policy_output,
                **PPO_SHARED,
            )
            train_s = round(time.time() - t_arm, 1)
        end_iso = datetime.now(timezone.utc).isoformat()

        # Held-out test on seed 101 (256 paired eps)
        base_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=101, **ENV_KWARGS)
        eval_env = wrapper_fn(base_env) if wrapper_fn is not None else base_env
        policy, ckpt = load_policy_from_dir(arm_dir, eval_env)
        rec_traj = arm_name in ("residual_ppo_strong", "sc_apr")
        eval_res = eval_policy_on_env(
            base_env, eval_env, policy,
            seed=101, max_episodes=256, record_trajectories=rec_traj,
        )
        if rec_traj:
            trajs[arm_name] = eval_res.pop("trajectories")
        eval_res["train_wall_s"] = train_s
        eval_res["checkpoint"] = ckpt.name
        rl_results[arm_name] = eval_res
        print(fmt_row("TEST-101", arm_name, eval_res) + f" | train={train_s:.1f}s", flush=True)

        # Profile 60 Hz latency on CPU/GPU
        try:
            latency_results[arm_name] = profile_latency(policy, obs_dim, base_env.device)
            print(f"    Latency {arm_name}: {latency_results[arm_name]}", flush=True)
        except Exception as exc:
            latency_results[arm_name] = {"error": str(exc)}

        eval_env.close()
        metrics_path.write_text(json.dumps(eval_res, indent=2))
        write_manifest(
            arm_dir,
            experiment_id="EXP-002",
            run_id="RUN-001",
            evidence_type="Pilot",
            algorithm="PPO",
            method_variant=arm_name,
            training_seeds=[7],
            evaluation_seeds=[101],
            start_iso=start_iso,
            end_iso=end_iso,
            wall_s=train_s,
            transitions=PPO_SHARED["num_envs"] * PPO_SHARED["num_steps_per_env"] * PPO_SHARED["updates"],
            hyperparameters=PPO_SHARED,
            metrics_path=metrics_path,
            checkpoint_path=ckpt,
        )

    summary = {
        "total_wall_s": round(time.time() - t_all, 1),
        "classical": tier2_res["test_seed101"],
        "best_tier2_cfg": {"tpn_tuned": tier2_res["best_tpn_cfg"], "kalman_apn": tier2_res["best_kal_cfg"]},
        "rl_seed7_300u": rl_results,
        "latency": latency_results,
    }
    (OUT_ROOT / "phase1_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_ROOT / "trajectories_seed101.json").write_text(json.dumps(trajs))
    print(f"\n=== PHASE 1 COMPLETE in {summary['total_wall_s']:.1f}s ===", flush=True)
    print(json.dumps({k: v["overall"] for k, v in {**summary["classical"], **summary["rl_seed7_300u"]}.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
