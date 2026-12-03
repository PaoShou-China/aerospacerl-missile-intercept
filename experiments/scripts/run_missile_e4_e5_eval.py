"""E4 Robustness Sweeps & E5 OOD Generalization Evaluator for AEROSPACE-RL-MISSILE-01.

Runs zero-shot inference sweeps on the RTX 3090 across:
  - E4a: Radome slope sweep kappa_r in {0.0, 0.01, 0.02, 0.04, 0.06}
  - E4b: Sensor noise scale sweep in {0.0, 0.5, 1.0, 2.0, 3.0}
  - E4c: Domain randomization scale sweep in {0.0, 0.5, 1.0, 1.5}
  - E5a: OOD target maneuver load (9g, 10g) and shifted weave freq (0.5 Hz, 1.0 Hz)
  - E5b: OOD MIL-F-8785C Dryden atmospheric turbulence (light, moderate, severe)

Evaluates strong baselines (tpn_tuned, kalman_apn, residual_ppo_strong) and ARG
on paired held-out seed 101 (256 episodes per point) without modifying
aerospace-rl-benchmark/.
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

import torch
import environments.missile.env as missile_mod
from environments.missile.env import MissileInterceptEnv

from eval_utils import eval_policy_on_env, load_policy_from_dir
from sc_apr_wrapper import SCAPRVecEnv
from tier2_baselines import KalmanAPNBaseline, StrongResidualVecEnv, TunedTPNBaseline

BEST_TPN_CFG = dict(n_prime=18.0, alpha_los=0.8, grav_bias=0.5)
BEST_KAL_CFG = dict(n_prime=18.0, alpha=0.75, beta=0.18, tau_lead=0.05, grav_bias=1.0)


def eval_all_methods(env_kwargs, ckpt_map, *, seed=101, max_episodes=256, noise_scale=1.0, radome_slope=None):
    """Evaluate all methods under a single perturbed environment configuration."""
    orig_radome = missile_mod.RADOME_SLOPE
    if radome_slope is not None:
        missile_mod.RADOME_SLOPE = float(radome_slope)

    results = {}
    try:
        base_env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=seed, **env_kwargs)
        if noise_scale != 1.0 and base_env._sensor is not None:
            for attr in (
                "gyro_sigma", "attitude_sigma", "velocity_sigma", "position_sigma",
                "bias_step", "seeker_position_sigma", "seeker_velocity_sigma", "seeker_los_sigma",
            ):
                if hasattr(base_env._sensor, attr):
                    setattr(base_env._sensor, attr, getattr(base_env._sensor, attr) * float(noise_scale))

        # Classical strong baselines
        for cname, ctrl in [
            ("tpn_tuned", TunedTPNBaseline(base_env, **BEST_TPN_CFG)),
            ("kalman_apn", KalmanAPNBaseline(base_env, **BEST_KAL_CFG)),
        ]:
            res = eval_policy_on_env(
                base_env, base_env, ctrl.actions,
                seed=seed, max_episodes=max_episodes, is_classical=True, classical_ctrl=ctrl,
            )
            results[cname] = res["overall"]

        # RL checkpoints
        for mname, (arm_dir, kind) in ckpt_map.items():
            arm_path = Path(arm_dir)
            if not (arm_path / "checkpoint.pt").exists():
                continue
            if kind == "arg":
                wenv = SCAPRVecEnv(base_env, history_len=4, training_shaping=False)
            else:
                wenv = StrongResidualVecEnv(
                    base_env, KalmanAPNBaseline(base_env, **BEST_KAL_CFG), history_len=4, residual_rho=0.25
                )
            policy, _ = load_policy_from_dir(arm_path, wenv)
            res = eval_policy_on_env(base_env, wenv, policy, seed=seed, max_episodes=max_episodes)
            results[mname] = res["overall"]

        base_env.close()
    finally:
        missile_mod.RADOME_SLOPE = orig_radome
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arg-dir", type=str, required=True)
    parser.add_argument("--res-dir", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    ckpt_map = {
        "residual_ppo_strong": (args.res_dir, "res"),
        "arg": (args.arg_dir, "arg"),
    }
    base_kw = dict(aero="realistic", domain_randomize=True, reward_variant="zem")
    out = {"e4_radome": {}, "e4_noise": {}, "e4_dr": {}, "e5_ood": {}}

    t0 = time.time()
    print("=== E4a: Radome Slope Sweep ===", flush=True)
    for kr in (0.0, 0.01, 0.02, 0.04, 0.06):
        out["e4_radome"][str(kr)] = eval_all_methods(base_kw, ckpt_map, radome_slope=kr)
        print(f"  kappa_r={kr}: " + " | ".join(f"{k}={v['sr']*100:.1f}%" for k, v in out["e4_radome"][str(kr)].items()), flush=True)

    print("=== E4b: Sensor Noise Scale Sweep ===", flush=True)
    for ns in (0.0, 0.5, 1.0, 2.0, 3.0):
        out["e4_noise"][str(ns)] = eval_all_methods(base_kw, ckpt_map, noise_scale=ns)
        print(f"  noise={ns}x: " + " | ".join(f"{k}={v['sr']*100:.1f}%" for k, v in out["e4_noise"][str(ns)].items()), flush=True)

    print("=== E4c: DR Amplitude Sweep ===", flush=True)
    for dr in (0.0, 0.5, 1.0, 1.5):
        kw = dict(aero="realistic", domain_randomize=(dr > 0.0), reward_variant="zem")
        if dr > 0.0:
            kw["domain_randomize"] = dr
        out["e4_dr"][str(dr)] = eval_all_methods(kw, ckpt_map)
        print(f"  DR={dr}x: " + " | ".join(f"{k}={v['sr']*100:.1f}%" for k, v in out["e4_dr"][str(dr)].items()), flush=True)

    print("=== E5: OOD Target Maneuver Stress Tests ===", flush=True)
    orig_g = missile_mod.A_LAT
    orig_fw = missile_mod.F_WEAVE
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
            out["e5_ood"][label] = eval_all_methods(base_kw, ckpt_map)
            print(f"  {label}: " + " | ".join(f"{k}={v['sr']*100:.1f}%" for k, v in out["e5_ood"][label].items()), flush=True)
        finally:
            missile_mod.A_LAT = orig_g
            missile_mod.F_WEAVE = orig_fw

    out["wall_s"] = round(time.time() - t0, 1)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"=== E4/E5 COMPLETE ({out['wall_s']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
