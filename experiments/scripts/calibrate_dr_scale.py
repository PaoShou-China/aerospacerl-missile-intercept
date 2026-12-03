"""Calibrate realistic 18-parameter DR operating point on seed 101."""
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "aerospace-rl-benchmark"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from environments.missile.env import MissileInterceptEnv
from algorithms.baselines.baselines import MissileAPNBaseline
from tier2_baselines import TunedTPNBaseline, KalmanAPNBaseline
from eval_utils import eval_policy_on_env


def make_dr_dict(scale=0.5, max_act_delay=1.0):
    """Physically grounded 18-parameter DR scaled by `scale` around 1.0."""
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


def main():
    configs = [
        ("s0.5_d1.0", make_dr_dict(0.50, 1.0)),
        ("s0.5_d0.0", make_dr_dict(0.50, 0.0)),
        ("s0.3_d0.5", make_dr_dict(0.30, 0.5)),
    ]
    for label, dr_dict in configs:
        env = MissileInterceptEnv(
            num_envs=256, backend="gpu", seed=101,
            aero="realistic", domain_randomize=dr_dict,
        )
        parts = []
        for name, ctrl in [
            ("apn", MissileAPNBaseline(env)),
            ("tpn_tuned", TunedTPNBaseline(env, n_prime=18.0, alpha_los=0.8, grav_bias=0.5)),
            ("kalman_apn", KalmanAPNBaseline(env, n_prime=18.0, alpha=0.75, beta=0.18, tau_lead=0.05, grav_bias=1.0)),
        ]:
            r = eval_policy_on_env(
                env, env, ctrl.actions, seed=101, max_episodes=256,
                is_classical=True, classical_ctrl=ctrl,
            )
            ov, bt = r["overall"], r["by_type"]
            parts.append(
                f"{name}={ov['sr']*100:4.1f}% "
                f"(S:{bt['straight']['sr']*100:4.1f} W:{bt['weave']['sr']*100:4.1f} B:{bt['barrel']['sr']*100:4.1f})"
            )
        env.close()
        print(f"{label:10s} | " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
