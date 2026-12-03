"""Stage-1 Failure Mode Diagnostic for Classical Missile Guidance Baselines.

Evaluates apn_rate, tpn, and ppn on MissileInterceptEnv under:
  1. Nominal: aero='legacy', domain_randomize=False
  2. Realistic (no DR): aero='realistic', domain_randomize=False
  3. Disturbed (Realistic + default DR): aero='realistic', domain_randomize=None
Plus targeted causal-factor probes on apn_rate under realistic+DR to pinpoint
why high-N APN collapses (navigation ratio, LOS filter bandwidth, sensor noise,
transport latency, radome slope, actuator/aero DR).

Reuses one Genesis env per condition (fast!) and resets RNG counters so all
controllers within a condition face paired initial conditions.
Uses the env.reset_idx spy contract (matching eval_missile_scenarios.py) to
record ground-truth per-maneuver-type (straight / weave / barrel) kill rate,
median & P90 miss distance, terminal speed, rate-command saturation fraction,
control smoothness ||Delta u||_2, seeker lock-loss rate, and flight time.
"""

import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4] / "aerospace-rl-benchmark"
sys.path.insert(0, str(_REPO))

import torch  # noqa: E402

from algorithms.baselines.baselines import (  # noqa: E402
    MissileAPNBaseline,
    MissilePPNBaseline,
    MissileTPNBaseline,
)
from environments.missile.env import MissileInterceptEnv  # noqa: E402

TYPE_NAMES = ("straight", "weave", "barrel")
BASELINES = {
    "apn_rate": MissileAPNBaseline,
    "tpn": MissileTPNBaseline,
    "ppn": MissilePPNBaseline,
}


def _reset_env_rng(env):
    """Reset RNG counters for paired evaluation across controllers."""
    if hasattr(env.plant, "rng") and hasattr(env.plant.rng, "counter"):
        env.plant.rng.counter.zero_()
    if env._sensor is not None and hasattr(env._sensor, "rng") and hasattr(env._sensor.rng, "counter"):
        env._sensor.rng.counter.zero_()
    env._dr_counter = 0


def eval_on_env(
    env,
    ctrl_cls,
    *,
    seed=7,
    max_episodes=256,
    ctrl_overrides=None,
    sensor_scale_override=None,
    sensor_latency_override=None,
):
    torch.manual_seed(seed)
    _reset_env_rng(env)

    orig_latency = env._sensor.latency if env._sensor is not None else None
    if sensor_latency_override is not None and env._sensor is not None:
        env._sensor.latency = int(sensor_latency_override)

    ctrl = ctrl_cls(env)
    if ctrl_overrides:
        for k, v in ctrl_overrides.items():
            setattr(ctrl, k, v)
    obs = env.reset()
    if sensor_scale_override is not None and env._sensor is not None:
        env._sensor.set_scale(sensor_scale_override)
    ctrl.reset_idx(env.reset_buf)

    num_envs = env.num_envs
    d = env.device
    ep_steps = torch.zeros(num_envs, device=d, dtype=torch.float32)
    ep_sat_steps = torch.zeros(num_envs, device=d, dtype=torch.float32)
    ep_du_sum = torch.zeros(num_envs, device=d, dtype=torch.float32)
    ep_lock_loss = torch.zeros(num_envs, device=d, dtype=torch.float32)
    ep_los_sq_sum = torch.zeros(num_envs, device=d, dtype=torch.float32)
    prev_act = torch.zeros((num_envs, env.num_actions), device=d, dtype=torch.float32)

    rec = {
        "t_type": [],
        "kill": [],
        "min_dist": [],
        "term_speed": [],
        "sim_time": [],
        "sat_frac": [],
        "mean_du": [],
        "lock_loss_frac": [],
        "rms_los_rate": [],
        "coast_ep": [],
    }

    orig_reset = env.reset_idx

    def spy(mask, nonempty=None):
        if mask.any():
            m = mask
            _, _, v, _ = env.plant.state()
            spd = v.norm(dim=-1)[m].to(torch.float32).clone()
            st = ep_steps[m].clamp_min(1.0)
            rec["t_type"].append(env.t_type[m].clone())
            rec["kill"].append(env.complete[m].clone())
            rec["min_dist"].append(env.min_distance[m].to(torch.float32).clone())
            rec["term_speed"].append(spd)
            rec["sim_time"].append(env.sim_time[m].to(torch.float32).clone())
            rec["sat_frac"].append((ep_sat_steps[m] / st).clone())
            rec["mean_du"].append((ep_du_sum[m] / st).clone())
            rec["lock_loss_frac"].append((ep_lock_loss[m] / st).clone())
            rec["rms_los_rate"].append((ep_los_sq_sum[m] / st).sqrt().clone())
            rec["coast_ep"].append((env.sim_time[m] > 4.0).clone())

            ep_steps.masked_fill_(m, 0.0)
            ep_sat_steps.masked_fill_(m, 0.0)
            ep_du_sum.masked_fill_(m, 0.0)
            ep_lock_loss.masked_fill_(m, 0.0)
            ep_los_sq_sum.masked_fill_(m, 0.0)
            prev_act.masked_fill_(m[:, None], 0.0)
        orig_reset(mask, nonempty=nonempty)
        if sensor_scale_override is not None and env._sensor is not None:
            env._sensor.set_scale(sensor_scale_override)

    env.reset_idx = spy
    try:
        for _ in range(3000):
            with torch.no_grad():
                act = ctrl.actions(obs)
            sat = (act[:, 1:3].abs() >= 0.98).any(dim=-1).to(torch.float32)
            du = (act - prev_act).norm(dim=-1)
            du = torch.where(ep_steps > 0, du, torch.zeros_like(du))
            los_mag_sq = obs["policy"][:, 29:32].square().sum(dim=-1)
            ep_steps += 1.0
            ep_sat_steps += sat
            ep_du_sum += du
            ep_lock_loss += (~env.seeker_lock).to(torch.float32)
            ep_los_sq_sum += los_mag_sq
            prev_act.copy_(act)

            obs, _, term, trunc, _ = env.step(act)
            ctrl.reset_idx(env.reset_buf)
            if sum(int(x.numel()) for x in rec["t_type"]) >= max_episodes:
                break
    finally:
        env.reset_idx = orig_reset
        if orig_latency is not None and env._sensor is not None:
            env._sensor.latency = orig_latency
        if sensor_scale_override is not None and env._sensor is not None:
            env._sensor.set_scale(1.0)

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
        lr = cat["rms_los_rate"][idx].to(torch.float64)
        coast = cat["coast_ep"][idx].to(torch.float64)
        return {
            "episodes": n,
            "sr": round(float(kills.mean()), 4),
            "miss_med_m": round(float(md.median()), 2),
            "miss_p90_m": round(float(torch.quantile(md, 0.90)), 2),
            "term_speed_mps": round(float(spd.mean()), 1),
            "flight_time_s": round(float(tm.mean()), 2),
            "coast_frac": round(float(coast.mean()), 3),
            "sat_frac": round(float(sf.mean()), 4),
            "mean_du": round(float(du.mean()), 4),
            "lock_loss_frac": round(float(ll.mean()), 4),
            "rms_los_rate": round(float(lr.mean()), 4),
        }

    out = {"overall": summarize(), "by_type": {}}
    for t_id, name in enumerate(TYPE_NAMES):
        out["by_type"][name] = summarize(cat["t_type"] == t_id)
    return out


def log_row(tag, name, res):
    ov = res["overall"]
    bt = res["by_type"]
    print(
        f"[{tag:15s}] {name:16s} | SR={ov['sr']*100:5.1f}% "
        f"(S:{bt['straight']['sr']*100:5.1f}% W:{bt['weave']['sr']*100:5.1f}% B:{bt['barrel']['sr']*100:5.1f}%) | "
        f"med={ov['miss_med_m']:6.1f}m P90={ov['miss_p90_m']:6.1f}m | "
        f"V_end={ov['term_speed_mps']:5.1f} t={ov['flight_time_s']:.2f}s coast={ov['coast_frac']*100:4.1f}% | "
        f"sat={ov['sat_frac']*100:5.1f}% du={ov['mean_du']:.3f} LL={ov['lock_loss_frac']*100:4.1f}%",
        flush=True,
    )


def main():
    t0 = time.time()
    results = {}
    conditions = [
        ("nominal", dict(aero="legacy", domain_randomize=False)),
        ("realistic_nodr", dict(aero="realistic", domain_randomize=False)),
        ("realistic_dr", dict(aero="realistic", domain_randomize=None)),
    ]
    for cond_name, kwargs in conditions:
        env = MissileInterceptEnv(num_envs=256, backend="gpu", seed=7, **kwargs)
        results[cond_name] = {}
        for bname, bcls in BASELINES.items():
            res = eval_on_env(env, bcls, seed=7, max_episodes=256)
            results[cond_name][bname] = res
            log_row(cond_name, bname, res)

        if cond_name == "realistic_dr":
            probes = [
                ("apn_N4_a08", dict(ctrl_overrides={"N": 4.0, "LOS_FILTER": 0.8})),
                ("apn_N6_a02", dict(ctrl_overrides={"N": 6.0, "LOS_FILTER": 0.2})),
                ("apn_N10_a02", dict(ctrl_overrides={"N": 10.0, "LOS_FILTER": 0.2})),
                ("apn_N15_a02", dict(ctrl_overrides={"N": 15.0, "LOS_FILTER": 0.2})),
                ("apn_no_noise", dict(sensor_scale_override=0.0)),
                ("apn_no_latency", dict(sensor_latency_override=0)),
            ]
            results["realistic_dr_probes"] = {}
            for pname, pkw in probes:
                res = eval_on_env(env, MissileAPNBaseline, seed=7, max_episodes=256, **pkw)
                results["realistic_dr_probes"][pname] = res
                log_row("probe_real_dr", pname, res)
        env.close()

    out_dir = Path(__file__).resolve().parents[1] / "results" / "EXP-000-DIAG"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "classical_diag_seed7.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
