"""Stage-1 Pilot Failure Mode Diagnostic for Existing RL Baselines.

Runs controlled pilot training (512 envs, 200 PPO updates, seed 7) on
MissileInterceptEnv(aero='realistic', domain_randomize=None, reward_variant='terminal_gauss')
for the three existing learning baselines:
  1. ppo_scratch  : vanilla PPO from scratch (zero-init output head)
  2. bc_ppo       : BC warm-start on MissileAPNBaseline + PPO
  3. residual_ppo : ResidualVecEnv around MissileAPNBaseline (rho=0.25, tanh)

Evaluates each trained policy on 256 episodes (held-out seed 101) using the
env.reset_idx spy contract (matching eval_missile_scenarios.py) to record
ground-truth per-maneuver-type (straight / weave / barrel) metrics.
"""

import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4] / "aerospace-rl-benchmark"
sys.path.insert(0, str(_REPO))

import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from algorithms.baselines.baselines import MissileAPNBaseline  # noqa: E402
from algorithms.residual.residual_env import (  # noqa: E402
    ResidualVecEnv,
    zero_init_policy_output,
)
from algorithms.train_utils import RslVecEnv, run_training  # noqa: E402
from environments.missile.env import MissileInterceptEnv  # noqa: E402

TYPE_NAMES = ("straight", "weave", "barrel")
OUT_ROOT = Path(__file__).resolve().parents[1] / "results" / "EXP-000-DIAG" / "rl_pilot_seed7"

ENV_KWARGS = {"aero": "realistic", "reward_variant": "terminal_gauss"}
PPO_KWARGS = dict(
    num_envs=512,
    updates=200,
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


def eval_checkpoint(run_dir, *, residual=False, residual_rho=0.25, eval_seed=101, max_episodes=256):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    ckpts = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"No model_*.pt in {run_dir}")
    ckpt = ckpts[-1]

    torch.manual_seed(eval_seed)
    base_env = MissileInterceptEnv(
        num_envs=256,
        backend="gpu",
        seed=eval_seed,
        aero="realistic",
        reward_variant="terminal_gauss",
    )
    if residual:
        ctrl = MissileAPNBaseline(base_env)
        env = ResidualVecEnv(
            base_env,
            ctrl,
            residual_rho=residual_rho,
            residual_squash="tanh",
            task="missile",
        )
    else:
        env = base_env

    init_std = cfg.get("actor", {}).get("distribution_cfg", {}).get("init_std")
    if isinstance(init_std, list):
        cfg["actor"]["distribution_cfg"]["init_std"] = torch.tensor(init_std)
    runner = OnPolicyRunner(
        RslVecEnv(env),
        cfg,
        log_dir=str(run_dir / "eval_tb"),
        device=str(base_env.device),
    )
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=str(base_env.device))

    obs = env.reset()
    num_envs = base_env.num_envs
    d = base_env.device
    ep_steps = torch.zeros(num_envs, device=d, dtype=torch.float32)
    ep_sat_steps = torch.zeros(num_envs, device=d, dtype=torch.float32)
    ep_du_sum = torch.zeros(num_envs, device=d, dtype=torch.float32)
    ep_lock_loss = torch.zeros(num_envs, device=d, dtype=torch.float32)
    prev_act = torch.zeros((num_envs, base_env.num_actions), device=d, dtype=torch.float32)

    rec = {
        "t_type": [],
        "kill": [],
        "min_dist": [],
        "term_speed": [],
        "sim_time": [],
        "sat_frac": [],
        "mean_du": [],
        "lock_loss_frac": [],
    }
    orig_reset = base_env.reset_idx

    def spy(mask, nonempty=None):
        if mask.any():
            m = mask
            _, _, v, _ = base_env.plant.state()
            spd = v.norm(dim=-1)[m].to(torch.float32).clone()
            st = ep_steps[m].clamp_min(1.0)
            rec["t_type"].append(base_env.t_type[m].clone())
            rec["kill"].append(base_env.complete[m].clone())
            rec["min_dist"].append(base_env.min_distance[m].to(torch.float32).clone())
            rec["term_speed"].append(spd)
            rec["sim_time"].append(base_env.sim_time[m].to(torch.float32).clone())
            rec["sat_frac"].append((ep_sat_steps[m] / st).clone())
            rec["mean_du"].append((ep_du_sum[m] / st).clone())
            rec["lock_loss_frac"].append((ep_lock_loss[m] / st).clone())
            ep_steps.masked_fill_(m, 0.0)
            ep_sat_steps.masked_fill_(m, 0.0)
            ep_du_sum.masked_fill_(m, 0.0)
            ep_lock_loss.masked_fill_(m, 0.0)
            prev_act.masked_fill_(m[:, None], 0.0)
        orig_reset(mask, nonempty=nonempty)

    base_env.reset_idx = spy
    try:
        for _ in range(3000):
            with torch.no_grad():
                act = policy(obs)
            obs, _, term, trunc, _ = env.step(act)
            applied = env.last_applied if residual else act.clamp(-1.0, 1.0)
            sat = (applied[:, 1:3].abs() >= 0.98).any(dim=-1).to(torch.float32)
            du = (applied - prev_act).norm(dim=-1)
            du = torch.where(ep_steps > 0, du, torch.zeros_like(du))
            ep_steps += 1.0
            ep_sat_steps += sat
            ep_du_sum += du
            ep_lock_loss += (~base_env.seeker_lock).to(torch.float32)
            prev_act.copy_(applied)
            if sum(int(x.numel()) for x in rec["t_type"]) >= max_episodes:
                break
    finally:
        base_env.reset_idx = orig_reset
    res_stats = env.stats_snapshot() if residual else None
    env.close()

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
        return {
            "episodes": n,
            "sr": round(float(kills.mean()), 4),
            "miss_med_m": round(float(md.median()), 2),
            "miss_p90_m": round(float(torch.quantile(md, 0.90)), 2),
            "term_speed_mps": round(float(spd.mean()), 1),
            "flight_time_s": round(float(tm.mean()), 2),
            "sat_frac": round(float(sf.mean()), 4),
            "mean_du": round(float(du.mean()), 4),
            "lock_loss_frac": round(float(ll.mean()), 4),
        }

    out = {"checkpoint": ckpt.name, "overall": summarize(), "by_type": {}}
    for t_id, name in enumerate(TYPE_NAMES):
        out["by_type"][name] = summarize(cat["t_type"] == t_id)
    if res_stats is not None:
        out["residual_stats"] = {
            "cancellation_fraction": round(res_stats["cancellation_fraction"], 4),
            "nominal_saturated_fraction": round(res_stats["nominal_saturated_fraction"], 4),
            "composed_clip_fraction": round(res_stats["composed_clip_fraction"], 4),
            "mean_abs_residual": round(res_stats["mean_abs_residual"], 4),
        }
    return out


def main():
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary = {}

    arms = [
        ("ppo_scratch", dict(bc_warmstart=None, env_wrapper=None, post_init_hook=None), False),
        (
            "bc_ppo",
            dict(
                bc_warmstart=dict(steps=None, epochs=50, batch_size=8192, lr=1e-3, fit_critic=True),
                env_wrapper=None,
                post_init_hook=None,
            ),
            False,
        ),
        (
            "residual_ppo",
            dict(
                bc_warmstart=None,
                env_wrapper=lambda e: ResidualVecEnv(
                    e,
                    MissileAPNBaseline(e),
                    residual_rho=0.25,
                    residual_squash="tanh",
                    task="missile",
                ),
                post_init_hook=zero_init_policy_output,
            ),
            True,
        ),
    ]

    for arm_name, extra, is_res in arms:
        arm_dir = OUT_ROOT / arm_name
        print(f"\n=== Training pilot arm: {arm_name} ===", flush=True)
        t_arm = time.time()
        run_training(
            "missile",
            MissileInterceptEnv,
            out_dir=arm_dir,
            env_kwargs=ENV_KWARGS,
            **PPO_KWARGS,
            **extra,
        )
        train_s = round(time.time() - t_arm, 1)
        eval_res = eval_checkpoint(arm_dir, residual=is_res, residual_rho=0.25)
        eval_res["train_wall_s"] = train_s
        summary[arm_name] = eval_res
        ov = eval_res["overall"]
        bt = eval_res["by_type"]
        print(
            f"[PILOT {arm_name:12s}] SR={ov['sr']*100:5.1f}% "
            f"(S:{bt['straight']['sr']*100:5.1f}% W:{bt['weave']['sr']*100:5.1f}% B:{bt['barrel']['sr']*100:5.1f}%) | "
            f"med={ov['miss_med_m']:6.1f}m P90={ov['miss_p90_m']:6.1f}m | "
            f"V_end={ov['term_speed_mps']:5.1f} sat={ov['sat_frac']*100:5.1f}% du={ov['mean_du']:.3f} | "
            f"train={train_s:.1f}s",
            flush=True,
        )

    out_path = OUT_ROOT / "rl_pilot_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved RL pilot summary to {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
