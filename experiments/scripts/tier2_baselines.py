"""Tier-2 Strong Classical Baselines & Matched-History RL Wrappers.

Non-strawman baselines for AEROSPACE-RL-MISSILE-01:
  - TunedTPNBaseline     : Lock-aware TPN with tunable (N_prime, alpha_los, grav_bias)
  - KalmanAPNBaseline    : Discrete alpha-beta / Kalman LOS-rate & rate-derivative
                           estimator with phase-lead compensation + 1g_perp + lock guard
  - HistoryPPOVecEnv     : Pure PPO wrapper with identical H=4 causal difference basis
                           (136-dim) so pure RL matches SC-APR's observation history
  - StrongResidualVecEnv : Fixed-weight additive residual RL with matched H=4 history
                           around a strong Tier-2 classical baseline (e.g. kalman_apn)
"""

import torch
from tensordict import TensorDict

from environments.common.dynamics import COMPUTE_DTYPE
from environments.missile.env import OMEGA_LAT, OMEGA_MAX
from sc_apr_wrapper import _quat_to_matrix_xyzw


def _obs_vec(obs):
    return obs["policy"] if isinstance(obs, (dict, TensorDict)) else obs


class TunedTPNBaseline:
    """Lock-aware True Proportional Navigation with tunable (N', alpha, grav_bias)."""

    name = "tpn_tuned"

    def __init__(self, env, n_prime=12.0, alpha_los=0.35, grav_bias=1.0):
        self.device = env.device
        self.num_envs = int(env.num_envs)
        self.n_prime = float(n_prime)
        self.alpha_los = float(alpha_los)
        self.grav_bias = float(grav_bias)
        self.omega_scale = torch.tensor(
            (OMEGA_MAX, OMEGA_LAT, OMEGA_LAT), device=self.device, dtype=COMPUTE_DTYPE
        )
        self.lam_filt = torch.zeros((self.num_envs, 3), device=self.device, dtype=COMPUTE_DTYPE)

    def reset_idx(self, mask):
        self.lam_filt.masked_fill_(mask[:, None], 0.0)

    @torch.no_grad()
    def actions(self, obs):
        o = _obs_vec(obs).to(COMPUTE_DTYPE)
        q, vb = o[:, 3:7], o[:, 7:10]
        r_b, lam, vc = o[:, 23:26], o[:, 29:32], o[:, 32].clamp_min(0.0)

        rng_raw = r_b.norm(dim=-1)
        locked = rng_raw > 1e-3
        rng = rng_raw.clamp_min(1e-3)

        alpha = torch.where(
            locked & (vc >= 50.0),
            torch.full_like(vc, self.alpha_los),
            torch.zeros_like(vc),
        )
        self.lam_filt = self.lam_filt + alpha[:, None] * (lam - self.lam_filt)

        R = _quat_to_matrix_xyzw(q)
        lam_w = torch.einsum("nij,nj->ni", R, self.lam_filt)
        r_hat_w = torch.einsum("nij,nj->ni", R, r_b / rng[:, None])
        g = torch.tensor((0.0, 0.0, -9.81), device=self.device, dtype=COMPUTE_DTYPE).expand_as(r_b)
        g_perp = g - (g * r_hat_w).sum(-1, keepdim=True) * r_hat_w

        a_cmd = (
            self.n_prime * vc[:, None] * torch.linalg.cross(lam_w, r_hat_w)
            + self.grav_bias * g_perp
        )
        a_lat_b = torch.einsum("nji,nj->ni", R, a_cmd)
        a_lat_b = a_lat_b - a_lat_b[:, 0:1] * torch.tensor(
            (1.0, 0.0, 0.0), device=self.device, dtype=COMPUTE_DTYPE
        )
        V = vb.norm(dim=-1).clamp_min(50.0)
        b_x = torch.tensor((1.0, 0.0, 0.0), device=self.device, dtype=COMPUTE_DTYPE).expand_as(a_lat_b)
        w_cmd = torch.linalg.cross(b_x, a_lat_b) / V[:, None]
        u = (w_cmd / self.omega_scale).clamp(-1.0, 1.0) * locked[:, None].to(COMPUTE_DTYPE)
        return u.to(torch.float32)


class KalmanAPNBaseline:
    """Alpha-beta (steady-state Kalman) LOS-rate + derivative observer with phase-lead.

    Predicts:
        lam_pred = lam_hat + lam_dot_hat * dt
        innov    = lam_meas - lam_pred
        lam_hat  = lam_pred + alpha * innov
        lam_dot  = lam_dot_hat + (beta / dt) * innov
    Compensates seeker/transport/actuator lag via phase-lead:
        lam_eff  = lam_hat + tau_lead * lam_dot
    """

    name = "kalman_apn"

    def __init__(self, env, n_prime=12.0, alpha=0.45, beta=0.08, tau_lead=0.04, grav_bias=1.0, dt=1.0 / 60.0):
        self.device = env.device
        self.num_envs = int(env.num_envs)
        self.n_prime = float(n_prime)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.tau_lead = float(tau_lead)
        self.grav_bias = float(grav_bias)
        self.dt = float(dt)
        self.omega_scale = torch.tensor(
            (OMEGA_MAX, OMEGA_LAT, OMEGA_LAT), device=self.device, dtype=COMPUTE_DTYPE
        )
        self.lam_hat = torch.zeros((self.num_envs, 3), device=self.device, dtype=COMPUTE_DTYPE)
        self.lam_dot = torch.zeros((self.num_envs, 3), device=self.device, dtype=COMPUTE_DTYPE)
        self.initialized = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

    def reset_idx(self, mask):
        self.lam_hat.masked_fill_(mask[:, None], 0.0)
        self.lam_dot.masked_fill_(mask[:, None], 0.0)
        self.initialized.masked_fill_(mask, False)

    @torch.no_grad()
    def actions(self, obs):
        o = _obs_vec(obs).to(COMPUTE_DTYPE)
        q, vb = o[:, 3:7], o[:, 7:10]
        r_b, lam, vc = o[:, 23:26], o[:, 29:32], o[:, 32].clamp_min(0.0)

        rng_raw = r_b.norm(dim=-1)
        locked = rng_raw > 1e-3
        rng = rng_raw.clamp_min(1e-3)
        upd = locked & (vc >= 50.0)

        first = upd & (~self.initialized)
        lam_pred = self.lam_hat + self.lam_dot * self.dt
        innov = lam - lam_pred
        lam_new = lam_pred + self.alpha * innov
        dot_new = (self.lam_dot + (self.beta / self.dt) * innov).clamp(-2.0, 2.0)

        self.lam_hat = torch.where(first[:, None], lam, torch.where(upd[:, None], lam_new, self.lam_hat))
        self.lam_dot = torch.where(first[:, None], torch.zeros_like(self.lam_dot), torch.where(upd[:, None], dot_new, self.lam_dot))
        self.initialized |= first

        lam_eff = self.lam_hat + self.tau_lead * self.lam_dot

        R = _quat_to_matrix_xyzw(q)
        lam_w = torch.einsum("nij,nj->ni", R, lam_eff)
        r_hat_w = torch.einsum("nij,nj->ni", R, r_b / rng[:, None])
        g = torch.tensor((0.0, 0.0, -9.81), device=self.device, dtype=COMPUTE_DTYPE).expand_as(r_b)
        g_perp = g - (g * r_hat_w).sum(-1, keepdim=True) * r_hat_w

        a_cmd = (
            self.n_prime * vc[:, None] * torch.linalg.cross(lam_w, r_hat_w)
            + self.grav_bias * g_perp
        )
        a_lat_b = torch.einsum("nji,nj->ni", R, a_cmd)
        a_lat_b = a_lat_b - a_lat_b[:, 0:1] * torch.tensor(
            (1.0, 0.0, 0.0), device=self.device, dtype=COMPUTE_DTYPE
        )
        V = vb.norm(dim=-1).clamp_min(50.0)
        b_x = torch.tensor((1.0, 0.0, 0.0), device=self.device, dtype=COMPUTE_DTYPE).expand_as(a_lat_b)
        w_cmd = torch.linalg.cross(b_x, a_lat_b) / V[:, None]
        u = (w_cmd / self.omega_scale).clamp(-1.0, 1.0) * locked[:, None].to(COMPUTE_DTYPE)
        return u.to(torch.float32)


class HistoryPPOVecEnv:
    """Pure PPO wrapper exposing the exact same H-step causal difference basis as SC-APR."""

    def __init__(self, env, history_len=4):
        self.__dict__["env"] = env
        self.num_envs = int(env.num_envs)
        self.num_actions = int(env.num_actions)
        self.device = env.device
        self.history_len = int(history_len)
        self.clip_actions = float(getattr(env, "clip_actions", 1.0))
        raw = env.get_observations()["policy"].clone()
        self._hist = raw.unsqueeze(1).repeat(1, self.history_len, 1).clone()
        self.last_applied = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)

    def _pack(self):
        cur = self._hist[:, -1, :]
        if self.history_len == 1:
            feat = cur
        else:
            diffs = [cur - self._hist[:, -1 - k, :] for k in range(1, self.history_len)]
            feat = torch.cat([cur] + diffs, dim=-1)
        return TensorDict({"policy": feat}, batch_size=[self.num_envs])

    def get_observations(self):
        return self._pack()

    def reset(self):
        raw = self.env.reset()["policy"]
        self._hist.copy_(raw.unsqueeze(1).expand(-1, self.history_len, -1))
        return self._pack()

    def step(self, action):
        applied = action.to(self.device, dtype=torch.float32).clamp(-1.0, 1.0)
        self.last_applied.copy_(applied)
        obs_td, rew, term, trunc, extras = self.env.step(applied)
        done = term | trunc
        raw = obs_td["policy"]
        if self.history_len > 1:
            self._hist[:, :-1, :].copy_(self._hist[:, 1:, :].clone())
        self._hist[:, -1, :].copy_(raw)
        if done.any():
            self._hist[done] = raw[done].unsqueeze(1).expand(-1, self.history_len, -1)
        return self._pack(), rew, term, trunc, extras

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)


class StrongResidualVecEnv:
    """Fixed-weight additive residual RL with matched H-step causal history around a strong controller."""

    def __init__(self, env, controller, *, history_len=4, residual_rho=0.5):
        self.__dict__["env"] = env
        self.controller = controller
        self.num_envs = int(env.num_envs)
        self.num_actions = int(env.num_actions)
        self.device = env.device
        self.history_len = int(history_len)
        self.limit = float(residual_rho) * 2.0  # rho of [-1, 1] width=2 -> limit in [0, 1]
        self.clip_actions = 10.0
        raw = env.get_observations()["policy"].clone()
        self._raw_obs = raw.clone()
        self._hist = raw.unsqueeze(1).repeat(1, self.history_len, 1).clone()
        self.controller.reset_idx(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        self.last_applied = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)

    def _pack(self):
        cur = self._hist[:, -1, :]
        if self.history_len == 1:
            feat = cur
        else:
            diffs = [cur - self._hist[:, -1 - k, :] for k in range(1, self.history_len)]
            feat = torch.cat([cur] + diffs, dim=-1)
        return TensorDict({"policy": feat}, batch_size=[self.num_envs])

    def get_observations(self):
        return self._pack()

    def reset(self):
        raw = self.env.reset()["policy"]
        self._raw_obs.copy_(raw)
        self._hist.copy_(raw.unsqueeze(1).expand(-1, self.history_len, -1))
        self.controller.reset_idx(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        return self._pack()

    def step(self, action):
        act = action.to(self.device, dtype=torch.float32)
        act = torch.where(torch.isfinite(act), act, torch.zeros_like(act))
        nominal = self.controller.actions(self._raw_obs)
        residual = torch.tanh(act) * self.limit
        applied = (nominal + residual).clamp(-1.0, 1.0)
        self.last_applied.copy_(applied)
        obs_td, rew, term, trunc, extras = self.env.step(applied)
        done = term | trunc
        if done.any():
            self.controller.reset_idx(done)
        raw = obs_td["policy"]
        self._raw_obs.copy_(raw)
        if self.history_len > 1:
            self._hist[:, :-1, :].copy_(self._hist[:, 1:, :].clone())
        self._hist[:, -1, :].copy_(raw)
        if done.any():
            self._hist[done] = raw[done].unsqueeze(1).expand(-1, self.history_len, -1)
        return self._pack(), rew, term, trunc, extras

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)
