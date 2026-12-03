"""Adaptive Residual Guidance (ARG) Wrapper for MissileInterceptEnv.

Clean, minimal, orthogonal implementation without modifying aerospace-rl-benchmark/:
  1. Lock-aware alpha-beta Kalman-Lead PN Prior (alpha=0.75, beta=0.18,
     tau_lead=0.05 s, N_0=18.0, 1g_perp gravity feedforward, lock-loss zeroing).
  2. Causal H-step temporal difference basis psi(h_t) (34*H dims) augmented
     with causal prior-command feedback u_prior_{t-1} (3 dims, strictly
     derived from sensor obs, zero privileged state) so the policy observes
     prior saturation directly.
  3. Orthogonal 4-dim unconstrained Gaussian action [a_res(3), a_gate(1)]:
        g_t   = 1.0 + 0.5 * tanh(a_gate)   in [0.5, 1.5]  (exact 1.0 at init)
        du_t  = 0.5 * tanh(a_res)          in [-0.5, 0.5]^3 (exact 0.0 at init)
        u_t   = clip(g_t * u_prior(o_t) + du_t, -1, 1)
     Zero collinearity between gate and navigation gain, zero dead roll gate.
"""

import torch
from tensordict import TensorDict

from environments.common.dynamics import COMPUTE_DTYPE
from environments.missile.env import OMEGA_LAT, OMEGA_MAX


def _quat_to_matrix_xyzw(q):
    """Batched xyzw quaternion -> (N, 3, 3) body-to-world rotation matrix."""
    x, y, z, w = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            1.0 - 2.0 * (xx + yy),
        ),
        dim=-1,
    ).unflatten(-1, (3, 3))


class SCAPRVecEnv:
    """Five-tuple vector-env wrapper implementing Adaptive Residual Guidance (ARG)."""

    def __init__(
        self,
        env,
        *,
        history_len=4,
        alpha_los=0.75,
        beta_los=0.18,
        tau_lead=0.05,
        n_init=18.0,
        gate_amp=0.5,
        residual_scale=0.5,
        fixed_gate=False,
        raw_apn_prior=False,
        prior_feedback=True,
        observer_features=False,
        training_shaping=False,
    ):
        self.__dict__["env"] = env
        self.num_envs = int(env.num_envs)
        self.device = env.device
        self.history_len = int(history_len)
        self.alpha_los = 0.8 if raw_apn_prior else float(alpha_los)
        self.beta_los = 0.0 if raw_apn_prior else float(beta_los)
        self.tau_lead = 0.0 if raw_apn_prior else float(tau_lead)
        self.n_init = 15.0 if raw_apn_prior else float(n_init)
        self.gate_amp = float(gate_amp)
        self.residual_scale = float(residual_scale)
        self.fixed_gate = bool(fixed_gate)
        self.raw_apn_prior = bool(raw_apn_prior)
        self.prior_feedback = bool(prior_feedback)
        self.observer_features = bool(observer_features)
        self.dt = 1.0 / 60.0

        self.base_actions = int(env.num_actions)  # 3
        # Orthogonal minimal action space: 3 residual dims (+ 1 scalar gate if adaptive)
        self.num_actions = self.base_actions if self.fixed_gate else (self.base_actions + 1)
        self.clip_actions = 10.0

        d = self.device
        self.omega_scale = torch.tensor(
            (OMEGA_MAX, OMEGA_LAT, OMEGA_LAT), device=d, dtype=COMPUTE_DTYPE
        )
        self.lam_hat = torch.zeros((self.num_envs, 3), device=d, dtype=COMPUTE_DTYPE)
        self.lam_dot = torch.zeros((self.num_envs, 3), device=d, dtype=COMPUTE_DTYPE)
        self.lam_init = torch.zeros(self.num_envs, device=d, dtype=torch.bool)

        self._raw_obs = env.get_observations()["policy"].clone()
        self.obs_dim_single = int(self._raw_obs.shape[-1])
        self._hist = self._raw_obs.unsqueeze(1).repeat(1, self.history_len, 1).clone()

        self.last_applied = torch.zeros((self.num_envs, self.base_actions), device=d, dtype=torch.float32)
        self.last_prior = torch.zeros_like(self.last_applied)
        self.last_gate = torch.ones_like(self.last_applied)
        self.last_n_eff = torch.full((self.num_envs,), self.n_init, device=d, dtype=torch.float32)
        self.last_residual = torch.zeros_like(self.last_applied)
        self.last_lock = torch.zeros((self.num_envs, 1), device=d, dtype=torch.float32)

    def _pack_obs(self):
        cur = self._hist[:, -1, :]
        if self.history_len == 1:
            feat = cur
        else:
            diffs = [cur - self._hist[:, -1 - k, :] for k in range(1, self.history_len)]
            feat = torch.cat([cur] + diffs, dim=-1)
        if self.observer_features:
            feat = torch.cat(
                [feat, self.lam_hat.to(torch.float32), self.lam_dot.to(torch.float32), self.last_lock],
                dim=-1,
            )
        if self.prior_feedback:
            feat = torch.cat([feat, self.last_prior], dim=-1)
        return TensorDict({"policy": feat}, batch_size=[self.num_envs])

    def _push_history(self, obs_vec, reset_mask=None):
        if self.history_len > 1:
            self._hist[:, :-1, :].copy_(self._hist[:, 1:, :].clone())
        self._hist[:, -1, :].copy_(obs_vec)
        if reset_mask is not None and reset_mask.any():
            m = reset_mask
            self._hist[m] = obs_vec[m].unsqueeze(1).expand(-1, self.history_len, -1)

    def _compute_prior(self, obs_vec):
        o = obs_vec.to(COMPUTE_DTYPE)
        q = o[:, 3:7]
        vb = o[:, 7:10]
        r_b = o[:, 23:26]
        lam = o[:, 29:32]
        vc = o[:, 32].clamp_min(0.0)

        rng_raw = r_b.norm(dim=-1)
        locked = rng_raw > 1e-3
        rng = rng_raw.clamp_min(1e-3)
        upd = locked & (vc >= 50.0)

        if self.raw_apn_prior:
            alpha = torch.where(upd, torch.full_like(vc, self.alpha_los), torch.zeros_like(vc))
            self.lam_hat = self.lam_hat + alpha[:, None] * (lam - self.lam_hat)
            lam_eff = self.lam_hat
        else:
            first = upd & (~self.lam_init)
            lam_pred = self.lam_hat + self.lam_dot * self.dt
            innov = lam - lam_pred
            lam_new = lam_pred + self.alpha_los * innov
            dot_new = (self.lam_dot + (self.beta_los / self.dt) * innov).clamp(-2.0, 2.0)
            self.lam_hat = torch.where(first[:, None], lam, torch.where(upd[:, None], lam_new, self.lam_hat))
            self.lam_dot = torch.where(
                first[:, None],
                torch.zeros_like(self.lam_dot),
                torch.where(upd[:, None], dot_new, self.lam_dot),
            )
            self.lam_init |= first
            lam_eff = self.lam_hat + self.tau_lead * self.lam_dot

        R = _quat_to_matrix_xyzw(q)
        lam_w = torch.einsum("nij,nj->ni", R, lam_eff)
        r_hat_w = torch.einsum("nij,nj->ni", R, r_b / rng[:, None])
        g = torch.tensor((0.0, 0.0, -9.81), device=self.device, dtype=COMPUTE_DTYPE).expand_as(r_b)
        g_perp = g - (g * r_hat_w).sum(-1, keepdim=True) * r_hat_w

        n_use = torch.full_like(vc, self.n_init)
        grav_gain = 0.5 * n_use if self.raw_apn_prior else torch.ones_like(vc)

        a_cmd = n_use[:, None] * vc[:, None] * torch.linalg.cross(lam_w, r_hat_w) + grav_gain[:, None] * g_perp
        a_lat_b = torch.einsum("nji,nj->ni", R, a_cmd)
        a_lat_b = a_lat_b - a_lat_b[:, 0:1] * torch.tensor(
            (1.0, 0.0, 0.0), device=self.device, dtype=COMPUTE_DTYPE
        )
        V = vb.norm(dim=-1).clamp_min(50.0)
        b_x = torch.tensor((1.0, 0.0, 0.0), device=self.device, dtype=COMPUTE_DTYPE).expand_as(a_lat_b)
        w_cmd = torch.linalg.cross(b_x, a_lat_b) / V[:, None]
        u_prior = (w_cmd / self.omega_scale).clamp(-1.0, 1.0)
        if not self.raw_apn_prior:
            u_prior = u_prior * locked[:, None].to(COMPUTE_DTYPE)
        self.last_lock = locked[:, None].to(torch.float32)
        return u_prior.to(torch.float32)

    def get_observations(self):
        return self._pack_obs()

    def reset(self):
        raw = self.env.reset()["policy"]
        self._raw_obs.copy_(raw)
        self.lam_hat.zero_()
        self.lam_dot.zero_()
        self.lam_init.zero_()
        self.last_prior.zero_()
        self.last_applied.zero_()
        self._hist.copy_(raw.unsqueeze(1).expand(-1, self.history_len, -1))
        return self._pack_obs()

    def step(self, policy_action):
        act = policy_action.to(self.device, dtype=torch.float32)
        act = torch.where(torch.isfinite(act), act, torch.zeros_like(act))
        res = self.residual_scale * torch.tanh(act[:, 0:3])
        if self.fixed_gate:
            g_scalar = torch.ones((self.num_envs, 1), device=self.device, dtype=torch.float32)
        else:
            # Single orthogonal scalar authority gate g in [1-amp, 1+amp], exact 1.0 at init
            g_scalar = 1.0 + self.gate_amp * torch.tanh(act[:, 3:4])

        gate = g_scalar.expand(-1, 3)
        u_prior = self._compute_prior(self._raw_obs)
        applied = (gate * u_prior + res).clamp(-1.0, 1.0)

        self.last_prior.copy_(u_prior)
        self.last_gate.copy_(gate)
        self.last_n_eff.copy_(g_scalar.squeeze(-1) * self.n_init)
        self.last_residual.copy_(res)
        self.last_applied.copy_(applied)

        obs_td, rew, term, trunc, extras = self.env.step(applied)
        done = term | trunc
        raw_next = obs_td["policy"]

        if done.any():
            self.lam_hat.masked_fill_(done[:, None], 0.0)
            self.lam_dot.masked_fill_(done[:, None], 0.0)
            self.lam_init.masked_fill_(done, False)
            self.last_prior.masked_fill_(done[:, None], 0.0)

        self._raw_obs.copy_(raw_next)
        self._push_history(raw_next, reset_mask=done)
        return self._pack_obs(), rew, term, trunc, extras

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)
