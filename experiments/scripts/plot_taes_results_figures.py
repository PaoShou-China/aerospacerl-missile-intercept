"""Generate Unified IEEE TAES Experimental Result Figures (Figs. 5, 6) from EXP-ARG-PHYS.

Style: Strictly unified AerospaceRL IEEE TAES style from experiments/analysis/taes_style.py:
  - Times New Roman + STIX math, 1:1 DOUBLE_COL_W = 7.10 in (and SINGLE_COL_W = 3.45 in)
  - Role-locked METHOD_STYLES palette, 8.0-10.0 pt typography, zero overlapping text
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = ROOT / "experiments" / "analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from taes_style import (
    apply_taes_style,
    COLORS,
    METHOD_STYLES,
    SINGLE_COL_W,
    DOUBLE_COL_W,
    save_fig,
)

apply_taes_style()

RES_DIR = ROOT / "experiments" / "results" / "EXP-ARG-PHYS"
FIG_DIR = ROOT / "manuscript" / "images" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

STYLES = {
    "tpn_tuned":           {**METHOD_STYLES["classical"], "label": "Tuned TPN"},
    "kalman_apn":          {**METHOD_STYLES["secondary"], "label": "Kalman-PN"},
    "residual_ppo_strong": {**METHOD_STYLES["rl_prior"],  "label": "Fixed-Gate R-PPO"},
    "arg":                 {**METHOD_STYLES["proposed"],  "label": "ARG (Proposed)"},
}


def _line_style(key: str) -> dict:
    return {k: v for k, v in STYLES[key].items() if k not in ("marker", "markersize")}


def make_fig4_ecdf():
    """Legacy ECDF figure (note: manuscript uses bar-contrast fig4_ecdf.pdf from
    plot_fig4_theory_and_fig5_tradeoff.py)."""
    p = RES_DIR / "ecdf_seed101.json"
    if not p.exists():
        print(f"Skip Fig. 4: {p} not found")
        return
    data = json.loads(p.read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(SINGLE_COL_W, 2.50), sharey=True)

    for key in ("tpn_tuned", "kalman_apn", "residual_ppo_strong", "arg"):
        if key not in data:
            continue
        st = _line_style(key)
        d = np.asarray(data[key]["d_min"], dtype=float)
        t = np.asarray(data[key]["t_type"], dtype=int)

        d_all = np.sort(d)
        y_all = np.arange(1, len(d_all) + 1) / len(d_all) * 100.0
        ax1.semilogx(np.maximum(d_all, 1.0), y_all, **st)

        d_bar = np.sort(d[t == 2])
        if len(d_bar) > 0:
            y_bar = np.arange(1, len(d_bar) + 1) / len(d_bar) * 100.0
            ax2.semilogx(np.maximum(d_bar, 1.0), y_bar, **st)

    for ax, title in [(ax1, "(a) Overall"), (ax2, "(b) Barrel Roll")]:
        ax.axvline(15.0, color=COLORS["target"], lw=1.0, ls="--")
        ax.text(17.0, 90.0, "$R_{\\mathrm{kill}}$", fontsize=8.0, color=COLORS["target"])
        ax.set_xlim(3.0, 400.0)
        ax.set_ylim(0, 103)
        ax.set_xlabel("Miss Distance $d_{\\min}$ (m)")
        ax.set_title(title, fontsize=9.5, pad=4)

    ax1.set_ylabel("Cumulative Intercept (%)")
    ax1.legend(loc="lower right", fontsize=8.0, handlelength=1.4)
    fig.tight_layout(pad=0.4, w_pad=0.4)
    out = FIG_DIR / "fig4_ecdf_legacy.pdf"
    save_fig(fig, out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig5_robustness():
    p = RES_DIR / "e4_e5_results.json"
    if not p.exists():
        print(f"Skip Fig. 5: {p} not found")
        return
    data = json.loads(p.read_text())
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(DOUBLE_COL_W, 1.98), sharey=True)

    # (a) Radome slope sweep
    krs = sorted(data["e4_radome"].keys(), key=float)
    x_kr = [float(k) for k in krs]
    for m in ("tpn_tuned", "kalman_apn", "residual_ppo_strong", "arg"):
        if m not in data["e4_radome"][krs[0]]:
            continue
        y = [data["e4_radome"][k][m]["sr"] * 100.0 for k in krs]
        ax1.plot(x_kr, y, **STYLES[m])
    ax1.axvline(0.02, color=COLORS["text"], lw=0.85, ls=":")
    ax1.set_xlabel(r"Radome Slope $\kappa_r$ (rad/rad)")
    ax1.set_ylabel("Kill Rate / SR (%)")
    ax1.set_title("(a) Radome Aberration Sweep", fontsize=9.5, pad=5)

    # (b) DR amplitude sweep
    drs = sorted(data["e4_dr"].keys(), key=float)
    x_dr = [float(k) for k in drs]
    for m in ("tpn_tuned", "kalman_apn", "residual_ppo_strong", "arg"):
        if m not in data["e4_dr"][drs[0]]:
            continue
        y = [data["e4_dr"][k][m]["sr"] * 100.0 for k in drs]
        ax2.plot(x_dr, y, **STYLES[m])
    ax2.axvline(0.50, color=COLORS["text"], lw=0.85, ls=":")
    ax2.set_xlabel(r"DR Dispersion Scale")
    ax2.set_title("(b) Parametric DR Sweep", fontsize=9.5, pad=5)

    # (c) OOD maneuver stress tests
    ood_keys = ["nom_7.5g_0.75Hz", "ood_9g", "ood_10g", "ood_weave_0.5Hz", "ood_weave_1.0Hz"]
    ood_lbls = ["7.5g\nNom", "9g\nOOD", "10g\nOOD", "0.5Hz\nWeave", "1.0Hz\nWeave"]
    x_ood = np.arange(len(ood_keys))
    for m in ("tpn_tuned", "kalman_apn", "residual_ppo_strong", "arg"):
        if m not in data["e5_ood"][ood_keys[0]]:
            continue
        y = [data["e5_ood"][k][m]["sr"] * 100.0 for k in ood_keys]
        ax3.plot(x_ood, y, **STYLES[m])
    ax3.set_xticks(x_ood)
    ax3.set_xticklabels(ood_lbls, fontsize=8.0)
    ax3.set_title("(c) Zero-Shot OOD Maneuvers", fontsize=9.5, pad=5)

    for ax in (ax1, ax2, ax3):
        ax.set_ylim(35, 92)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4,
        fontsize=8.5, bbox_to_anchor=(0.5, 1.00),
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.77, bottom=0.23, wspace=0.14)
    out = FIG_DIR / "fig5_robustness_ood.pdf"
    save_fig(fig, out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig6_state_comparison(maneuver="barrel"):
    p = RES_DIR / "trajectories_seed101.json"
    if not p.exists():
        print(f"Skip Fig. 6: {p} not found")
        return
    trajs = json.loads(p.read_text())
    methods = [m for m in ("kalman_apn", "residual_ppo_strong", "arg") if m in trajs and maneuver in trajs[m]]
    if not methods:
        print(f"Skip Fig. 6: no {maneuver} trajectories found")
        return

    fig = plt.figure(figsize=(DOUBLE_COL_W, 3.55))
    gs = fig.add_gridspec(2, 3, hspace=0.56, wspace=0.62, left=0.075, right=0.985, top=0.86, bottom=0.12)

    # (a) Endgame Relative Horizontal Miss Plane (final 0.25 s, target-centered)
    ax1 = fig.add_subplot(gs[0, 0])
    theta = np.linspace(0, 2 * np.pi, 120)
    ax1.fill(15.0 * np.cos(theta), 15.0 * np.sin(theta), color=COLORS["target"], alpha=0.14, zorder=1)
    ax1.plot(15.0 * np.cos(theta), 15.0 * np.sin(theta), color=COLORS["target"], lw=1.0, ls="--", zorder=2)
    ax1.scatter([0.0], [0.0], color=COLORS["text"], marker="*", s=40, zorder=6)
    ax1.text(17.0, 12.0, r"$R_{\mathrm{kill}}$", fontsize=8.0, color=COLORS["target"], ha="left")
    for m in methods:
        tr = trajs[m][maneuver]
        pm = np.asarray(tr["p_m"], dtype=float)
        pt = np.asarray(tr["p_t"], dtype=float)
        rel = pm - pt
        seg = rel[-15:]
        st = _line_style(m)
        ax1.plot(seg[:, 0], seg[:, 1], **st)
        ax1.scatter([seg[-1, 0]], [seg[-1, 1]], color=st["color"], s=18, zorder=5)
    ax1.set_xlim(-120, 46)
    ax1.set_ylim(-55, 30)
    ax1.set_xlabel(r"$\Delta E = E_M - E_T$ (m)")
    ax1.set_ylabel(r"$\Delta N = N_M - N_T$ (m)")
    ax1.set_title("(a) Endgame Relative Plane", fontsize=9.5, pad=4)

    # (b) Closing Range d(t) & Airspeed V(t)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.grid(False)
    for m in methods:
        tr = trajs[m][maneuver]
        t = np.asarray(tr["t"], dtype=float)
        d = np.asarray(tr["dist"], dtype=float)
        v = np.asarray(tr["speed"], dtype=float)
        st = _line_style(m)
        ax2.plot(t, d, **st)
        ax2_r.plot(t, v, color=st["color"], ls=":", lw=1.0, alpha=0.80)
    ax2.axhline(15.0, color=COLORS["target"], lw=0.9, ls="--")
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel("Range $d$ (m)")
    ax2_r.set_ylabel("Speed $V$ (m/s)", color=COLORS["classical"], fontsize=9.0)
    ax2_r.tick_params(axis="y", labelsize=8.0, colors=COLORS["classical"], direction="in")
    ax2.set_title("(b) Range $d(t)$ & Airspeed $V(t)$", fontsize=9.5, pad=4)

    # (c) Lateral Body-Rate Command max(|u_y|, |u_z|) vs Saturation Cap
    ax3 = fig.add_subplot(gs[0, 2])
    for m in methods:
        tr = trajs[m][maneuver]
        t = np.asarray(tr["t"], dtype=float)
        u = np.asarray(tr["u"], dtype=float)
        u_lat = np.max(np.abs(u[:, 1:3]), axis=1)
        st = _line_style(m)
        ax3.plot(t, u_lat, **st)
    ax3.axhline(1.0, color=COLORS["constraint"], lw=1.1, ls="--")
    ax3.set_ylim(-0.02, 1.14)
    ax3.set_xlabel("Time $t$ (s)")
    ax3.set_ylabel(r"$\max(|u_y|, |u_z|)$")
    ax3.set_title("(c) Lateral Rate Saturation", fontsize=9.5, pad=4)

    # (d) Cumulative Rate-Saturation Duty Cycle (%)
    ax4 = fig.add_subplot(gs[1, 0])
    for m in methods:
        tr = trajs[m][maneuver]
        t = np.asarray(tr["t"], dtype=float)
        u = np.asarray(tr["u"], dtype=float)
        sat_step = (np.max(np.abs(u[:, 1:3]), axis=1) >= 0.99).astype(float)
        cum_sat = np.cumsum(sat_step) / np.arange(1, len(sat_step) + 1) * 100.0
        st = _line_style(m)
        ax4.plot(t, cum_sat, **st)
    ax4.set_ylim(-2, 55)
    ax4.set_xlabel("Time $t$ (s)")
    ax4.set_ylabel("Cum. Saturation (%)")
    ax4.set_title("(d) Cumulative Saturation", fontsize=9.5, pad=4)

    # (e) Learned Authority Gate g_theta(t) & Effective Gain N_eff(t) for ARG
    ax5 = fig.add_subplot(gs[1, 1])
    ax5_r = ax5.twinx()
    ax5_r.spines["top"].set_visible(False)
    ax5_r.spines["right"].set_visible(True)
    ax5_r.grid(False)
    if "arg" in trajs and maneuver in trajs["arg"]:
        tr = trajs["arg"][maneuver]
        t = np.asarray(tr["t"], dtype=float)
        g = np.asarray(tr["gate"], dtype=float)
        g_s = g[:, 1] if g.ndim == 2 else g
        ax5.plot(t, g_s, color=COLORS["proposed"], lw=1.8, label=r"ARG $g_\theta(t)$")
        ax5.axhline(1.0, color=COLORS["constraint"], lw=1.1, ls="--", label=r"Fixed ($g{\equiv}1$)")
        ax5_r.plot(t, g_s * 18.0, color=COLORS["proposed"], lw=0.0)
        ax5_r.set_ylim(0.92 * 18.0, 1.08 * 18.0)
        ax5_r.set_ylabel(r"$N_{\mathrm{eff}}(t)$", fontsize=9.0, color=COLORS["proposed"], labelpad=2)
        ax5_r.tick_params(axis="y", labelsize=8.0, colors=COLORS["proposed"], direction="in")
    ax5.set_ylim(0.92, 1.08)
    ax5.set_xlabel("Time $t$ (s)")
    ax5.set_ylabel(r"Gate $g_\theta(t)$")
    ax5.legend(loc="lower left", fontsize=8.0, handlelength=1.4)
    ax5.set_title("(e) Online Authority Gate $g_\\theta(t)$", fontsize=9.5, pad=4)

    # (f) Control Increment ||Delta u_t||_2
    ax6 = fig.add_subplot(gs[1, 2])
    for m in methods:
        tr = trajs[m][maneuver]
        t = np.asarray(tr["t"], dtype=float)
        u = np.asarray(tr["u"], dtype=float)
        du = np.linalg.norm(np.diff(u, axis=0, prepend=u[0:1]), axis=1)
        st = _line_style(m)
        ax6.plot(t, du, **st)
    ax6.set_xlabel("Time $t$ (s)")
    ax6.set_ylabel(r"$\|\Delta u_t\|_2$")
    ax6.set_title("(f) Command Smoothness", fontsize=9.5, pad=4)

    # Shared crisp legend along top
    handles, labels = ax3.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=len(methods),
        fontsize=8.5, bbox_to_anchor=(0.5, 0.995),
    )
    out = FIG_DIR / "fig6_state_comparison.pdf"
    save_fig(fig, out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    # Note: fig4_ecdf.pdf is generated by plot_fig4_theory_and_fig5_tradeoff.py
    make_fig5_robustness()
    make_fig6_state_comparison("barrel")
