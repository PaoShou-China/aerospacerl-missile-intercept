"""Generate High-Clarity Fig. 4 (Theory: Phase Lag + Parasitic Stability Map)
and Fig. 5 (Barrel/P90 Contrast) using the unified IEEE TAES style.

Style: Unified AerospaceRL IEEE TAES style from experiments/analysis/taes_style.py
       (1:1 SINGLE_COL_W = 3.45 in, Times New Roman + STIX math, 8.0-10.0 pt).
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
    draw_raincloud,
)

apply_taes_style()

RES_DIR = ROOT / "experiments" / "results" / "EXP-ARG-PHYS"
FIG_DIR = ROOT / "manuscript" / "images" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_fig4_theory():
    """2-panel analytical Proposition 1 verification:
    Top: Cumulative open-loop phase lag phi_lag(omega) with explicit lead callout at omega_w.
    Bottom: Radome parasitic gain G_para(V_M) vs coast airspeed V_M showing stability boundary G_para=1
            and how adaptive gate attenuation (g_theta = 0.65) expands the stable low-speed envelope.
    """
    dt = 1.0 / 60.0
    tau_alpha = 1.21
    tau_s = 0.02
    tau_a = 0.02
    d_L = 1

    w = np.logspace(np.log10(0.5), np.log10(20.0), 400)
    z = np.exp(1j * w * dt)

    def H_1st(alpha):
        return alpha * z / (z - (1.0 - alpha))

    def H_ab(alpha, beta, tau_lead):
        gL = beta * tau_lead / dt
        num = (alpha + gL) * z**2 + (beta - alpha - gL) * z
        den = z**2 + (alpha + beta - 2.0) * z + (1.0 - alpha)
        return num / den

    base_lag = w * d_L * dt + np.arctan(w * tau_s) + np.arctan(w * tau_a) + np.arctan(w * tau_alpha)
    lag_a02 = np.degrees(base_lag - np.angle(H_1st(0.20)))
    lag_a08 = np.degrees(base_lag - np.angle(H_1st(0.80)))
    lag_ab = np.degrees(base_lag - np.angle(H_ab(0.75, 0.18, 0.05)))

    # Exact values at weave frequency omega_w = 4.71 rad/s
    ww = 4.7124
    zw = np.exp(1j * ww * dt)
    bw = ww * d_L * dt + np.arctan(ww * tau_s) + np.arctan(ww * tau_a) + np.arctan(ww * tau_alpha)
    l02_w = np.degrees(bw - np.angle(0.20 * zw / (zw - 0.80)))
    lab_w = np.degrees(
        bw
        - np.angle(
            ((0.75 + 0.18 * 3.0) * zw**2 + (0.18 - 0.75 - 0.54) * zw)
            / (zw**2 + (0.75 + 0.18 - 2.0) * zw + 0.25)
        )
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(SINGLE_COL_W, 3.15))

    # --- Panel (a): Phase Lag ---
    ax1.axhspan(135, 185, color=COLORS["constraint"], alpha=0.10)
    ax1.axhline(135, color=COLORS["constraint"], lw=1.1, ls="--")
    ax1.text(0.55, 141, "Low phase margin ($>135^\\circ$)", fontsize=8.0, color=COLORS["constraint"])

    ax1.semilogx(
        w, lag_a02,
        color=METHOD_STYLES["classical"]["color"],
        ls=METHOD_STYLES["classical"]["linestyle"],
        lw=METHOD_STYLES["classical"]["linewidth"],
        label=r"1st-order ($\alpha{=}0.20$)",
    )
    ax1.semilogx(
        w, lag_a08,
        color=METHOD_STYLES["secondary"]["color"],
        ls=METHOD_STYLES["secondary"]["linestyle"],
        lw=METHOD_STYLES["secondary"]["linewidth"],
        label=r"1st-order ($\alpha{=}0.80$)",
    )
    ax1.semilogx(
        w, lag_ab,
        color=METHOD_STYLES["proposed"]["color"],
        ls=METHOD_STYLES["proposed"]["linestyle"],
        lw=METHOD_STYLES["proposed"]["linewidth"],
        label=r"$\alpha$–$\beta$ Lead ($\tau_{\mathrm{lead}}{=}50$ ms)",
    )

    ax1.axvline(ww, color=COLORS["text"], lw=0.85, ls=":")
    ax1.annotate(
        "", xy=(ww, lab_w), xytext=(ww, l02_w),
        arrowprops=dict(arrowstyle="<->", color=COLORS["proposed"], lw=1.2),
    )
    ax1.text(
        ww * 1.15, 0.5 * (lab_w + l02_w) + 2,
        f"+{l02_w - lab_w:.0f}$^\\circ$ lead\nvs. $\\alpha{{=}}0.20$",
        fontsize=8.0, color=COLORS["proposed"], fontweight="bold", va="center",
        bbox=dict(boxstyle="square,pad=0.12", fc=COLORS["bg"], ec="none", alpha=0.85),
    )
    ax1.text(ww * 0.90, 42, r"$\omega_w{=}4.71$", fontsize=8.0, color=COLORS["text"], ha="right")

    ax1.set_xlim(0.5, 20.0)
    ax1.set_ylim(30, 178)
    ax1.set_xlabel(r"Frequency $\omega$ (rad/s)", labelpad=2)
    ax1.set_ylabel(r"Phase Lag $\phi_{\mathrm{lag}}$ ($^\circ$)")
    ax1.set_title(r"(a) Phase-Margin Recovery at Weave Freq.", fontsize=9.5, pad=4)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.77), fontsize=8.0, handlelength=1.6)

    # --- Panel (b): Parasitic-Loop Stability Envelope vs Airspeed ---
    V = np.linspace(260.0, 680.0, 300)
    rho, m, Ax, Cna = 0.819, 105.0, 0.0314, 16.0
    tau_a_v = (2.0 * m) / (rho * V * Ax * Cna)
    Vc = V + 250.0
    kr = 0.04
    N0 = 18.0
    G_base = N0 * kr * (Vc / V) * tau_a_v

    ax2.axhspan(1.0, 2.5, color=COLORS["constraint"], alpha=0.10)
    ax2.axhline(1.0, color=COLORS["constraint"], lw=1.1, ls="--")
    ax2.text(
        268, 1.07, r"Instability ($G_{\mathrm{para}}{=}1$)",
        fontsize=8.0, color=COLORS["constraint"], ha="left",
        bbox=dict(boxstyle="square,pad=0.1", fc=COLORS["bg"], ec="none", alpha=0.82),
    )

    ax2.plot(
        V, 1.35 * G_base,
        color=METHOD_STYLES["classical"]["color"],
        ls=":", lw=METHOD_STYLES["classical"]["linewidth"],
        label=r"Boosted ($g_\theta{=}1.35$)",
    )
    ax2.plot(
        V, 1.00 * G_base,
        color=METHOD_STYLES["secondary"]["color"],
        ls=METHOD_STYLES["secondary"]["linestyle"],
        lw=METHOD_STYLES["secondary"]["linewidth"],
        label=r"Fixed ($g{\equiv}1.00$)",
    )
    ax2.plot(
        V, 0.65 * G_base,
        color=METHOD_STYLES["proposed"]["color"],
        ls=METHOD_STYLES["proposed"]["linestyle"],
        lw=METHOD_STYLES["proposed"]["linewidth"],
        label=r"Attenuated ($g_\theta{=}0.65$)",
    )

    v_crit_10 = V[np.argmin(np.abs(1.00 * G_base - 1.0))]
    v_crit_065 = V[np.argmin(np.abs(0.65 * G_base - 1.0))]
    ax2.scatter([v_crit_10, v_crit_065], [1.0, 1.0],
                color=[COLORS["secondary"], COLORS["proposed"]], s=22, zorder=5)
    ax2.annotate(
        "", xy=(v_crit_065, 0.80), xytext=(v_crit_10, 0.80),
        arrowprops=dict(arrowstyle="->", color=COLORS["proposed"], lw=1.2),
    )
    ax2.text(
        0.5 * (v_crit_065 + v_crit_10) - 10, 0.68, "Expanded stable\ncoast envelope",
        fontsize=8.0, color=COLORS["proposed"], fontweight="bold", ha="center", va="top",
        bbox=dict(boxstyle="square,pad=0.12", fc=COLORS["bg"], ec="none", alpha=0.85),
    )

    ax2.set_xlim(260, 680)
    ax2.set_ylim(0.20, 2.40)
    ax2.set_xlabel(r"Coast-Phase Airspeed $V_M$ (m/s)", labelpad=2)
    ax2.set_ylabel(r"Parasitic Gain $G_{\mathrm{para}}$")
    ax2.set_title(r"(b) Radome Stability Envelope ($\kappa_r{=}0.04$)", fontsize=9.5, pad=4)
    ax2.legend(loc="upper right", fontsize=8.0, handlelength=1.6)

    fig.tight_layout(pad=0.45, h_pad=0.75)
    out = FIG_DIR / "fig3b_bode_analysis.pdf"
    save_fig(fig, out)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig5_contrast():
    """Single-column log-scale raincloud (half-violin + 256-episode jittered scatter
    + IQR bar + median dot) of terminal miss distance d_min from EXP-ARG-PHYS/ecdf_seed101.json.
    """
    p = RES_DIR / "ecdf_seed101.json"
    data = json.loads(p.read_text())

    keys = ["tpn_tuned", "kalman_apn", "residual_ppo_strong", "arg"]
    labels = ["Tuned\nTPN", "Kalman-\nPN", "Fixed-Gate\nR-PPO", "ARG\n(Proposed)"]
    colors = [
        COLORS["classical"],
        COLORS["secondary"],
        COLORS["rl_prior"],
        COLORS["proposed"],
    ]

    raw_arrays = [np.asarray(data[k]["d_min"], dtype=float) for k in keys]
    # Compute KDE in log10 space so the half-violin is smooth and undistorted on a log axis
    log_arrays = [np.log10(np.maximum(arr, 1.0)) for arr in raw_arrays]

    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_W, 2.55))

    # Subtle safe kill-zone shading below R_kill = 15 m
    y_kill = np.log10(15.0)
    ax.axhspan(np.log10(2.0), y_kill, color=COLORS["target"], alpha=0.07, zorder=0)

    draw_raincloud(
        ax,
        log_arrays,
        labels,
        colors,
        vertical=True,
        width=0.62,
        seed=101,
        scatter_size=6.5,
        scatter_alpha=0.38,
        violin_alpha=0.28,
        max_points=256,
    )

    # 15 m proximity-fuse kill-radius reference line
    ax.axhline(y_kill, color=COLORS["constraint"], ls="--", lw=1.15, zorder=6)
    ax.text(
        3.44, y_kill + 0.035, r"$R_{\mathrm{kill}}{=}15\ \mathrm{m}$",
        fontsize=8.0, color=COLORS["constraint"], ha="right", va="bottom",
        bbox=dict(boxstyle="square,pad=0.08", fc=COLORS["bg"], ec="none", alpha=0.82),
        zorder=7,
    )

    # Compact P90 tail-miss annotations above each raincloud
    y_top_lbl = np.log10(315.0)
    for idx, (arr, col) in enumerate(zip(raw_arrays, colors)):
        p90 = float(np.percentile(arr, 90))
        ax.text(
            idx, y_top_lbl, f"P90\n{p90:.1f} m",
            ha="center", va="bottom", fontsize=8.0,
            fontweight="bold" if idx == 3 else "normal",
            color=col, linespacing=1.05,
        )

    yticks_m = [5, 10, 15, 30, 60, 120, 250]
    ax.set_yticks([np.log10(v) for v in yticks_m])
    ax.set_yticklabels([str(v) for v in yticks_m])
    ax.set_ylim(np.log10(3.2), np.log10(620.0))
    ax.set_ylabel(r"Miss Distance $d_{\min}$ (m, log)")
    ax.set_title("256-Episode Miss-Distance Distribution", fontsize=9.5, pad=4)
    ax.tick_params(axis="x", labelsize=8.2)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)

    fig.tight_layout(pad=0.40)
    out = FIG_DIR / "fig4_ecdf.pdf"
    save_fig(fig, out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig4_theory()
    make_fig5_contrast()
