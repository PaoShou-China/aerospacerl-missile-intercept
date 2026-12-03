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
    """Clean 2-row single-column bar comparison (zero overlap at 1:1 print width):
    (a) 7.5g Barrel-Roll Intercept Rate (%) with 3-seed std error bars.
    (b) Overall P90 Tail Miss Distance (m) with 3-seed std error bars.
    """
    p = RES_DIR / "phys_summary.json"
    d = json.loads(p.read_text())
    arg_agg = json.loads((ROOT / "experiments" / "results" / "EXP-ARG-MSEED" / "agg_3seed_7_13_21.json").read_text())
    rppo_agg = json.loads((ROOT / "experiments" / "results" / "EXP-RPPO-MSEED" / "rppo_mseed_summary.json").read_text())["aggregate"]

    labels = ["Tuned\nTPN", "Kalman-\nPN", "R-PPO\n(3-seed)", "ARG\n(3-seed)"]
    colors = [
        COLORS["classical"],
        COLORS["secondary"],
        COLORS["rl_prior"],
        COLORS["proposed"],
    ]
    barrel_mean = [
        d["classical"]["tpn_tuned"]["by_type"]["barrel"]["sr"] * 100.0,
        d["classical"]["kalman_apn"]["by_type"]["barrel"]["sr"] * 100.0,
        rppo_agg["sr_barrel"]["mean"] * 100.0,
        arg_agg["sr_barrel"]["mean"] * 100.0,
    ]
    barrel_std = [0.0, 0.0, rppo_agg["sr_barrel"]["std"] * 100.0, arg_agg["sr_barrel"]["std"] * 100.0]

    p90_mean = [
        d["classical"]["tpn_tuned"]["overall"]["miss_p90_m"],
        d["classical"]["kalman_apn"]["overall"]["miss_p90_m"],
        rppo_agg["miss_p90_m"]["mean"],
        arg_agg["miss_p90_m"]["mean"],
    ]
    p90_std = [0.0, 0.0, rppo_agg["miss_p90_m"]["std"], arg_agg["miss_p90_m"]["std"]]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(SINGLE_COL_W, 2.50), sharex=True)
    x = np.arange(len(labels))
    w_bar = 0.52

    # (a) Barrel SR (higher is better)
    b1 = ax1.bar(
        x, barrel_mean, width=w_bar, yerr=barrel_std, capsize=3.0,
        color=colors, edgecolor=COLORS["text"], lw=0.75, alpha=0.92,
        error_kw=dict(ecolor=COLORS["text"], lw=0.9, capthick=0.9),
    )
    for rect, val, err in zip(b1, barrel_mean, barrel_std):
        ax1.text(
            rect.get_x() + rect.get_width() / 2, val + err + 2.0, f"{val:.1f}%",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=COLORS["text"],
        )
    ax1.set_ylim(0, 74)
    ax1.set_ylabel("Barrel SR (%)")
    ax1.set_title("(a) $7.5g$ Barrel-Roll Capture (higher is better)", fontsize=9.5, pad=4)
    ax1.grid(True, axis="y")
    ax1.set_axisbelow(True)

    # (b) P90 Tail Miss (lower is better)
    b2 = ax2.bar(
        x, p90_mean, width=w_bar, yerr=p90_std, capsize=3.0,
        color=colors, edgecolor=COLORS["text"], lw=0.75, alpha=0.92,
        error_kw=dict(ecolor=COLORS["text"], lw=0.9, capthick=0.9),
    )
    for rect, val, err in zip(b2, p90_mean, p90_std):
        ax2.text(
            rect.get_x() + rect.get_width() / 2, val + err + 2.2, f"{val:.1f} m",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=COLORS["text"],
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("P90 Miss (m)")
    ax2.set_title("(b) Overall P90 Tail Miss Distance (lower is better)", fontsize=9.5, pad=4)
    ax2.grid(True, axis="y")
    ax2.set_axisbelow(True)

    fig.tight_layout(pad=0.45, h_pad=0.65)
    out = FIG_DIR / "fig4_ecdf.pdf"
    save_fig(fig, out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig4_theory()
    make_fig5_contrast()
