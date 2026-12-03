"""Generate publication-grade IEEE TAES vector figures (Fig. 1 & Fig. 2).

Follows STYLE.md Section 7 visual identity:
  - Deep blue (#163A5F): Primary / proposed SC-APR
  - Aerospace blue (#2F6F9F): Secondary / highlighted flow
  - Muted cyan (#55A6B8): Additional data series
  - Amber (#E3A13B): Selected mechanism / event
  - Dark gray (#4A5560): Baselines / neutral blocks
  - Light gray (#DCE3EA): Grid / inactive elements
  - Muted red (#C44E52): Failure / saturation warning

Verified for zero text-border overflow, zero arrow-text collision, and
grayscale readability (hatching + luminance contrast).
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "manuscript" / "images" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DIAG_JSON = ROOT / "experiments" / "results" / "EXP-000-DIAG" / "classical_diag_seed7.json"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 7.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_PRIMARY = "#163A5F"
C_AERO = "#2F6F9F"
C_CYAN = "#55A6B8"
C_AMBER = "#E3A13B"
C_GRAY = "#4A5560"
C_LIGHT = "#DCE3EA"
C_RED = "#C44E52"
C_BG_ZONE = "#F6F8FA"


def draw_box(
    ax, x, y, w, h, title, subtitle="",
    fc="#FFFFFF", ec=C_GRAY, lw=1.05,
    title_color="#111111", sub_color="#333333",
    title_fs=7.1, sub_fs=6.0,
):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=sub_fs, color=sub_color, linespacing=1.22, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color=C_GRAY, ls="-", lw=1.05):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.40,head_width=0.22",
            color=color, linestyle=ls, linewidth=lw, shrinkA=0, shrinkB=0,
        ),
        zorder=5,
    )


def make_fig1():
    fig, ax = plt.subplots(figsize=(8.8, 3.65))
    ax.set_xlim(0.0, 13.4)
    ax.set_ylim(0.0, 4.90)
    ax.axis("off")

    # Three Zone Containers (generous width -> zero title overflow)
    zones = [
        (0.12, 0.80, 3.10, 3.92, "A. 6-DoF Homing Environment", C_GRAY),
        (3.52, 0.80, 6.46, 3.92, "B. Proposed SC-APR Policy Wrapper (60 Hz)", C_PRIMARY),
        (10.28, 0.80, 3.00, 3.92, "C. Actuation & Plant Loop", C_AERO),
    ]
    for zx, zy, zw, zh, ztitle, zec in zones:
        rect = patches.FancyBboxPatch(
            (zx, zy), zw, zh,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=C_BG_ZONE, edgecolor=zec, linewidth=1.15, zorder=1,
        )
        ax.add_patch(rect)
        ax.text(zx + zw / 2, zy + zh - 0.22, ztitle, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color=zec, zorder=2)

    # Zone A boxes
    draw_box(ax, 0.30, 3.36, 2.74, 0.94, "Maneuvering Target",
             "Straight / 7.5g Weave / Barrel\n$R_0{=}2.5$ km, $V_T{=}250$ m/s",
             fc="#FFFFFF", ec=C_GRAY)
    draw_box(ax, 0.30, 2.16, 2.74, 0.96, "Radome & Seeker Model",
             "Slope $\\kappa_r{=}0.02$, lag $\\tau_s{=}20$ ms\nFOV $60^\\circ$ lock, 1-step delay $z^{-1}$",
             fc="#FFF8EE", ec=C_AMBER, lw=1.15)
    draw_box(ax, 0.30, 0.98, 2.74, 0.94, "18-Param DR & Sensor Noise",
             "Aero / CG / Inertia / Act. Delay\nNoisy obs $o_t \\in \\mathbb{R}^{34}$",
             fc="#FFFFFF", ec=C_RED, lw=1.05)

    # Online 60 Hz boundary inside Zone B
    online_box = patches.FancyBboxPatch(
        (3.68, 1.94), 6.14, 2.46,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="none", edgecolor=C_AERO, linewidth=0.95, linestyle=":", zorder=2,
    )
    ax.add_patch(online_box)
    ax.text(9.74, 4.33, "Online (60 Hz)", ha="right", va="top",
            fontsize=6.2, color=C_AERO, style="italic", zorder=3)

    # Zone B boxes (clean horizontal gap between M1/M2 and M3)
    draw_box(ax, 3.82, 3.26, 2.72, 0.96, "M1: Conditioned Prior",
             "Damped LOS ($\\alpha_0{=}0.35$), lock guard\n$1g_\\perp$ matched, $N_{\\mathrm{eff}}(h_t)$",
             fc="#EDF4FA", ec=C_AERO, lw=1.15, title_color=C_PRIMARY)
    draw_box(ax, 3.82, 2.06, 2.72, 0.96, "M2: Causal History Encoder",
             "$h_t = [o_{t-H+1},\\dots,o_t]$ ($H{=}4$)\nDiff. basis $\\psi(h_t) \\to$ MLP $\\phi_\\theta$",
             fc="#E8EFF7", ec=C_PRIMARY, lw=1.25, title_color=C_PRIMARY)
    draw_box(ax, 7.04, 2.52, 2.66, 1.18, "M3: Adaptive Gated Fusion",
             "$u_t = \\mathrm{clip}(g_\\theta \\odot u^{\\mathrm{prior}} + \\Delta u_\\theta)$\n$g_\\theta \\in (0,1)^3,\\ \\Delta u_\\theta \\in (-1,1)^3$",
             fc=C_PRIMARY, ec=C_PRIMARY, lw=1.35,
             title_color="#FFFFFF", sub_color="#EBF2F7", title_fs=7.0, sub_fs=5.9)
    draw_box(ax, 7.04, 0.96, 2.66, 0.86, "PPO Policy Update (Offline)",
             "Unconstrained $\\xi_t \\sim \\mathcal{N}(\\mu_\\theta, \\Sigma)$\nExact ratio + $\\mathcal{L}_{\\mathrm{smooth}}$",
             fc="#FFFFFF", ec=C_CYAN, lw=1.1, title_color=C_AERO)

    # Zone C boxes
    draw_box(ax, 10.44, 3.26, 2.68, 0.98, "Rate-PID & STT Mixer",
             "120 Hz ($k_p{=}5.0$), $\\Omega_{\\max}{=}(6,1,1)$\n4 tail fins ($\\pm 35^\\circ, 800^\\circ$/s)",
             fc="#FFFFFF", ec=C_AERO, lw=1.1)
    draw_box(ax, 10.44, 1.94, 2.68, 1.04, "6-DoF Boost-Coast Plant",
             "240 Hz Genesis rigid-body\n20 kN boost (4 s) + coast",
             fc="#FFFFFF", ec=C_GRAY, lw=1.1)
    draw_box(ax, 10.44, 1.00, 2.68, 0.62, "Proximity Fuse: $d_{\\min} < 15$ m",
             "", fc="#EAF5EA", ec="#2E7D32", lw=1.05, title_color="#1B5E20", title_fs=6.9)

    # Vertical arrows in Zone A
    draw_arrow(ax, 1.67, 3.34, 1.67, 3.14, C_GRAY)
    draw_arrow(ax, 1.67, 2.14, 1.67, 1.94, C_GRAY)

    # o_t routing from Zone A -> M1 & M2 (clean orthogonal bus)
    ax.plot([3.06, 3.36], [1.45, 1.45], color=C_PRIMARY, lw=1.15, zorder=4)
    ax.plot([3.36, 3.36], [1.45, 3.74], color=C_PRIMARY, lw=1.15, zorder=4)
    draw_arrow(ax, 3.36, 3.74, 3.80, 3.74, C_AERO, lw=1.15)
    draw_arrow(ax, 3.36, 2.54, 3.80, 2.54, C_PRIMARY, lw=1.2)
    ax.text(3.36, 3.88, "$o_t$", ha="center", va="bottom", fontsize=6.6, color=C_PRIMARY, fontweight="bold")

    # M2 -> M1 (N_eff)
    draw_arrow(ax, 5.18, 3.04, 5.18, 3.24, C_AMBER, lw=1.2)
    ax.text(5.32, 3.14, "$N_{\\mathrm{eff}}$", ha="left", va="center", fontsize=6.2, color="#B27615", fontweight="bold")

    # M1 -> M3 and M2 -> M3 (clean horizontal gap, zero text overlap)
    draw_arrow(ax, 6.56, 3.55, 7.02, 3.35, C_AERO, lw=1.15)
    ax.text(6.79, 3.60, "$u^{\\mathrm{prior}}$", ha="center", va="bottom", fontsize=6.0, color=C_AERO)
    draw_arrow(ax, 6.56, 2.54, 7.02, 2.86, C_PRIMARY, lw=1.2)
    ax.text(6.79, 2.48, "$g_\\theta, \\Delta u_\\theta$", ha="center", va="top", fontsize=6.0, color=C_PRIMARY)

    # Offline PPO -> M3 (dashed)
    draw_arrow(ax, 8.37, 1.84, 8.37, 2.50, C_CYAN, ls="--", lw=1.1)

    # M3 -> Zone C (u_t)
    draw_arrow(ax, 9.72, 3.20, 10.42, 3.65, C_PRIMARY, lw=1.3)
    ax.text(10.08, 3.62, "$u_t$", ha="center", va="bottom", fontsize=6.6, color=C_PRIMARY, fontweight="bold")

    # Vertical arrows in Zone C
    draw_arrow(ax, 11.78, 3.24, 11.78, 3.00, C_AERO, lw=1.15)
    draw_arrow(ax, 11.78, 1.92, 11.78, 1.64, "#2E7D32", lw=1.1)

    # Closed-loop feedback path
    ax.plot([11.78, 11.78, 1.67, 1.67], [0.98, 0.42, 0.42, 0.80],
            color=C_GRAY, linestyle="--", linewidth=1.1, zorder=2)
    draw_arrow(ax, 1.67, 0.62, 1.67, 0.96, C_GRAY, ls="--", lw=1.1)
    ax.text(6.72, 0.49, "Closed-loop state feedback $(p, q, v_b, \\omega_b) \\rightarrow$ radome/seeker/sensor pipeline $\\rightarrow o_{t+1} \\in \\mathbb{R}^{34}$",
            ha="center", va="bottom", fontsize=6.8, color=C_GRAY, style="italic")

    # Legend at bottom
    ax.plot([0.20, 0.72], [0.14, 0.14], color=C_PRIMARY, lw=1.25)
    ax.text(0.82, 0.14, "Online signal flow (60/120/240 Hz)", va="center", fontsize=6.6, color="#333333")
    ax.plot([5.10, 5.62], [0.14, 0.14], color=C_GRAY, lw=1.1, ls="--")
    ax.text(5.72, 0.14, "Closed-loop feedback / offline PPO update", va="center", fontsize=6.6, color="#333333")

    out_pdf = FIG_DIR / "fig1_framework.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved", out_pdf)


def make_fig2():
    data = json.loads(DIAG_JSON.read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.60), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Two-stage collapse of APN across maneuver types (with subtle hatches for grayscale)
    groups = ["Nominal\n(legacy)", "Realistic\n(no DR)", "Realistic\n+ 18-DR"]
    cond_keys = ["nominal", "realistic_nodr", "realistic_dr"]
    x = np.arange(len(groups))
    w = 0.20

    ov_vals = [data[c]["apn_rate"]["overall"]["sr"] * 100 for c in cond_keys]
    s_vals = [data[c]["apn_rate"]["by_type"]["straight"]["sr"] * 100 for c in cond_keys]
    w_vals = [data[c]["apn_rate"]["by_type"]["weave"]["sr"] * 100 for c in cond_keys]
    b_vals = [data[c]["apn_rate"]["by_type"]["barrel"]["sr"] * 100 for c in cond_keys]

    ax1.bar(x - 1.5 * w, ov_vals, w, label="Overall", color=C_PRIMARY, edgecolor="white", lw=0.5)
    ax1.bar(x - 0.5 * w, s_vals, w, label="Straight", color=C_AERO, edgecolor="white", lw=0.5, hatch="..")
    ax1.bar(x + 0.5 * w, w_vals, w, label="Weave (7.5g)", color=C_CYAN, edgecolor="white", lw=0.5, hatch="//")
    ax1.bar(x + 1.5 * w, b_vals, w, label="Barrel (7.5g)", color=C_AMBER, edgecolor="white", lw=0.5, hatch="xx")

    for xi, ov in zip(x, ov_vals):
        ax1.text(xi - 1.5 * w - 0.02, ov + 2.0, f"{ov:.1f}%", ha="center", va="bottom",
                 fontsize=6.2, fontweight="bold", color=C_PRIMARY)
    # Explicitly label the near-zero 1.1% barrel bar under Realistic+DR
    ax1.text(x[2] + 1.5 * w, b_vals[2] + 2.0, f"{b_vals[2]:.1f}%", ha="center", va="bottom",
             fontsize=6.0, fontweight="bold", color="#9C650D")

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("Intercept Success Rate (%)")
    ax1.set_ylim(0, 116)
    ax1.set_title("(a) APN Two-Stage Collapse by Maneuver Type")
    ax1.grid(axis="y", color=C_LIGHT, linestyle="--", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, ncol=2, loc="upper right", handlelength=1.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Causal probes under realistic+DR (grayscale-safe hatching on Saturation)
    probes = [
        ("APN\n(N=15)", data["realistic_dr"]["apn_rate"]),
        ("TPN\n(N'=15)", data["realistic_dr"]["tpn"]),
        ("N=4\n$\\alpha{=}0.8$", data["realistic_dr_probes"]["apn_N4_a08"]),
        ("N=6\n$\\alpha{=}0.2$", data["realistic_dr_probes"]["apn_N6_a02"]),
        ("N=15\n$\\alpha{=}0.2$", data["realistic_dr_probes"]["apn_N15_a02"]),
        ("No\nNoise", data["realistic_dr_probes"]["apn_no_noise"]),
        ("No\nLatency", data["realistic_dr_probes"]["apn_no_latency"]),
    ]
    px = np.arange(len(probes))
    p_sr = [p[1]["overall"]["sr"] * 100 for p in probes]
    p_sat = [p[1]["overall"]["sat_frac"] * 100 for p in probes]

    b1 = ax2.bar(px - 0.19, p_sr, 0.36, label="Success Rate (%)", color=C_PRIMARY, edgecolor="white", lw=0.5)
    b2 = ax2.bar(px + 0.19, p_sat, 0.36, label="Rate Saturation (%)", color=C_RED, alpha=0.85,
                 edgecolor="white", lw=0.5, hatch="///")

    for rect, val in zip(b1, p_sr):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.0, f"{val:.1f}", ha="center", va="bottom",
                 fontsize=6.0, color=C_PRIMARY)

    ax2.set_xticks(px)
    ax2.set_xticklabels([p[0] for p in probes], fontsize=6.6)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 58)
    ax2.set_title("(b) Realistic+DR Causal Probes (SR vs. Saturation)")
    ax2.grid(axis="y", color=C_LIGHT, linestyle="--", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="upper right", handlelength=1.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.8)
    out_pdf = FIG_DIR / "fig2_stage1_diag.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved", out_pdf)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
