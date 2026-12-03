"""Classic IEEE TAES Engineering Line-Art Figures (1:1 Printed Width, Unified TAES Style).

Style: Strictly unified IEEE TAES style from experiments/analysis/taes_style.py:
  - Times New Roman + STIX math, 1:1 DOUBLE_COL_W (7.10 in)
  - Mandatory AerospaceRL TAES palette, body-matched fonts (8.0-10.0 pt)
  - Pure symbolic labels in Figs. 1-2 (concrete numerical values live in Section IV)
"""

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Polygon, Circle, Wedge, Arc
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

FIG_DIR = ROOT / "manuscript" / "images" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DIAG_JSON = ROOT / "experiments" / "results" / "EXP-000-DIAG" / "classical_diag_seed7.json"

K_BLK = COLORS["text"]
K_CHR = COLORS["classical"]
K_NAVY = COLORS["proposed"]
K_TEAL = COLORS["secondary"]
K_SLATE = COLORS["classical"]
K_CRIM = COLORS["constraint"]
K_TARG = COLORS["target"]
K_GRID = COLORS["grid"]
K_FILL_L = COLORS["panel_bg"]
K_FILL_B = COLORS["panel_bg"]
K_FILL_R = COLORS["panel_bg"]


def arrow(ax, x1, y1, x2, y2, color=K_BLK, lw=1.0, ls="-", hl=0.22, hw=0.12, zorder=5):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=f"-|>,head_length={hl},head_width={hw}",
            color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0,
        ),
        zorder=zorder,
    )


def double_arrow(ax, x1, y1, x2, y2, color=K_CHR, lw=0.8, zorder=4):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="<->,head_length=0.20,head_width=0.10",
            color=color, lw=lw, shrinkA=0, shrinkB=0,
        ),
        zorder=zorder,
    )


def draw_cg_symbol(ax, cx, cy, r=0.16, zorder=8):
    """Standard aerospace engineering CG quadrant symbol."""
    ax.add_patch(Circle((cx, cy), r, facecolor=COLORS["bg"], edgecolor=K_BLK, lw=0.85, zorder=zorder))
    ax.add_patch(Wedge((cx, cy), r, 0, 90, facecolor=K_BLK, edgecolor="none", zorder=zorder + 1))
    ax.add_patch(Wedge((cx, cy), r, 180, 270, facecolor=K_BLK, edgecolor="none", zorder=zorder + 1))


# =============================================================================
# FIG 1: IEEE TAES Orthographic 3-D Engagement Geometry & 6-DoF CAD Blueprint
# =============================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL_W, 2.75), gridspec_kw={"width_ratios": [1.0, 1.12]}
    )

    # -------------------------------------------------------------------------
    # Panel (a): Classic Isometric 3-D Engagement Geometry (Wide Separation)
    # -------------------------------------------------------------------------
    ax1.set_xlim(0.0, 10.2)
    ax1.set_ylim(-0.1, 7.8)
    ax1.axis("off")

    # Inertial ENU frame O_I - X_I Y_I Z_I (X_I front-left, Y_I right, Z_I up)
    ox, oy = 3.15, 2.25
    gx_dir = np.array([-0.86, -0.50])   # X_I pointing front-left
    gy_dir = np.array([0.98, -0.18])    # Y_I pointing right
    arrow(ax1, ox, oy, ox + 2.85 * gx_dir[0], oy + 2.85 * gx_dir[1], color=K_BLK, lw=1.0)
    arrow(ax1, ox, oy, ox + 5.65 * gy_dir[0], oy + 5.65 * gy_dir[1], color=K_BLK, lw=1.0)
    arrow(ax1, ox, oy, ox, oy + 4.95, color=K_BLK, lw=1.0)
    ax1.text(ox + 0.14, oy + 0.14, "$O_I$", fontsize=8.5, ha="left", va="bottom", color=K_BLK)
    ax1.text(ox + 3.05 * gx_dir[0], oy + 3.05 * gx_dir[1], "$X_I$", fontsize=8.5, ha="right", va="top", color=K_BLK)
    ax1.text(ox + 5.80 * gy_dir[0], oy + 5.80 * gy_dir[1], "$Y_I$", fontsize=8.5, ha="left", va="center", color=K_BLK)
    ax1.text(ox, oy + 5.08, "$Z_I$", fontsize=8.5, ha="center", va="bottom", color=K_BLK)

    # Missile position M (front-left) and ground projection M'
    mx, my = 2.05, 4.20
    mpx, mpy = 2.05, 1.45
    # Target position T (back-right-upper) and ground projection T'
    tx, ty = 8.15, 5.95
    tpx, tpy = 8.15, 2.45

    # Vertical drop lines to X_I-Y_I plane
    ax1.plot([mx, mpx], [my, mpy], color=K_SLATE, lw=0.8, ls=":")
    ax1.plot([tx, tpx], [ty, tpy], color=K_SLATE, lw=0.8, ls=":")
    ax1.plot([mpx, tpx], [mpy, tpy], color=K_SLATE, lw=0.9, ls="--")
    ax1.scatter([mpx, tpx], [mpy, tpy], s=12, color=K_SLATE, zorder=4)
    ax1.text(mpx + 0.16, mpy - 0.36, "$M'$", fontsize=8.0, color=K_SLATE, ha="left")
    ax1.text(tpx + 0.15, tpy - 0.15, "$T'$", fontsize=8.0, color=K_SLATE, ha="left")

    # Horizontal reference line from M parallel to M'T' for LOS elevation theta_L
    h_dx = tpx - mpx
    h_dy = tpy - mpy
    h_len = math.hypot(h_dx, h_dy)
    ux_h, uy_h = h_dx / h_len, h_dy / h_len
    ax1.plot([mx, mx + 3.1 * ux_h], [my, my + 3.1 * uy_h], color=K_SLATE, lw=0.8, ls="-.")

    # Position vectors p and p_T
    arrow(ax1, ox, oy, mx + 0.08, my - 0.10, color=K_CHR, lw=0.85, ls="--", hl=0.18, hw=0.09)
    arrow(ax1, ox, oy, tx - 0.12, ty - 0.10, color=K_CHR, lw=0.85, ls="--", hl=0.18, hw=0.09)
    ax1.text(2.12, 3.02, "$p$", fontsize=8.5, color=K_CHR)
    ax1.text(5.75, 3.72, "$p_T$", fontsize=8.5, color=K_CHR)

    # Boost-coast curved trajectory passing through M
    t_b = np.linspace(0.0, 1.0, 35)
    bx = 0.70 + 1.35 * t_b
    by = 2.95 + 1.25 * (t_b ** 0.85)
    ax1.plot(bx, by, color=K_NAVY, lw=1.6, ls="-", zorder=4)
    t_c = np.linspace(0.0, 1.0, 45)
    cx = mx + 4.45 * t_c
    cy = my + 1.55 * t_c + 0.42 * np.sin(np.pi * t_c)
    ax1.plot(cx, cy, color=K_NAVY, lw=1.15, ls="-.", zorder=4)
    ax1.text(0.45, 2.75, "Boost", fontsize=8.0, color=K_NAVY)
    ax1.text(4.70, 5.70, "Coast", fontsize=8.0, color=K_NAVY)

    # Missile point M & velocity vector v
    ax1.scatter([mx], [my], s=30, color=K_NAVY, edgecolor=K_BLK, lw=0.65, zorder=7)
    ax1.text(mx - 0.34, my + 0.24, "$M$", fontsize=9.0, fontweight="bold", color=K_NAVY)
    arrow(ax1, mx, my, mx + 1.65, my + 0.92, color=K_NAVY, lw=1.35, hl=0.24, hw=0.12)
    ax1.text(mx + 1.58, my + 1.08, "$v$", fontsize=8.8, color=K_NAVY, fontweight="bold")

    # Line-of-sight vector r = p_T - p
    arrow(ax1, mx, my, tx - 0.14, ty - 0.06, color=K_BLK, lw=1.25, hl=0.24, hw=0.12, zorder=6)
    ax1.text(5.45, 5.02, "$r = p_T - p$", fontsize=8.5, rotation=16, ha="center", va="top", color=K_BLK)

    # LOS elevation angle arc theta_L
    ang_h = math.degrees(math.atan2(uy_h, ux_h))
    ang_r = math.degrees(math.atan2(ty - my, tx - mx))
    ax1.add_patch(Arc((mx, my), 2.7, 2.7, angle=0, theta1=ang_h, theta2=ang_r, color=K_CRIM, lw=0.95))
    ax1.text(mx + 1.55, my + 0.22, "$\\theta_L$", fontsize=8.5, color=K_CRIM)

    # Azimuth angle psi_L on ground plane
    ax1.plot([mpx, mpx + 2.15 * gy_dir[0]], [mpy, mpy + 2.15 * gy_dir[1]], color=K_SLATE, lw=0.8, ls=":")
    ang_y = math.degrees(math.atan2(gy_dir[1], gy_dir[0]))
    ax1.add_patch(Arc((mpx, mpy), 2.1, 2.1, angle=0, theta1=ang_y, theta2=ang_h, color=K_CHR, lw=0.9))
    ax1.text(mpx + 1.28, mpy - 0.04, "$\\psi_L$", fontsize=8.2, color=K_CHR)

    # Target point T, proximity sphere R_kill, velocity v_T, lateral accel a_T
    ax1.add_patch(Circle((tx, ty), 0.45, facecolor="none", edgecolor=K_TARG, lw=1.0, ls="--", zorder=5))
    ax1.scatter([tx], [ty], marker="^", s=36, color=K_BLK, zorder=7)
    ax1.text(tx - 0.15, ty + 0.58, "$T$", fontsize=9.0, fontweight="bold", color=K_BLK, ha="center")
    ax1.text(tx + 0.52, ty - 0.48, "$R_{\\mathrm{kill}}$", fontsize=8.2, color=K_TARG)

    arrow(ax1, tx, ty, tx + 1.35, ty + 0.42, color=K_BLK, lw=1.2, hl=0.22, hw=0.11)
    ax1.text(tx + 1.42, ty + 0.44, "$v_T$", fontsize=8.5, color=K_BLK)
    arrow(ax1, tx, ty, tx - 0.35, ty + 1.18, color=K_CRIM, lw=1.1, hl=0.22, hw=0.11)
    ax1.text(tx - 0.46, ty + 1.18, "$a_T$", fontsize=8.5, color=K_CRIM, ha="right")

    # Compact legend box of maneuver classes
    ax1.text(
        0.15, 7.55,
        "Target classes:\n(0) Straight\n(1) Weave ($a_T, \\omega_w$)\n(2) Barrel ($a_T, R_b$)",
        fontsize=8.0, color=K_BLK, va="top",
        bbox=dict(boxstyle="square,pad=0.28", facecolor=K_FILL_L, edgecolor=K_GRID, lw=0.75),
    )

    ax1.text(5.1, 0.0, "(a) 3-D Inertial Engagement Geometry ($\\mathcal{F}_I$)",
             ha="center", va="bottom", fontsize=9.5, color=K_BLK)

    # -------------------------------------------------------------------------
    # Panel (b): 14:1 Slender-Body CAD Engineering Blueprint & Radome Geometry
    # -------------------------------------------------------------------------
    ax2.set_xlim(-0.3, 11.7)
    ax2.set_ylim(-0.3, 7.8)
    ax2.axis("off")

    # Missile pitched cleanly at theta = 15 deg
    th = math.radians(15.0)
    ct, st = math.cos(th), math.sin(th)
    R2 = np.array([[ct, -st], [st, ct]])
    cg = np.array([4.35, 3.45])

    def to_w(pts):
        return (R2 @ np.asarray(pts).T).T + cg

    r_b = 0.24
    x_tail, x_sh, x_tip = -2.75, 1.45, 2.75
    fus_top = np.array([[x_tail, r_b], [x_sh, r_b]])
    fus_bot = np.array([[x_sh, -r_b], [x_tail, -r_b]])
    t_og = np.linspace(0.0, 1.0, 28)
    og_x = x_sh + (x_tip - x_sh) * t_og
    og_y = r_b * (1.0 - t_og ** 1.65)
    og_top = np.column_stack([og_x, og_y])
    og_bot = np.column_stack([og_x[::-1], -og_y[::-1]])

    body_poly = to_w(np.vstack([fus_top, fus_bot]))
    ax2.add_patch(Polygon(body_poly, closed=True, facecolor=COLORS["bg"], edgecolor=K_BLK, lw=1.05, zorder=4))

    rad_poly = to_w(np.vstack([og_top, og_bot]))
    ax2.add_patch(Polygon(rad_poly, closed=True, facecolor=K_FILL_R, edgecolor=K_CRIM, lw=1.05, hatch="///", zorder=5))
    rad_sep = to_w([[x_sh, -r_b], [x_sh, r_b]])
    ax2.plot(rad_sep[:, 0], rad_sep[:, 1], color=K_BLK, lw=0.9, zorder=6)

    fin_top = to_w([[-2.72, r_b], [-2.55, r_b + 0.68], [-2.08, r_b + 0.68], [-1.72, r_b]])
    fin_bot = to_w([[-2.72, -r_b], [-2.55, -r_b - 0.68], [-2.08, -r_b - 0.68], [-1.72, -r_b]])
    ax2.add_patch(Polygon(fin_top, closed=True, facecolor=K_FILL_L, edgecolor=K_BLK, lw=0.9, zorder=3))
    ax2.add_patch(Polygon(fin_bot, closed=True, facecolor=K_FILL_L, edgecolor=K_BLK, lw=0.9, zorder=3))
    fin_mid = to_w([[-2.68, 0.0], [-1.76, 0.0]])
    ax2.plot(fin_mid[:, 0], fin_mid[:, 1], color=K_BLK, lw=2.0, zorder=6)

    noz = to_w([[-2.92, 0.16], [-2.75, 0.21], [-2.75, -0.21], [-2.92, -0.16]])
    ax2.add_patch(Polygon(noz, closed=True, facecolor=K_FILL_L, edgecolor=K_BLK, lw=0.85, zorder=4))
    th_p1 = to_w([[-2.95, 0.0]])[0]
    th_p2 = to_w([[-3.95, 0.0]])[0]
    arrow(ax2, th_p2[0], th_p2[1], th_p1[0], th_p1[1], color=K_CHR, lw=1.15, hl=0.22, hw=0.11, zorder=5)
    ax2.text(th_p2[0] + 0.12, th_p2[1] - 0.48, "$F_{\\mathrm{thrust}}(t)$", fontsize=8.2, color=K_CHR, ha="center")

    # Body centerline & axes x_b, z_b
    cl = to_w([[-3.10, 0.0], [4.50, 0.0]])
    ax2.plot(cl[:, 0], cl[:, 1], color=K_SLATE, lw=0.75, ls="-.", zorder=2)
    ax_x = to_w([[0.0, 0.0], [4.65, 0.0]])
    ax_z = to_w([[0.0, 0.0], [0.0, 2.35]])
    arrow(ax2, ax_x[0, 0], ax_x[0, 1], ax_x[1, 0], ax_x[1, 1], color=K_BLK, lw=1.0)
    arrow(ax2, ax_z[0, 0], ax_z[0, 1], ax_z[1, 0], ax_z[1, 1], color=K_BLK, lw=1.0)
    ax2.text(ax_x[1, 0] + 0.14, ax_x[1, 1] - 0.05, "$x_b$", fontsize=8.8, fontweight="bold", color=K_BLK)
    ax2.text(ax_z[1, 0] - 0.05, ax_z[1, 1] + 0.16, "$z_b$", fontsize=8.8, fontweight="bold", ha="center", color=K_BLK)

    # Standard CG symbol
    draw_cg_symbol(ax2, cg[0], cg[1], r=0.15, zorder=9)
    ax2.text(cg[0] + 0.24, cg[1] - 0.58, "CG", fontsize=8.2, fontweight="bold", color=K_BLK)

    # Center of pressure CP & normal force F_lat,body
    cp = to_w([[-0.92, 0.0]])[0]
    ax2.scatter([cp[0]], [cp[1]], marker="s", s=24, color=K_NAVY, zorder=8)
    f_tip = to_w([[-0.92, 1.85]])[0]
    arrow(ax2, cp[0], cp[1], f_tip[0], f_tip[1], color=K_NAVY, lw=1.25, hl=0.22, hw=0.11, zorder=7)
    ax2.text(f_tip[0] - 0.12, f_tip[1] + 0.15, "$F_{\\mathrm{lat,body}}$", fontsize=8.5, color=K_NAVY, ha="center")

    # Engineering dimension lines for x_cp and x_fin
    d1_a, d1_b = to_w([[-0.92, -1.05]])[0], to_w([[0.0, -1.05]])[0]
    d2_a, d2_b = to_w([[-2.25, -1.62]])[0], to_w([[0.0, -1.62]])[0]
    for xloc, yend in [(-0.92, -1.12), (-2.25, -1.70), (0.0, -1.70)]:
        ext = to_w([[xloc, -r_b - 0.05], [xloc, yend]])
        ax2.plot(ext[:, 0], ext[:, 1], color=K_SLATE, lw=0.65, ls=":")
    double_arrow(ax2, d1_a[0], d1_a[1], d1_b[0], d1_b[1])
    ax2.text(0.5 * (d1_a[0] + d1_b[0]) + 0.12, 0.5 * (d1_a[1] + d1_b[1]) - 0.30, "$x_{\\mathrm{cp}}$", fontsize=8.2, color=K_CHR, ha="center")
    double_arrow(ax2, d2_a[0], d2_a[1], d2_b[0], d2_b[1])
    ax2.text(0.5 * (d2_a[0] + d2_b[0]) + 0.15, 0.5 * (d2_a[1] + d2_b[1]) - 0.32, "$x_{\\mathrm{fin}}$", fontsize=8.2, color=K_CHR, ha="center")

    # Fin callout
    fin_lbl = to_w([[-2.25, 1.58]])[0]
    ax2.text(fin_lbl[0] - 0.35, fin_lbl[1] + 0.12, "Tail fins ($\\delta$)", fontsize=8.2, color=K_BLK, ha="center")

    # Radome callout
    rad_pt = to_w([[2.05, -0.18]])[0]
    rad_txt = to_w([[2.15, -1.30]])[0]
    ax2.plot([rad_pt[0], rad_txt[0]], [rad_pt[1], rad_txt[1] + 0.24], color=K_CRIM, lw=0.75)
    ax2.text(rad_txt[0], rad_txt[1] - 0.10, "Radome ($\\kappa_r$)", fontsize=8.2, color=K_CRIM, ha="center")

    # Velocity vector v_b at AoA alpha below nose axis
    alpha_deg = 17.0
    v_ang = th - math.radians(alpha_deg)
    v_tip = cg + 2.85 * np.array([math.cos(v_ang), math.sin(v_ang)])
    arrow(ax2, cg[0], cg[1], v_tip[0], v_tip[1], color=K_NAVY, lw=1.3, hl=0.22, hw=0.11, zorder=7)
    ax2.text(v_tip[0] + 0.12, v_tip[1] - 0.08, "$v_b$", fontsize=8.8, color=K_NAVY, fontweight="bold")
    ax2.add_patch(Arc((cg[0], cg[1]), 2.6, 2.6, angle=0,
                      theta1=math.degrees(v_ang), theta2=math.degrees(th), color=K_NAVY, lw=0.95))
    ax2.text(cg[0] + 1.88, cg[1] + 0.06, "$\\alpha$", fontsize=8.5, color=K_NAVY)

    # Seeker FOV cone (+/- theta_FOV) from nose tip
    nose = to_w([[x_tip, 0.0]])[0]
    for sgn in (+1, -1):
        fa = th + sgn * math.radians(48.0)
        p_fov = nose + 2.75 * np.array([math.cos(fa), math.sin(fa)])
        ax2.plot([nose[0], p_fov[0]], [nose[1], p_fov[1]], color=K_SLATE, lw=0.85, ls=":")
    ax2.text(nose[0] + 1.75, nose[1] - 1.85, "FOV $\\pm\\theta_{\\mathrm{FOV}}$", fontsize=8.0, color=K_SLATE, ha="center")

    # True LOS vs Refracted Apparent LOS
    los_true = th + math.radians(38.0)
    los_app = th + math.radians(22.0)
    pt_true = nose + 2.75 * np.array([math.cos(los_true), math.sin(los_true)])
    pt_app = nose + 2.75 * np.array([math.cos(los_app), math.sin(los_app)])
    arrow(ax2, nose[0], nose[1], pt_true[0], pt_true[1], color=K_BLK, lw=1.2, hl=0.22, hw=0.11, zorder=7)
    arrow(ax2, nose[0], nose[1], pt_app[0], pt_app[1], color=K_CRIM, lw=1.15, ls="--", hl=0.22, hw=0.11, zorder=7)
    ax2.text(pt_true[0] - 0.25, pt_true[1] + 0.20, "True LOS ($r_b, \\lambda_b$)", fontsize=8.2, ha="center", color=K_BLK)
    ax2.text(pt_app[0] + 0.10, pt_app[1] - 0.14, "Apparent LOS\n($\\tilde{r}_b, \\tilde{\\lambda}_b$)",
             fontsize=8.0, ha="left", va="top", color=K_CRIM)
    ax2.add_patch(Arc((nose[0], nose[1]), 2.1, 2.1, angle=0,
                      theta1=math.degrees(los_app), theta2=math.degrees(los_true), color=K_CRIM, lw=1.0))
    ax2.text(nose[0] + 1.55, nose[1] + 1.78, "$\\Delta\\lambda_r{=}{-}\\kappa_r\\alpha$", fontsize=8.0, color=K_CRIM, ha="left")

    ax2.text(5.4, -0.18, "(b) Slender-Body Airframe, Tail Fins & Radome Refraction",
             ha="center", va="bottom", fontsize=9.5, color=K_BLK)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02, wspace=0.03)
    out = FIG_DIR / "fig1_engagement_geometry.pdf"
    save_fig(fig, out)
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIG 2: Intuitive IEEE TAES Control Block Diagram (ARG + Mini Graphics)
# =============================================================================
def box(ax, x, y, w, h, title="", body="", fc=COLORS["bg"], ec=K_BLK, lw=0.95, title_color=K_BLK, zorder=4):
    rect = patches.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw, zorder=zorder)
    ax.add_patch(rect)
    if title and body:
        ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=8.5, fontweight="bold", color=title_color, zorder=zorder + 1)
        ax.text(x + w / 2, y + h / 2 - 0.20, body, ha="center", va="center", fontsize=8.0, color=K_CHR, linespacing=1.18, zorder=zorder + 1)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color=title_color, zorder=zorder + 1)


def make_fig2():
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 2.70))
    ax.set_xlim(0.0, 14.40)
    ax.set_ylim(0.0, 6.40)
    ax.axis("off")

    # Outer dashed system boundaries
    ax.add_patch(patches.Rectangle((0.18, 0.85), 7.72, 5.38, facecolor="none", edgecolor=K_NAVY, lw=1.0, ls="--", zorder=1))
    ax.text(0.32, 6.08, "ARG Integrated Guidance–Control Policy Wrapper (Outer Loop)", fontsize=9.0, fontweight="bold", color=K_NAVY, va="top")

    ax.add_patch(patches.Rectangle((8.18, 0.85), 6.04, 5.38, facecolor="none", edgecolor=K_CHR, lw=1.0, ls="--", zorder=1))
    ax.text(8.32, 6.08, "6-DoF Interceptor Plant, Seeker & Parametric DR", fontsize=9.0, fontweight="bold", color=K_CHR, va="top")

    # --- M1: Stability-Conditioned Kalman-Lead Physical Prior (top-left) ---
    box(ax, 0.90, 3.80, 3.38, 1.88, fc=K_FILL_B, ec=K_NAVY, lw=1.05)
    ax.text(2.59, 5.56, "M1: Kalman-Lead Prior", ha="center", va="top", fontsize=8.5, fontweight="bold", color=K_NAVY, zorder=5)
    ax.add_patch(patches.Rectangle((1.02, 4.44), 1.46, 0.72, facecolor=COLORS["bg"], edgecolor=K_NAVY, lw=0.75, zorder=5))
    ax.text(1.75, 4.80, "$\\alpha$–$\\beta$ LOS Obs.\n$(\\hat{\\lambda}_b, \\hat{\\dot{\\lambda}}_b)$", ha="center", va="center", fontsize=8.0, color=K_BLK, zorder=6)
    arrow(ax, 2.48, 4.80, 2.68, 4.80, color=K_NAVY, lw=0.8, hl=0.14, hw=0.08, zorder=6)
    ax.add_patch(patches.Rectangle((2.68, 4.44), 1.48, 0.72, facecolor=COLORS["bg"], edgecolor=K_NAVY, lw=0.75, zorder=5))
    ax.text(3.42, 4.80, "Lead $+ 1g_\\perp$\n$N_{\\mathrm{eff}}\\cdot V_c$", ha="center", va="center", fontsize=8.0, color=K_BLK, zorder=6)
    ax.text(2.59, 4.08, "Lock guard $L_t \\in \\{0,1\\}$", ha="center", va="center", fontsize=8.0, color=K_CHR, zorder=5)

    # --- M2: Causal H-Step Temporal Encoder + Mini Neural Network Graphic (bottom-left) ---
    box(ax, 0.90, 1.12, 3.38, 2.08, fc=K_FILL_B, ec=K_NAVY, lw=1.05)
    ax.text(2.59, 3.08, "M2: Causal History & Policy $\\pi_\\theta$", ha="center", va="top", fontsize=8.3, fontweight="bold", color=K_NAVY, zorder=5)
    for k in range(4):
        bx = 1.14 + k * 0.26
        fc_k = K_GRID if k == 3 else COLORS["bg"]
        ax.add_patch(patches.Rectangle((bx, 1.82), 0.23, 0.85, facecolor=fc_k, edgecolor=K_NAVY, lw=0.7, zorder=5))
    ax.text(1.66, 1.46, "Ring buf $h_t$\n$\\psi(h_t)$", ha="center", va="center", fontsize=8.0, color=K_CHR, zorder=6)
    arrow(ax, 2.20, 2.24, 2.48, 2.24, color=K_NAVY, lw=0.8, hl=0.14, hw=0.08, zorder=6)
    lx = [2.62, 3.20, 3.78]
    ly_sets = [[1.84, 2.11, 2.38, 2.65], [1.93, 2.24, 2.55], [1.89, 2.24, 2.59]]
    for i in range(2):
        for y1 in ly_sets[i]:
            for y2 in ly_sets[i + 1]:
                ax.plot([lx[i], lx[i + 1]], [y1, y2], color=K_SLATE, lw=0.45, zorder=5)
    for xs, ys in zip(lx, ly_sets):
        ax.scatter([xs] * len(ys), ys, s=15, facecolor=COLORS["bg"], edgecolor=K_NAVY, lw=0.8, zorder=6)
    ax.text(3.22, 1.40, "Gaussian MLP $\\pi_\\theta$", ha="center", va="center", fontsize=8.0, color=K_NAVY, zorder=6)

    # --- M3: Adaptive Fusion (Multiply -> Sum -> Saturation) ---
    mx, my = 5.20, 4.74
    ax.add_patch(Circle((mx, my), 0.25, facecolor=COLORS["bg"], edgecolor=K_BLK, lw=1.0, zorder=5))
    ax.text(mx, my, "$\\times$", ha="center", va="center", fontsize=9.5, color=K_BLK, zorder=6)

    sx, sy = 6.00, 3.55
    ax.add_patch(Circle((sx, sy), 0.26, facecolor=COLORS["bg"], edgecolor=K_BLK, lw=1.0, zorder=5))
    ax.text(sx, sy, "$\\Sigma$", ha="center", va="center", fontsize=9.5, color=K_BLK, zorder=6)
    ax.text(sx - 0.36, sy + 0.28, "$+$", fontsize=8.2, color=K_BLK)
    ax.text(sx - 0.36, sy - 0.40, "$+$", fontsize=8.2, color=K_BLK)

    sat_x, sat_y, sat_w, sat_h = 6.66, 3.07, 0.96, 0.96
    ax.add_patch(patches.Rectangle((sat_x, sat_y), sat_w, sat_h, facecolor=COLORS["bg"], edgecolor=K_BLK, lw=1.0, zorder=4))
    cx_s, cy_s = sat_x + sat_w / 2, sat_y + sat_h / 2
    ax.plot([sat_x + 0.10, sat_x + sat_w - 0.10], [cy_s, cy_s], color=K_GRID, lw=0.65, zorder=5)
    ax.plot([cx_s, cx_s], [sat_y + 0.10, sat_y + sat_h - 0.10], color=K_GRID, lw=0.65, zorder=5)
    ax.plot([sat_x + 0.14, cx_s - 0.17, cx_s + 0.17, sat_x + sat_w - 0.14],
            [sat_y + 0.22, sat_y + 0.22, sat_y + sat_h - 0.22, sat_y + sat_h - 0.22],
            color=K_BLK, lw=1.2, zorder=6)
    ax.text(cx_s, sat_y - 0.18, "$\\mathrm{clip}(\\cdot,{-}1,1)$", ha="center", va="top", fontsize=8.0, color=K_BLK)

    # --- Plant Side (Right) ---
    box(ax, 8.42, 3.80, 2.20, 1.62,
        title="Inner Autopilot",
        body="Rate-PID ($k_p$)\nSTT Fin Mixer",
        fc=COLORS["bg"], ec=K_BLK, lw=1.0)

    box(ax, 11.20, 3.80, 2.82, 1.62, fc=COLORS["bg"], ec=K_BLK, lw=1.0)
    ax.text(12.61, 5.29, "6-DoF Boost–Coast Plant", ha="center", va="top", fontsize=8.4, fontweight="bold", color=K_BLK, zorder=5)
    mx0, my0 = 11.52, 4.58
    m_pts = np.array([
        [mx0, my0 + 0.10], [mx0 + 1.58, my0 + 0.10], [mx0 + 2.08, my0],
        [mx0 + 1.58, my0 - 0.10], [mx0, my0 - 0.10],
    ])
    ax.add_patch(Polygon(m_pts, closed=True, facecolor=K_FILL_L, edgecolor=K_BLK, lw=0.8, zorder=5))
    ax.add_patch(Polygon([[mx0 + 0.04, my0 + 0.10], [mx0 + 0.14, my0 + 0.28], [mx0 + 0.36, my0 + 0.28], [mx0 + 0.45, my0 + 0.10]],
                         closed=True, facecolor=K_FILL_L, edgecolor=K_BLK, lw=0.75, zorder=5))
    ax.add_patch(Polygon([[mx0 + 0.04, my0 - 0.10], [mx0 + 0.14, my0 - 0.28], [mx0 + 0.36, my0 - 0.28], [mx0 + 0.45, my0 - 0.10]],
                         closed=True, facecolor=K_FILL_L, edgecolor=K_BLK, lw=0.75, zorder=5))
    ax.text(12.61, 3.92, "Rigid-Body + Aero + DR", ha="center", va="bottom", fontsize=8.0, color=K_CHR, zorder=5)

    # Radome & FOV Seeker block
    box(ax, 11.20, 1.20, 2.82, 1.68, fc=K_FILL_R, ec=K_CRIM, lw=1.0)
    ax.text(12.61, 2.76, "Radome & FOV Seeker", ha="center", va="top", fontsize=8.4, fontweight="bold", color=K_CRIM, zorder=5)
    nx0, ny0 = 11.55, 1.98
    ax.plot([nx0, nx0 + 0.45, nx0], [ny0 + 0.22, ny0, ny0 - 0.22], color=K_CRIM, lw=0.95, zorder=5)
    arrow(ax, nx0 + 0.45, ny0, nx0 + 1.15, ny0 + 0.36, color=K_BLK, lw=0.85, hl=0.14, hw=0.08, zorder=5)
    arrow(ax, nx0 + 0.45, ny0, nx0 + 1.15, ny0 + 0.12, color=K_CRIM, lw=0.85, ls="--", hl=0.14, hw=0.08, zorder=5)
    ax.text(13.34, 2.08, "$\\kappa_r\\alpha$\n$\\theta_{\\mathrm{FOV}}$", ha="center", va="center", fontsize=8.0, color=K_CRIM, zorder=5)
    ax.text(12.61, 1.32, "Aberration & Lock-Loss", ha="center", va="bottom", fontsize=8.0, color=K_CRIM, zorder=5)

    # Seeker Lag & Noise/Delay block
    box(ax, 8.42, 1.20, 2.20, 1.68,
        title="Seeker Lag & Delay",
        body="$\\frac{1}{\\tau_s s + 1}$ + Noise\nDelay $z^{-d_L}$",
        fc=K_FILL_R, ec=K_CRIM, lw=1.0, title_color=K_CRIM)

    # --- Signal Routing Arrows ---
    ax.plot([0.52, 0.52], [0.42, 4.74], color=K_BLK, lw=1.05)
    arrow(ax, 0.52, 4.74, 0.90, 4.74)
    arrow(ax, 0.52, 2.16, 0.90, 2.16)
    ax.text(0.42, 3.45, "$o_t$", rotation=90, ha="right", va="center", fontsize=8.8, fontweight="bold", color=K_BLK)

    # M2 -> M1 (N_eff)
    arrow(ax, 2.59, 3.20, 2.59, 3.80, color=K_NAVY, lw=1.0)
    ax.text(2.72, 3.50, "$N_{\\mathrm{eff}}(h_t)$", ha="left", va="center", fontsize=8.2, color=K_NAVY)

    # M1 -> Multiplier (u_prior)
    arrow(ax, 4.28, 4.74, mx - 0.25, my)
    ax.text(4.60, 4.88, "$u_t^{\\mathrm{prior}}$", ha="center", va="bottom", fontsize=8.5, color=K_BLK)

    # M2 -> Multiplier (g_theta)
    ax.plot([4.28, mx], [2.56, 2.56], color=K_NAVY, lw=1.0)
    arrow(ax, mx, 2.56, mx, my - 0.25, color=K_NAVY, lw=1.0)
    ax.text(5.10, 3.55, "$g_\\theta(h_t)$", ha="right", va="center", fontsize=8.2, color=K_NAVY)

    # M2 -> Summer (Delta u_theta)
    ax.plot([4.28, sx], [1.80, 1.80], color=K_NAVY, lw=1.0)
    arrow(ax, sx, 1.80, sx, sy - 0.26, color=K_NAVY, lw=1.0)
    ax.text(5.15, 1.90, "$\\Delta u_\\theta(h_t)$", ha="center", va="bottom", fontsize=8.2, color=K_NAVY)

    # Multiplier -> Summer -> Saturation -> Inner Autopilot
    ax.plot([mx + 0.25, sx], [my, my], color=K_BLK, lw=1.0)
    arrow(ax, sx, my, sx, sy + 0.26)
    arrow(ax, sx + 0.26, sy, sat_x, sy)
    ax.plot([sat_x + sat_w, 8.04, 8.04], [sy, sy, 4.60], color=K_BLK, lw=1.1)
    arrow(ax, 8.04, 4.60, 8.42, 4.60, lw=1.1)
    ax.text(8.04, 4.82, "$u_t$", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=K_BLK)

    # Plant internal loop
    arrow(ax, 10.62, 4.60, 11.20, 4.60)
    ax.text(10.91, 4.74, "$\\delta$", ha="center", va="bottom", fontsize=8.5, color=K_BLK)
    arrow(ax, 12.61, 3.80, 12.61, 2.88)
    ax.text(12.74, 3.34, "$x_t, \\alpha, \\beta$", ha="left", va="center", fontsize=8.2, color=K_BLK)
    arrow(ax, 11.20, 2.04, 10.62, 2.04, color=K_CRIM, lw=1.0)

    # Return feedback path
    ax.plot([8.42, 8.04, 8.04, 0.52], [2.04, 2.04, 0.42, 0.42], color=K_BLK, lw=1.05)
    ax.text(4.50, 0.50, "Delayed, noisy sensor observation feedback $o_{t+1}$", ha="center", va="bottom", fontsize=8.5, style="italic", color=K_CHR)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    out = FIG_DIR / "fig2_scapr_block_diagram.pdf"
    save_fig(fig, out)
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIG 3: Verified Stage-1 Classical Failure-Mode Diagnostics
# =============================================================================
def make_fig3():
    data = json.loads(DIAG_JSON.read_text())
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL_W, 2.25), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Panel (a): Two-stage collapse of apn_rate
    regimes = ["Nominal\n(legacy)", "Realistic\n(no DR)", "Realistic\n+ 18-DR"]
    r_keys = ["nominal", "realistic_nodr", "realistic_dr"]
    x = np.arange(len(regimes))
    w = 0.21

    vals_ov = [data[k]["apn_rate"]["overall"]["sr"] * 100 for k in r_keys]
    vals_st = [data[k]["apn_rate"]["by_type"]["straight"]["sr"] * 100 for k in r_keys]
    vals_wv = [data[k]["apn_rate"]["by_type"]["weave"]["sr"] * 100 for k in r_keys]
    vals_br = [data[k]["apn_rate"]["by_type"]["barrel"]["sr"] * 100 for k in r_keys]

    b1 = ax1.bar(x - 1.5 * w, vals_ov, w, label="Overall", color=K_NAVY, edgecolor=K_BLK, lw=0.7)
    ax1.bar(x - 0.5 * w, vals_st, w, label="Straight", color=COLORS["bg"], edgecolor=K_BLK, lw=0.7, hatch="///")
    ax1.bar(x + 0.5 * w, vals_wv, w, label="Weave", color=K_TEAL, edgecolor=K_BLK, lw=0.7, alpha=0.80, hatch="\\\\\\")
    b4 = ax1.bar(x + 1.5 * w, vals_br, w, label="Barrel", color=K_CRIM, edgecolor=K_BLK, lw=0.7)

    for bar, v in zip(b1, vals_ov):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color=K_NAVY)
    for bar, v in zip(b4, vals_br):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color=K_CRIM)

    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=8.5)
    ax1.set_ylabel("Kill Rate / SR (%)")
    ax1.set_ylim(0, 120)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(ncol=2, loc="upper right", fontsize=8.2, handlelength=1.4)
    ax1.set_title("(a) Two-Stage Collapse of Classical APN", pad=6)

    # Panel (b): Causal probes under realistic+DR
    probes = [
        ("APN\nbase", data["realistic_dr"]["apn_rate"]),
        ("TPN\n($1g_\\perp$)", data["realistic_dr"]["tpn"]),
        ("$N{=}4$\n$\\alpha{=}0.8$", data["realistic_dr_probes"]["apn_N4_a08"]),
        ("$N{=}6$\n$\\alpha{=}0.2$", data["realistic_dr_probes"]["apn_N6_a02"]),
        ("No\nNoise", data["realistic_dr_probes"]["apn_no_noise"]),
        ("No\nDelay", data["realistic_dr_probes"]["apn_no_latency"]),
    ]
    px = np.arange(len(probes))
    p_sr = [p[1]["overall"]["sr"] * 100 for p in probes]
    p_sat = [p[1]["overall"]["sat_frac"] * 100 for p in probes]

    bw = 0.36
    bars_sr = ax2.bar(px - bw / 2, p_sr, bw, label="SR (%)", color=K_NAVY, edgecolor=K_BLK, lw=0.7)
    ax2.bar(px + bw / 2, p_sat, bw, label="Sat. (%)", color=COLORS["bg"], edgecolor=K_CRIM, lw=0.8, hatch="xxx")

    for bar, v in zip(bars_sr, p_sr):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=8.0, color=K_NAVY)

    ax2.set_xticks(px)
    ax2.set_xticklabels([p[0] for p in probes], fontsize=8.0)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 64)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", fontsize=8.2)
    ax2.set_title("(b) Causal Probes Under Realistic + 18-DR", pad=6)

    fig.tight_layout(pad=0.6)
    out = FIG_DIR / "fig3_stage1_diag.pdf"
    save_fig(fig, out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
