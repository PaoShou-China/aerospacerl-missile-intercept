"""Analytical Frequency-Domain Bode / Phase-Lag Verification for Proposition 1.

Generates a classic austere IEEE TAES single-column figure (3.48 x 2.45 in)
comparing first-order LOS filters (alpha=0.80, 0.20) vs the alpha-beta
phase-lead observer (alpha=0.75, beta=0.18, tau_lead=50 ms) under coupled
delay d_L=1, seeker lag tau_s=20 ms, fin lag tau_a=20 ms, and airframe
incidence lag tau_alpha=1.21 s.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "manuscript" / "images" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

K_BLK = "#111111"
K_NAVY = "#1B365D"
K_CRIM = "#9E2A2B"
K_SLATE = "#64748B"
K_GRID = "#D1D5DB"


def main():
    dt = 1.0 / 60.0
    tau_s = 0.02
    tau_a = 0.02
    tau_alpha = 1.21
    d_L = 1

    w = np.logspace(np.log10(0.3), np.log10(25.0), 400)
    z = np.exp(1j * w * dt)

    # First-order filters: H_f(z) = a * z / (z - (1 - a))
    H_08 = 0.80 * z / (z - 0.20)
    H_02 = 0.20 * z / (z - 0.80)

    # Alpha-beta phase-lead observer (Eq. hab)
    a, b, tlead = 0.75, 0.18, 0.05
    num = (a + b * (tlead / dt)) * (z ** 2) + (b - a - b * (tlead / dt)) * z
    den = (z ** 2) + (a + b - 2.0) * z + (1.0 - a)
    H_ab = num / den

    # Base plant + seeker + fin + transport delay phase lag (deg)
    base_lag_deg = np.degrees(
        w * d_L * dt + np.arctan(w * tau_s) + np.arctan(w * tau_a) + np.arctan(w * tau_alpha)
    )

    lag_08 = base_lag_deg - np.degrees(np.angle(H_08))
    lag_02 = base_lag_deg - np.degrees(np.angle(H_02))
    lag_ab = base_lag_deg - np.degrees(np.angle(H_ab))

    mag_08 = 20.0 * np.log10(np.abs(H_08))
    mag_02 = 20.0 * np.log10(np.abs(H_02))
    mag_ab = 20.0 * np.log10(np.abs(H_ab))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.48, 2.55), sharex=True)

    # Top: Cumulative open-loop phase lag
    ax1.semilogx(w, lag_02, color=K_SLATE, lw=1.1, ls=":", label=r"1st-order ($\alpha{=}0.20$)")
    ax1.semilogx(w, lag_08, color=K_CRIM, lw=1.15, ls="--", label=r"1st-order ($\alpha{=}0.80$)")
    ax1.semilogx(w, lag_ab, color=K_NAVY, lw=1.45, ls="-", label=r"$\alpha$–$\beta$ Lead ($\tau_{\mathrm{lead}}{=}50$ ms)")
    ax1.axvline(4.71, color=K_BLK, lw=0.75, ls="-.", alpha=0.8)
    ax1.text(4.95, 42.0, r"$\omega_w{=}4.71$", fontsize=7.3, color=K_BLK)
    ax1.set_ylabel(r"Phase Lag $\phi_{\mathrm{lag}}$ ($^\circ$)")
    ax1.set_ylim(25, 160)
    ax1.grid(True, which="major", color=K_GRID, lw=0.5, ls="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", edgecolor=K_GRID, loc="upper left", fontsize=7.0, handlelength=1.8)

    # Bottom: Observer magnitude response (dB)
    ax2.semilogx(w, mag_02, color=K_SLATE, lw=1.1, ls=":")
    ax2.semilogx(w, mag_08, color=K_CRIM, lw=1.15, ls="--")
    ax2.semilogx(w, mag_ab, color=K_NAVY, lw=1.45, ls="-")
    ax2.axvline(4.71, color=K_BLK, lw=0.75, ls="-.", alpha=0.8)
    ax2.axhline(0.0, color=K_SLATE, lw=0.6, ls=":")
    ax2.set_ylabel(r"$|H(e^{j\omega\Delta t})|$ (dB)")
    ax2.set_xlabel(r"Frequency $\omega$ (rad/s)")
    ax2.set_ylim(-14, 12)
    ax2.grid(True, which="major", color=K_GRID, lw=0.5, ls="--")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.35, h_pad=0.25)
    out = FIG_DIR / "fig3b_bode_analysis.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
