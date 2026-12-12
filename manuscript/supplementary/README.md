# Supplementary Material — Adaptive Residual Reinforcement Learning for 6-DoF Integrated Guidance and Control With Seeker Lag and Saturation

**Target Journal:** *IEEE Transactions on Aerospace and Electronic Systems* (TAES)  
**Benchmark Dependency:** `https://github.com/PaoShou-China/aerospace-rl-benchmark` (commit `165388cbb51d6339e2d4b8523c56257a37332375`, unmodified)

## Contents

| File / Path (relative to project root) | Purpose |
|---|---|
| `experiments/scripts/sc_apr_wrapper.py` | Standalone Adaptive Residual Guidance (ARG) wrapper (`SCAPRVecEnv`: $\alpha$--$\beta$ phase-lead PN prior, $H=4$ causal difference history + prior feedback, orthogonal 4-dim gate & residual). |
| `experiments/scripts/tier2_baselines.py` | Strong tuned classical baselines (`TunedTPNBaseline`, `KalmanAPNBaseline`) and matched-history Fixed-Gate Residual PPO (`StrongResidualVecEnv`). |
| `experiments/scripts/eval_utils.py` | Paired `env.reset_idx` spy evaluator, trajectory recorder, and `manifest.json` logger. |
| `experiments/scripts/run_missile_phys_suite.py` | Full end-to-end training, validation selection (`seed 42`), held-out test (`seed 101`), E3 ablation, and E4/E5 zero-shot sweep runner. |
| `experiments/scripts/plot_taes_academic_figures.py` | Vector PDF generator for Figs. 1–3. |
| `experiments/scripts/plot_taes_bode.py` | Analytical Proposition 1 Bode phase-lag and magnitude generator (Fig. 4). |
| `experiments/scripts/plot_taes_results_figures.py` | Vector PDF generator for ECDF, E4/E5 robustness sweeps, and 2×3 closed-loop state comparison. |
| `experiments/results/EXP-000-DIAG/classical_diag_seed7.json` | Verified Stage-1 classical failure-mode and causal-probe dataset. |
| `experiments/results/EXP-ARG-PHYS/` | Verified main comparison, ECDF, trajectory, and E4/E5 sweep JSON outputs and run manifests. |

## Reproduction

1. Clone `aerospace-rl-benchmark` at commit `165388cbb51d6339e2d4b8523c56257a37332375`.
2. Run `python papers/missile_intercept/experiments/scripts/run_missile_phys_suite.py --updates 100`.
3. Regenerate all figures via `plot_taes_academic_figures.py`, `plot_taes_bode.py`, and `plot_taes_results_figures.py`.
