# Adaptive Residual Reinforcement Learning for 6-DoF Integrated Guidance and Control With Seeker Lag and Saturation

<p align="center">
  <a href="https://github.com/PaoShou-China/aerospace-rl-benchmark"><img src="https://img.shields.io/badge/Upstream-AerospaceRL-00549d?style=flat-square" alt="AerospaceRL"></a>
  <img src="https://img.shields.io/badge/Task-Missile--Intercept-0ea5e9?style=flat-square" alt="Missile-Intercept">
  <img src="https://img.shields.io/badge/Target-Astrodynamics-163A5F?style=flat-square" alt="Astrodynamics">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-ee4c2c?style=flat-square" alt="PyTorch CUDA">
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#repository-structure">Structure</a> ·
  <a href="experiments/PERFORMANCE_AND_BUGFIX_NOTES.md">Acceleration &amp; Engineering Notes</a> ·
  <a href="#aerospacerl-paper-series">Paper Series</a>
</p>

---

## Overview

This repository contains the experiment code, training/evaluation scripts, and benchmark results for **6-DoF boost-coast missile integrated guidance and control (IGC)** under radome refraction, seeker tracking lag, body-rate saturation, and aerodynamic dispersion, built on top of [AerospaceRL](https://github.com/PaoShou-China/aerospace-rl-benchmark).

- **Authors:** Donghe Chen, Yuxuan Gong, Lin Cheng (Corresponding Author), Shengping Gong, Di Wu — School of Astronautics, Beihang University.
- **Upstream Benchmark:** [PaoShou-China/aerospace-rl-benchmark](https://github.com/PaoShou-China/aerospace-rl-benchmark) (task id: `missile`). Original task dynamics, observation/action contracts, and success criteria are preserved untouched.

## Quick Start

```bash
# 1. Install upstream AerospaceRL benchmark
git clone https://github.com/PaoShou-China/aerospace-rl-benchmark.git
cd aerospace-rl-benchmark && pip install -r requirements.txt && cd ..

# 2. Clone this paper repository
git clone https://github.com/PaoShou-China/aerospacerl-missile-intercept.git
cd aerospacerl-missile-intercept

# 3. Run diagnostics / full physics evaluation / training
python experiments/scripts/diag_stage1_classical.py
python experiments/scripts/run_missile_phys_suite.py
python experiments/scripts/train_arg_optimized.py

```

> **Single-GPU Acceleration & Correctness:** See [experiments/PERFORMANCE_AND_BUGFIX_NOTES.md](experiments/PERFORMANCE_AND_BUGFIX_NOTES.md) for CUDA Graph `performance=True` acceleration (~6x speedup on Genesis rigid-body tasks), in-place `obs.clone()` safety, `true_done` timeout-bootstrapping masks, and `BC-Stable` guidelines.

## Repository Structure

```text
aerospacerl-missile-intercept/
└── experiments/       # Task-specific methods, training/evaluation scripts, configs, results, engineering notes
```

## AerospaceRL Paper Series

| Repository | Scope | Venue / Status |
|---|---|---|
| [PaoShou-China/aerospace-rl-benchmark](https://github.com/PaoShou-China/aerospace-rl-benchmark) | 10-task GPU-parallel aerospace control benchmark suite | Benchmark Suite (ICML) |
| [PaoShou-China/aerospacerl-rocket-landing](https://github.com/PaoShou-China/aerospacerl-rocket-landing) | Reusable rocket vertical landing under unmeasured wind shear & turbulence | Astrodynamics |
| [PaoShou-China/aerospacerl-missile-intercept](https://github.com/PaoShou-China/aerospacerl-missile-intercept) | 6-DoF integrated guidance and control with seeker lag & saturation | Astrodynamics |
| [PaoShou-China/aerospacerl-quadplane-vtol](https://github.com/PaoShou-China/aerospacerl-quadplane-vtol) | Mode-switch-free quadplane VTOL residual control allocation | IEEE TAES |
| [PaoShou-China/aerospacerl-quadx-track](https://github.com/PaoShou-China/aerospacerl-quadx-track) | Belief-aware active target tracking under occlusions | IEEE TAES |

