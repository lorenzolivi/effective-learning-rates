# Time-Scale Coupling Between States and Parameters in Recurrent Neural Networks

[![arXiv](https://img.shields.io/badge/arXiv-2508.12121-b31b1b.svg)](https://arxiv.org/abs/2508.12121)

Code accompanying the paper:

**Lorenzo Livi**
*Time-Scale Coupling Between States and Parameters in Recurrent Neural Networks*
Paper: https://arxiv.org/abs/2508.12121

---

## Overview

This repository contains the code used to generate the experiments reported in the paper.
The work shows that gating mechanisms in RNNs induce lag-dependent and
direction-dependent **effective learning rates**, even when training uses a fixed,
global step size. This behavior arises from a coupling between state-space
time-scales (parametrized by the gates) and parameter-space dynamics during
gradient descent. By deriving exact Jacobians and applying a first-order
expansion, we make explicit how constant, scalar, and multi-dimensional gates
reshape gradient propagation, modulate effective step sizes, and introduce
anisotropy in parameter updates.

---

## Repository structure

```
.
├── CITATION.cff             # Citation metadata for GitHub / scholarly tools
├── LICENSE                  # Software license
├── s1_effective_lr.py       # Single-seed: effective LR profiles (Section VII-A)
├── s2_joint_anisotropy.py   # Single-seed: Jacobian & gradient-covariance anisotropy (Section VII-B)
├── matrixprodexp_check.py   # Single-seed: Frechet matrix-product expansion validation
├── s1_robust.py             # Multi-seed wrapper for S1 (aggregation + plotting)
├── s2_robust.py             # Multi-seed wrapper for S2 (aggregation + plotting)
├── matrixprodexp_robust.py  # Multi-seed wrapper for matrix-product expansion validation
├── s2_loss_curves.py        # Diagnostic: training loss and gradient norms (S2)
├── s2_loss_curves_plot.py   # Plot learning curves from s2_loss_curves.py
├── run_all_robust.py        # Master runner: executes all three experiments
├── test_regression.py       # Regression tests for Jacobians, indexing, and expansion scaling
├── requirements.txt
└── README.md
```

Each experiment has two scripts:

- **Core script** (`s1_effective_lr.py`, `s2_joint_anisotropy.py`, `matrixprodexp_check.py`):
  implements the single-seed training, probing, and analysis logic.
- **Robust wrapper** (`s1_robust.py`, `s2_robust.py`, `matrixprodexp_robust.py`):
  runs the core script across multiple random seeds and produces aggregated
  plots with uncertainty bands (mean +/- std or median + IQR).

---

## Requirements

```
pip install -r requirements.txt
```

The code requires Python 3.9+ and depends on PyTorch, torchvision, NumPy, and
Matplotlib. `torchvision` is used only for the psMNIST task. MNIST is
downloaded once to `~/.cache/mnist` on first use and cached across calls.

---

## Reproducing the paper results

### Full replication (20 seeds, as in the paper)

```bash
python run_all_robust.py --num-seeds 20 --s1-tasks adding sinmix --device cpu

python s2_robust.py --seeds $(seq 1 20) --tasks psmnist \
    --T 784 --lags 1 2 4 8 16 32 64 128 256 512 \
    --out s2_robust --device cpu

# S2 optimization diagnostics (loss + pre-clip gradient norm) -- 20 seeds,
# primary (no-clip) protocol. The s2_loss_curves.py call writes the JSON
# outputs (loss_curves_*.json); s2_loss_curves_plot.py renders the figures
# (loss_curve_*.png) and prints the per-task summaries used for
# Table tab:s2_gradnorm in the supplement.
python s2_loss_curves.py --out results/s2_loss_curves_v3_noclip \
    --tasks adding ar2 movingavg delaysum psmnist \
    --seeds $(seq 1 20) --iters 1200 --device cpu
python s2_loss_curves_plot.py --in-dir results/s2_loss_curves_v3_noclip

# Clipped robustness counterpart (grad_clip=1.0).
python s2_loss_curves.py --out results/s2_loss_curves_v3 \
    --tasks adding ar2 movingavg delaysum psmnist \
    --seeds $(seq 1 20) --iters 1200 --grad-clip 1.0 --device cpu
python s2_loss_curves_plot.py --in-dir results/s2_loss_curves_v3
```

The master runner covers S1, the four synthetic S2 tasks, and the
matrix-product expansion validation. psMNIST is launched separately because it
uses the canonical sequence length `T=784` and a longer lag grid than the
synthetic S2 tasks. The two `s2_loss_curves.py` + `s2_loss_curves_plot.py`
pairs produce the JSON outputs and corresponding figures/summary tables for
the supplementary optimization diagnostics (no-clip and clipped protocols),
including the numbers used in Table `tab:s2_gradnorm`. On a modern CPU,
expect an overnight run for the complete 20-seed replication. To use a GPU,
pass `--device cuda` to all commands.

```bash
python run_all_robust.py --num-seeds 20 --s1-tasks adding sinmix --device cuda
python s2_robust.py --seeds $(seq 1 20) --tasks psmnist \
    --T 784 --lags 1 2 4 8 16 32 64 128 256 512 \
    --out s2_robust --device cuda
python s2_loss_curves.py --out results/s2_loss_curves_v3_noclip \
    --tasks adding ar2 movingavg delaysum psmnist \
    --seeds $(seq 1 20) --iters 1200 --device cuda
python s2_loss_curves_plot.py --in-dir results/s2_loss_curves_v3_noclip
python s2_loss_curves.py --out results/s2_loss_curves_v3 \
    --tasks adding ar2 movingavg delaysum psmnist \
    --seeds $(seq 1 20) --iters 1200 --grad-clip 1.0 --device cuda
python s2_loss_curves_plot.py --in-dir results/s2_loss_curves_v3
```

### Quick verification (fewer seeds)

```bash
python run_all_robust.py --num-seeds 3 --s1-tasks adding sinmix --s1-steps 200 --s2-iters 400 --device cpu
```

### Running individual experiments

```bash
# S1: Effective learning rate profiles
python s1_robust.py --seeds 1 2 3 4 5 --tasks adding sinmix --models leaky scalar multigate --device cpu

# S2: Joint anisotropy (4 synthetic tasks; primary no-clip protocol)
python s2_robust.py --seeds 1 2 3 4 5 --tasks adding ar2 movingavg delaysum --device cpu

# S2: Joint anisotropy on psMNIST (real-world long-range benchmark)
# Requires --T 784 (canonical psMNIST length) and an extended lag grid;
# the other hyperparameters match the synthetic-task setup.
python s2_robust.py --seeds 1 2 3 4 5 --tasks psmnist \
    --T 784 --lags 1 2 4 8 16 32 64 128 256 512 --device cpu

# Optional S2 robustness-control run with uniform global gradient clipping
python s2_robust.py --seeds 1 2 3 4 5 --tasks adding ar2 movingavg delaysum \
    --grad-clip 1.0 --out s2_robust_clipped --device cpu

# Matrix-product expansion validation
python matrixprodexp_robust.py --seeds 0 1 2 3 4 --device cpu

# S2 learning-curve diagnostic (loss and pre-clip grad norm for each arch+opt)
python s2_loss_curves.py --out results/s2_loss_curves \
    --tasks adding ar2 movingavg delaysum psmnist \
    --seeds 1 2 3 --iters 1200 --device cpu
python s2_loss_curves_plot.py --in-dir results/s2_loss_curves
```

### Outputs

Each experiment produces:
- **PNG figures** suitable for inclusion in the paper
- **JSON summaries** with per-seed and aggregated statistics

Outputs are saved in directories specified by the `--out` flag (defaults:
`s1_robust/`, `s2_robust/`, `matrixprodexp_robust/`).

---

## Experiment details

### S1 -- Effective learning rate profiles

Trains leaky-integrator, scalar-gated, and multi-gated RNNs on the adding and
sinmix tasks with plain SGD. At selected checkpoints, measures the
lag-conditioned sensitivity
$S_{t,k} = \| \prod_{j=k+1}^{t} J_j \|_2$ and compares the empirical profile
against zeroth-order gate-product predictors. Reports the fitted log-log slope
$s(\ell)$ across training.

### S2 -- Joint anisotropy analysis

Compares propagation anisotropy (from Jacobian products) with update anisotropy
(from gradient covariance) across five tasks: four synthetic benchmarks (adding,
AR(2), moving-average, delay-sum) and one real-world benchmark (permuted
sequential MNIST, `psmnist`). Three models are trained per task: plain RNN +
Adam (no gates), scalar-gated RNN + SGD, and multi-gated RNN + SGD. The
primary protocol uses no gradient clipping; `--grad-clip 1.0` reproduces the
uniform clipped robustness-control run.
The pairing of architectures with optimizers is deliberate — the goal is not
to compare performance across architectures but to verify, via the loss
curves (`s2_loss_curves.py`), that each architecture+optimizer is in fact
learning, and then to compare propagation and update geometry between them.

The `psmnist` task is used here as a *regression surrogate* of the standard
classification benchmark: the digit label is normalized to `[0, 1]` and the
models are trained under MSE, so that a single pipeline handles all five tasks
uniformly. This is a deliberate choice: the S2 measurements (Jacobian and
gradient-covariance anisotropy, per-step perturbative ratio) are loss-agnostic
and characterize transport and update geometry rather than classification
accuracy, so results remain directly comparable to the synthetic tasks.
`psmnist` requires `--T 784` exactly and benefits from the extended lag grid
shown in the command above.

### Matrix-Product Expansion -- Validation

Verifies that the first-order truncation error of gated Jacobian products
scales as $O(\varepsilon^2)$ and the second-order truncation error scales as
$O(\varepsilon^3)$, for both scalar-gated and multi-gated architectures.

---

## Validation

For a quick correctness check of the main analytical pieces:

```bash
python test_regression.py
```

This runs regression tests for:
- analytic vs autograd one-step Jacobians
- gate-product indexing
- matrix-product expansion factorization $J_j = A_j + B_j$
- first- and second-order residual scaling
- lag-only baseline fitting on planted exponential data

---

## Citation

```bibtex
@article{livi2025timescale,
  title={Time-Scale Coupling Between States and Parameters in Recurrent Neural Networks},
  author={Livi, Lorenzo},
  journal={arXiv preprint arXiv:2508.12121},
  year={2025}
}
```

## License

This code is released under the MIT License. See [LICENSE](LICENSE).
