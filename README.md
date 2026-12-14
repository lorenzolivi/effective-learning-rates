# Time-Scale Coupling Between States and Parameters in Recurrent Neural Networks

[![arXiv](https://img.shields.io/badge/arXiv-2508.12121-b31b1b.svg)](https://arxiv.org/abs/2508.12121)

**Lorenzo Livi**

[Read the paper on arXiv](https://arxiv.org/abs/2508.12121)

---

## Overview

This repository reproduces the numerical validation of the Jacobian product
expansion and the two training studies in the paper. S1 evaluates the accuracy
of the first-order approximation along trained trajectories. S2 compares the
directional structure of state transport, gradients, and optimizer updates.

## Repository structure

```text
.
├── matrixprodexp_robust.py      # Product expansion across gate settings and seeds
├── matrixprodexp_summary.py     # Product-expansion figures and table
├── s1.py, s1_robust.py          # S1 single-run and multi-seed experiments
├── s2.py, s2_robust.py          # S2 single-run and multi-seed experiments
├── run_final_experiments.sh     # S1, S2, and clipping controls
├── s1_s2_summary.py             # S1/S2 figures and numerical summaries
├── test_regression.py           # Regression suite
└── requirements.txt
```

---

## Requirements

Run the commands from the repository root using Python 3.10+ and Bash.

```bash
python -m pip install -r requirements.txt
python test_regression.py
```

The paper runs used CPU and float64. The first psMNIST run downloads MNIST
to `~/.cache/mnist`. To use another cache, set `MNIST_ROOT` for both training
and plotting.

---

## Reproducing the paper results

Each configuration uses 20 seeds. Bash expands `{0..19}` and `{1..20}` into
the inclusive seed lists used below.

### Numerical validation of the product expansion

Run all 12 gate configurations on untrained trajectories driven by noisy
sinusoids, using seeds 0 through 19.

```bash
python matrixprodexp_robust.py --seeds {0..19} --diff-method autograd \
    --out results/matrixprodexp_retention
```

### S1. Effective learning rates

Run all three tasks with seeds 1 through 20 and 800 fixed-rate SGD updates.
The CLI keys `current` and `retention` select the comparison setting and the
retention-biased setting, respectively. `leaky` denotes the constant-gate model.

```bash
python s1_robust.py --seeds {1..20} --tasks adding sinmix tailsum \
    --models leaky scalar multigate --regimes current retention \
    --steps 800 --mu 0.01 --out results/s1
```

### S2. Propagation and update anisotropy

Each task pairs seeds 1 through 20 across all six combinations of plain,
scalar-gated, and multi-gated RNNs with SGD (0.01) and Adam (0.001).
Each model receives 1,200 updates. The primary S1 and S2 runs use no clipping.

Run the four synthetic tasks, including the input-independent AR(2) control.

```bash
python s2_robust.py --seeds {1..20} --tasks adding delaysum movingavg ar2 \
    --T 120 --Bprobe 32 --grad-clip 0 --out results/s2
```

Run the psMNIST regression task, which predicts `label/9` under mean squared error.

```bash
python s2_robust.py --seeds {1..20} --tasks psmnist --T 784 --Bprobe 16 \
    --lags 1,2,4,8,16,32,64,128,256,512 --grad-clip 0 --out results/s2_psmnist
```

### S2 clipping controls

Repeat adding and psMNIST with the same seeds and a global gradient norm limit of 1.

```bash
python s2_robust.py --seeds {1..20} --tasks adding \
    --T 120 --Bprobe 32 --grad-clip 1 --out results/s2_clipped

python s2_robust.py --seeds {1..20} --tasks psmnist --T 784 --Bprobe 16 \
    --lags 1,2,4,8,16,32,64,128,256,512 --grad-clip 1 --out results/s2_psmnist_clipped
```

### Optional parallel launcher

To run S1, S2, and both controls together, replace the five training commands
above with `NUM_SEEDS=20 bash run_final_experiments.sh`. The launcher uses
seeds 1 through 20, selects CPU on macOS and CUDA when available elsewhere,
and logs progress to `results/run.log`. Run the product expansion separately.

---

## Figures and tables

After all experiments finish, generate the paper figures and summaries.

```bash
python matrixprodexp_summary.py --in-dir results/matrixprodexp_retention
python s1_s2_summary.py --results results
```

The product-expansion panels and table are in
`results/matrixprodexp_retention/publication/`. S1/S2 summaries are in
`results/paper_summary/` with the panels in its `figures/` subdirectory.
All publication panels are 400 dpi PNGs.

---

## Citation

```bibtex
@article{livi_timescale_coupling,
  title={Time-Scale Coupling Between States and Parameters in Recurrent Neural Networks},
  author={Livi, Lorenzo},
  journal={arXiv preprint arXiv:2508.12121},
  year={2025}
}
```

## License

This project is released under the [MIT License](LICENSE).
