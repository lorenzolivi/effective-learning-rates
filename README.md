# Time-Scale Coupling Between States and Parameters in Recurrent Neural Networks

Code for Lorenzo Livi's [paper on arXiv](https://arxiv.org/abs/2508.12121).

## Reproduce the results

Run these commands in order from the repository root with Python 3.10+ and Bash.

```bash
python -m pip install -r requirements.txt
python matrixprodexp_robust.py --num-seeds 20 --diff-method autograd
bash run_final_experiments.sh
python matrixprodexp_summary.py
python s1_s2_summary.py
```

The launcher runs the regression tests, S1, S2, and the clipping controls.
It uses CPU on macOS and selects CUDA when available on other systems.
The first psMNIST run downloads MNIST to `~/.cache/mnist`. Set `MNIST_ROOT`
to use another cache and keep it available for the summary step.

The scripts write results to `results/` and log S1/S2 progress in `results/run.log`.
The summaries and 400 dpi figures are in `results/matrixprodexp_retention/publication/`
and `results/paper_summary/`.

## Experimental setup

All studies use float64 and 20 seeds per setting.

| Study | Inputs or tasks | Protocol |
| --- | --- | --- |
| Product expansion | Noisy sinusoidal input | 12 untrained gate configurations, seeds 0 to 19 |
| S1 | Adding, sinmix, tail-sum | Constant, scalar, and multi-gated RNNs in the comparison and retention-biased settings, 800 SGD updates, seeds 1 to 20 |
| S2 | Adding, AR(2), delay-sum, moving-average, psMNIST | Plain, scalar-gated, and multi-gated RNNs each trained with SGD and Adam, 1,200 updates, paired seeds 1 to 20 |

Learning rates are fixed at 0.01 for SGD and 0.001 for Adam. Primary runs use
no gradient clipping. S2 repeats adding and psMNIST with a global gradient
norm limit of 1. AR(2) is an input-independent negative control. The psMNIST
regression task predicts `label/9` using mean squared error.

[Citation](CITATION.cff) | [MIT license](LICENSE)
