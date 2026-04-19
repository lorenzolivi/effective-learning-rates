#!/usr/bin/env python3
"""
s2_loss_curves.py — Diagnostic: per-iter training loss AND pre-clip gradient L2 norm
for each architecture+optimizer across the S2 tasks, to verify that all three
models are in fact learning under the same optimizer protocol used in S2.

Re-uses model definitions, batch generators, and the training routine
(`train_with_opt`) from `s2_joint_anisotropy.py` so the loss and grad-norm
curves reflect the exact training regime used in the full S2 runs. The only
difference: `record_trace=True` captures per-iter scalars, and the heavy
Jacobian/GradCov machinery is skipped.

Architectures / optimizers (paper spec):
  - plain   RNN  + Adam (lr=1e-3)        baseline, no gates
  - scalar  RNN  + SGD  (lr=1e-2)        scalar gate
  - multi   RNN  + SGD  (lr=1e-2)        multi-dim gate

The primary S2 protocol uses no gradient clipping (`--grad-clip 0`, the
default). Passing a positive `--grad-clip` value reproduces the optional
robustness-control runs. In all cases, the gradient norm recorded here is the
pre-clip value, i.e. the norm before any optional clipping would rescale it.

Note: the goal is NOT to compare performance across architectures (they use
different optimizers on purpose), but to check that each architecture+optimizer
combination is actually learning on each task, and to characterize gradient
magnitude behavior over training.

Usage:
  python s2_loss_curves.py --out results/s2_loss_curves \
      --seeds 1 2 3 --tasks adding ar2 movingavg delaysum psmnist \
      --iters 1200 --device cpu

For psMNIST, the script uses `--T_psmnist` (default 784) automatically.
"""
import argparse, os, json, time
import numpy as np
import torch
import torch.optim as optim

from s2_joint_anisotropy import (
    PlainRNN, ScalarGateRNN, MultiGateRNN,
    set_seed, ensure_dir, train_with_opt,
)


def _subsample(trace_dict, log_every):
    """Return {'loss': ..., 'grad_norm_preclip': ...} subsampled every N steps.

    `train_with_opt` records every iteration; for compactness we keep every
    `log_every`-th sample (plus the first and last).
    """
    if log_every <= 1:
        return {k: list(map(float, v)) for k, v in trace_dict.items()}
    out = {}
    for k, v in trace_dict.items():
        arr = np.asarray(v, dtype=float)
        idx = np.arange(0, len(arr), log_every)
        if (len(arr) - 1) not in idx:
            idx = np.append(idx, len(arr) - 1)
        out[k] = arr[idx].tolist()
    return out


def run_task(task, seeds, T, B, ni, nh, no, iters, lr_adam, lr_sgd,
             grad_clip, device, log_every):
    """For one task, train each of the 3 architectures under all seeds and
    collect per-iter loss and pre-clip grad L2 norm."""
    out = {'task': task, 'seeds': seeds, 'iters': iters,
           'T': T, 'B': B, 'ni': ni, 'nh': nh, 'no': no,
           'lr_adam': lr_adam, 'lr_sgd': lr_sgd,
           'grad_clip': grad_clip,
           'log_every': log_every,
           'per_seed': {}}
    dev = torch.device(device)
    # No model checkpoints are needed for this diagnostic — empty ckpt_set.
    empty_ckpt_set = set()

    for seed in seeds:
        print(f"[{task}] seed={seed} ...", flush=True)
        t0 = time.time()
        seed_rec = {}

        # --- plain + Adam ---
        set_seed(seed)
        m = PlainRNN(ni, nh, no).to(dev)
        opt = optim.Adam(m.parameters(), lr=lr_adam)
        _, tr = train_with_opt(m, opt, task, T, ni, dev, iters, B,
                               empty_ckpt_set, grad_clip=grad_clip,
                               record_trace=True)
        seed_rec['plain_adam'] = _subsample(tr, log_every)

        # --- scalar + SGD ---
        set_seed(seed)
        m = ScalarGateRNN(ni, nh, no).to(dev)
        opt = optim.SGD(m.parameters(), lr=lr_sgd)
        _, tr = train_with_opt(m, opt, task, T, ni, dev, iters, B,
                               empty_ckpt_set, grad_clip=grad_clip,
                               record_trace=True)
        seed_rec['scalar_sgd'] = _subsample(tr, log_every)

        # --- multi + SGD ---
        set_seed(seed)
        m = MultiGateRNN(ni, nh, no).to(dev)
        opt = optim.SGD(m.parameters(), lr=lr_sgd)
        _, tr = train_with_opt(m, opt, task, T, ni, dev, iters, B,
                               empty_ckpt_set, grad_clip=grad_clip,
                               record_trace=True)
        seed_rec['multi_sgd'] = _subsample(tr, log_every)

        dt = time.time() - t0
        print(f"[{task}] seed={seed} done in {dt:.1f}s", flush=True)
        out['per_seed'][str(seed)] = seed_rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/s2_loss_curves')
    ap.add_argument('--tasks', nargs='+',
                    default=['adding', 'ar2', 'movingavg', 'delaysum', 'psmnist'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    ap.add_argument('--iters', type=int, default=1200)
    ap.add_argument('--T', type=int, default=120)
    ap.add_argument('--T_psmnist', type=int, default=784)
    ap.add_argument('--B', type=int, default=64)
    ap.add_argument('--ni', type=int, default=6)
    ap.add_argument('--nh', type=int, default=64)
    ap.add_argument('--no', type=int, default=1)
    ap.add_argument('--lr_adam', type=float, default=1e-3)
    ap.add_argument('--lr_sgd', type=float, default=1e-2)
    ap.add_argument('--grad-clip', type=float, default=0.0,
                    help='L2 norm for gradient clipping (must match the value '
                         'used in the corresponding s2_robust.py run to make '
                         'the diagnostic meaningful). Default 0 reproduces the '
                         'primary no-clip protocol; pass 1.0 for the robustness '
                         'control.')
    ap.add_argument('--log-every', type=int, default=5,
                    help='record scalars every N steps (default: 5)')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    ensure_dir(args.out)
    for task in args.tasks:
        T = args.T_psmnist if task == 'psmnist' else args.T
        res = run_task(task, args.seeds, T, args.B, args.ni, args.nh, args.no,
                       args.iters, args.lr_adam, args.lr_sgd,
                       args.grad_clip, args.device, args.log_every)
        out_path = os.path.join(args.out, f'loss_curves_{task}.json')
        with open(out_path, 'w') as f:
            json.dump(res, f)
        print(f"[saved] {out_path}")


if __name__ == '__main__':
    main()
