#!/usr/bin/env python3
"""
s2_loss_curves_plot.py — read loss_curves_*.json produced by s2_loss_curves.py
and generate a two-panel learning-curve figure per task:

  - top: training MSE (log scale) vs iteration
  - bot: pre-clip gradient L2 norm (log scale) vs iteration

Both panels show median + IQR over seeds for each architecture+optimizer.

If the JSON records a positive `grad_clip`, a horizontal dashed line marks the
clipping threshold so readers can see how often clipping would rescale the
gradient. For the primary no-clip protocol (`grad_clip=0`), no threshold line is
drawn.

Usage:
  python s2_loss_curves_plot.py --in-dir results/s2_loss_curves
"""
import argparse, os, json, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


COLORS = {
    'plain_adam': '#1f77b4',   # plain RNN + Adam
    'scalar_sgd': '#2ca02c',   # scalar-gate + SGD
    'multi_sgd':  '#d62728',   # multi-gate  + SGD
}
LABELS = {
    'plain_adam': 'plain RNN + Adam',
    'scalar_sgd': 'scalar-gate + SGD',
    'multi_sgd':  'multi-gate + SGD',
}


def load_task(path):
    with open(path) as f:
        return json.load(f)


def _stack_trace(per_seed, model_key, field):
    """Return (xs, arr) where arr has shape (n_seed, L). `field` is
    'loss' or 'grad_norm_preclip'. Handles both the new trace-dict format
    and the old flat-list format (legacy)."""
    traj = []
    for s in per_seed:
        rec = per_seed[s].get(model_key)
        if rec is None:
            continue
        if isinstance(rec, dict):
            vals = rec.get(field)
        else:  # legacy format: flat list of losses
            vals = rec if field == 'loss' else None
        if vals is None:
            continue
        traj.append(np.asarray(vals, dtype=float))
    if not traj:
        return None, None
    L = min(len(t) for t in traj)
    arr = np.stack([t[:L] for t in traj], axis=0)  # (n_seed, L)
    return arr, L


def plot_task(data, out_path):
    task = data['task']
    log_every = data.get('log_every', 1)
    grad_clip = data.get('grad_clip', None)
    per_seed = data['per_seed']
    n_seed = len(per_seed)
    models = list(COLORS.keys())

    fig, (ax_loss, ax_gn) = plt.subplots(2, 1, figsize=(6.8, 7.2),
                                         sharex=True)

    summary_rows = []
    any_grad_plotted = False

    for m in models:
        # --- Loss panel ---
        arr, L = _stack_trace(per_seed, m, 'loss')
        if arr is None:
            continue
        xs = np.arange(L) * log_every
        med = np.nanmedian(arr, axis=0)
        q25 = np.nanpercentile(arr, 25, axis=0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        ax_loss.plot(xs, med, color=COLORS[m], label=LABELS[m], lw=1.8)
        ax_loss.fill_between(xs, q25, q75, color=COLORS[m], alpha=0.2)

        # --- Grad-norm panel ---
        garr, gL = _stack_trace(per_seed, m, 'grad_norm_preclip')
        if garr is not None:
            gxs = np.arange(gL) * log_every
            gmed = np.nanmedian(garr, axis=0)
            gq25 = np.nanpercentile(garr, 25, axis=0)
            gq75 = np.nanpercentile(garr, 75, axis=0)
            ax_gn.plot(gxs, gmed, color=COLORS[m], label=LABELS[m], lw=1.8)
            ax_gn.fill_between(gxs, gq25, gq75, color=COLORS[m], alpha=0.2)
            any_grad_plotted = True
            # Fraction of iters where pre-clip norm exceeded the clip threshold.
            if grad_clip is not None and grad_clip > 0:
                frac_clipped = float(np.nanmean(garr > grad_clip))
            else:
                frac_clipped = float('nan')
        else:
            frac_clipped = float('nan')

        # --- Summary ---
        L0 = float(np.nanmedian(arr[:, 0]))
        last_window = arr[:, -min(50, L):]
        Lfinal_per_seed = np.nanmean(last_window, axis=1)
        Lfinal_med = float(np.nanmedian(Lfinal_per_seed))
        reduction = (L0 - Lfinal_med) / (abs(L0) + 1e-12)
        summary_rows.append((m, L0, Lfinal_med, reduction, frac_clipped))

    # Loss panel styling
    ax_loss.set_yscale('log')
    ax_loss.set_ylabel('training MSE (log scale)')
    ax_loss.set_title(f'Learning curves & gradient norms — {task}\n'
                      f'(median + IQR over {n_seed} seeds)')
    ax_loss.grid(True, which='both', ls=':', alpha=0.3)
    ax_loss.legend(loc='upper right', fontsize=8)

    # Grad-norm panel styling
    ax_gn.set_yscale('log')
    ax_gn.set_xlabel('iteration')
    ax_gn.set_ylabel('pre-clip $\\|g\\|_2$ (log scale)')
    ax_gn.grid(True, which='both', ls=':', alpha=0.3)
    if grad_clip is not None and grad_clip > 0 and any_grad_plotted:
        ax_gn.axhline(grad_clip, color='k', ls='--', lw=1.0, alpha=0.6,
                      label=f'clip threshold = {grad_clip:g}')
        ax_gn.legend(loc='upper right', fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return summary_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in-dir', default='results/s2_loss_curves')
    args = ap.parse_args()

    jsons = sorted(glob.glob(os.path.join(args.in_dir, 'loss_curves_*.json')))
    if not jsons:
        print(f"No loss_curves_*.json files found in {args.in_dir}")
        return

    header = (f"{'task':<10}{'model':<20}{'L_init':>12}{'L_final':>14}"
              f"{'rel_red%':>10}{'clip%':>10}")
    print(header)
    print('-' * len(header))
    for j in jsons:
        data = load_task(j)
        task = data['task']
        png = os.path.join(args.in_dir, f'loss_curve_{task}.png')
        rows = plot_task(data, png)
        for m, L0, Lf, red, clip_frac in rows:
            clip_pct = (f'{100*clip_frac:>9.1f}%'
                        if np.isfinite(clip_frac) else f'{"-":>10}')
            print(f'{task:<10}{m:<20}{L0:>12.4g}{Lf:>14.4g}'
                  f'{100*red:>9.1f}%{clip_pct}')
        print(f'[saved] {png}')


if __name__ == '__main__':
    main()
