#!/usr/bin/env python3
"""
Run configurable subsets of the three multi-seed experiments.

Sequentially runs s1_robust, s2_robust, and matrixprodexp_robust. The S2
defaults cover adding and delay-sum only; psMNIST and clipping controls are
not included. Use run_final_experiments.sh for the full S1/S2 campaign.

Usage:
  # Quick multi-seed run with the default 5 seeds
  python run_all_robust.py --device cpu

  # S1, the two default S2 tasks, and product-expansion validation
  python run_all_robust.py --num-seeds 20 --workers 8 --device cpu --out-root results

  # psMNIST uses T=784 and should be launched separately with s2_robust.py

  # Quick verification with 2 seeds and reduced iterations
  python run_all_robust.py --num-seeds 2 --s1-steps 100 --s2-iters 200 --device cpu

  # Run only specific experiments
  python run_all_robust.py --skip-s1 --skip-matrixprodexp --device cpu

  # Re-plot all from saved data (no simulation)
  python run_all_robust.py --plot-only --device cpu
"""

import argparse
import os
import subprocess
import sys
import time

from experiment_runtime import validate_seed_list


def run_cmd(cmd, label):
    """Run a command and print timing info."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}\n")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    elapsed = time.time() - t0
    status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
    print(f"\n  [{status}] {label} - {elapsed:.1f}s\n")
    return result.returncode


def main():
    ap = argparse.ArgumentParser(
        description="Configurable experiment subsets; use run_final_experiments.sh for the full S1/S2 campaign")
    ap.add_argument('--num-seeds', type=int, default=5,
                    help='Number of seeds (generates 1..N for s1/s2, 0..N-1 for matrix-product expansion validation)')
    ap.add_argument('--seeds', type=int, nargs='+', default=None,
                    help='Explicit seed list (overrides --num-seeds)')
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--gpus', type=int, nargs='+', default=None,
                    help='Visible CUDA indices; one S1/S2 worker per GPU; use --device cuda')
    ap.add_argument('--threads', type=int, default=1, help='Torch threads per S1/S2 worker')
    ap.add_argument('--s2-grad-chunk-size', type=int, default=1,
                    help='Independent per-sample gradient chunk size (try 16 on CUDA)')
    ap.add_argument('--out-root', type=str, default='results',
                    help='Root directory for all outputs')
    ap.add_argument('--workers', type=int, default=1,
                    help='Parallel worker processes for the S1/S2 runs (one run per process)')

    # S1 overrides
    ap.add_argument('--s1-steps', type=int, default=800)
    ap.add_argument('--s1-tasks', type=str, nargs='+', default=['adding', 'sinmix', 'tailsum'])
    ap.add_argument('--s1-models', type=str, nargs='+',
                    default=['leaky', 'scalar', 'multigate'])
    ap.add_argument('--s1-checkpoints', type=str, default='0,50,200,400,600,800')
    ap.add_argument('--s1-regimes', type=str, nargs='+', default=['current', 'retention'])

    # S2 overrides
    ap.add_argument('--s2-iters', type=int, default=1200)
    ap.add_argument('--s2-grad-clip', type=float, default=0.0,
                    help='Optional global gradient clip for S2. Default 0 is '
                         'the primary no-clip protocol; use 1.0 for the clipped '
                         'robustness-control run.')
    ap.add_argument('--s2-tasks', type=str, nargs='+',
                    default=['adding', 'delaysum'],
                    help='S2 tasks (default: adding + delaysum; movingavg and ar2 '
                         'are available). psMNIST requires T=784, an extended lag grid '
                         'so run it separately with all six conditions using '
                         's2_robust.py; NARMA is kept for reference only.')
    ap.add_argument('--s2-checkpoints', type=str, default='0,400,800,1200')
    ap.add_argument('--s2-conditions', type=str, nargs='+', default=None,
                    help='Subset of the six S2 conditions (default: all six)')

    # Skip flags
    ap.add_argument('--skip-s1', action='store_true')
    ap.add_argument('--skip-s2', action='store_true')
    ap.add_argument('--skip-matrixprodexp', '--skip-appendix',
                    dest='skip_matrixprodexp', action='store_true',
                    help='Skip the retention/residual product-expansion validation '
                         '(--skip-appendix is kept as a backward-compatible alias)')

    # Plot-only mode
    ap.add_argument('--plot-only', action='store_true',
                    help='Skip simulations; reload saved JSON data and re-plot only')

    args = ap.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        seeds = validate_seed_list(args.seeds if args.seeds is not None else range(1, args.num_seeds + 1))
    except ValueError as exc:
        ap.error(str(exc))
    seeds_str = ' '.join(str(s) for s in seeds)

    # Seeds for matrix-product expansion validation (traditionally start at 0)
    seeds_exp = args.seeds if args.seeds else list(range(0, args.num_seeds))

    print("Multi-seed subset runner")
    print(f"Seeds: {seeds_str}")
    print(f"Device: {args.device}")
    mode_str = "PLOT-ONLY" if args.plot_only else "RUN"
    print(f"S1: {'SKIP' if args.skip_s1 else mode_str}")
    print(f"S2: {'SKIP' if args.skip_s2 else mode_str}")
    print(f"Product expansion: {'SKIP' if args.skip_matrixprodexp else mode_str}")

    t_total = time.time()
    results = {}

    # S1: effective learning rates along trained trajectories.
    if not args.skip_s1:
        cmd = [
            sys.executable, os.path.join(script_dir, 's1_robust.py'),
            '--seeds'] + [str(s) for s in seeds] + [
            '--tasks'] + args.s1_tasks + [
            '--models'] + args.s1_models + [
            '--regimes'] + args.s1_regimes + [
            '--steps', str(args.s1_steps),
            '--checkpoints', args.s1_checkpoints,
            '--device', args.device,
            '--workers', str(args.workers),
            '--threads', str(args.threads),
            '--out', os.path.join(args.out_root, 's1'),
        ]
        if args.plot_only:
            cmd.append('--plot-only')
        if args.gpus is not None:
            cmd += ['--gpus'] + [str(g) for g in args.gpus]
        results['s1'] = run_cmd(cmd, "S1: effective learning rates (multi-seed)")

    # ---- S2: Joint Anisotropy ---- #
    if not args.skip_s2:
        cmd = [
            sys.executable, os.path.join(script_dir, 's2_robust.py'),
            '--seeds'] + [str(s) for s in seeds] + [
            '--tasks'] + args.s2_tasks + [
            '--iters', str(args.s2_iters),
            '--checkpoints', args.s2_checkpoints,
            '--grad-clip', str(args.s2_grad_clip),
            '--device', args.device,
            '--workers', str(args.workers),
            '--threads', str(args.threads),
            '--grad-chunk-size', str(args.s2_grad_chunk_size),
            '--out', os.path.join(args.out_root, 's2_robust'),
        ]
        if args.s2_conditions:
            cmd += ['--conditions'] + args.s2_conditions
        if args.plot_only:
            cmd.append('--plot-only')
        if args.gpus is not None:
            cmd += ['--gpus'] + [str(g) for g in args.gpus]
        results['s2'] = run_cmd(cmd, "S2: Joint Anisotropy (multi-seed)")

    # Product-expansion validation uses independent, untrained trajectories.
    if not args.skip_matrixprodexp:
        cmd = [
            sys.executable, os.path.join(script_dir, 'matrixprodexp_robust.py'),
            '--seeds'] + [str(s) for s in seeds_exp] + [
            '--out', os.path.join(args.out_root, 'matrixprodexp_retention'),
        ]
        if args.plot_only:
            cmd.append('--plot-only')
        results['matrixprodexp'] = run_cmd(cmd, "Product-expansion validation (multi-seed)")

    elapsed_total = time.time() - t_total

    print(f"\n{'='*60}")
    print(f"  Finished - total time: {elapsed_total:.1f}s")
    print(f"{'='*60}")
    for k, v in results.items():
        status = "OK" if v == 0 else "FAILED"
        print(f"  {k}: {status}")
    print()

    # Propagate failures of any child run to the caller (shell chaining, overnight jobs)
    failed = [k for k, v in results.items() if v != 0]
    if failed:
        print(f"  Exiting with status 1 because these experiments failed: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
