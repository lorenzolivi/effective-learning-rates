#!/usr/bin/env python3
"""
s2_robust.py -- multi-seed runner and aggregator for S2 (joint anisotropy of transport and updates).

Runs s2.run for every (task, seed) -- each run trains all requested conditions
{plain, scalar, multigate} x {sgd, adam} on the same batch stream -- stores one JSON per run under
<out>/json/, and aggregates across seeds into CSV tables and single-panel PNG figures (400 dpi)
under <out>/figures/.

Uncertainty quantification (same conventions as S1):
  * within a seed, lag-resolved transport quantities are medians over the pooled
    (source, sequence) windows of the probe batch; update/gradient spectra are one number per
    seed (spectrum of the per-sample matrix on the gradient-probe set);
  * across seeds: median with IQR (25th-75th percentile) bands / brackets;
  * headline scalars carry a 95% bootstrap CI of the across-seed median (10,000 resamples);
  * paired comparisons between conditions (e.g. multigate+SGD vs plain+Adam) use per-seed
    log-ratios (both conditions share init, batch stream and probes within a seed) with a
    bootstrap CI and the fraction of seeds with ratio > 1.
Accounting follows s1_robust.py: quantiles are nearest-rank, infinite values are kept (and
drawn as off-scale markers), undefined values are excluded but counted, and table cells report
"n=valid/total" whenever the two differ.  Cached per-run JSON files are reused only if their
stored configuration matches the request; aggregation refuses incompatible runs.

Usage:
  python s2_robust.py --seeds 1 2 3 --tasks adding delaysum --out results/s2_robust --workers 3
  python s2_robust.py --tasks psmnist --T 784 --lags 1,2,4,8,16,32,64,128,256,512 --Bprobe 16 \
                      --out results/s2_psmnist
  python s2_robust.py --plot-only --out results/s2_robust
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List

import numpy as np
from experiment_runtime import execution_devices, run_jobs, validate_seed_list

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s1_robust import across_seeds, lag_summary, _fmt, _fmt_ci, _write_csv, _f, _plt, _save, plot_series, _g, _counts  # noqa: E402
from s1 import config_mismatch  # noqa: E402
from s2 import CONFIG_KEYS as S2_CONFIG_KEYS  # noqa: E402
from transport_probe import validate_analysis_version  # noqa: E402

ARCH_COLOR = {"plain": "C0", "scalar": "C1", "multigate": "C2"}
ARCH_LABEL = {"plain": "plain", "scalar": "scalar gate", "multigate": "multi-gate"}
OPT_STYLE = {"sgd": "-", "adam": "--"}
OPT_MARK = {"sgd": "o", "adam": "s"}
COND_ORDER = ["plain_sgd", "plain_adam", "scalar_sgd", "scalar_adam", "multigate_sgd", "multigate_adam"]
PAIRS = [("scalar_sgd", "plain_adam"), ("multigate_sgd", "plain_adam"), ("multigate_sgd", "multigate_adam"),
         ("scalar_sgd", "scalar_adam"), ("plain_sgd", "plain_adam"), ("multigate_sgd", "plain_sgd"), ("scalar_sgd", "plain_sgd")]
MATRICES = ("M", "diagM", "Phi")
METRICS = ("AI10", "CE10", "erank")
UPDATE_SETS = ("grad_all", "grad_wr", "update_all", "update_wr")
PRIMARY_CONV = "raw_covariance"


def cond_label(cond):
    a, o = cond.split("_")
    return f"{ARCH_LABEL[a]} + {o.upper() if o == 'sgd' else 'Adam'}"


def cond_style(cond):
    a, o = cond.split("_")
    return dict(color=ARCH_COLOR[a], ls=OPT_STYLE[o], marker=OPT_MARK[o])


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #

def json_path(out, task, seed):
    return os.path.join(out, "json", f"s2_{task}_seed{seed}.json")


def run_single_seed(cfg: dict) -> str:
    """Worker: run one (task, seed).  An existing JSON is reused only if its stored configuration
    matches the requested one; a mismatch raises unless `force` is set. With `force`, an
    existing run is always recomputed."""
    import torch
    import s2
    path = json_path(cfg["out"], cfg["task"], cfg["seed"])
    ns = argparse.Namespace(**{k: v for k, v in cfg.items() if k not in ("threads", "force")})
    ns.out = os.path.join(cfg["out"], "json")
    if os.path.exists(path) and not cfg.get("force", False):
        with open(path) as f:
            stored = json.load(f).get("config")
        diffs = config_mismatch(stored, s2.expected_config(ns), s2.CONFIG_KEYS)
        if not diffs:
            return path
        raise RuntimeError(f"{path} exists with a different configuration ({'; '.join(diffs)}); "
                           f"use --force to recompute it or a different --out")
    if cfg.get("force", False) and os.path.exists(path):
        print(f"[S2] recomputing {os.path.basename(path)} (--force)", flush=True)
    torch.set_num_threads(int(cfg.get("threads", 1)))
    s2.run(ns)
    return path


# --------------------------------------------------------------------------- #
# Aggregation helpers
# --------------------------------------------------------------------------- #

def load_results(out: str) -> Dict[str, List[dict]]:
    """Load all per-run JSON files grouped by task; every run must carry a `config` block and all
    runs of a task must share it (seed excepted), otherwise a RuntimeError names the files."""
    groups: Dict[str, List[dict]] = {}
    for p in sorted(glob.glob(os.path.join(out, "json", "s2_*.json"))):
        with open(p) as f:
            r = json.load(f)
        if "config" not in r:
            raise RuntimeError(f"{p} has no configuration block (produced by an older version); re-run it")
        validate_analysis_version(r["config"], p)
        if set(r["per_condition"]) != set(r["config"]["conditions"]):
            raise RuntimeError(f"{p} has conditions inconsistent with its configuration; re-run it")
        expected = {int(c) for c in r["config"]["checkpoints"]}
        if any({int(c) for c in cond["per_ckpt"]} != expected for cond in r["per_condition"].values()):
            raise RuntimeError(f"{p} has checkpoints inconsistent with its configuration; re-run it")
        r["_path"] = p
        groups.setdefault(r["task"], []).append(r)
    for k, res in groups.items():
        res.sort(key=lambda r: r["seed"])
        validate_seed_list(r["seed"] for r in res)
        ref = res[0]
        for r in res[1:]:
            diffs = config_mismatch(r["config"], ref["config"], S2_CONFIG_KEYS)
            if diffs:
                raise RuntimeError(f"incompatible runs for task {k}: {os.path.basename(r['_path'])} vs "
                                   f"{os.path.basename(ref['_path'])} ({'; '.join(diffs)})")
    return groups


def conditions_of(results):
    conds = results[0]["config"]["conditions"]     # identical across the group (validated on load)
    return [c for c in COND_ORDER if c in conds]


def checkpoints_of(results, cond):
    return [int(c) for c in results[0]["config"]["checkpoints"]]


def per_seed_lag(results, cond, ckpt, key, stat="median"):
    lags = results[0]["lags"]
    A = np.full((len(results), len(lags)), np.nan)
    for i, r in enumerate(results):
        d = r["per_condition"].get(cond, {}).get("per_ckpt", {}).get(str(ckpt), {}).get("by_lag", {})
        for j, h in enumerate(lags):
            e = d.get(str(h), {}).get(key)
            A[i, j] = _f(e.get(stat)) if isinstance(e, dict) else _f(e)
    return np.asarray(lags), A


def per_seed_update(results, cond, ckpt, mset, conv, metric):
    vals = []
    for r in results:
        u = r["per_condition"].get(cond, {}).get("per_ckpt", {}).get(str(ckpt), {}).get("updates", {})
        vals.append(u.get(mset, {}).get(conv, {}).get(metric))
    return np.asarray([_f(v) for v in vals])


def per_seed_scalar(results, cond, ckpt, path):
    vals = []
    for r in results:
        d = r["per_condition"].get(cond, {}).get("per_ckpt", {}).get(str(ckpt), {})
        for k in path:
            d = d.get(k, {}) if isinstance(d, dict) else {}
        vals.append(d if not isinstance(d, dict) else None)
    return np.asarray([_f(v) for v in vals])


def curve_matrix(results, cond, key):
    n = min(len(r["per_condition"][cond][key]) for r in results)
    return np.asarray([r["per_condition"][cond][key][:n] for r in results], dtype=float)


def paired_log_ratio(results, cond_a, cond_b, ckpt, mset, conv, metric):
    """Paired nonnegative metrics: retain infinite log-ratios and count undefined pairs.

    The fraction above one is conditional on defined pairs (including +/-inf); n_total
    records all requested seeds. Log subtraction avoids overflow in the ratio itself.
    """
    a = per_seed_update(results, cond_a, ckpt, mset, conv, metric); b = per_seed_update(results, cond_b, ckpt, mset, conv, metric)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.where((a >= 0) & (b >= 0), np.log(a) - np.log(b), np.nan)
    d = across_seeds(lr)
    valid = ~np.isnan(lr)
    d["frac_gt_1"] = float(np.mean(lr[valid] > 0)) if valid.any() else np.nan
    return d


def paired_ratio_fields(d):
    """CSV fields for a log-ratio summary, including original seed support and infinities."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        med, lo, hi = (float(np.exp(d[key])) for key in ("median", "ci_lo", "ci_hi"))
    suffix = _counts(d)
    return {"n_seeds": d["n_total"], "n_valid": d["n"], "n_undefined": d["n_undefined"], "n_inf": d["n_inf"],
            "median_ratio": _g(med, 3) + suffix,
            "ci95_ratio": (f"({_g(lo, 3)}, {_g(hi, 3)})" if not np.isnan(lo) else "n/a") + suffix,
            "frac_seeds_ratio_gt_1": _g(d["frac_gt_1"], 3)}


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #

def write_tables(groups, out):
    rows_summary, rows_lag, rows_pairs = [], [], []
    for task, res in sorted(groups.items()):
        conds = conditions_of(res); lags = res[0]["lags"]
        for cond in conds:
            ckpts = checkpoints_of(res, cond)
            for c in ckpts:
                row = {"task": task, "condition": cond, "checkpoint": c, "n_seeds": len(res)}
                row["probe_loss"] = _fmt(across_seeds(per_seed_scalar(res, cond, c, ["probe_loss"]), boot=False))
                row["train_loss_last50"] = _fmt(across_seeds([np.mean(r["per_condition"][cond]["loss"][max(0, c - 50):c]) for r in res], boot=False)) if c > 0 else "n/a"
                row["gate_median"] = _fmt(across_seeds(per_seed_scalar(res, cond, c, ["gate_stats", "median"]), boot=False))
                for hk in ("eta_lt_1", "rel1_le_0.1", "rel0_le_0.1"):
                    row[f"horizon_{hk}"] = _fmt_ci(across_seeds(per_seed_scalar(res, cond, c, ["horizons", hk])))
                for mset in UPDATE_SETS:
                    for metric in METRICS:
                        row[f"{mset}_{PRIMARY_CONV}_{metric}"] = _fmt_ci(across_seeds(per_seed_update(res, cond, c, mset, PRIMARY_CONV, metric)))
                for conv in ("raw_second_moment", "normalized_covariance", "normalized_second_moment"):
                    for mset in ("grad_all", "update_all"):
                        row[f"{mset}_{conv}_AI10"] = _fmt_ci(across_seeds(per_seed_update(res, cond, c, mset, conv, "AI10")))
                        row[f"{mset}_{conv}_CE10"] = _fmt_ci(across_seeds(per_seed_update(res, cond, c, mset, conv, "CE10")))
                row["grad_row_norm_median"] = _fmt(across_seeds(per_seed_scalar(res, cond, c, ["updates", "grad_all", "row_norm", "median"]), boot=False))
                row["cosine_update_grad"] = _fmt(across_seeds(per_seed_scalar(res, cond, c, ["updates", "cosine_update_grad"]), boot=False))
                for key in ("frac_clipped", "frac_update_entries_near_resolution", "frac_update_entries_zero"):
                    row[key] = _fmt(across_seeds(per_seed_scalar(res, cond, c, ["updates", key]), boot=False))
                sgdc = per_seed_scalar(res, cond, c, ["updates", "sgd_consistency_rel"])
                row["sgd_consistency_rel_max"] = f"{np.nanmax(sgdc):.2e}" if np.any(np.isfinite(sgdc)) else "n/a"
                bp = [max(r["per_condition"][cond]["per_ckpt"][str(c)]["bptt_check"].values()) for r in res]
                row["bptt_max_rel_err"] = f"{max(bp):.2e}"
                gn = [np.max(r["per_condition"][cond]["grad_norm_preclip"]) for r in res]
                row["grad_norm_preclip_max"] = _fmt(across_seeds(gn, boot=False))
                rows_summary.append(row)
                for h in lags:
                    lrow = {"task": task, "condition": cond, "checkpoint": c, "lag": h, "n_seeds": len(res)}
                    for key in ([f"{m}_{k}" for m in MATRICES for k in ("AI5", "AI10", "AI20", "CE5", "CE10", "CE20", "erank")]
                                + ["offdiag_frac_M", "eta", "mu_exact", "mu_zero", "mu_hat", "rel0_vs_retention", "rel1_vs_retention",
                                   "rel_matrix_err_order1", "norm_M", "frac_exact_positive"]):
                        _, A = per_seed_lag(res, cond, c, key)
                        lrow[key] = _fmt(across_seeds(A[:, lags.index(h)], boot=False))
                    rows_lag.append(lrow)
        # paired comparisons
        for ca, cb in PAIRS:
            if ca in conds and cb in conds:
                for c in checkpoints_of(res, ca):
                    for mset in ("update_all", "update_wr", "grad_all"):
                        for metric in METRICS:
                            d = paired_log_ratio(res, ca, cb, c, mset, PRIMARY_CONV, metric)
                            rows_pairs.append({"task": task, "cond_a": ca, "cond_b": cb, "checkpoint": c, "matrix": mset, "metric": metric,
                                               **paired_ratio_fields(d)})
    _write_csv(os.path.join(out, "s2_summary.csv"), rows_summary)
    _write_csv(os.path.join(out, "s2_by_lag.csv"), rows_lag)
    _write_csv(os.path.join(out, "s2_paired_ratios.csv"), rows_pairs)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def fig_transport(plt, res, task, conds, ckpt, key, ylabel, path, logy=True, hline=None):
    lags = res[0]["lags"]
    fig, ax = plt.subplots()
    any_line = False
    for cond in conds:
        _, A = per_seed_lag(res, cond, ckpt, key)
        if np.all(np.isnan(A)):
            continue
        med, lo, hi = lag_summary(A)
        st = cond_style(cond)
        plot_series(ax, lags, med, lo, hi, color=st["color"], ls=st["ls"], marker=st["marker"], label=cond_label(cond), band_alpha=0.12)
        any_line = True
    if not any_line:
        plt.close(fig); return
    if hline is not None:
        ax.axhline(hline, color="gray", lw=0.8, ls="-.")
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("lag  $h = t-k$"); ax.set_ylabel(ylabel)
    ax.set_title(f"{task}, iter {ckpt}", fontsize=8)
    ax.legend(frameon=False, fontsize=6, ncol=2)
    _save(plt, fig, path)


def fig_update(plt, res, task, conds, mset, conv, metric, ylabel, path, logy=True):
    fig, ax = plt.subplots()
    for cond in conds:
        ckpts = checkpoints_of(res, cond)
        stats = [across_seeds(per_seed_update(res, cond, c, mset, conv, metric), boot=False) for c in ckpts]
        med = np.array([s["median"] for s in stats]); lo = np.array([s["q25"] for s in stats]); hi = np.array([s["q75"] for s in stats])
        if np.all(np.isnan(med)):
            continue
        st = cond_style(cond)
        fin = np.isfinite(med) & np.isfinite(lo) & np.isfinite(hi)
        x = np.asarray(ckpts, dtype=float)
        if fin.any():
            ax.errorbar(x[fin], med[fin], yerr=[np.maximum(med[fin] - lo[fin], 0), np.maximum(hi[fin] - med[fin], 0)], color=st["color"],
                        ls=st["ls"], marker=st["marker"], ms=3, capsize=2, lw=1, label=cond_label(cond))
        plot_series(ax, x, np.where(fin, np.nan, med), None, None, color=st["color"], ls=st["ls"], marker=st["marker"],
                    label=(None if fin.any() else cond_label(cond)), band=False)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("training iteration"); ax.set_ylabel(ylabel)
    ax.set_title(f"{task}", fontsize=8)
    ax.legend(frameon=False, fontsize=6, ncol=2)
    _save(plt, fig, path)


def fig_curves(plt, res, task, conds, key, ylabel, path):
    fig, ax = plt.subplots()
    for cond in conds:
        L = curve_matrix(res, cond, key)
        it = np.arange(1, L.shape[1] + 1)
        med, lo, hi = lag_summary(L)
        st = cond_style(cond)
        ax.plot(it, med, color=st["color"], ls=st["ls"], lw=0.9, label=cond_label(cond))
        ax.fill_between(it, lo, hi, color=st["color"], alpha=0.10, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("training iteration"); ax.set_ylabel(ylabel)
    ax.set_title(f"{task}", fontsize=8)
    ax.legend(frameon=False, fontsize=6, ncol=2)
    _save(plt, fig, path)


def make_figures(groups, out):
    plt = _plt()
    fdir = os.path.join(out, "figures"); os.makedirs(fdir, exist_ok=True)
    for task, res in sorted(groups.items()):
        conds = conditions_of(res)
        ckpts = checkpoints_of(res, conds[0]); final = ckpts[-1]
        for c in (ckpts[0], final):
            for mat in MATRICES:
                for metric, lab, logy in (("AI10", r"$\mathrm{AI}_{10}=\sigma_1/\sigma_{10}$", True), ("CE10", r"$\mathrm{CE}_{10}$", False),
                                          ("erank", "effective rank", False)):
                    name = {"M": r"$\mathcal{M}_{t,k}$", "diagM": r"$\mathrm{diag}(\mathcal{M}_{t,k})$", "Phi": r"$\Phi_{t,k}$"}[mat]
                    fig_transport(plt, res, task, conds, c, f"{mat}_{metric}", f"{lab} of {name}",
                                  os.path.join(fdir, f"s2_transport_{mat}_{metric}_{task}_iter{c}.png"), logy=logy)
            fig_transport(plt, res, task, conds, c, "offdiag_frac_M", r"off-diagonal fraction of $\mathcal{M}_{t,k}$",
                          os.path.join(fdir, f"s2_offdiag_{task}_iter{c}.png"), logy=False)
            fig_transport(plt, res, task, conds, c, "eta", r"$\eta_{t,k}$", os.path.join(fdir, f"s2_eta_{task}_iter{c}.png"), logy=True, hline=1.0)
            fig_transport(plt, res, task, conds, c, "norm_M", r"$\|\mathcal{M}_{t,k}\|_2$", os.path.join(fdir, f"s2_normM_{task}_iter{c}.png"), logy=True)
        for mset in UPDATE_SETS:
            for metric, lab, logy in (("AI10", r"$\mathrm{AI}_{10}$", True), ("CE10", r"$\mathrm{CE}_{10}$", False), ("erank", "effective rank", False)):
                what = {"grad_all": "per-sample gradients (all params)", "grad_wr": r"per-sample gradients ($W^r$)",
                        "update_all": "one-step updates (all params)", "update_wr": r"one-step updates ($W^r$)"}[mset]
                fig_update(plt, res, task, conds, mset, PRIMARY_CONV, metric, f"{lab}, {what}",
                           os.path.join(fdir, f"s2_update_{mset}_{metric}_{task}.png"), logy=logy)
        fig_update(plt, res, task, conds, "grad_all", "normalized_covariance", "AI10", r"$\mathrm{AI}_{10}$, normalized-row gradient covariance",
                   os.path.join(fdir, f"s2_update_grad_all_normalized_AI10_{task}.png"))
        fig_curves(plt, res, task, conds, "loss", "training MSE", os.path.join(fdir, f"s2_loss_{task}.png"))
        fig_curves(plt, res, task, conds, "grad_norm_preclip", r"gradient norm $\|g\|_2$ (pre-clip)", os.path.join(fdir, f"s2_gradnorm_{task}.png"))


def print_headline(groups):
    for task, res in sorted(groups.items()):
        conds = conditions_of(res)
        for cond in conds:
            final = checkpoints_of(res, cond)[-1]
            ai = across_seeds(per_seed_update(res, cond, final, "update_all", PRIMARY_CONV, "AI10"))
            ce = across_seeds(per_seed_update(res, cond, final, "update_all", PRIMARY_CONV, "CE10"))
            er = across_seeds(per_seed_update(res, cond, final, "update_all", PRIMARY_CONV, "erank"))
            pl = across_seeds(per_seed_scalar(res, cond, final, ["probe_loss"]), boot=False)
            print(f"{task:9s} {cond:15s} n={len(res):2d} iter {final}: probe loss {_fmt(pl)} | update AI10 {_fmt_ci(ai)} "
                  f"CE10 {_fmt_ci(ce)} erank {_fmt_ci(er)}")
        for ca, cb in PAIRS:
            if ca in conds and cb in conds:
                final = checkpoints_of(res, ca)[-1]
                d = paired_log_ratio(res, ca, cb, final, "update_all", PRIMARY_CONV, "AI10")
                fields = paired_ratio_fields(d)
                print(f"{task:9s} AI10 ratio {ca}/{cb} at iter {final}: {fields['median_ratio']} "
                      f"(95% CI {fields['ci95_ratio']}); defined seeds with ratio>1: {fields['frac_seeds_ratio_gt_1']}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="Multi-seed runner/aggregator for S2")
    ap.add_argument("--num-seeds", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--tasks", type=str, nargs="+", default=["adding", "delaysum"],
                    choices=["adding", "delaysum", "movingavg", "ar2", "psmnist", "narma10", "narma20"])
    ap.add_argument("--conditions", type=str, nargs="+", default=None)
    ap.add_argument("--T", type=int, default=120); ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--Bprobe", type=int, default=32); ap.add_argument("--M", type=int, default=256)
    ap.add_argument("--ni", type=int, default=6); ap.add_argument("--nh", type=int, default=64); ap.add_argument("--no", type=int, default=1)
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--checkpoints", type=str, default="0,400,800,1200")
    ap.add_argument("--lags", type=str, default=None); ap.add_argument("--sources", type=str, default=None)
    ap.add_argument("--n-sources", type=int, default=5)
    ap.add_argument("--lr_sgd", "--lr-sgd", dest="lr_sgd", type=float, default=1e-2)
    ap.add_argument("--lr_adam", "--lr-adam", dest="lr_adam", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--gate-bias", type=float, default=0.0)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--gpus", type=int, nargs="+", default=None,
                    help="visible CUDA indices; requires --device cuda; one spawned worker per GPU")
    ap.add_argument("--grad-chunk-size", type=int, default=1,
                    help="independent per-sample gradients per vmap chunk (1 = serial; try 16 on CUDA)")
    ap.add_argument("--float32", action="store_true", help="train and probe in float32 (default: float64)")
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--no-save-states", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run even if a matching JSON exists")
    ap.add_argument("--out", type=str, default="results/s2_robust")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    import s2
    args.tasks = list(dict.fromkeys(args.tasks))
    try:
        seeds = validate_seed_list(args.seeds if args.seeds is not None else range(1, args.num_seeds + 1))
    except ValueError as exc:
        ap.error(str(exc))
    if not args.plot_only:
        if args.threads < 1:
            ap.error("--threads must be positive")
        if args.grad_chunk_size < 1:
            ap.error("--grad-chunk-size must be positive")
        try:
            devices = execution_devices(args.device, args.gpus, args.workers, args.float32)
        except ValueError as exc:
            ap.error(str(exc))
        if "psmnist" in args.tasks:
            if args.T != 784:
                ap.error("psMNIST requires --T 784; run it separately from the shorter synthetic tasks")
            s2.ensure_mnist_downloaded()
        cfgs = [dict(task=task, seed=seed, conditions=args.conditions, T=args.T, B=args.B, Bprobe=args.Bprobe, M=args.M, ni=args.ni,
                     nh=args.nh, no=args.no, iters=args.iters, checkpoints=args.checkpoints, lags=args.lags or s2.DEFAULT_LAGS,
                     sources=args.sources, n_sources=args.n_sources, lr_sgd=args.lr_sgd, lr_adam=args.lr_adam, grad_clip=args.grad_clip,
                     gate_bias=args.gate_bias, device=args.device, float32=args.float32, no_save_states=args.no_save_states,
                     grad_chunk_size=args.grad_chunk_size,
                     verbose=(len(devices) == 1), out=args.out, threads=args.threads, force=args.force)
                for task in args.tasks for seed in seeds]
        print(f"[S2] {len(cfgs)} runs ({len(args.tasks)} tasks x {len(seeds)} seeds; conditions: {args.conditions or 'all six'}), devices={devices}", flush=True)
        os.makedirs(os.path.join(args.out, "json"), exist_ok=True)
        for i, p in enumerate(run_jobs(run_single_seed, cfgs, devices)):
            print(f"[S2] done {i + 1}/{len(cfgs)}: {os.path.basename(p)}", flush=True)

    groups = load_results(args.out)
    if not groups:
        ap.error(f"no S2 JSON results found under {os.path.join(args.out, 'json')}")
    write_tables(groups, args.out)
    make_figures(groups, args.out)
    print_headline(groups)
    print(f"[S2] tables and figures written under {args.out}")


if __name__ == "__main__":
    main()
