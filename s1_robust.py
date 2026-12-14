#!/usr/bin/env python3
"""
s1_robust.py -- multi-seed runner and aggregator for S1 (effective learning rates along training).

Runs s1.run for every (task, model, regime, seed), stores one JSON per run under
<out>/json/, and aggregates across seeds into CSV tables and single-panel PNG figures (400 dpi)
under <out>/figures/.

Uncertainty quantification (used consistently in all outputs):
  * within a seed, every per-lag quantity is the nearest-rank median over the pooled (source,
    sequence, neuron) samples of the probe batch (quartiles are stored as well);
  * across seeds, we report the nearest-rank median of the per-seed values with the
    inter-quartile range (IQR, 25th-75th percentile) as the band / bracket;
  * headline scalars (horizons, MSE reductions, intervention deviations) additionally carry a
    95% bootstrap confidence interval of the across-seed median (seeds resampled with
    replacement, 10,000 resamples, percentile method).
Accounting: no seed, window, or neuron is excluded.  Infinite values (e.g. a relative error
whose reference is exactly zero, or an overflowed norm) are kept as +-inf in every quantile and
appear as off-scale markers in the figures; undefined values (0/0, unresolved singular-value
ratios) are excluded from quantiles but counted.  Every table cell whose valid count differs
from the total carries the counts "n=valid/total" (with the number of infinite values).
Cached per-run JSON files are reused only if their stored configuration matches the request.

Usage:
  python s1_robust.py --seeds 1 2 3 --tasks adding sinmix tailsum --models leaky scalar multigate \
                      --regimes current retention --out results/s1 --workers 4
  python s1_robust.py --plot-only --out results/s1
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from typing import Dict, List

import numpy as np
from s1 import SETTING_LABELS
from transport_probe import nearest_rank, validate_analysis_version
from experiment_runtime import execution_devices, run_jobs, validate_seed_list

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL_LABEL = {"leaky": "leaky (constant α)", "scalar": "scalar gate", "multigate": "multi-gate"}
MODEL_COLOR = {"leaky": "C0", "scalar": "C1", "multigate": "C2"}
REGIME_STYLE = {"current": "--", "retention": "-"}
ORDER_STYLE = {"exact": dict(color="k", ls="-", label=r"exact  $\mu^\star$"),
               "zero": dict(color="C0", ls="--", label=r"zeroth order  $\mu\gamma^{(0)}$"),
               "first": dict(color="C3", ls=":", label=r"first order  $\hat\mu^\star$")}
DPI = 400
N_BOOT = 10000


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #

def json_path(out, task, model, regime, seed):
    return os.path.join(out, "json", f"s1_{task}_{model}_{regime}_seed{seed}.json")


def run_single_seed(cfg: dict) -> str:
    """Worker: run one (task, model, regime, seed) and return the JSON path.  An existing JSON is
    reused only if its stored configuration matches the requested one; a mismatch raises unless
    `force` is set. With `force`, an existing run is always recomputed."""
    import torch  # noqa: F401  (imported here so that --plot-only works without torch)
    import s1
    cfg = {**cfg, "task": s1.canonical_task(cfg["task"])}
    path = json_path(cfg["out"], cfg["task"], cfg["model"], cfg["regime"], cfg["seed"])
    ns = argparse.Namespace(**{k: v for k, v in cfg.items() if k not in ("threads", "force")})
    ns.out = os.path.join(cfg["out"], "json")
    if os.path.exists(path) and not cfg.get("force", False):
        with open(path) as f:
            stored = json.load(f).get("config")
        diffs = s1.config_mismatch(stored, s1.expected_config(ns))
        if not diffs:
            return path
        raise RuntimeError(f"{path} exists with a different configuration ({'; '.join(diffs)}); "
                           f"use --force to recompute it or a different --out")
    if cfg.get("force", False) and os.path.exists(path):
        print(f"[S1] recomputing {os.path.basename(path)} (--force)", flush=True)
    torch.set_num_threads(int(cfg.get("threads", 1)))
    s1.run(ns)
    return path


# --------------------------------------------------------------------------- #
# Aggregation helpers (numpy only)
# --------------------------------------------------------------------------- #

def load_results(out: str, config_keys=None) -> Dict[tuple, List[dict]]:
    """Load all per-run JSON files and group them by (task, model, regime).  Every run must carry
    a `config` block and all runs of a group must share it (the seed is not part of it);
    otherwise a RuntimeError names the offending files."""
    from s1 import config_mismatch, CONFIG_KEYS
    keys = config_keys or CONFIG_KEYS
    groups: Dict[tuple, List[dict]] = {}
    for p in sorted(glob.glob(os.path.join(out, "json", "s1_*.json"))):
        with open(p) as f:
            r = json.load(f)
        if "config" not in r:
            raise RuntimeError(f"{p} has no configuration block (produced by an older version); re-run it")
        validate_analysis_version(r["config"], p)
        expected = {int(c) for c in r["config"]["checkpoints"]}
        if {int(c) for c in r["per_ckpt"]} != expected:
            raise RuntimeError(f"{p} has checkpoints inconsistent with its configuration; re-run it")
        r["_path"] = p
        groups.setdefault((r["task"], r["model"], r["regime"]), []).append(r)
    for k, res in groups.items():
        res.sort(key=lambda r: r["seed"])
        validate_seed_list(r["seed"] for r in res)
        ref = res[0]
        for r in res[1:]:
            diffs = config_mismatch(r["config"], ref["config"], keys)
            if diffs:
                raise RuntimeError(f"incompatible runs in group {k}: {os.path.basename(r['_path'])} vs "
                                   f"{os.path.basename(ref['_path'])} ({'; '.join(diffs)})")
    return groups


def _f(v):
    """JSON value -> float: None (undefined) -> nan; the strings "inf"/"-inf" -> +-inf."""
    if v is None:
        return np.nan
    if isinstance(v, str):
        return float(v)
    return float(v)


def across_seeds(vals, boot=True, rng=None) -> dict:
    """Nearest-rank median / IQR across seeds of one scalar per seed, with a bootstrap 95% CI of
    the median.  Infinite values are ranked (a median can be inf); undefined values (NaN) are
    excluded and counted: n = valid (finite or infinite), n_inf, n_undefined, n_total."""
    v = np.asarray([_f(x) for x in vals], dtype=float)
    und = np.isnan(v); v = v[~und]
    d = {"n": int(v.size), "n_inf": int(np.sum(np.isinf(v))), "n_undefined": int(und.sum()), "n_total": int(und.size),
         "median": np.nan, "q25": np.nan, "q75": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
    if v.size == 0:
        return d
    q = nearest_rank(v)
    d["q25"], d["median"], d["q75"] = float(q[0]), float(q[1]), float(q[2])
    if boot and v.size >= 2:
        rng = np.random.default_rng(0) if rng is None else rng
        idx = rng.integers(0, v.size, size=(N_BOOT, v.size))
        meds = np.sort(v[idx], axis=1)[:, min(v.size - 1, max(0, int(np.ceil(0.5 * v.size)) - 1))]
        d["ci_lo"], d["ci_hi"] = float(nearest_rank(meds, (2.5,))[0]), float(nearest_rank(meds, (97.5,))[0])
    return d


def per_seed_lag_values(results, ckpt, key, stat="median", which="by_lag_all"):
    """Array (n_seeds, n_lags) of per-seed statistics of `key` at `ckpt` for the tabulated lags."""
    lags = results[0]["lags"]
    A = np.full((len(results), len(lags)), np.nan)
    for i, r in enumerate(results):
        d = r["per_ckpt"].get(str(ckpt), {}).get(which, {})
        for j, h in enumerate(lags):
            e = d.get(str(h), {}).get(key)
            if isinstance(e, dict):
                A[i, j] = _f(e.get(stat))
            elif e is not None:
                A[i, j] = _f(e)
    return np.asarray(lags), A


def lag_summary(A):
    """Across-seed nearest-rank median / quartiles per column (NaN excluded, inf ranked)."""
    A = np.asarray(A, dtype=float)
    out = np.full((3, A.shape[1]), np.nan)
    for j in range(A.shape[1]):
        col = A[:, j]; col = col[~np.isnan(col)]
        if col.size:
            q = nearest_rank(col)
            out[:, j] = [q[1], q[0], q[2]]
    return out[0], out[1], out[2]


def per_seed_beyond_lag(results, ckpt, predictor, field):
    lags = results[0]["lags"]
    A = np.full((len(results), len(lags)), np.nan)
    for i, r in enumerate(results):
        d = r["per_ckpt"].get(str(ckpt), {}).get("beyond_lag", {})
        for j, h in enumerate(lags):
            e = d.get(str(h), {})
            if field == "mse_lag_only":
                A[i, j] = _f(e.get("mse_lag_only"))
            else:
                A[i, j] = _f(e.get(predictor, {}).get(field))
    return np.asarray(lags), A


def per_seed_intervention(results, delta, key, stat="median"):
    lags = results[0]["lags"]
    A = np.full((len(results), len(lags)), np.nan)
    for i, r in enumerate(results):
        d = r["intervention"].get(str(delta), {}).get("per_lag", {})
        for j, h in enumerate(lags):
            e = d.get(str(h), {}).get(key)
            A[i, j] = _f(e.get(stat)) if isinstance(e, dict) else _f(e)
    return np.asarray(lags), A


def per_seed_scalar(results, getter):
    return [getter(r) for r in results]


def loss_matrix(results):
    n = min(len(r["loss"]) for r in results)
    return np.asarray([r["loss"][:n] for r in results], dtype=float)


def deltas_of(results):
    return [str(d) for d in results[0]["intervention"].keys()]


def checkpoints_of(results):
    return sorted(int(c) for c in results[0]["config"]["checkpoints"])


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #

def _counts(d):
    """Suffix with the valid/total counts whenever something is undefined or infinite."""
    if d is None:
        return ""
    n, tot, ninf = d.get("n", 0), d.get("n_total", d.get("n", 0)), d.get("n_inf", 0)
    if n == tot and ninf == 0:
        return ""
    return f" n={n}/{tot}" + (f" ({ninf} inf)" if ninf else "")


def _g(x, digits):
    return "n/a" if x is None or np.isnan(x) else f"{x:.{digits}g}"


def _fmt(d, digits=3):
    if d is None or d.get("median") is None or np.isnan(d.get("median", np.nan)):
        return "n/a" + _counts(d)
    return f"{_g(d['median'], digits)} [{_g(d['q25'], digits)}, {_g(d['q75'], digits)}]" + _counts(d)


def _fmt_ci(d, digits=3):
    if d is None or d.get("median") is None or np.isnan(d.get("median", np.nan)):
        return "n/a" + _counts(d)
    if not np.isnan(d.get("ci_lo", np.nan)):
        return f"{_g(d['median'], digits)} ({_g(d['ci_lo'], digits)}, {_g(d['ci_hi'], digits)})" + _counts(d)
    return _g(d["median"], digits) + _counts(d)


def write_tables(groups, out):
    os.makedirs(out, exist_ok=True)
    rows_summary, rows_lag = [], []
    for (task, model, regime), res in sorted(groups.items()):
        lags = res[0]["lags"]; ckpts = checkpoints_of(res); final = ckpts[-1]
        for c in ckpts:
            row = {"task": task, "model": model, "regime": regime, "checkpoint": c, "n_seeds": len(res)}
            gs = lambda key: across_seeds([r["per_ckpt"][str(c)]["gate_stats"][key] for r in res], boot=False)
            row["gate_median"] = _fmt(gs("median")); row["gate_q05"] = _fmt(gs("q05")); row["gate_q95"] = _fmt(gs("q95"))
            row["gate_time_scale"] = _fmt(gs("implied_time_scale_median"))
            for hk in ("eta_lt_1", "rel1_le_0.1", "rel0_le_0.1", "rel1_le_0.5", "rel0_le_0.5", "matrix1_le_0.1"):
                row[f"horizon_{hk}"] = _fmt_ci(across_seeds([r["per_ckpt"][str(c)]["horizons"][hk] for r in res]))
            row["probe_loss"] = _fmt(across_seeds([r["per_ckpt"][str(c)].get("probe_loss") for r in res], boot=False))
            if c > 0:
                row["train_loss_last50"] = _fmt(across_seeds([np.mean(r["loss"][max(0, c - 50):c]) for r in res], boot=False))
            else:
                row["train_loss_last50"] = "n/a"
            for h in (4, 8, 16, 32):
                if h in lags:
                    for pred, fld, name in (("retention", "reduction_direct", "ret_direct"), ("retention", "reduction_ols", "ret_ols"),
                                            ("first_order", "reduction_direct", "first_direct"), ("first_order", "reduction_ols", "first_ols")):
                        _, A = per_seed_beyond_lag(res, c, pred, fld)
                        row[f"beyondlag_{name}_h{h}"] = _fmt_ci(across_seeds(A[:, lags.index(h)]))
                    _, A = per_seed_lag_values(res, c, "frac_exact_positive")
                    row[f"frac_exact_positive_h{h}"] = _fmt(across_seeds(A[:, lags.index(h)], boot=False))
            ts = [r["per_ckpt"][str(c)].get("timescales", {}) for r in res]
            row["timescale_frac_fittable"] = _fmt(across_seeds([t.get("frac_fittable") for t in ts], boot=False))
            row["timescale_log_ratio_tau"] = _fmt(across_seeds([t.get("log_ratio_tau", {}).get("median") for t in ts], boot=False))
            if c == final:
                for dlt in deltas_of(res):
                    for h in (4, 16):
                        if h in lags:
                            for key in ("abs_dev_pred0", "abs_dev_pred1"):
                                _, A = per_seed_intervention(res, dlt, key)
                                row[f"interv_d{dlt}_{key}_h{h}"] = _fmt_ci(across_seeds(A[:, lags.index(h)]))
                            _, A = per_seed_intervention(res, dlt, "sign_agreement_pred0", stat=None)
                            row[f"interv_d{dlt}_sign_agree_h{h}"] = _fmt(across_seeds(A[:, lags.index(h)], boot=False))
                row["bptt_max_rel_err"] = f"{max(max(r['bptt_check'].values()) for r in res):.2e}"
            rows_summary.append(row)
            # per-lag table
            for h in lags:
                lrow = {"task": task, "model": model, "regime": regime, "checkpoint": c, "lag": h, "n_seeds": len(res)}
                for key in ("mu_exact", "mu_zero", "mu_hat", "rel0_vs_retention", "rel1_vs_retention", "rel1_vs_exact",
                            "eta", "kappa", "offdiag_frac_M", "rel_matrix_err_order0", "rel_matrix_err_order1"):
                    _, A = per_seed_lag_values(res, c, key)
                    lrow[key] = _fmt(across_seeds(A[:, lags.index(h)], boot=False))
                _, A = per_seed_lag_values(res, c, "frac_exact_positive")
                lrow["frac_exact_positive"] = _fmt(across_seeds(A[:, lags.index(h)], boot=False))
                for pred, fld, name in (("retention", "reduction_direct", "ret_direct"), ("retention", "reduction_ols", "ret_ols"),
                                        ("first_order", "reduction_direct", "first_direct"), ("first_order", "reduction_ols", "first_ols"),
                                        ("retention", "r2_direct_held", "ret_r2_held"), ("first_order", "r2_direct_held", "first_r2_held")):
                    _, A = per_seed_beyond_lag(res, c, pred, fld)
                    lrow[f"beyondlag_{name}"] = _fmt_ci(across_seeds(A[:, lags.index(h)]))
                if c == final:
                    for dlt in deltas_of(res):
                        for key in ("measured_logratio", "pred0_logratio", "pred1_logratio", "abs_dev_pred0", "abs_dev_pred1"):
                            _, A = per_seed_intervention(res, dlt, key)
                            lrow[f"interv_d{dlt}_{key}"] = _fmt(across_seeds(A[:, lags.index(h)], boot=False))
                rows_lag.append(lrow)
    _write_csv(os.path.join(out, "s1_summary.csv"), rows_summary)
    _write_csv(os.path.join(out, "s1_by_lag.csv"), rows_lag)


def _write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


# --------------------------------------------------------------------------- #
# Figures (one panel per file)
# --------------------------------------------------------------------------- #

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "legend.fontsize": 8, "figure.figsize": (3.6, 2.8)})
    return plt


def _save(plt, fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_series(ax, x, med, lo, hi, color, ls="-", marker="o", ms=2.5, lw=1.0, label=None, band=True, band_alpha=0.25):
    """Plot a lag series with its band; finite points are drawn normally, +inf medians are
    marked with an upward triangle at the top of the axes and -inf with a downward one at the
    bottom (off-scale markers), so that infinite statistics are visible rather than dropped."""
    import matplotlib.transforms as mtransforms
    x = np.asarray(x, dtype=float); med = np.asarray(med, dtype=float)
    fin = np.isfinite(med)
    if fin.any():
        ax.plot(x[fin], med[fin], color=color, ls=ls, marker=marker, ms=ms, lw=lw, label=label)
        if band and lo is not None and hi is not None:
            lo = np.asarray(lo, dtype=float); hi = np.asarray(hi, dtype=float)
            ok = fin & np.isfinite(lo) & np.isfinite(hi)
            if ok.any():
                ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=band_alpha, lw=0)
    elif label is not None:
        ax.plot([], [], color=color, ls=ls, marker=marker, ms=ms, lw=lw, label=label)
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    pos = np.isposinf(med); neg = np.isneginf(med)
    if pos.any():
        ax.plot(x[pos], np.full(pos.sum(), 0.985), transform=trans, color=color, marker="^", ls="none", ms=5, clip_on=False)
    if neg.any():
        ax.plot(x[neg], np.full(neg.sum(), 0.015), transform=trans, color=color, marker="v", ls="none", ms=5, clip_on=False)


def fig_profile(plt, res, task, model, regime, ckpt, path):
    lags = res[0]["lags"]; mu = res[0]["mu"]
    fig, ax = plt.subplots()
    for key, st in (("mu_exact", "exact"), ("mu_zero", "zero"), ("mu_hat", "first")):
        _, A = per_seed_lag_values(res, ckpt, key)
        med, lo, hi = lag_summary(A / mu)
        _, Aq25 = per_seed_lag_values(res, ckpt, key, stat="q25"); _, Aq75 = per_seed_lag_values(res, ckpt, key, stat="q75")
        wlo, _, _ = lag_summary(Aq25 / mu); whi, _, _ = lag_summary(Aq75 / mu)
        s = ORDER_STYLE[st]
        plot_series(ax, lags, med, lo, hi, color=s["color"], ls=s["ls"], label=s["label"])
        ok = np.isfinite(wlo) & np.isfinite(whi)
        if ok.any():
            ax.fill_between(np.asarray(lags)[ok], wlo[ok], whi[ok], color=s["color"], alpha=0.08, lw=0)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xscale("log")
    ax.set_xlabel("lag  $h = t-k$")
    ax.set_ylabel(r"diagonal coefficient / $\mu$")
    ax.set_title(f"{task}, {MODEL_LABEL[model]}\n{SETTING_LABELS[regime]}, iter {ckpt}", fontsize=8)
    ax.legend(frameon=False)
    _save(plt, fig, path)


def fig_relerr(plt, res, task, model, regime, ckpt, path):
    lags = res[0]["lags"]
    fig, ax = plt.subplots()
    for key, st, lab in (("rel0_vs_retention", "zero", r"$|\mu^\star-\mu\gamma^{(0)}| / \mu\gamma^{(0)}$"),
                         ("rel1_vs_retention", "first", r"$|\mu^\star-\hat\mu^\star| / \mu\gamma^{(0)}$")):
        _, A = per_seed_lag_values(res, ckpt, key)
        med, lo, hi = lag_summary(A)
        s = ORDER_STYLE[st]
        plot_series(ax, lags, med, lo, hi, color=s["color"], ls=s["ls"], label=lab)
    ax.axhline(0.1, color="gray", lw=0.8, ls="-.")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("lag  $h = t-k$"); ax.set_ylabel("relative error")
    ax.set_title(f"{task}, {MODEL_LABEL[model]}\n{SETTING_LABELS[regime]}, iter {ckpt}", fontsize=8)
    ax.legend(frameon=False)
    _save(plt, fig, path)


def fig_regime(plt, res, task, model, regime, ckpt, path, key="eta"):
    lags = res[0]["lags"]
    fig, ax = plt.subplots()
    _, A = per_seed_lag_values(res, ckpt, key)
    med, lo, hi = lag_summary(A)
    plot_series(ax, lags, med, lo, hi, color=MODEL_COLOR[model])
    if key == "eta":
        ax.axhline(1.0, color="gray", lw=0.8, ls="-."); ax.set_ylabel(r"$\eta_{t,k}=\sum_j \|\mathcal{R}_j\|/\|\mathcal{T}_j\|$")
    elif key == "kappa":
        ax.set_ylabel(r"$\kappa^{(i)}_{t,k} = A_{t,k}/\gamma^{(0,i)}_{t,k}$")
    elif key == "offdiag_frac_M":
        ax.set_ylabel(r"off-diagonal fraction of $\mathcal{M}_{t,k}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("lag  $h = t-k$")
    ax.set_title(f"{task}, {MODEL_LABEL[model]}\n{SETTING_LABELS[regime]}, iter {ckpt}", fontsize=8)
    _save(plt, fig, path)


def fig_beyond_lag(plt, res, task, model, regime, ckpt, path):
    """Held-out MSE reduction vs the lag-only constant.  The reduction is bounded above by 1 but
    not below; the vertical range adapts to the data (symmetric-log below -1 when needed) and
    infinite values are drawn as off-scale markers."""
    lags = res[0]["lags"]
    fig, ax = plt.subplots()
    ymin = -1.0
    for pred, fld, st, lab in (("retention", "reduction_direct", "zero", r"$\mu\gamma^{(0)}$ (no fit)"),
                               ("retention", "reduction_ols", "zero", r"$\mu\gamma^{(0)}$ (OLS)"),
                               ("first_order", "reduction_direct", "first", r"$\hat\mu^\star$ (no fit)"),
                               ("first_order", "reduction_ols", "first", r"$\hat\mu^\star$ (OLS)")):
        _, A = per_seed_beyond_lag(res, ckpt, pred, fld)
        if not np.any(np.isfinite(A)) and not np.any(np.isinf(A)):
            continue
        med, lo, hi = lag_summary(A)
        s = ORDER_STYLE[st]
        plot_series(ax, lags, med, lo, hi, color=s["color"], ls=(s["ls"] if fld == "reduction_direct" else "-"),
                    marker=("o" if fld == "reduction_direct" else "s"), label=lab, band_alpha=0.15)
        fin = np.concatenate([lo[np.isfinite(lo)], med[np.isfinite(med)]])
        if fin.size:
            ymin = min(ymin, float(fin.min()))
    ax.axhline(0.0, color="gray", lw=0.8, ls="-.")
    if ymin < -3:
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_ylim(ymin * 1.5, 1.2)
    else:
        ax.set_ylim(ymin - 0.05 * (1.05 - ymin), 1.05)
    ax.set_xscale("log")
    ax.set_xlabel("lag  $h = t-k$"); ax.set_ylabel("held-out MSE reduction")
    ax.set_title(f"{task}, {MODEL_LABEL[model]}\n{SETTING_LABELS[regime]}, iter {ckpt}", fontsize=8)
    ax.legend(frameon=False, ncol=2, fontsize=6.5)
    _save(plt, fig, path)


def fig_intervention(plt, res, task, model, regime, path):
    lags = res[0]["lags"]
    fig, ax = plt.subplots()
    colors = {"-1.0": "C0", "1.0": "C3", "-1": "C0", "1": "C3"}
    for dlt in deltas_of(res):
        col = colors.get(dlt, "C4")
        for key, ls, mk, lab in (("measured_logratio", "-", "o", "measured"), ("pred0_logratio", "--", "s", "zeroth order"),
                                 ("pred1_logratio", ":", "^", "first order")):
            _, A = per_seed_intervention(res, dlt, key)
            med, lo, hi = lag_summary(A)
            plot_series(ax, lags, med, lo, hi, color=col, ls=ls, marker=mk, label=f"δ={float(dlt):+.0f}: {lab}",
                        band=(key == "measured_logratio"), band_alpha=0.2)
    ax.axhline(0.0, color="gray", lw=0.8, ls="-.")
    ax.set_xscale("log")
    ax.set_xlabel("lag  $h = t-k$"); ax.set_ylabel(r"change of $\log \mu^\star$ under gate shift")
    ax.set_title(f"{task}, {MODEL_LABEL[model]}\n{SETTING_LABELS[regime]}, final iter", fontsize=8)
    ax.legend(frameon=False, ncol=2, fontsize=6.5)
    _save(plt, fig, path)


def fig_gates(plt, groups, task, regime, path):
    """Across-seed median and IQR of each seed's pooled gate median."""
    fig, ax = plt.subplots()
    for model in ("leaky", "scalar", "multigate"):
        res = groups.get((task, model, regime))
        if not res:
            continue
        ckpts = checkpoints_of(res)
        stats = [across_seeds([r["per_ckpt"][str(c)]["gate_stats"]["median"] for r in res], boot=False) for c in ckpts]
        med, q25, q75 = ([s[key] for s in stats] for key in ("median", "q25", "q75"))
        plot_series(ax, ckpts, med, q25, q75, color=MODEL_COLOR[model], ms=3,
                    label=MODEL_LABEL[model], band_alpha=0.2)
    ax.set_xlabel("training iteration"); ax.set_ylabel("update gate  $g$")
    ax.set_title(f"{task}, {SETTING_LABELS[regime]}", fontsize=8)
    ax.legend(frameon=False)
    _save(plt, fig, path)


def fig_horizons(plt, groups, task, regime, path):
    fig, ax = plt.subplots()
    for model in ("leaky", "scalar", "multigate"):
        res = groups.get((task, model, regime))
        if not res:
            continue
        ckpts = checkpoints_of(res)
        for hk, ls, lab in (("rel1_le_0.1", "-", "first order"), ("rel0_le_0.1", "--", "zeroth order")):
            stats = [across_seeds([r["per_ckpt"][str(c)]["horizons"][hk] for r in res], boot=False) for c in ckpts]
            med = np.array([s["median"] for s in stats]); lo = np.array([s["q25"] for s in stats]); hi = np.array([s["q75"] for s in stats])
            ax.errorbar(ckpts, med, yerr=[med - lo, hi - med], color=MODEL_COLOR[model], ls=ls, marker="o", ms=3,
                        capsize=2, lw=1, label=f"{MODEL_LABEL[model]}, {lab}")
    ax.set_xlabel("training iteration"); ax.set_ylabel("horizon (rel. error ≤ 0.1)")
    ax.set_title(f"{task}, {SETTING_LABELS[regime]}", fontsize=8)
    ax.legend(frameon=False, fontsize=6, ncol=1, loc="best")
    _save(plt, fig, path)


def fig_loss(plt, groups, task, path):
    fig, ax = plt.subplots()
    for model in ("leaky", "scalar", "multigate"):
        for regime in ("current", "retention"):
            res = groups.get((task, model, regime))
            if not res:
                continue
            L = loss_matrix(res)
            it = np.arange(1, L.shape[1] + 1)
            med, lo, hi = lag_summary(L)
            ax.plot(it, med, color=MODEL_COLOR[model], ls=REGIME_STYLE[regime], lw=1, label=f"{MODEL_LABEL[model]}, {SETTING_LABELS[regime]}")
            ax.fill_between(it, lo, hi, color=MODEL_COLOR[model], alpha=0.12, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("training iteration"); ax.set_ylabel("training MSE")
    ax.set_title(f"{task}: learning curves", fontsize=8)
    ax.legend(frameon=False, fontsize=6, ncol=1, loc="best")
    _save(plt, fig, path)


def make_figures(groups, out):
    plt = _plt()
    fdir = os.path.join(out, "figures"); os.makedirs(fdir, exist_ok=True)
    for (task, model, regime), res in sorted(groups.items()):
        ckpts = checkpoints_of(res); final = ckpts[-1]
        for c in (ckpts[0], final):
            fig_profile(plt, res, task, model, regime, c, os.path.join(fdir, f"s1_profile_{task}_{model}_{regime}_iter{c}.png"))
            fig_relerr(plt, res, task, model, regime, c, os.path.join(fdir, f"s1_relerr_{task}_{model}_{regime}_iter{c}.png"))
            fig_beyond_lag(plt, res, task, model, regime, c, os.path.join(fdir, f"s1_beyondlag_{task}_{model}_{regime}_iter{c}.png"))
        for key in ("eta", "kappa", "offdiag_frac_M"):
            fig_regime(plt, res, task, model, regime, final, os.path.join(fdir, f"s1_{key}_{task}_{model}_{regime}_iter{final}.png"), key=key)
        fig_intervention(plt, res, task, model, regime, os.path.join(fdir, f"s1_intervention_{task}_{model}_{regime}.png"))
    tasks = sorted(set(k[0] for k in groups)); regimes = sorted(set(k[2] for k in groups))
    for task in tasks:
        fig_loss(plt, groups, task, os.path.join(fdir, f"s1_loss_{task}.png"))
        for regime in regimes:
            if any((task, m, regime) in groups for m in MODEL_LABEL):
                fig_gates(plt, groups, task, regime, os.path.join(fdir, f"s1_gates_{task}_{regime}.png"))
                fig_horizons(plt, groups, task, regime, os.path.join(fdir, f"s1_horizons_{task}_{regime}.png"))


def print_headline(groups):
    for (task, model, regime), res in sorted(groups.items()):
        ckpts = checkpoints_of(res); final = ckpts[-1]; lags = res[0]["lags"]
        h1 = across_seeds([r["per_ckpt"][str(final)]["horizons"]["rel1_le_0.1"] for r in res])
        h0 = across_seeds([r["per_ckpt"][str(final)]["horizons"]["rel0_le_0.1"] for r in res])
        he = across_seeds([r["per_ckpt"][str(final)]["horizons"]["eta_lt_1"] for r in res])
        g = across_seeds([r["per_ckpt"][str(final)]["gate_stats"]["median"] for r in res], boot=False)
        msg = (f"{task:8s} {model:9s} {SETTING_LABELS[regime]:24s} n={len(res):2d} | gate {g['median']:.3f} | horizons (iter {final}): "
               f"eta<1 {_fmt_ci(he)}, rel1<=0.1 {_fmt_ci(h1)}, rel0<=0.1 {_fmt_ci(h0)}")
        if 8 in lags:
            _, A = per_seed_beyond_lag(res, final, "retention", "reduction_direct")
            msg += f" | beyond-lag(h=8, retention) {_fmt_ci(across_seeds(A[:, lags.index(8)]))}"
        print(msg)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="Multi-seed runner/aggregator for S1")
    ap.add_argument("--num-seeds", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--tasks", type=str, nargs="+", default=["adding", "sinmix", "tailsum"], choices=["adding", "recall", "sinmix", "tailsum", "short"],
                    help="short is a compatibility alias for tailsum")
    ap.add_argument("--models", type=str, nargs="+", default=["leaky", "scalar", "multigate"], choices=["leaky", "scalar", "multigate"])
    ap.add_argument("--regimes", type=str, nargs="+", default=["current", "retention"], choices=["current", "retention"],
                    help="settings: current = comparison; retention = retention-biased")
    ap.add_argument("--alpha", type=float, default=None); ap.add_argument("--gate-bias", type=float, default=None)
    ap.add_argument("--T", type=int, default=80); ap.add_argument("--Btrain", type=int, default=64)
    ap.add_argument("--Bprobe", type=int, default=64); ap.add_argument("--ni", type=int, default=4)
    ap.add_argument("--Beval", type=int, default=4096, help="independent task-evaluation sequences, tailsum only")
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--nh", type=int, default=64); ap.add_argument("--no", type=int, default=1)
    ap.add_argument("--mu", type=float, default=1e-2); ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--checkpoints", type=str, default="0,50,200,400,600,800")
    ap.add_argument("--lags", type=str, default=None); ap.add_argument("--sources", type=str, default=None)
    ap.add_argument("--deltas", type=str, default="-1,1")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--gpus", type=int, nargs="+", default=None,
                    help="visible CUDA indices; requires --device cuda; one spawned worker per GPU")
    ap.add_argument("--float32", action="store_true", help="train and probe in float32 (default: float64)")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes over runs")
    ap.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    ap.add_argument("--no-save-states", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run even if the JSON exists")
    ap.add_argument("--out", type=str, default="results/s1")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    import s1
    args.tasks = list(dict.fromkeys(s1.canonical_task(t) for t in args.tasks))
    args.models = list(dict.fromkeys(args.models))
    args.regimes = list(dict.fromkeys(args.regimes))
    try:
        seeds = validate_seed_list(args.seeds if args.seeds is not None else range(1, args.num_seeds + 1))
    except ValueError as exc:
        ap.error(str(exc))
    if not args.plot_only:
        if args.threads < 1:
            ap.error("--threads must be positive")
        try:
            devices = execution_devices(args.device, args.gpus, args.workers, args.float32)
        except ValueError as exc:
            ap.error(str(exc))
        cfgs = []
        for task in args.tasks:
            for model in args.models:
                for regime in args.regimes:
                    for seed in seeds:
                        cfgs.append(dict(task=task, model=model, regime=regime, seed=seed, alpha=args.alpha, gate_bias=args.gate_bias,
                                         T=args.T, Btrain=args.Btrain, Bprobe=args.Bprobe, ni=args.ni, nh=args.nh, no=args.no,
                                         mu=args.mu, steps=args.steps, checkpoints=args.checkpoints,
                                         Beval=args.Beval, eval_batch_size=args.eval_batch_size,
                                         lags=args.lags or s1.DEFAULT_LAGS, sources=args.sources or s1.DEFAULT_SOURCES,
                                         deltas=args.deltas, device=args.device, float32=args.float32, no_save_states=args.no_save_states,
                                         verbose=(len(devices) == 1), out=args.out, threads=args.threads, force=args.force))
        print(f"[S1] {len(cfgs)} runs ({len(args.tasks)} tasks x {len(args.models)} models x {len(args.regimes)} regimes x {len(seeds)} seeds), "
              f"devices={devices}", flush=True)
        os.makedirs(os.path.join(args.out, "json"), exist_ok=True)
        for i, p in enumerate(run_jobs(run_single_seed, cfgs, devices)):
            print(f"[S1] done {i + 1}/{len(cfgs)}: {os.path.basename(p)}", flush=True)

    groups = load_results(args.out)
    if not groups:
        ap.error(f"no S1 JSON results found under {os.path.join(args.out, 'json')}")
    write_tables(groups, args.out)
    make_figures(groups, args.out)
    print_headline(groups)
    print(f"[S1] tables and figures written under {args.out}")


if __name__ == "__main__":
    main()
