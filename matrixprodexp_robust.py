#!/usr/bin/env python3
"""
matrixprodexp_robust.py -- Multi-seed runner for the Jacobian-product expansion validation.

Runs matrixprodexp_check.run_one for every (gate kind, regime, seed), stores the per-seed
outputs under <out>/per_seed/seed<k>/, and aggregates across seeds:

  * lag profiles (matrix errors, coefficient errors, eta, A, kappa, bound tightness,
    positivity fractions): median and interquartile range over seeds x sources,
    plus min/max;
  * eps sweeps (truncation errors, C2, C3): median and IQR over seeds;
  * per-step ratios r_j pooled over seeds;
  * validated horizons (largest tabulated lag with eta < 1, coefficient error <= 0.1 / 0.5)
    reported per seed and summarized by median and minimum;
  * agreement with direct differentiation (one-step Jacobians, ordered transport) as the
    maximum error over seeds, and the reversed-order control as the minimum error over
    seeds (it must stay large).  Direct differentiation uses torch autograd when torch is
    installed and central finite differences otherwise (see matrixprodexp_check.py).

No seed is excluded by an outlier filter. Seeds where
the approximation fails are part of the result, and the min/max columns show them.
Bound percentiles include values that overflow float64, using their saved logarithms
and arithmetic (not geometric) interpolation. Norm/bound plots use log coordinates.

Usage:
  python matrixprodexp_robust.py --num-seeds 20 --out results/matrixprodexp_retention
  python matrixprodexp_robust.py --seeds 0 1 2 --gates scalar multi --gate-bias -3 0
  python matrixprodexp_robust.py --plot-only --out results/matrixprodexp_retention
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matrixprodexp_check as mpc
from experiment_runtime import validate_seed_list

LAG_KEYS = ["norm_M", "norm_Phi", "norm_K1", "norm_E2", "rel_matrix_err_order0", "rel_matrix_err_order1",
            "offdiag_fraction_M", "offdiag_fraction_K1", "A", "log_A", "eta", "bound_K1", "bound_E2", "log_bound_K1", "log_bound_E2",
            "K1_over_bound", "E2_over_bound", "frac_exact_positive", "frac_hat_positive",
            "mu_exact_median", "mu_zero_median", "mu_hat_median",
            "rel_err_order0_vs_retention_median", "rel_err_order1_vs_retention_median",
            "rel_err_order1_vs_exact_median", "slowest_rel_err_order1_vs_retention",
            "kappa_median", "kappa_max", "gamma1_over_gamma0_median"]
HORIZON_KEYS = ["lag_eta_lt_1", "lag_eta_lt_log2", "lag_coef_order0_rel_err_le_0.1",
                "lag_coef_order1_rel_err_le_0.1", "lag_coef_order0_rel_err_le_0.5",
                "lag_coef_order1_rel_err_le_0.5", "lag_matrix_order1_rel_err_le_0.1"]
BOUND_KEYS = ("bound_K1", "bound_E2")
BOUND_EXTRA_STATS = ("log_median", "log_q25", "log_q75", "log_min", "log_max",
                     "n", "n_overflow", "n_unavailable")


def _stats(values):
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return {"median": None, "q25": None, "q75": None, "min": None, "max": None, "n": 0}
    return {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)),
            "q75": float(np.percentile(v, 75)), "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def aggregate(prefix, per_seed, lags, outdir, make_plots=True):
    """per_seed: list of dicts loaded from <prefix>_lag_profile.json (one per seed)."""
    seeds = [d["summary"]["seed"] for d in per_seed]
    # ---- lag profiles: pool records over seeds and sources ---- #
    lag_stats = {}
    for h in lags:
        recs = [r for d in per_seed for r in d["records"] if r["h"] == h]
        if not recs:
            continue
        lag_stats[h] = {key: _stats([r.get(key) for r in recs]) for key in LAG_KEYS}
        for key in BOUND_KEYS:
            lag_stats[h][key] = mpc.bound_statistics(recs, key)
        lag_stats[h]["n_windows"] = len(recs)
    # ---- eps sweeps ---- #
    eps = np.array(per_seed[0]["eps_sweep"]["eps"])
    err1 = np.array([d["eps_sweep"]["err1"] for d in per_seed]); err2 = np.array([d["eps_sweep"]["err2"] for d in per_seed])
    C2 = np.array([d["eps_sweep"]["C2"] for d in per_seed]); C3 = np.array([d["eps_sweep"]["C3"] for d in per_seed])
    # ---- per-step ratios pooled ---- #
    ratios_all = np.concatenate([np.array(d["per_step"]["ratio"], dtype=np.float64) for d in per_seed])
    ratios = ratios_all[np.isfinite(ratios_all)]           # empty when retention vanishes (alpha = 1)
    n_zero_ret = int(np.sum(~np.isfinite(ratios_all)))
    # ---- scalar summaries ---- #
    S = [d["summary"] for d in per_seed]
    identity_small_eps = [error for d in per_seed
                          for eps_value, error in zip(d["eps_sweep"]["eps"], d["eps_sweep"]["identity_rel_err"])
                          if 0 < eps_value <= 0.1 and np.isfinite(error)]
    agg = {
        "bound_statistics_method": "linear_percentiles_from_logs",
        "prefix": prefix, "seeds": seeds, "n_seeds": len(seeds), "lags": list(lags),
        "kind": S[0]["kind"], "alpha": S[0]["alpha"], "gate_bias": S[0]["gate_bias"],
        "gate_mean": _stats([s["gate_mean"] for s in S]),
        "max_abs_err_onestep_jacobian_vs_direct": max(s["max_abs_err_onestep_jacobian_vs_direct"] for s in S),
        "max_err_ordered_vs_direct": max(s["max_err_ordered_vs_direct"] for s in S if s["max_err_ordered_vs_direct"] is not None),
        "min_err_reversed_vs_direct": min(s["min_err_reversed_vs_direct"] for s in S if s["min_err_reversed_vs_direct"] is not None),
        "min_rel_err_reversed_vs_direct": min(s["min_rel_err_reversed_vs_direct"] for s in S if s["min_rel_err_reversed_vs_direct"] is not None),
        "max_rel_err_ordered_vs_direct": max(s["max_rel_err_ordered_vs_direct"] for s in S if s["max_rel_err_ordered_vs_direct"] is not None),
        "eps_identity_max_rel_err": max(s["eps_identity_max_rel_err"] for s in S),
        "eps_identity_max_rel_err_le_0p1": max(identity_small_eps) if identity_small_eps else None,
        "eps_slope_first_order": _stats([s["eps_slope_first_order"] for s in S]),
        "eps_slope_second_order": _stats([s["eps_slope_second_order"] for s in S]),
        "ratio_median": float(np.median(ratios)) if ratios.size else None,
        "ratio_p90": float(np.percentile(ratios, 90)) if ratios.size else None,
        "ratio_max": float(ratios.max()) if ratios.size else None,
        "n_steps_with_zero_retention": n_zero_ret,
        "bounds_violated_total": int(sum(s["bounds_violated"] for s in S)),
        "bounds_unavailable_total": int(sum(s.get("bounds_unavailable", 0) for s in S)),
        "bound_K1_overflow_total": sum(st["bound_K1"]["n_overflow"] for st in lag_stats.values()),
        "bound_E2_overflow_total": sum(st["bound_E2"]["n_overflow"] for st in lag_stats.values()),
        "n_windows_total": int(sum(s["n_windows"] for s in S)),
        "horizons": {k: {"per_seed": [s[k] for s in S], "median": float(np.median([s[k] for s in S])),
                         "min": int(min(s[k] for s in S)), "max": int(max(s[k] for s in S))} for k in HORIZON_KEYS},
        "lag_stats": {str(h): v for h, v in lag_stats.items()},
        "eps": eps.tolist(),
        "eps_err1_median": np.median(err1, 0).tolist(), "eps_err1_q25": np.percentile(err1, 25, 0).tolist(),
        "eps_err1_q75": np.percentile(err1, 75, 0).tolist(),
        "eps_err2_median": np.median(err2, 0).tolist(), "eps_err2_q25": np.percentile(err2, 25, 0).tolist(),
        "eps_err2_q75": np.percentile(err2, 75, 0).tolist(),
        "eps_C2_median": np.median(C2, 0).tolist(), "eps_C2_q25": np.percentile(C2, 25, 0).tolist(),
        "eps_C2_q75": np.percentile(C2, 75, 0).tolist(),
        "eps_C3_median": np.median(C3, 0).tolist(), "eps_C3_q25": np.percentile(C3, 25, 0).tolist(),
        "eps_C3_q75": np.percentile(C3, 75, 0).tolist(),
    }
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{prefix}_robust_data.json"), "w") as f:
        json.dump({"aggregate": agg, "per_seed_summaries": S}, f, indent=1)
    # summary CSV: one row per lag
    with open(os.path.join(outdir, f"{prefix}_robust_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k in ("n_seeds", "gate_mean", "max_abs_err_onestep_jacobian_vs_direct", "max_err_ordered_vs_direct",
                  "max_rel_err_ordered_vs_direct", "min_err_reversed_vs_direct", "min_rel_err_reversed_vs_direct",
                  "eps_identity_max_rel_err", "eps_identity_max_rel_err_le_0p1", "eps_slope_first_order",
                  "eps_slope_second_order", "ratio_median", "ratio_p90", "ratio_max", "n_steps_with_zero_retention",
                  "bounds_violated_total", "bounds_unavailable_total", "bound_K1_overflow_total",
                  "bound_E2_overflow_total", "n_windows_total"):
            v = agg[k]
            w.writerow([k, v["median"] if isinstance(v, dict) else v])
        for k, v in agg["horizons"].items():
            w.writerow([k + "_median_over_seeds", v["median"]]); w.writerow([k + "_min_over_seeds", v["min"]])
        w.writerow([])
        cols = ["h", "n_windows"] + [f"{key}_{st}" for key in LAG_KEYS for st in ("median", "q25", "q75", "min", "max")]
        cols += [f"{key}_{st}" for key in BOUND_KEYS for st in BOUND_EXTRA_STATS]
        w.writerow(cols)
        for h, st in lag_stats.items():
            w.writerow([h, st["n_windows"]] + [st[key][s] for key in LAG_KEYS for s in ("median", "q25", "q75", "min", "max")] +
                       [st[key][s] for key in BOUND_KEYS for s in BOUND_EXTRA_STATS])
    if agg["bound_K1_overflow_total"] or agg["bound_E2_overflow_total"]:
        print(f"[{prefix}] bounds above float64 range retained in statistics/plots: "
              f"K1={agg['bound_K1_overflow_total']}, E2={agg['bound_E2_overflow_total']} (not unavailable checks)")
    if make_plots:
        plots(prefix, agg, lag_stats, ratios, outdir)
    return agg


def _band(ax, h, st, key, label, style="-", color=None, log=True, log_coordinates=False):
    def get(hh, q):
        if log_coordinates:
            return mpc.statistic_log10(st[hh][key], q)
        v = st[hh][key][q]
        return np.nan if (v is None or not np.isfinite(v)) else v
    med = np.array([get(hh, "median") for hh in h]); lo = np.array([get(hh, "q25") for hh in h]); hi = np.array([get(hh, "q75") for hh in h])
    line = ax.plot(h, med, style, marker="o", ms=3, label=label, color=color)[0]
    ax.fill_between(h, lo, hi, alpha=0.18, color=line.get_color())
    if log_coordinates:
        mpc.format_log10_y(ax)
    elif log:
        mpc.set_log_y(ax)


def plots(prefix, agg, lag_stats, ratios, outdir):
    h = sorted(lag_stats.keys())
    # lag errors + bounds
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    _band(ax, h, lag_stats, "norm_M", r"$\|M_{t,k}\|_2$", log_coordinates=True)
    _band(ax, h, lag_stats, "norm_Phi", r"$\|\Phi_{t,k}\|_2$", "--", log_coordinates=True)
    _band(ax, h, lag_stats, "norm_K1", r"$\|K^{(1)}_{t,k}\|_2$", "-.", log_coordinates=True)
    _band(ax, h, lag_stats, "norm_E2", r"$\|E^{(\geq 2)}_{t,k}\|_2$", ":", log_coordinates=True)
    _band(ax, h, lag_stats, "bound_K1", r"bound $A\eta$", "-", color="gray", log_coordinates=True)
    _band(ax, h, lag_stats, "bound_E2", r"bound $A(e^\eta-1-\eta)$", "-", color="black", log_coordinates=True)
    ax.set_xlabel("lag $h$"); ax.set_ylabel("spectral norm (median, IQR over seeds and sources)")
    ax.set_title("Transport, expansion terms and bounds"); ax.legend(fontsize=7)
    ax = axes[1]
    _band(ax, h, lag_stats, "rel_matrix_err_order0", r"$\|M-\Phi\|/\|M\|$")
    _band(ax, h, lag_stats, "rel_matrix_err_order1", r"$\|E^{(\geq 2)}\|/\|M\|$")
    _band(ax, h, lag_stats, "rel_err_order0_vs_retention_median", r"$|\mu^*-\mu\gamma^{(0)}|/\mu\gamma^{(0)}$", "--")
    _band(ax, h, lag_stats, "rel_err_order1_vs_retention_median", r"$|\mu^*-\hat{\mu}^*|/\mu\gamma^{(0)}$", "--")
    _band(ax, h, lag_stats, "offdiag_fraction_M", r"off-diagonal fraction of $M$", ":")
    ax.axhline(1.0, color="gray", lw=0.8); ax.set_xlabel("lag $h$"); ax.set_ylabel("relative error")
    ax.set_title("Zeroth- and first-order errors"); ax.legend(fontsize=7)
    fig.suptitle(f"{prefix} ({agg['n_seeds']} seeds)"); fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{prefix}_robust_lag_errors.png"), dpi=200); plt.close(fig)
    # eta / kappa
    fig, ax = plt.subplots(figsize=(6, 4.2))
    _band(ax, h, lag_stats, "eta", r"$\eta_{t,k}$"); _band(ax, h, lag_stats, "A", r"$A_{t,k}$")
    _band(ax, h, lag_stats, "kappa_median", r"$\kappa^{(i)}$ median", "--"); _band(ax, h, lag_stats, "kappa_max", r"$\kappa^{(i)}$ max", "--")
    ax.axhline(1.0, color="gray", lw=0.8); ax.axhline(math.log(2), color="gray", lw=0.8, ls=":")
    ax.set_xlabel("lag $h$"); ax.set_title(f"Regime quantities: {prefix}"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, f"{prefix}_robust_eta_kappa.png"), dpi=200); plt.close(fig)
    # diagonal coefficients
    fig, ax = plt.subplots(figsize=(6, 4.2))
    _band(ax, h, lag_stats, "mu_exact_median", r"$\mu^{*(i)}$ (exact)", "-", log=False)
    _band(ax, h, lag_stats, "mu_zero_median", r"$\mu\gamma^{(0,i)}$", "--", log=False)
    _band(ax, h, lag_stats, "mu_hat_median", r"$\hat{\mu}^{*(i)}$", "-.", log=False)
    ax.set_yscale("symlog", linthresh=1e-6); ax.set_xlabel("lag $h$"); ax.set_ylabel("median over neurons")
    ax.set_title(f"Diagonal coefficients: {prefix}"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, f"{prefix}_robust_diag_coeff.png"), dpi=200); plt.close(fig)
    # eps sweep
    eps = np.array(agg["eps"])
    plt.figure(figsize=(5.2, 4))
    plt.loglog(eps, agg["eps_err1_median"], marker="o", color="C0", label=r"$\|F-T_1\|_2$ median")
    plt.fill_between(eps, agg["eps_err1_q25"], agg["eps_err1_q75"], alpha=0.2, color="C0")
    plt.loglog(eps, agg["eps_err2_median"], marker="s", color="C1", label=r"$\|F-T_2\|_2$ median")
    plt.fill_between(eps, agg["eps_err2_q25"], agg["eps_err2_q75"], alpha=0.2, color="C1")
    mpc.set_log_y(plt.gca())
    plt.xlabel(r"$\varepsilon$"); plt.ylabel("truncation error"); plt.title(f"Truncation error vs $\\varepsilon$: {prefix}")
    plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{prefix}_robust_error_vs_eps.png"), dpi=200); plt.close()
    plt.figure(figsize=(5.2, 4))
    plt.loglog(eps, agg["eps_C2_median"], marker="o", color="C0", label=r"$C_2(\varepsilon)$ median")
    plt.fill_between(eps, agg["eps_C2_q25"], agg["eps_C2_q75"], alpha=0.18, color="C0")
    plt.loglog(eps, agg["eps_C3_median"], marker="s", ls="--", color="C1", label=r"$C_3(\varepsilon)$ median")
    plt.fill_between(eps, agg["eps_C3_q25"], agg["eps_C3_q75"], alpha=0.12, color="C1")
    mpc.set_log_y(plt.gca())
    plt.xlabel(r"$\varepsilon$"); plt.ylabel("rescaled remainder"); plt.title(f"Rescaled remainders: {prefix}")
    plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{prefix}_robust_C2_C3_vs_eps.png"), dpi=200); plt.close()
    # ratio histogram
    plt.figure(figsize=(5, 3.8)); plt.hist(ratios, bins=40)
    plt.xlabel(r"$r_j=\|R_j\|_2/\|T_j\|_2$"); plt.ylabel("count (all seeds)")
    plt.title(f"Per-step ratios: {prefix}"); plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{prefix}_robust_ratio_hist.png"), dpi=200); plt.close()


def write_regime_summary(aggs, outdir):
    path = os.path.join(outdir, "regime_summary.csv")
    cols = ["prefix", "kind", "alpha", "gate_bias", "n_seeds", "gate_mean", "ratio_median", "ratio_p90",
            "max_err_onestep_jac", "max_rel_err_ordered", "min_rel_err_reversed_control", "eps_slope1", "eps_slope2",
            "bounds_violated", "bounds_unavailable", "bound_E2_overflow", "n_windows",
            "eps_identity_max_rel_err", "eps_identity_max_rel_err_le_0p1"] + [f"{k}_{s}" for k in HORIZON_KEYS for s in ("median", "min")]
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for a in aggs:
            w.writerow([a["prefix"], a["kind"], a["alpha"], a["gate_bias"], a["n_seeds"], a["gate_mean"]["median"],
                        a["ratio_median"], a["ratio_p90"], a["max_abs_err_onestep_jacobian_vs_direct"],
                        a["max_rel_err_ordered_vs_direct"], a["min_rel_err_reversed_vs_direct"],
                        a["eps_slope_first_order"]["median"], a["eps_slope_second_order"]["median"],
                        a["bounds_violated_total"], a["bounds_unavailable_total"], a["bound_E2_overflow_total"], a["n_windows_total"],
                        a["eps_identity_max_rel_err"], a["eps_identity_max_rel_err_le_0p1"]] +
                       [a["horizons"][k][s] for k in HORIZON_KEYS for s in ("median", "min")])
    print(f"\n=== Product-expansion accuracy summary ({len(aggs)} configurations) -> {path} ===")
    print(f"{'prefix':16s} {'g_mean':>7s} {'r_med':>7s} {'jac':>8s} {'ord':>8s} {'rev':>8s} {'s1':>5s} {'s2':>5s} "
          f"{'eta<1':>6s} {'c0<.1':>6s} {'c1<.1':>6s} {'c0<.5':>6s} {'c1<.5':>6s} {'viol':>5s} {'n/a':>5s}")

    def fmt(v, spec):
        return format(v, spec) if (v is not None and np.isfinite(v)) else " " * (int(spec.split(".")[0].lstrip("0")) - 3) + "nan"

    for a in aggs:
        H = a["horizons"]
        print(f"{a['prefix']:16s} {fmt(a['gate_mean']['median'], '7.3f')} {fmt(a['ratio_median'], '7.3f')} "
              f"{fmt(a['max_abs_err_onestep_jacobian_vs_direct'], '8.1e')} {fmt(a['max_rel_err_ordered_vs_direct'], '8.1e')} "
              f"{fmt(a['min_rel_err_reversed_vs_direct'], '8.1e')} {fmt(a['eps_slope_first_order']['median'], '5.2f')} "
              f"{fmt(a['eps_slope_second_order']['median'], '5.2f')} "
              f"{H['lag_eta_lt_1']['median']:6.0f} {H['lag_coef_order0_rel_err_le_0.1']['median']:6.0f} "
              f"{H['lag_coef_order1_rel_err_le_0.1']['median']:6.0f} {H['lag_coef_order0_rel_err_le_0.5']['median']:6.0f} "
              f"{H['lag_coef_order1_rel_err_le_0.5']['median']:6.0f} {a['bounds_violated_total']:5d} {a['bounds_unavailable_total']:5d}")
    print("columns: median gate value; median per-step ratio r_j; max one-step Jacobian error vs direct differentiation; "
          "max relative error of the ordered product vs direct sensitivity; MIN relative error of the reversed product over "
          "lags >= 2 (control: must stay large); eps slopes (expect 2, 3); "
          "largest tabulated lag (median over seeds) with eta<1 and with median coefficient error <=0.1/0.5 relative to "
          "retention at zeroth (c0) and first (c1) order; bound violations and unavailable bound checks (undefined ratios, "
          "e.g. zero retention). The horizon columns summarize MEDIAN coefficient errors over neurons, sources and seeds; "
          "they are not uniform guarantees. CSV min/max coefficient errors are extrema of neuron medians; "
          "*_min_over_seeds rows give the smallest median-based horizons. Per-seed lag-profile JSON records "
          "contain the neuron-wise error maxima.")


def main():
    ap = argparse.ArgumentParser(description="Multi-seed validation of the Jacobian-product expansion and its first-order approximation")
    mpc.add_common_args(ap)
    ap.add_argument("--num-seeds", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--out", type=str, default="results/matrixprodexp_retention")
    ap.add_argument("--plot-only", action="store_true", help="reload per-seed JSON files and re-aggregate/plot")
    ap.add_argument("--per-seed-plots", action="store_true", help="also write per-seed figures")
    args = ap.parse_args()

    try:
        seeds = validate_seed_list(args.seeds if args.seeds is not None else range(args.num_seeds))
    except ValueError as exc:
        ap.error(str(exc))
    lags = mpc.parse_list(args.lags, int); sources = mpc.parse_list(args.sources, int)
    eps_list = mpc.parse_list(args.eps); tlags = mpc.parse_list(args.transport_lags, int)
    wr = args.wr_spectral_norm if args.wr_spectral_norm > 0 else None
    method = mpc.method_from_args(args)
    configs = mpc.configs_from_args(args)
    if args.plot_only:
        missing = [os.path.join(args.out, "per_seed", f"seed{seed}",
                                f"{mpc.regime_prefix(kind, alpha, bias)}_lag_profile.json")
                   for kind, alpha, bias in configs for seed in seeds
                   if not os.path.isfile(os.path.join(args.out, "per_seed", f"seed{seed}",
                                                      f"{mpc.regime_prefix(kind, alpha, bias)}_lag_profile.json"))]
        if missing:
            ap.error(f"missing {len(missing)} requested per-seed files; first: {missing[0]}")
    os.makedirs(args.out, exist_ok=True)

    print("=== Jacobian-product expansion: robust multi-seed validation" + (" (plot-only)" if args.plot_only else "") + " ===")
    print(f"seeds: {seeds}\nlags: {lags}\nsources: {sources}\ndirect differentiation: {method}")
    aggs = []
    for kind, alpha, b in configs:
        prefix = mpc.regime_prefix(kind, alpha, b)
        per_seed = []
        for seed in seeds:
            sdir = os.path.join(args.out, "per_seed", f"seed{seed}")
            path = os.path.join(sdir, f"{prefix}_lag_profile.json")
            if not args.plot_only:
                print(f"[{prefix}] seed {seed} ...", end=" ", flush=True)
                s = mpc.run_one(kind, args.T, args.hidden, args.input_dim, seed, args.mu, alpha, b, wr,
                                args.init_std, args.signal, lags, sources, eps_list, args.fit_first, tlags,
                                sdir, make_plots=args.per_seed_plots, verbose=False, method=method)
                print(f"jac {s['max_abs_err_onestep_jacobian_vs_direct']:.1e}, ordered {s['max_err_ordered_vs_direct']:.1e}, "
                      f"reversed {s['min_err_reversed_vs_direct']:.1e}, slopes {s['eps_slope_first_order']:.2f}/{s['eps_slope_second_order']:.2f}, "
                      f"eta<1 up to h={s['lag_eta_lt_1']}, coef1<=0.1 up to h={s['lag_coef_order1_rel_err_le_0.1']}")
            with open(path) as f:
                per_seed.append(json.load(f))
        aggs.append(aggregate(prefix, per_seed, [h for h in lags if h <= args.T], args.out))
    if aggs:
        write_regime_summary(aggs, args.out)
    print("\n=== done ===")


if __name__ == "__main__":
    main()
