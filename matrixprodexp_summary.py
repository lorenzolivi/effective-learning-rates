#!/usr/bin/env python3
"""Generate publication summaries for the Jacobian-product expansion validation.

Reads *_robust_data.json only; does not rerun simulations or alter input files.
Outputs four separate 400-dpi PNGs, a LaTeX table block for inline insertion,
and a JSON report with source hashes.
The figure shows the three strong-retention configurations; the table includes
all regimes. Horizons are aggregated from saved per-seed horizons, never inferred
from threshold crossings of the pooled figure curves.

Usage:
    python matrixprodexp_summary.py --in-dir results/matrixprodexp_retention
    python matrixprodexp_summary.py --in-dir results/matrixprodexp_retention \
        --out results/matrixprodexp_retention/publication
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


REGIMES = (
    ("constant_a0.05", "constant", 0.05),
    ("constant_a0.2", "constant", 0.2),
    ("constant_a0.5", "constant", 0.5),
    ("constant_a0.8", "constant", 0.8),
    ("scalar_b-3", "scalar", -3.0),
    ("scalar_b-1", "scalar", -1.0),
    ("scalar_b+0", "scalar", 0.0),
    ("scalar_b+2", "scalar", 2.0),
    ("multi_b-3", "multi", -3.0),
    ("multi_b-1", "multi", -1.0),
    ("multi_b+0", "multi", 0.0),
    ("multi_b+2", "multi", 2.0),
)
REPRESENTATIVES = ("constant_a0.05", "scalar_b-3", "multi_b-3")
FIGURE_DPI = 400
FIGURE_SIZE = (5.2, 3.75)
PANEL_FILES = {
    "c2": "product_expansion_C2_vs_eps.png",
    "c3": "product_expansion_C3_vs_eps.png",
    "diagonal": "product_expansion_diagonal_error_vs_lag.png",
    "matrix": "product_expansion_matrix_error_vs_lag.png",
}
HORIZONS = {
    "eta_le_1": "lag_eta_lt_1",  # The producer uses <=, despite the legacy field name.
    "diagonal_order0": "lag_coef_order0_rel_err_le_0.1",
    "diagonal_order1": "lag_coef_order1_rel_err_le_0.1",
    "matrix_order1": "lag_matrix_order1_rel_err_le_0.1",
}
METADATA = ("T", "H", "ni", "mu", "signal", "diff_method", "wr_spectral_norm")
DIAGONAL_KEYS = ("rel_err_order0_vs_retention_median", "rel_err_order1_vs_retention_median")
PLOT_KEYS = (*DIAGONAL_KEYS, "rel_matrix_err_order1", "E2_over_bound")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(values, name, nonnegative=True):
    a = np.asarray(values, dtype=float)
    _require(np.all(np.isfinite(a)), f"{name}: missing or non-finite values")
    _require(not nonnegative or np.all(a >= 0), f"{name}: negative values")
    return a


def _triplet(median, q25, q75, name):
    med, lo, hi = (_finite(v, name) for v in (median, q25, q75))
    _require(med.shape == lo.shape == hi.shape, f"{name}: incompatible array shapes")
    _require(np.all(lo <= med) and np.all(med <= hi), f"{name}: invalid quartile ordering")


def load_results(in_dir: Path, expected_seeds: int = 20) -> dict:
    """Validate recorded metadata, seed support and the statistics used in the report."""
    _require(expected_seeds > 0, "expected-seeds must be positive")
    paths = sorted(in_dir.glob("*_robust_data.json"))
    expected = {prefix for prefix, _, _ in REGIMES}
    actual = {p.name.removesuffix("_robust_data.json") for p in paths}
    _require(actual == expected,
             f"Expected the 12 publication regimes; missing={sorted(expected - actual)}, "
             f"unexpected={sorted(actual - expected)}")
    results = {}
    reference = None
    for prefix, kind, setting in REGIMES:
        path = in_dir / f"{prefix}_robust_data.json"
        content = path.read_bytes()
        document = json.loads(content)
        a, seeds = document["aggregate"], document["per_seed_summaries"]
        _require(a["prefix"] == prefix and a["kind"] == kind, f"{prefix}: mislabeled regime")
        setting_key = "alpha" if kind == "constant" else "gate_bias"
        _require(a[setting_key] == setting, f"{prefix}: wrong gate setting")
        ids = [s["seed"] for s in seeds]
        _require(len(ids) == len(set(ids)) == a["n_seeds"] == expected_seeds,
                 f"{prefix}: incomplete or duplicate seeds (expected {expected_seeds})")
        _require(ids == a["seeds"], f"{prefix}: aggregate and per-seed ordering differ")
        for s in seeds:
            _require(s["prefix"] == prefix and s["kind"] == kind and s[setting_key] == setting,
                     f"{prefix}: inconsistent per-seed regime")
            metadata = {k: s[k] for k in METADATA}
            signature = (metadata, sorted(ids), a["lags"], a["eps"])
            if reference is None:
                reference = signature
            _require(signature == reference, f"{prefix}: incompatible configuration or grids")
            _require(np.isfinite(s["wr_spectral_norm_actual"]), f"{prefix}: invalid weight norm")
            if s["wr_spectral_norm"] is not None and s["wr_spectral_norm"] > 0:
                _require(np.isclose(s["wr_spectral_norm_actual"], s["wr_spectral_norm"]),
                         f"{prefix}: recurrent norm differs from requested normalization")
        lags = _finite(a["lags"], f"{prefix}: lags")
        eps = _finite(a["eps"], f"{prefix}: epsilon")
        _require(lags.size > 0 and np.all(lags > 0) and np.all(np.diff(lags) > 0)
                 and np.all(lags == lags.astype(int)) and max(lags) <= metadata["T"],
                 f"{prefix}: invalid lag grid")
        _require(eps.size > 1 and np.all(eps > 0) and np.all(np.diff(eps) > 0),
                 f"{prefix}: invalid epsilon grid")
        for key in ("C2", "C3"):
            values = [a[f"eps_{key}_{q}"] for q in ("median", "q25", "q75")]
            _require(all(len(v) == len(eps) for v in values), f"{prefix}: epsilon array length mismatch")
            _triplet(*values, f"{prefix}: {key}")
        for h in a["lags"]:
            stats = a["lag_stats"][str(h)]
            _require(stats["n_windows"] > 0, f"{prefix}: no windows at lag {h}")
            for key in PLOT_KEYS:
                st = stats[key]
                _require(st["n"] == stats["n_windows"], f"{prefix}: incomplete {key} at lag {h}")
                _triplet(st["median"], st["q25"], st["q75"], f"{prefix}: {key}, lag {h}")
        for key in HORIZONS.values():
            values = [s[key] for s in seeds]
            _require(all(v == 0 or v in a["lags"] for v in values), f"{prefix}: off-grid seed horizon")
            h = a["horizons"][key]
            _require(h["per_seed"] == values and h["median"] == float(np.median(values))
                     and h["min"] == min(values) and h["max"] == max(values),
                     f"{prefix}: stale horizon aggregation for {key}")
        for key in ("bounds_violated", "bounds_unavailable", "n_windows"):
            _require(a[f"{key}_total"] == sum(s[key] for s in seeds), f"{prefix}: stale {key} count")
        _require(sum(v["n_windows"] for v in a["lag_stats"].values()) == a["n_windows_total"],
                 f"{prefix}: inconsistent window count")
        _require(a["gate_mean"]["median"] == float(np.median([s["gate_mean"] for s in seeds])),
                 f"{prefix}: stale mean-gate statistic")
        _finite([a["gate_mean"]["median"], a["ratio_median"]], f"{prefix}: gate/ratio summary")
        for s in seeds:
            _finite([s[k] for k in ("eps_slope_first_order", "eps_slope_second_order",
                                    "max_abs_err_onestep_jacobian_vs_direct",
                                    "max_rel_err_ordered_vs_direct", "eps_identity_max_rel_err")],
                    f"{prefix}: verification summaries")
        results[prefix] = {"aggregate": a, "per_seed_summaries": seeds,
                           "source": {"file": path.name, "sha256": hashlib.sha256(content).hexdigest()}}
    return results


def build_report(results: dict) -> dict:
    """Keep numerical claims traceable to source JSONs and their aggregation definitions."""
    all_seeds = [s for d in results.values() for s in d["per_seed_summaries"]]
    first = next(iter(results.values()))
    report = {
        "schema_version": 1,
        "configuration": {k: all_seeds[0][k] for k in METADATA},
        "seeds": first["aggregate"]["seeds"],
        "lags": first["aggregate"]["lags"], "eps": first["aggregate"]["eps"],
        "representative_regimes": list(REPRESENTATIVES),
        "figure": {"format": "png", "dpi": FIGURE_DPI, "panels": dict(PANEL_FILES)},
        "definitions": {
            "gate": "median across seeds of each seed's time/neuron mean gate",
            "ratio": "median per-step residual/retention norm ratio, pooled across seeds and steps",
            "diagonal_error": "absolute diagonal coefficient error / (mu * gamma0_i)",
            "matrix_error": "spectral norm of first-order remainder / spectral norm of exact product",
            "lag_curves": "median and IQR over source/seed windows; diagonal errors first take the neuron median",
            "horizon": "per seed: largest consecutive tested lag passing the criterion, using source medians; then median/min/max across seeds",
            "horizon_zero": "no positive tested lag satisfies the consecutive-lag criterion",
            "horizon_at_grid_end": "criterion holds through the last tested lag; no failure beyond it is established",
            "epsilon": "fixed full-trajectory factors, k=0 and t=T; epsilon does not change the trajectory",
            "ordered_transport_error": "maximum absolute entrywise discrepancy / direct transport spectral norm, restricted to direct norms > 1e-6",
            "metadata_scope": "compatibility checks cover recorded metadata; initialization scale and source grids are not stored in aggregate summaries",
        },
        "checks": {
            "windows": sum(s["n_windows"] for s in all_seeds),
            "bound_violations": sum(s["bounds_violated"] for s in all_seeds),
            "bound_checks_unavailable": sum(s["bounds_unavailable"] for s in all_seeds),
            "max_one_step_abs_error": max(s["max_abs_err_onestep_jacobian_vs_direct"] for s in all_seeds),
            "max_ordered_transport_relative_error": max(s["max_rel_err_ordered_vs_direct"] for s in all_seeds),
            "max_polynomial_identity_relative_error": max(s["eps_identity_max_rel_err"] for s in all_seeds),
            "max_polynomial_identity_relative_error_eps_le_0p1": max(
                d["aggregate"]["eps_identity_max_rel_err_le_0p1"] for d in results.values()),
            "slope_first_order_range": [min(s["eps_slope_first_order"] for s in all_seeds),
                                         max(s["eps_slope_first_order"] for s in all_seeds)],
            "slope_second_order_range": [min(s["eps_slope_second_order"] for s in all_seeds),
                                          max(s["eps_slope_second_order"] for s in all_seeds)],
        },
        "regimes": [],
    }
    for prefix, kind, setting in REGIMES:
        d = results[prefix]
        a = d["aggregate"]
        horizons = {name: a["horizons"][key] for name, key in HORIZONS.items()}
        h0, h1 = (horizons[key]["median"] for key in ("diagonal_order0", "diagonal_order1"))
        report["regimes"].append({
            "prefix": prefix, "kind": kind, "setting": setting, "source": d["source"],
            "gate_mean_median_over_seeds": a["gate_mean"]["median"],
            "per_step_ratio_median": a["ratio_median"], "horizons": horizons,
            "diagonal_horizon_gain_percent": 100 * (h1 / h0 - 1) if h0 else None,
            "E2_over_bound_median_by_lag": {h: st["E2_over_bound"]["median"] for h, st in a["lag_stats"].items()},
        })
    return report


def latex_table(report: dict) -> str:
    drive = {"sinusoid": "noisy-sinusoid", "white": "white-noise"}.get(
        report["configuration"]["signal"], "prescribed")
    lines = [
        "% Generated by matrixprodexp_summary.py; do not edit numerical entries by hand.",
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Jacobian-product expansion: gate statistics and grid-resolved "
        "approximation-accuracy horizons under the " + drive + r" drive, across all gate settings.}",
        r"\label{tab:product_expansion_accuracy}", r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
        r"Model & Setting & $\overline g$ & $\widetilde r$ & $h_\eta$ & $h_0^{\rm diag}$ & $h_1^{\rm diag}$ [min] & $h_1^{\rm mat}$ \\",
        r"\midrule",
    ]
    last_kind = None
    names = {"constant": "Constant", "scalar": "Scalar", "multi": "Multi-gate"}
    for row in report["regimes"]:
        if last_kind is not None and row["kind"] != last_kind:
            lines.append(r"\midrule")
        setting = (r"$\alpha=" if row["kind"] == "constant" else "$b=") + f"{row['setting']:g}$"
        h = row["horizons"]
        entries = [names[row["kind"]], setting, f"{row['gate_mean_median_over_seeds']:.3f}",
                   f"{row['per_step_ratio_median']:.3f}", f"{h['eta_le_1']['median']:g}",
                   f"{h['diagonal_order0']['median']:g}",
                   f"{h['diagonal_order1']['median']:g} [{h['diagonal_order1']['min']:g}]",
                   f"{h['matrix_order1']['median']:g}"]
        lines.append(" & ".join(entries) + r" \\")
        last_kind = row["kind"]
    grid = ",".join(f"{h:g}" for h in report["lags"])
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\begin{minipage}{0.97\linewidth}\footnotesize",
              r"$\overline g$ is the median across seeds of the mean gate; $\widetilde r$ is the pooled median per-step ratio. "
              r"$h_\eta$ uses $\eta\leq1$; the other horizons use a $10\%$ error threshold. "
              r"Diagonal errors are normalized by $\mu\gamma^{(0,i)}$, and matrix errors by $\|\mathcal M_{t,k}\|_2$. "
              r"For each seed, a horizon is the largest tested lag for which the criterion holds at that and all smaller tested lags, "
              r"using source medians (and neuron medians for diagonal errors). Entries are medians across seeds; brackets give the minimum seed horizon, not a worst-neuron guarantee. "
              f"The lag grid is $\\{{{grid}\\}}$. "
              r"Zero means no positive tested lag passes; a horizon at the grid endpoint is a lower bound on the threshold-crossing lag.",
              r"\end{minipage}", r"\end{table}", ""]
    return "\n".join(lines)


def make_figures(results: dict):
    """Return standalone panels; LaTeX supplies their captions and panel letters.

    Use saved medians/IQRs without smoothing, clipping, or a positive plotting floor.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    def band(ax, x, med, lo, hi, color, style="-"):
        # Structural zeros have no logarithm; mask them rather than inventing a floor.
        arrays = [np.ma.masked_less_equal(np.asarray(v, dtype=float), 0) for v in (med, lo, hi)]
        ax.plot(x, arrays[0], color=color, ls=style, lw=1.5, marker="o", ms=3)
        ax.fill_between(x, arrays[1], arrays[2], color=color, alpha=0.10)

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False}):
        figures, axes = {}, {}
        for name in PANEL_FILES:
            figures[name], axes[name] = plt.subplots(figsize=FIGURE_SIZE)
        colors = ("#276599", "#bb651e", "#28755b")
        labels = (r"Constant ($\alpha=0.05$)", r"Scalar ($b=-3$)", r"Multi-gate ($b=-3$)")
        for prefix, color in zip(REPRESENTATIVES, colors):
            a = results[prefix]["aggregate"]
            for name, key in (("c2", "C2"), ("c3", "C3")):
                band(axes[name], a["eps"], *[a[f"eps_{key}_{q}"] for q in ("median", "q25", "q75")], color)
            for key, style in zip(DIAGONAL_KEYS, ("--", "-")):
                values = [[a["lag_stats"][str(h)][key][q] for h in a["lags"]] for q in ("median", "q25", "q75")]
                band(axes["diagonal"], a["lags"], *values, color, style)
            values = [[a["lag_stats"][str(h)]["rel_matrix_err_order1"][q] for h in a["lags"]]
                      for q in ("median", "q25", "q75")]
            band(axes["matrix"], a["lags"], *values, color)
        for ax in axes.values():
            ax.set_yscale("log", nonpositive="mask")
            ax.grid(axis="y", which="major", alpha=0.18)
        for name, key in (("c2", "2"), ("c3", "3")):
            ax = axes[name]
            ax.set_xscale("log")
            ax.set_xlabel(r"$\varepsilon$")
            ax.set_ylabel(r"$C_" + key + r"(\varepsilon)$")
        axes["diagonal"].set_ylabel(r"$e_q^{(i)}$")
        axes["matrix"].set_ylabel(r"$\|\mathcal{E}^{(\geq 2)}\|_2/\|\mathcal{M}\|_2$")
        for name in ("diagonal", "matrix"):
            ax = axes[name]
            ax.set_xlabel(r"Lag $h=t-k$")
            ax.axhline(0.1, ls=":", lw=1, color="0.3")
        axes["diagonal"].legend(handles=[Line2D([], [], color="0.3", ls="--", label="Zeroth order"),
                                  Line2D([], [], color="0.3", label="First order"),
                                  Line2D([], [], color="0.3", ls=":", label="10% threshold")],
                          loc="lower right", fontsize=8)
        for fig in figures.values():
            fig.legend(handles=[Line2D([], [], color=c, label=l, lw=2) for c, l in zip(colors, labels)],
                       loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
                       fontsize=8, handlelength=1.7, columnspacing=1.0)
            fig.tight_layout(rect=(0, 0, 1, 0.92), pad=0.8)
    return figures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in-dir", type=Path, default=Path("results/matrixprodexp_retention"))
    parser.add_argument("--out", type=Path, help="Output directory (default: <in-dir>/publication)")
    parser.add_argument("--expected-seeds", type=int, default=20, help="Required seeds per regime; none are filtered")
    args = parser.parse_args(argv)
    try:
        results = load_results(args.in_dir, args.expected_seeds)
        report = build_report(results)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(f"Cannot summarize saved results: {exc}")
    out = args.out or args.in_dir / "publication"
    out.mkdir(parents=True, exist_ok=True)
    (out / "product_expansion_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (out / "product_expansion_accuracy.tex").write_text(latex_table(report))
    import matplotlib.pyplot as plt
    for name, fig in make_figures(results).items():
        fig.savefig(out / PANEL_FILES[name], dpi=FIGURE_DPI)
        plt.close(fig)
    checks = report["checks"]
    print(f"Wrote four panels ({FIGURE_DPI}-dpi PNGs), LaTeX table and JSON summary to {out}")
    print(f"{checks['windows']} windows; {checks['bound_violations']} bound violations; "
          f"{checks['bound_checks_unavailable']} unavailable bound checks")
    for row in report["regimes"]:
        h = row["horizons"]
        print(f"{row['prefix']:16s} diagonal 10%: {h['diagonal_order0']['median']:g} -> "
              f"{h['diagonal_order1']['median']:g} [min {h['diagonal_order1']['min']:g}]; "
              f"matrix 10%: {h['matrix_order1']['median']:g}")


if __name__ == "__main__":
    main()
