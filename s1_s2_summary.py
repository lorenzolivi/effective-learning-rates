#!/usr/bin/env python3
"""Build manuscript panels and tables from the final, saved S1/S2 runs.

No models are trained or checkpoint files modified. Probe targets are regenerated
with the recorded seeds solely to evaluate population-mean loss baselines.
The full S1/S2 report requires cached MNIST; S1-only reporting does not. This
script never downloads data.

Usage:
    python s1_s2_summary.py --results results
    python s1_s2_summary.py --s1-only results/s1

Panels are separate 400-dpi PNGs under <results>/paper_summary/figures/ by
default; --figures selects another directory. Numerical summaries, paired seed-bootstrap
intervals, and source SHA-256 hashes are written to results/paper_summary/.
With --s1-only, outputs go under that run directory's summary/ instead; Tail-sum
reports include its saved independent task errors and final-output transport.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import s1_robust as a1
import s2_robust as a2
from s1 import SETTING_LABELS, sanitize

DPI = 400
TASKS = ("adding", "ar2", "delaysum", "movingavg", "psmnist")
TASK_LABELS = ("Adding", "AR(2)", "Delay-sum", "Moving-avg.", "psMNIST")
S1_TASK_LABELS = {"adding": "Adding", "sinmix": "Sinmix", "tailsum": "Tail-sum"}
MODELS = ("leaky", "scalar", "multigate")
ARCHES = ("plain", "scalar", "multigate")
COLORS = dict(zip(MODELS, ("#28618c", "#bc6124", "#258064")))
COLORS["plain"] = COLORS["leaky"]
LABELS = {"leaky": "Constant", "plain": "Plain", "scalar": "Scalar", "multigate": "Multi-gate"}
TRANSPORT_LABELS = {"M": r"$\mathcal{M}$", "diagM": r"$\operatorname{diag}\mathcal{M}$", "Phi": r"$\Phi$"}
CONDS = tuple(f"{a}_{o}" for o in ("sgd", "adam") for a in ARCHES)


def summary(values, boot=False):
    return a1.across_seeds(values, boot=boot)


def validate_seeds(groups, expected=20):
    for key, runs in groups.items():
        seeds = [r["seed"] for r in runs]
        if seeds != list(range(1, expected + 1)):
            raise ValueError(f"{key}: expected distinct seeds 1-{expected}, got {seeds}")


def validate_s1_groups(groups, tasks=None):
    """The publication protocol includes all three tasks and both settings."""
    tasks = set(S1_TASK_LABELS) if tasks is None else set(tasks)
    if not tasks or not tasks <= S1_TASK_LABELS.keys() or set(groups) != {
            (t, m, r) for t in tasks for m in MODELS for r in ("current", "retention")}:
        raise ValueError("Incomplete S1 groups: expected all architectures/settings for " + ", ".join(sorted(tasks)))


def validate_clipped_pairs(primary, clipped):
    """Clipped controls must differ only in the clipping threshold."""
    for task, runs in clipped.items():
        if len(runs) != len(primary[task]):
            raise ValueError(f"{task}: unmatched number of primary/clipped seeds")
        for base, control in zip(primary[task], runs):
            if base["seed"] != control["seed"]:
                raise ValueError(f"{task}: unpaired seed order")
            expected = dict(base["config"], grad_clip=1.0)
            if base["config"]["grad_clip"] != 0 or control["config"] != expected:
                raise ValueError(f"{task}: clipped control changes more than grad_clip")


def validate_publication_protocol(s1_groups, s2_groups):
    """Reject runs that would make the fixed manuscript panel labels misleading."""
    for (task, model, regime), runs in s1_groups.items():
        expected = {"steps": 800, "T": 80, "ni": 4, "nh": 64, "no": 1,
                    "Btrain": 64, "Bprobe": 64, "mu": .01, "dtype": "float64",
                    "alpha": .1 if regime == "retention" else .8,
                    "gate_bias": -3. if regime == "retention" else 0.}
        for key, value in expected.items():
            if runs[0]["config"].get(key) != value:
                raise ValueError(f"{task}/{model}/{regime}: unexpected {key}")
    for task, runs in s2_groups.items():
        expected = {"iters": 1200, "T": 784 if task == "psmnist" else 120,
                    "ni": 6, "nh": 64, "no": 1, "B": 64, "M": 256,
                    "Bprobe": 16 if task == "psmnist" else 32,
                    "grad_clip": 0., "dtype": "float64", "gate_bias": 0.,
                    "lr_sgd": .01, "lr_adam": .001}
        for key, value in expected.items():
            if runs[0]["config"].get(key) != value:
                raise ValueError(f"{task}: unexpected {key}")
        if set(runs[0]["config"]["conditions"]) != set(CONDS):
            raise ValueError(f"{task}: expected all six matched conditions")


def ratio_summary(numerator, denominator):
    """Pair by seed before bootstrapping; never divide marginal medians."""
    x, y = np.asarray(numerator, float), np.asarray(denominator, float)
    if x.shape != y.shape or np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)) or np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("Paired ratios require aligned, finite, positive values")
    d = summary(np.log(x) - np.log(y), boot=True)
    for key in ("median", "q25", "q75", "ci_lo", "ci_hi"):
        d[key] = float(np.exp(d[key]))
    d["n_above_one"] = int(np.sum(x > y))
    return d


def fully_resolved_mask(runs, cond, ckpt, key):
    """Do not plot an AI median based on a selectively resolved subset."""
    return np.asarray([
        all(r["per_condition"][cond]["per_ckpt"][str(ckpt)]["by_lag"][str(h)][key]["n_undefined"] == 0
            for r in runs) for h in runs[0]["lags"]
    ])


def panel(title, ylabel, xlabel="Lag $h$"):
    fig, ax = plt.subplots(figsize=(5.2, 3.75), layout="constrained")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, which="major", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def band(ax, x, values, label, color, ls="-", marker=None):
    med, lo, hi = a1.lag_summary(np.asarray(values, float))
    # Undefined/infinite medians are not converted to apparently finite values.
    finite = np.isfinite(med)
    y = np.where(finite, med, np.nan)
    ax.plot(x, y, color=color, ls=ls, marker=marker, ms=3, lw=1.5, label=label)
    ax.fill_between(x, np.where(np.isfinite(lo), lo, np.nan),
                    np.where(np.isfinite(hi), hi, np.nan), color=color, alpha=.10)
    if np.any(np.isinf(med)):
        ax.plot(np.asarray(x)[np.isposinf(med)], np.full(np.isposinf(med).sum(), .97),
                "^", color=color, transform=ax.get_xaxis_transform())
        ax.plot(np.asarray(x)[np.isneginf(med)], np.full(np.isneginf(med).sum(), .03),
                "v", color=color, transform=ax.get_xaxis_transform())


def save(fig, ax, out, name, legend=True, ncol=2):
    if legend:
        labels = ax.get_legend_handles_labels()[1]
        placement = {}
        if any(label.endswith(tuple(SETTING_LABELS.values())) for label in labels):
            # Full setting names need a separate legend area, not space over the data.
            placement = {"loc": "upper center", "bbox_to_anchor": (.5, -.23)}
        ax.legend(fontsize=7.2, ncol=ncol, frameon=False, **placement)
    path = out / (name + ".png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def lag_axis(ax, log_y=False):
    ax.set_xscale("log", base=2)
    if log_y:
        ax.set_yscale("log", nonpositive="mask")


def s1_panels(groups, out, report):
    for task in sorted({key[0] for key in groups}):
        title = S1_TASK_LABELS[task]
        for regime in ("retention", "current"):
            for kind, keys, ylabel in (
                ("diagonal", ("rel0_vs_retention", "rel1_vs_retention"), "Diagonal error / retention coefficient"),
                ("matrix", ("rel_matrix_err_order0", "rel_matrix_err_order1"), "Matrix error / exact spectral norm"),
            ):
                if regime == "current" and kind == "matrix":
                    continue
                fig, ax = panel(f"{title}: {SETTING_LABELS[regime]}", ylabel)
                for model in MODELS:
                    runs = groups[task, model, regime]
                    for order, key in enumerate(keys):
                        x, y = a1.per_seed_lag_values(runs, 800, key)
                        band(ax, x, y, f"{LABELS[model]}, order {order}", COLORS[model], "--" if order == 0 else "-")
                ax.axhline(.1, color=".4", lw=.8, ls=":")
                lag_axis(ax, True)
                save(fig, ax, out, f"sim1_{task}_{regime}_{kind}")
            fig, ax = panel(f"{title}: {SETTING_LABELS[regime]}", "Held-out MSE reduction vs. lag only")
            for model in MODELS:
                for order, pred in enumerate(("retention", "first_order")):
                    x, y = a1.per_seed_beyond_lag(groups[task, model, regime], 800, pred, "reduction_direct")
                    band(ax, x, y, f"{LABELS[model]}, order {order}", COLORS[model], "--" if order == 0 else "-")
            ax.axhline(0, color=".4", lw=.8)
            # Use ordinary ticks when all displayed reductions are near [0, 1].
            if ax.get_ylim()[0] < -3:
                ax.set_yscale("symlog", linthresh=1)
            lag_axis(ax)
            save(fig, ax, out, f"sim1_{task}_{regime}_beyond")
        for key, ylabel, name in (("eta", r"Accumulated ratio $\eta$", "eta"),
                                   ("kappa", r"Neuron-specific factor $\kappa^{(i)}$", "kappa"),
                                   ("offdiag_frac_M", "Off-diagonal Frobenius fraction", "offdiag")):
            fig, ax = panel(title, ylabel)
            for regime in ("retention", "current"):
                for model in MODELS:
                    x, y = a1.per_seed_lag_values(groups[task, model, regime], 800, key)
                    band(ax, x, y, f"{LABELS[model]}, {SETTING_LABELS[regime]}", COLORS[model], "-" if regime == "retention" else "--")
            lag_axis(ax, key != "offdiag_frac_M")
            if key == "eta":
                ax.axhline(1, color=".4", ls=":", lw=.8)
            save(fig, ax, out, f"sim1_{task}_{name}")
        for delta in ("-1.0", "1.0"):
            fig, ax = panel(f"{title}: {SETTING_LABELS['retention']}\nGate shift {float(delta):+g}", "Absolute error in log-coefficient change")
            for model in ("scalar", "multigate"):
                for order in (0, 1):
                    x, y = a1.per_seed_intervention(groups[task, model, "retention"], delta, f"abs_dev_pred{order}")
                    band(ax, x, y, f"{LABELS[model]}, order {order}", COLORS[model], "--" if order == 0 else "-")
            lag_axis(ax, True)
            save(fig, ax, out, f"sim1_{task}_intervention_{'minus' if delta.startswith('-') else 'plus'}")
        for what, ylabel in (("train", "Training MSE (50-update block mean)"), ("baseline", "Probe MSE / constant-predictor MSE")):
            fig, ax = panel(title, ylabel, "Training updates")
            for regime in ("retention", "current"):
                for model in MODELS:
                    runs = groups[task, model, regime]
                    if what == "train":
                        y = np.asarray([r["loss"] for r in runs]).reshape(len(runs), -1, 50).mean(2)
                        x = np.arange(50, 801, 50)
                    else:
                        x = runs[0]["checkpoints"]
                        y = np.asarray([[r["per_ckpt"][str(c)]["probe_loss"] / report["baselines"]["s1"][task][str(r["seed"])] for c in x] for r in runs])
                    band(ax, x, y, f"{LABELS[model]}, {SETTING_LABELS[regime]}", COLORS[model], "-" if regime == "retention" else "--")
            ax.set_yscale("log")
            if what == "baseline":
                ax.axhline(1, color=".4", ls=":", lw=.8)
            save(fig, ax, out, f"sim1_{task}_{what}")


def update_values(runs, cond, mset="update_wr", metric="AI10", conv="raw_covariance", ckpt=1200):
    return a2.per_seed_update(runs, cond, ckpt, mset, conv, metric)


def forest(groups, out, report, opt, mset="update_wr", conv="raw_covariance", suffix=""):
    fig, ax = panel(f"Matched {opt.upper() if opt == 'sgd' else 'Adam'}", r"Paired gated / plain $\mathrm{AI}_{10}$", "Task")
    for j, arch in enumerate(("scalar", "multigate")):
        for i, task in enumerate(TASKS):
            runs = groups[task]
            d = ratio_summary(update_values(runs, f"{arch}_{opt}", mset, conv=conv), update_values(runs, f"plain_{opt}", mset, conv=conv))
            report["paired"][f"{task}/{arch}/{opt}/{mset}/{conv}"] = d
            ax.errorbar(i + (j - .5) * .18, d["median"], yerr=[[d["median"]-d["ci_lo"]], [d["ci_hi"]-d["median"]]],
                        color=COLORS[arch], fmt="o" if j == 0 else "s", ms=4, capsize=3, label=LABELS[arch] if i == 0 else None)
    ax.axhline(1, color=".4", lw=.8, ls=":")
    ax.set_xticks(range(5), TASK_LABELS, rotation=15)
    ax.set_yscale("log")
    save(fig, ax, out, f"sim2_paired_{opt}{suffix}")


def s2_panels(groups, clipped, out, report):
    for opt in ("sgd", "adam"):
        forest(groups, out, report, opt)
        forest(groups, out, report, opt, mset="update_all", suffix="_all")
        forest(groups, out, report, opt, conv="normalized_covariance", suffix="_normalized")
    for task in TASKS:
        runs = groups[task]
        title = TASK_LABELS[TASKS.index(task)]
        for key, ylabel, name in (("M_CE10", r"Transport $\mathrm{CE}_{10}$", "ce"),
                                   ("M_erank", "Transport energy effective rank", "erank")):
            fig, ax = panel(title, ylabel)
            for cond in CONDS:
                arch, opt = cond.split("_")
                x, y = a2.per_seed_lag(runs, cond, 1200, key)
                band(ax, x, y, a2.cond_label(cond), COLORS[arch], "-" if opt == "sgd" else "--")
            lag_axis(ax, name == "erank")
            save(fig, ax, out, f"sim2_{task}_{name}")
        fig, ax = panel(title, r"Centered $W^r$ sample-matrix $\mathrm{AI}_{10}$", "Architecture and optimizer")
        for j, mset in enumerate(("grad_wr", "update_wr")):
            for i, cond in enumerate(CONDS):
                d = summary(update_values(runs, cond, mset))
                ax.errorbar(i + (j - .5)*.20, d["median"], yerr=[[d["median"]-d["q25"]], [d["q75"]-d["median"]]],
                            fmt="o" if j == 0 else "s", color=".45" if j == 0 else "#28618c", capsize=3,
                            label="Raw gradients" if (i,j)==(0,0) else "Conditional updates" if (i,j)==(0,1) else None)
        ax.set_xticks(range(6), [f"{LABELS[c.split('_')[0]]}\n{c.split('_')[1].upper()}" for c in CONDS], fontsize=7)
        ax.set_yscale("log")
        save(fig, ax, out, f"sim2_{task}_gradient_update")
        for what, ylabel in (("loss", "Training MSE (50-update block mean)"),
                              ("grad_norm_preclip", "Gradient norm (50-update block maximum)")):
            fig, ax = panel(title, ylabel, "Training updates")
            for cond in CONDS:
                arch, opt = cond.split("_")
                y = np.asarray([r["per_condition"][cond][what] for r in runs]).reshape(len(runs), -1, 50)
                y = y.mean(2) if what == "loss" else y.max(2)
                band(ax, np.arange(50,1201,50), y, a2.cond_label(cond), COLORS[arch], "-" if opt == "sgd" else "--")
            ax.set_yscale("log")
            save(fig, ax, out, f"sim2_{task}_{what}")
    runs = groups["psmnist"]
    for name, ylabel in (("ai", r"Resolved transport $\mathrm{AI}_{10}$"), ("coverage", "Fraction of windows with resolved AI")):
        fig, ax = panel("psMNIST: numerical support", ylabel)
        for cond in CONDS:
            arch, opt = cond.split("_")
            x, y = a2.per_seed_lag(runs, cond, 1200, "M_AI10")
            if name == "ai":
                y[:, ~fully_resolved_mask(runs, cond, 1200, "M_AI10")] = np.nan
            else:
                y = np.asarray([[r["per_condition"][cond]["per_ckpt"]["1200"]["by_lag"][str(h)]["M_AI10"]["n"] /
                                 r["per_condition"][cond]["per_ckpt"]["1200"]["by_lag"][str(h)]["M_AI10"]["n_total"] for h in x] for r in runs])
            band(ax, x, y, a2.cond_label(cond), COLORS[arch], "-" if opt == "sgd" else "--", "o")
        lag_axis(ax, name == "ai")
        save(fig, ax, out, f"sim2_psmnist_{name}")
    for task in ("movingavg", "psmnist"):
        fig, ax = panel(f"{TASK_LABELS[TASKS.index(task)]}: multi-gate transport", "Energy effective rank")
        for opt, ls in (("sgd", "-"), ("adam", "--")):
            for matrix, color in (("M", "#28618c"), ("diagM", "#bc6124"), ("Phi", "#258064")):
                x, y = a2.per_seed_lag(groups[task], "multigate_" + opt, 1200, matrix + "_erank")
                label = TRANSPORT_LABELS[matrix]
                band(ax, x, y, f"{label}, {'SGD' if opt == 'sgd' else 'Adam'}", color, ls)
        lag_axis(ax, True)
        save(fig, ax, out, f"sim2_{task}_decomposition")
    fig, ax = panel("Adding: learned gate structure", "Gate value", "Training updates")
    runs = groups["adding"]
    for cond, stat, label, ls in (("scalar_sgd", "median", "Scalar SGD, median", "--"),
                                 ("scalar_adam", "median", "Scalar Adam, median", "-"),
                                 ("multigate_adam", "neuron_mean_min", "Multi Adam, min neuron mean", ":"),
                                 ("multigate_adam", "neuron_mean_max", "Multi Adam, max neuron mean", "-")):
        x = runs[0]["checkpoints"]
        y = [[r["per_condition"][cond]["per_ckpt"][str(c)]["gate_stats"][stat] for c in x] for r in runs]
        band(ax, x, y, label, COLORS[cond.split('_')[0]], ls, "o")
    save(fig, ax, out, "sim2_adding_gates", ncol=1)
    for task, cruns in clipped.items():
        runs = groups[task]
        fig, ax = panel(f"{TASK_LABELS[TASKS.index(task)]}: clipping robustness", "Paired clipped / primary ratio", "Architecture and optimizer")
        for j, measure in enumerate(("AI10", "loss")):
            for i, cond in enumerate(CONDS):
                getter = (lambda rs: update_values(rs, cond)) if measure == "AI10" else (lambda rs: np.asarray([r["per_condition"][cond]["per_ckpt"]["1200"]["probe_loss"] for r in rs]))
                d = ratio_summary(getter(cruns), getter(runs))
                report["clipping"][f"{task}/{cond}/{measure}"] = d
                ax.errorbar(i+(j-.5)*.20,d["median"],yerr=[[d["median"]-d["ci_lo"]],[d["ci_hi"]-d["median"]]],
                            fmt="o" if j==0 else "s",color="#28618c" if j==0 else "#bc6124",capsize=3,
                            label=r"Update $\mathrm{AI}_{10}$" if (i,j)==(0,0) else "Probe MSE" if (i,j)==(0,1) else None)
        ax.axhline(1, color=".4", ls=":", lw=.8)
        ax.set_xticks(range(6),[f"{LABELS[c.split('_')[0]]}\n{c.split('_')[1].upper()}" for c in CONDS],fontsize=7)
        ax.set_yscale("log")
        save(fig,ax,out,f"sim2_{task}_clipping")


def baselines(s1_groups, s2_groups):
    """Evaluate the population-mean predictor on the very same fixed probe targets."""
    import torch
    import s1
    import s2
    torch.set_num_threads(1)
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        mean_digit = None
        if "psmnist" in s2_groups:
            from torchvision.datasets import MNIST
            ds = MNIST(os.path.expanduser(os.environ.get("MNIST_ROOT", "~/.cache/mnist")), train=True, download=False)
            # Match the target conversion in s2.make_psmnist_batch, without loading images.
            labels = ds.targets.float() / 9.0
            mean_digit = float(labels.double().mean())
        out = {"s1": {}, "s2": {}, "psmnist_mean": mean_digit}
        s1_tasks = sorted({key[0] for key in s1_groups})
        for sim, groups in (("s1", {t:s1_groups[t,"leaky","current"] for t in s1_tasks}), ("s2", s2_groups)):
            for task, runs in groups.items():
                out[sim][task] = {}
                for r in runs:
                    gen = torch.Generator().manual_seed(r["seed"]+999)
                    if task == "psmnist":
                        idx = torch.randint(len(labels), (r["Bprobe"],), generator=gen)
                        y = labels[idx].double(); mean = mean_digit
                    else:
                        maker = s1.make_batch if sim == "s1" else s2.make_batch
                        _, y = maker(task,r["T"],r["Bprobe"],r["ni"],"cpu",gen)
                        mean = {"adding":1.,"sinmix":0.,"tailsum":3.,"ar2":0.,"movingavg":.5,"delaysum":.5}[task]
                    out[sim][task][str(r["seed"])] = float(((y-mean)**2).mean())
        return out
    finally:
        torch.set_default_dtype(old_dtype)


def tailsum_tables(groups):
    """Pair task errors within seed; keep learning and transport evidence separate."""
    out = {}
    reference_by_seed = {}
    diagnostics = None
    for (task, model, regime), runs in groups.items():
        if task != "tailsum":
            continue
        per_ckpt = {}
        for r in runs:
            cfg = r["config"]["task_diagnostics"]
            if diagnostics is None:
                diagnostics = cfg
            if cfg != diagnostics:
                raise ValueError("Tail-sum evaluation protocols differ across conditions")
            if len(r["loss"]) != r["steps"] or not np.isfinite(r["loss"]).all():
                raise ValueError(f"Incomplete or non-finite training trace: {r.get('_path', model)}")
        for c in runs[0]["checkpoints"]:
            probes = [r["per_ckpt"][str(c)] for r in runs]
            evaluations = [p["task_evaluation"] for p in probes]
            for r, e in zip(runs, evaluations):
                reference = (e["n"], e["constant_mse"], e["last_input_mse"])
                if reference != reference_by_seed.setdefault(r["seed"], reference):
                    raise ValueError("Task references are not matched across conditions/checkpoints")
                if e["n"] != diagnostics["n_eval"] or not all(np.isfinite(v) for v in e.values()):
                    raise ValueError("Invalid Tail-sum task evaluation")
            d = {key: summary([e[key] for e in evaluations], boot=True)
                 for key in ("mse", "constant_mse", "last_input_mse", "constant_ratio", "last_input_ratio",
                             "constant_difference", "last_input_difference")}
            for reference in ("constant", "last_input"):
                d["n_below_" + reference] = sum(e[reference + "_ratio"] < 1 for e in evaluations)
            d["horizons"] = {k: summary([p["horizons"][k] for p in probes], boot=True)
                             for k in probes[0]["horizons"]}
            d["gate_median"] = summary([p["gate_stats"]["median"] for p in probes])
            d["final_time_transport"] = {}
            for h in range(1, 7):
                by_lag = [p["final_time_transport"]["by_lag"][str(h)] for p in probes]
                d["final_time_transport"][str(h)] = {
                    key: summary([b[key]["median"] for b in by_lag], boot=True)
                    for key in ("rel0_vs_retention", "rel1_vs_retention", "rel_matrix_err_order1", "eta")}
            per_ckpt[str(c)] = d
        out[model + "/" + regime] = {"n_seeds": len(runs), "per_ckpt": per_ckpt,
                                    "max_bptt_relative_error": max(max(r["bptt_check"].values()) for r in runs)}
    return out


def tailsum_panels(groups, out):
    """One panel per PNG; task-error ratios below one favor the trained model."""
    if not any(k[0] == "tailsum" for k in groups):
        return
    for regime in ("current", "retention"):
        for reference, label in (("constant", "constant"), ("last_input", "last-input-only")):
            fig, ax = panel(f"Tail-sum: {SETTING_LABELS[regime]}", f"Task MSE / {label} reference MSE", "Training updates")
            for model in MODELS:
                runs = groups["tailsum", model, regime]
                x = runs[0]["checkpoints"]
                y = [[r["per_ckpt"][str(c)]["task_evaluation"][reference + "_ratio"] for c in x] for r in runs]
                band(ax, x, y, LABELS[model], COLORS[model], marker="o")
            ax.axhline(1, color=".4", ls=":", lw=1, label="Reference; lower is better")
            ax.set_yscale("log")
            save(fig, ax, out, f"sim1_tailsum_{regime}_task_{reference}")
        fig, ax = panel(f"Tail-sum: {SETTING_LABELS[regime]}\nFinal-output transport", "Diagonal error / retention coefficient")
        for model in MODELS:
            runs = groups["tailsum", model, regime]
            x = np.arange(1, 7)
            for order in (0, 1):
                key = f"rel{order}_vs_retention"
                y = [[r["per_ckpt"]["800"]["final_time_transport"]["by_lag"][str(h)][key]["median"] for h in x] for r in runs]
                band(ax, x, y, f"{LABELS[model]}, order {order}", COLORS[model], "--" if order == 0 else "-", "o")
        ax.axhline(.1, color=".4", ls=":", lw=1)
        ax.set_xticks(x)
        ax.set_yscale("log", nonpositive="mask")
        save(fig, ax, out, f"sim1_tailsum_{regime}_final_transport")
        fig, ax = panel(f"Tail-sum: {SETTING_LABELS[regime]}", "10% diagonal-accuracy horizon (lag grid)", "Training updates")
        for model in MODELS:
            runs = groups["tailsum", model, regime]
            x = runs[0]["checkpoints"]
            for order in (0, 1):
                y = [[r["per_ckpt"][str(c)]["horizons"][f"rel{order}_le_0.1"] for c in x] for r in runs]
                band(ax, x, y, f"{LABELS[model]}, order {order}", COLORS[model], "--" if order == 0 else "-", "o")
        save(fig, ax, out, f"sim1_tailsum_{regime}_accuracy_training")
        fig, ax = panel(f"Tail-sum: {SETTING_LABELS[regime]}", r"Median update gate $g$", "Training updates")
        for model in MODELS:
            runs = groups["tailsum", model, regime]
            x = runs[0]["checkpoints"]
            y = [[r["per_ckpt"][str(c)]["gate_stats"]["median"] for c in x] for r in runs]
            band(ax, x, y, LABELS[model], COLORS[model], marker="o")
        ax.set_ylim(0, 1)
        save(fig, ax, out, f"sim1_tailsum_{regime}_gate_training")


def default_figure_directory(root, s1_only=False):
    """Keep generated figures with their numerical report, not in a private manuscript tree."""
    return Path(root) / ("summary" if s1_only else "paper_summary") / "figures"


def s1_only_summary(root, figures=None, expected_seeds=20):
    """Generate an S1 report without reading S2 or modifying manuscript figures."""
    groups = a1.load_results(str(root))
    tasks = {k[0] for k in groups}
    validate_s1_groups(groups, tasks)
    validate_seeds(groups, expected_seeds)
    validate_publication_protocol(groups, {})
    report = {"dpi": DPI, "baselines": baselines(groups, {}), "sources": {},
              "tailsum": tailsum_tables(groups)}
    for runs in groups.values():
        for r in runs:
            p = Path(r["_path"])
            report["sources"][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    numerical_tables(groups, {}, {}, report)
    dest = root / "summary"
    figures = figures or default_figure_directory(root, s1_only=True)
    figures.mkdir(parents=True, exist_ok=True)
    s1_panels(groups, figures, report)
    tailsum_panels(groups, figures)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "summary.json").open("w") as f:
        json.dump(sanitize(report), f, indent=2, allow_nan=False)
    write_tailsum_table(report, dest)
    print(f"Read {len(report['sources'])} S1 runs; report: {dest}; {DPI}-dpi figures: {figures}")
    return report


def write_tailsum_table(report, dest):
    """Write the same paired-learning table for S1-only and full-paper reporting."""
    fields = ["model", "regime", "checkpoint", "n_seeds", "mse", "constant_ratio", "last_input_ratio",
              "last_input_ratio_ci_lo", "last_input_ratio_ci_hi", "n_below_last_input",
              "horizon_zero_10pct", "horizon_first_10pct", "horizon_matrix_first_10pct",
              "final_h5_first_diagonal_error", "gate_median"]
    with (dest / "tailsum_learning_transport.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for condition, results in report["tailsum"].items():
            model, regime = condition.split("/")
            for c, d in results["per_ckpt"].items():
                writer.writerow(dict(model=model, regime=regime, checkpoint=c, n_seeds=results["n_seeds"],
                    mse=d["mse"]["median"], constant_ratio=d["constant_ratio"]["median"],
                    last_input_ratio=d["last_input_ratio"]["median"],
                    last_input_ratio_ci_lo=d["last_input_ratio"]["ci_lo"], last_input_ratio_ci_hi=d["last_input_ratio"]["ci_hi"],
                    n_below_last_input=d["n_below_last_input"], horizon_zero_10pct=d["horizons"]["rel0_le_0.1"]["median"],
                    horizon_first_10pct=d["horizons"]["rel1_le_0.1"]["median"],
                    horizon_matrix_first_10pct=d["horizons"]["matrix1_le_0.1"]["median"],
                    final_h5_first_diagonal_error=d["final_time_transport"]["5"]["rel1_vs_retention"]["median"],
                    gate_median=d["gate_median"]["median"]))


def numerical_tables(s1g, s2g, clipped, report):
    report["s1"] = {}
    for (task,model,regime), runs in s1g.items():
        d = {k:summary([r["per_ckpt"]["800"]["horizons"][k] for r in runs],boot=True)
             for k in runs[0]["per_ckpt"]["800"]["horizons"]}
        d["gate"] = summary([r["per_ckpt"]["800"]["gate_stats"]["median"] for r in runs])
        d["baseline_ratio"] = summary([r["per_ckpt"]["800"]["probe_loss"]/report["baselines"]["s1"][task][str(r["seed"])] for r in runs])
        for pred in ("retention","first_order"):
            d[pred+"_reduction_h16"] = summary([r["per_ckpt"]["800"]["beyond_lag"]["16"][pred]["reduction_direct"] for r in runs],boot=True)
        report["s1"]["/".join((task,model,regime))] = d
    report["s2"] = {}
    report["rank_sensitivity"] = {}
    for task,runs in s2g.items():
        for opt in ("sgd", "adam"):
            for arch in ("scalar", "multigate"):
                for rank in (5, 20):
                    report["rank_sensitivity"][f"{task}/{arch}/{opt}/AI{rank}"] = ratio_summary(
                        update_values(runs, f"{arch}_{opt}", metric=f"AI{rank}"),
                        update_values(runs, f"plain_{opt}", metric=f"AI{rank}"))
        for cond in CONDS:
            d = {metric:summary(update_values(runs,cond,metric=metric)) for metric in ("AI5","AI10","AI20","CE10","erank")}
            d["baseline_ratio"] = summary([r["per_condition"][cond]["per_ckpt"]["1200"]["probe_loss"]/report["baselines"]["s2"][task][str(r["seed"])] for r in runs])
            norms = [r["per_condition"][cond]["grad_norm_preclip"] for r in runs]
            d["grad_max"] = summary([max(v) for v in norms]); d["grad_max_all"] = float(np.max(norms))
            if task in clipped:
                d["clip_fraction"] = summary([np.mean(np.asarray(r["per_condition"][cond]["grad_norm_preclip"])>1) for r in clipped[task]])
            report["s2"][task+"/"+cond] = d


def build_parser():
    """CLI for saved-run reporting; outputs stay under the results root by default."""
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path("results"))
    ap.add_argument("--figures",type=Path,default=None,
                    help="PNG directory (default: <results>/paper_summary/figures, or <s1-only>/summary/figures)")
    ap.add_argument("--s1-only", type=Path, help="S1 results directory; no S2 data or MNIST required")
    ap.add_argument("--expected-seeds", type=int, default=20, help="S1-only mode: require seeds 1 through this number")
    return ap


def main():
    args=build_parser().parse_args()
    plt.rcParams.update({"font.size":9,"axes.titlesize":10,"axes.labelsize":9,"legend.fontsize":7.2})
    if args.s1_only is not None:
        s1_only_summary(args.s1_only, args.figures, args.expected_seeds)
        return
    args.figures = args.figures or default_figure_directory(args.results)
    s1g=a1.load_results(str(args.results/"s1"))
    s2g=a2.load_results(str(args.results/"s2")); s2g.update(a2.load_results(str(args.results/"s2_psmnist")))
    clipped=a2.load_results(str(args.results/"s2_clipped")); clipped.update(a2.load_results(str(args.results/"s2_psmnist_clipped")))
    validate_s1_groups(s1g)
    if set(s2g)!=set(TASKS) or set(clipped)!={"adding","psmnist"}:
        raise ValueError("Incomplete final experiment groups")
    for groups in (s1g,s2g,clipped):
        validate_seeds(groups)
    validate_publication_protocol(s1g, s2g)
    validate_clipped_pairs(s2g, clipped)
    report={"dpi":DPI,"paired":{},"clipping":{},"baselines":baselines(s1g,s2g),"sources":{},
            "tailsum": tailsum_tables(s1g)}
    for groups in (s1g,s2g,clipped):
        for runs in groups.values():
            for r in runs:
                p=Path(r["_path"]); report["sources"][str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    numerical_tables(s1g,s2g,clipped,report)
    args.figures.mkdir(parents=True,exist_ok=True)
    s1_panels(s1g,args.figures,report)
    tailsum_panels(s1g,args.figures)
    s2_panels(s2g,clipped,args.figures,report)
    dest=args.results/"paper_summary";dest.mkdir(parents=True,exist_ok=True)
    with (dest/"summary.json").open("w") as f:
        json.dump(sanitize(report),f,indent=2,allow_nan=False)
    write_tailsum_table(report, dest)
    print(f"Read {len(report['sources'])} saved runs; generated {DPI}-dpi panels in {args.figures}")
    print(f"Numerical summaries and source hashes: {dest/'summary.json'}")


if __name__=="__main__":
    main()
