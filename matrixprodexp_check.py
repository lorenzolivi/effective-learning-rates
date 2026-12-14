#!/usr/bin/env python3
"""
matrixprodexp_check.py -- Numerical validation of the Jacobian-product expansion
(single seed).

What is validated (one frozen trajectory per gate type and regime):

  1. Exact one-step Jacobians.  The analytic split J_j = T_j + R_j with
        T_j = I - Gamma_{j-1}                         (diagonal retention)
        R_j = Gamma_{j-1} D_{j-1} W^r + G_{j-1}       (candidate path + gate sensitivity)
     is compared with a direct differentiation of the one-step map (automatic
     differentiation when torch is installed, central finite differences otherwise).

  2. Ordered transport.  The exact product M_{t,k} = J_t ... J_{k+1} (later transition
     on the LEFT) is compared with the direct state sensitivity dx_t/dx_k of the unrolled
     map.  The chronologically reversed product J_{k+1} ... J_t is reported as a control:
     it must NOT agree.

  3. Insertion expansion.  M_{t,k} = Phi_{t,k} + K1_{t,k} + E2_{t,k} with
        Phi = T_t ... T_{k+1},   K1 = sum_m Phi_{t,m} R_m Phi_{m-1,k},
     and the polynomial identity prod_j (T_j + eps R_j) = sum_q eps^q K^(q) are checked
     at several eps.  First-/second-order truncation errors scale as eps^2 / eps^3.

  4. Lag sweep.  For several source times k and lags h = t - k: matrix errors of the
     zeroth- and first-order transport, the exact diagonal coefficients mu*_i = mu [M]_ii
     against mu gamma0_i and muhat_i = mu (gamma0_i + gamma1_i), the off-diagonal
     fraction of M and K1, the accumulated ratio eta_{t,k}, the prefactor A_{t,k}, the
     per-neuron factors kappa_i, and the manuscript bounds
        ||K1|| <= A eta,   ||E2|| <= A (e^eta - 1 - eta)
     next to the measured norms.  Relative coefficient errors use the retention scale
     mu gamma0_i as reference (manuscript convention); errors relative to the exact
     coefficient are reported separately.

Regimes are set by the gate bias b (added to the gate pre-activation; g ~ sigmoid(b) on
average) for scalar/multi gates, and by alpha for the constant gate.  Retention-dominated
(b = -3, alpha = 0.05), moderate (b = -1, alpha = 0.2), default (b = 0, alpha = 0.5) and
deliberately out-of-regime (b = +2, alpha = 0.8) settings are run by default.

Nothing here is trained: randomly initialized cells are driven by a fixed input signal,
without a target or loss. The default noisy-sinusoid drive is separate from the supervised
S1/S2 tasks (including sinmix); make_signal documents its exact construction. The recurrent
matrix is rescaled to a prescribed spectral norm (default 1) to control its scale while
sweeping gate settings; use --wr-spectral-norm 0 to keep the raw N(0, init_std^2) initialization.

The linear algebra lives in retention_expansion.py (numpy only).  torch is optional and
used only for automatic differentiation in the cross-checks.

Outputs (per prefix = <gate>_<regime>):
  <prefix>_lag_profile.json        all per-(source, lag) records, eps sweep, per-step norms
  <prefix>_summary.csv             regime summary (validated horizons, slopes, cross-check errors)
  <prefix>_lag_errors.png          matrix errors and bounds vs lag
  <prefix>_diag_coeff_vs_lag.png   exact / zeroth / first-order diagonal coefficients vs lag
  <prefix>_eta_kappa_vs_lag.png    eta, A and kappa vs lag
  <prefix>_error_vs_eps.png, <prefix>_C2_C3_vs_eps.png     eps sweep
  <prefix>_norms_timeseries.png, <prefix>_ratio_hist.png   per-step ||T_j||, ||R_j||, r_j

Usage:
  python matrixprodexp_check.py --outdir results/matrixprodexp_check --seed 0
  python matrixprodexp_check.py --gates scalar multi --gate-bias -3 0 --lags 1,2,4,8,16,32
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List, Sequence

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retention_expansion as rx

try:  # torch is optional (automatic differentiation for the cross-checks)
    import torch
    torch.set_default_dtype(torch.float64)
    HAVE_TORCH = True
except Exception:  # pragma: no cover
    torch = None
    HAVE_TORCH = False

GATE_KINDS = ("constant", "scalar", "multi")
DEFAULT_LAGS = "1,2,3,4,6,8,12,16,24,32,48,64,96"
FD_STEP = 1e-6
TRANSPORT_FLOOR = 1e-6   # ||dx_t/dx_k|| below this is treated as decayed for relative-error statistics


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# --------------------------------------------------------------------------- #
# Model (numpy, float64, single trajectory)
# --------------------------------------------------------------------------- #

class GatedRNN:
    """x_{t+1} = g_t * tanh(W^r x_t + W^i u_t) + (1 - g_t) * x_t with a constant, scalar or
    neuron-wise gate g_t = sigmoid(W^{r,g} x_t + W^{i,g} u_t + b).

    The gate bias b is a fixed scalar selecting the operating regime (not a parameter).
    For kind == "constant", g_t = alpha for all t.  Weights are drawn from N(0, init_std^2)
    with a numpy generator seeded by `seed`; W^r is then rescaled to spectral norm
    `wr_spectral_norm` unless that is None.
    """

    def __init__(self, kind: str, ni: int, H: int, seed: int = 0, alpha: float | None = None,
                 gate_bias: float = 0.0, init_std: float = 0.2, wr_spectral_norm: float | None = 1.0):
        assert kind in GATE_KINDS, kind
        self.kind, self.ni, self.H = kind, ni, H
        rng = np.random.default_rng(seed)
        self.Wi = rng.normal(scale=init_std, size=(H, ni))
        self.Wr = rng.normal(scale=init_std, size=(H, H))
        if wr_spectral_norm is not None and wr_spectral_norm > 0:
            self.Wr *= wr_spectral_norm / np.linalg.norm(self.Wr, 2)
        self.alpha = alpha
        self.gate_bias = float(gate_bias)
        if kind == "constant":
            assert alpha is not None and 0.0 < alpha <= 1.0, "constant gate needs alpha in (0,1]"
            self.Wgx = self.Wgu = None
        else:
            ng = 1 if kind == "scalar" else H
            self.Wgx = rng.normal(scale=init_std, size=(ng, H))
            self.Wgu = rng.normal(scale=init_std, size=(ng, ni))

    def gate_raw(self, x, u):
        return sigmoid(self.Wgx @ x + self.Wgu @ u + self.gate_bias)

    def gate(self, x, u):
        if self.kind == "constant":
            return np.full(self.H, self.alpha)
        g = self.gate_raw(x, u)
        return np.broadcast_to(g, (self.H,)).copy() if self.kind == "scalar" else g

    def step(self, x, u):
        cand = np.tanh(self.Wr @ x + self.Wi @ u)
        g = self.gate(x, u)
        return g * cand + (1.0 - g) * x

    def factors(self, x, u) -> Dict[str, np.ndarray]:
        """Analytic blocks of the transition that starts at state x (manuscript notation:
        transition j with x = x_{j-1}, u = u_{j-1})."""
        a = self.Wr @ x + self.Wi @ u
        cand = np.tanh(a)
        D = np.diag(1.0 - cand ** 2)
        if self.kind == "constant":
            g = np.full(self.H, self.alpha)
            G = np.zeros((self.H, self.H))
        else:
            graw = self.gate_raw(x, u)                       # (ng,)
            Jg = np.diag(graw * (1.0 - graw)) @ self.Wgx     # (ng, H): row derivative(s) dg/dx
            d = cand - x
            if self.kind == "scalar":
                g = np.broadcast_to(graw, (self.H,)).copy()
                G = d[:, None] @ Jg                           # rank <= 1
            else:
                g = graw
                G = np.diag(d) @ Jg
        Gam = np.diag(g)
        T = np.eye(self.H) - Gam
        R = Gam @ D @ self.Wr + G
        return {"T": T, "R": R, "G": G, "D": D, "gate": g, "cand": cand}

    # -- torch mirror of step() for automatic differentiation --
    def torch_step(self, x, u):
        Wr = torch.as_tensor(self.Wr); Wi = torch.as_tensor(self.Wi)
        cand = torch.tanh(Wr @ x + Wi @ torch.as_tensor(u))
        if self.kind == "constant":
            g = torch.full((self.H,), float(self.alpha), dtype=x.dtype)
        else:
            g = torch.sigmoid(torch.as_tensor(self.Wgx) @ x + torch.as_tensor(self.Wgu) @ torch.as_tensor(u) + self.gate_bias)
            g = g.expand(self.H) if self.kind == "scalar" else g
        return g * cand + (1.0 - g) * x


def make_signal(T: int, ni: int, seed: int = 0, kind: str = "sinusoid", noise: float = 0.05) -> np.ndarray:
    """Untrained-cell validation drive of shape (T, ni), shared by seed across cells.

    The default is sin(omega_c * s_j + psi_c) + xi_jc, with s_j on [0, 12],
    omega_c evenly spaced on [0.03, 0.09], independent psi_c ~ N(0, 1), and
    xi_jc ~ N(0, noise**2). The alternative is unit-variance Gaussian noise.
    Neither input protocol defines a target or an S1/S2 learning task.
    """
    rng = np.random.default_rng(10_000 + seed)
    if kind == "white":
        return rng.normal(size=(T, ni))
    t = np.linspace(0, 12, T)
    base = np.linspace(0.03, 0.09, ni)
    u = np.stack([np.sin(base[k] * t + rng.normal()) for k in range(ni)], axis=1)
    return u + noise * rng.normal(size=u.shape)


def simulate(model: GatedRNN, u: np.ndarray, x0: np.ndarray | None = None) -> np.ndarray:
    """States X of shape (T+1, H) with X[0] = x0 (zero by default); X[j] = x_j."""
    x = np.zeros(model.H) if x0 is None else x0.copy()
    X = [x]
    for j in range(u.shape[0]):
        x = model.step(x, u[j]); X.append(x)
    return np.stack(X)


def factor_lists(model: GatedRNN, X: np.ndarray, u: np.ndarray) -> Dict[str, list]:
    """Chronological lists of analytic blocks for transitions j = 1..T (T_j uses x_{j-1}, u_{j-1})."""
    out = {"T": [], "R": [], "G": [], "gate": [], "R_diag": [], "J": []}
    for j in range(1, X.shape[0]):
        f = model.factors(X[j - 1], u[j - 1])
        out["T"].append(f["T"]); out["R"].append(f["R"]); out["G"].append(f["G"])
        out["gate"].append(f["gate"]); out["R_diag"].append(np.diag(f["R"]).copy())
        out["J"].append(f["T"] + f["R"])
    return out


# --------------------------------------------------------------------------- #
# Direct differentiation (autograd if available, finite differences otherwise)
# --------------------------------------------------------------------------- #

def _fd_jacobian(fn, x: np.ndarray, step: float = FD_STEP) -> np.ndarray:
    n = x.size
    J = np.zeros((fn(x).size, n))
    for i in range(n):
        e = np.zeros(n); e[i] = step
        J[:, i] = (fn(x + e) - fn(x - e)) / (2 * step)
    return J


def direct_onestep_jacobian(model: GatedRNN, x: np.ndarray, u: np.ndarray, method: str) -> np.ndarray:
    if method == "autograd":
        fn = lambda xx: model.torch_step(xx, u)
        return torch.autograd.functional.jacobian(fn, torch.as_tensor(x), vectorize=True).numpy()
    return _fd_jacobian(lambda xx: model.step(xx, u), x)


def direct_transport(model: GatedRNN, X: np.ndarray, u: np.ndarray, k: int, t: int, method: str) -> np.ndarray:
    """Direct sensitivity dx_t / dx_k of the unrolled map (inputs fixed)."""
    if method == "autograd":
        def unroll(xk):
            x = xk
            for j in range(k, t):
                x = model.torch_step(x, u[j])
            return x
        return torch.autograd.functional.jacobian(unroll, torch.as_tensor(X[k]), vectorize=True).numpy()

    def unroll_np(xk):
        x = xk
        for j in range(k, t):
            x = model.step(x, u[j])
        return x
    return _fd_jacobian(unroll_np, X[k])


def default_method() -> str:
    return "autograd" if HAVE_TORCH else "fd"


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #

def check_jacobians(model, X, u, F, method) -> float:
    return max(float(np.abs(direct_onestep_jacobian(model, X[j - 1], u[j - 1], method) - F["J"][j - 1]).max())
               for j in range(1, X.shape[0]))


def check_transport_order(model, X, u, F, lags: Sequence[int], method, k0: int = 0) -> Dict[str, list]:
    """Ordered vs reversed product against the direct sensitivity for several lags."""
    rec = {"h": [], "err_ordered": [], "err_reversed": [], "norm_direct": []}
    T = len(F["J"])
    for h in lags:
        k, t = k0, k0 + h
        if t > T:
            continue
        direct = direct_transport(model, X, u, k, t, method)
        Jlist = F["J"][k:t]                       # J_{k+1} .. J_t, chronological
        rec["h"].append(int(h))
        rec["err_ordered"].append(float(np.abs(rx.ordered_product(Jlist) - direct).max()))
        rec["err_reversed"].append(float(np.abs(rx.reversed_product(Jlist) - direct).max()))
        rec["norm_direct"].append(rx.spectral_norm(direct))
    return rec


def lag_sweep(F, sources: Sequence[int], lags: Sequence[int], mu: float) -> List[dict]:
    """Records of window diagnostics for every (source k, lag h) with k + h <= T."""
    T = len(F["T"]); n = F["T"][0].shape[0]
    lagset = set(int(h) for h in lags)
    records = []
    for k in sources:
        inc = rx.IncrementalExpansion(n)
        for j in range(k + 1, T + 1):
            inc.step(F["T"][j - 1], F["R"][j - 1])
            h = j - k
            if h not in lagset:
                continue
            d = rx.window_diagnostics(inc.M, inc.K0, inc.K1, inc.log_A, inc.eta, mu=mu, h=h)
            rec = {"k": int(k), "t": int(j), "h": int(h)}
            for key in ("norm_M", "norm_Phi", "norm_K1", "norm_E2",
                        "rel_matrix_err_order0", "rel_matrix_err_order1",
                        "offdiag_fraction_M", "offdiag_fraction_K1",
                        "A", "log_A", "eta", "bound_K1", "bound_E2", "log_bound_K1", "log_bound_E2",
                        "K1_over_bound", "E2_over_bound",
                        "frac_exact_positive", "frac_hat_positive"):
                rec[key] = _f(d[key])
            # a bound check is "available" when the measured/bound ratio is a finite number
            rec["bound_check_available"] = bool(rec["K1_over_bound"] is not None and rec["E2_over_bound"] is not None)
            for key in ("gamma0", "gamma1", "mu_exact", "mu_hat", "mu_zero", "kappa",
                        "abs_err_order0", "abs_err_order1",
                        "rel_err_order0_vs_retention", "rel_err_order1_vs_retention",
                        "rel_err_order1_vs_exact", "gamma1_over_gamma0"):
                arr = np.asarray(d[key], dtype=np.float64)
                fin = arr[np.isfinite(arr)]
                rec[key + "_median"] = _f(np.median(fin)) if fin.size else None
                rec[key + "_min"] = _f(fin.min()) if fin.size else None
                rec[key + "_max"] = _f(fin.max()) if fin.size else None
            i_slow = int(np.argmax(d["gamma0"]))   # slowest neuron: the bound is most informative there
            rec["slowest_rel_err_order1_vs_retention"] = _f(d["rel_err_order1_vs_retention"][i_slow])
            rec["slowest_kappa"] = _f(d["kappa"][i_slow])
            records.append(rec)
    return records


def _f(x):
    x = float(x)
    return x if math.isfinite(x) else None


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #

def regime_table(records: List[dict], lags: Sequence[int]) -> List[dict]:
    """Median over sources of the key quantities, per lag."""
    rows = []
    for h in lags:
        rs = [r for r in records if r["h"] == h]
        if not rs:
            continue

        def med(key):
            v = np.array([r[key] for r in rs if r[key] is not None], dtype=np.float64)
            return _f(np.median(v)) if v.size else None

        rows.append({
            "h": int(h), "n_windows": len(rs),
            "eta": med("eta"), "A": med("A"),
            "rel_matrix_err_order0": med("rel_matrix_err_order0"),
            "rel_matrix_err_order1": med("rel_matrix_err_order1"),
            "coef_rel_err_order0_vs_retention_median": med("rel_err_order0_vs_retention_median"),
            "coef_rel_err_order1_vs_retention_median": med("rel_err_order1_vs_retention_median"),
            "coef_rel_err_order1_vs_exact_median": med("rel_err_order1_vs_exact_median"),
            "slowest_rel_err_order1_vs_retention": med("slowest_rel_err_order1_vs_retention"),
            "kappa_median": med("kappa_median"), "kappa_max": med("kappa_max"),
            "offdiag_fraction_M": med("offdiag_fraction_M"),
            "E2_over_bound": med("E2_over_bound"), "K1_over_bound": med("K1_over_bound"),
            "frac_exact_positive": med("frac_exact_positive"),
            "frac_hat_positive": med("frac_hat_positive"),
        })
    return rows


def validated_horizon(rows: List[dict], key: str, tol: float) -> int:
    """Largest tabulated lag such that `key` <= tol at that lag and at all smaller tabulated
    lags (0 if none)."""
    best = 0
    for r in rows:
        v = r[key]
        if v is None or v > tol:
            break
        best = r["h"]
    return best


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #

class _FiniteLogLocator(LogLocator):
    """Exclude unrepresentable ticks, not data, on very wide logarithmic axes."""

    def tick_values(self, vmin, vmax):
        # LogLocator includes ticks beyond the visible limits; those can overflow.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ticks = super().tick_values(vmin, vmax)
        return ticks[np.isfinite(ticks) & (ticks > 0)]


def set_log_y(ax):
    """Mask nonpositive values and keep log-axis limits and ticks representable."""
    # Remove padding only if it would take the limits outside the float64 range.
    lo, hi = ax.yaxis.get_data_interval()
    lo = max(lo, ax.yaxis.get_minpos())
    if np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi:
        log_lo, log_hi = math.log(lo), math.log(hi)
        padding = ax.margins()[1] * (log_hi - log_lo)
        if (log_hi + padding > math.log(np.finfo(float).max) or
                log_lo - padding < math.log(np.nextafter(0.0, 1.0))):
            ax.margins(y=0)
    ax.set_yscale("log", nonpositive="mask")
    ax.yaxis.set_major_locator(_FiniteLogLocator(base=10, subs=(1.0,)))
    ax.yaxis.set_minor_locator(_FiniteLogLocator(base=10, subs="auto"))


def bound_statistics(records, key):
    """Retain overflowing bounds using their saved logs; distinguish unavailable bounds."""
    logs = []
    for record in records:
        value = record.get("log_" + key)
        if value is None:
            raw = record.get(key)
            if raw is not None and np.isfinite(raw) and raw >= 0:
                value = math.log(raw) if raw > 0 else -math.inf
        logs.append(value)
    return rx.nonnegative_stats_from_logs(logs)


def statistic_log10(stats, name):
    """Logarithm of an arithmetic statistic, including values beyond float64 range."""
    value = stats.get("log_" + name)
    if value is not None and np.isfinite(value):
        return value / math.log(10)
    value = stats.get(name)
    return math.log10(value) if value is not None and np.isfinite(value) and value > 0 else np.nan


def format_log10_y(ax):
    """Label directly plotted log10 coordinates as powers of ten, without exponentiating."""
    ax.set_yscale("linear")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda exponent, _: rf"$10^{{{exponent:g}}}$"))


def _med(records, h, key):
    v = [r[key] for r in records if r["h"] == h and r[key] is not None]
    return np.median(v) if v else np.nan


def _vals(vals):
    return [v if (v is not None and np.isfinite(v)) else np.nan for v in vals]


def plot_lag_errors(prefix, rows, records, outdir):
    h = np.array([r["h"] for r in rows], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for key, lab, st in (("norm_M", r"$\|M_{t,k}\|_2$", "-"), ("norm_Phi", r"$\|\Phi_{t,k}\|_2$", "--"),
                         ("norm_K1", r"$\|K^{(1)}_{t,k}\|_2$", "-."), ("norm_E2", r"$\|E^{(\geq 2)}_{t,k}\|_2$", ":")):
        ax.plot(h, [statistic_log10({"median": _med(records, hh, key)}, "median") for hh in h],
                st, marker="o", ms=3, label=lab)
    for key, color, label in (("bound_K1", "gray", r"bound $A\eta$"),
                              ("bound_E2", "black", r"bound $A(e^{\eta}-1-\eta)$")):
        values = [statistic_log10(bound_statistics([r for r in records if r["h"] == hh], key), "median") for hh in h]
        ax.plot(h, values, color=color, lw=1, label=label)
    format_log10_y(ax)
    ax.set_xlabel("lag $h=t-k$"); ax.set_ylabel("spectral norm (median over sources)")
    ax.set_title("Transport, expansion terms and bounds"); ax.legend(fontsize=7)
    ax = axes[1]
    ax.semilogy(h, _vals([r["rel_matrix_err_order0"] for r in rows]), marker="o", ms=3, label=r"$\|M-\Phi\|/\|M\|$")
    ax.semilogy(h, _vals([r["rel_matrix_err_order1"] for r in rows]), marker="s", ms=3, label=r"$\|E^{(\geq 2)}\|/\|M\|$")
    ax.semilogy(h, _vals([r["coef_rel_err_order0_vs_retention_median"] for r in rows]), marker="^", ms=3, ls="--",
                label=r"$|\mu^*-\mu\gamma^{(0)}|/\mu\gamma^{(0)}$ (median $i$)")
    ax.semilogy(h, _vals([r["coef_rel_err_order1_vs_retention_median"] for r in rows]), marker="v", ms=3, ls="--",
                label=r"$|\mu^*-\hat{\mu}^*|/\mu\gamma^{(0)}$ (median $i$)")
    ax.semilogy(h, _vals([r["offdiag_fraction_M"] for r in rows]), marker="x", ms=3, ls=":", label=r"off-diagonal fraction of $M$")
    ax.axhline(1.0, color="gray", lw=0.8)
    set_log_y(ax)
    ax.set_xlabel("lag $h=t-k$"); ax.set_ylabel("relative error"); ax.set_title("Zeroth- and first-order errors")
    ax.legend(fontsize=7)
    fig.suptitle(prefix); fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{prefix}_lag_errors.png"), dpi=200); plt.close(fig)


def plot_diag_coeff(prefix, records, outdir):
    h = np.array(sorted(set(r["h"] for r in records)), dtype=float)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for key, lab, st in (("mu_exact_median", r"$\mu^{*(i)}_{t,k}$ (exact)", "-"), ("mu_zero_median", r"$\mu\gamma^{(0,i)}_{t,k}$", "--"),
                         ("mu_hat_median", r"$\hat{\mu}^{*(i)}_{t,k}$", "-.")):
        ax.plot(h, [_med(records, hh, key) for hh in h], st, marker="o", ms=3, label=lab)
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set_xlabel("lag $h=t-k$"); ax.set_ylabel("median over neurons and sources")
    ax.set_title(f"Diagonal coefficients: {prefix}"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, f"{prefix}_diag_coeff_vs_lag.png"), dpi=200); plt.close(fig)


def plot_eta_kappa(prefix, rows, outdir):
    h = np.array([r["h"] for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.semilogy(h, [r["eta"] for r in rows], marker="o", ms=3, label=r"$\eta_{t,k}$")
    ax.semilogy(h, [r["A"] for r in rows], marker="s", ms=3, label=r"$A_{t,k}$")
    ax.semilogy(h, [r["kappa_median"] for r in rows], marker="^", ms=3, ls="--", label=r"$\kappa^{(i)}$ median")
    ax.semilogy(h, [r["kappa_max"] for r in rows], marker="v", ms=3, ls="--", label=r"$\kappa^{(i)}$ max")
    ax.axhline(1.0, color="gray", lw=0.8); ax.axhline(math.log(2), color="gray", lw=0.8, ls=":")
    set_log_y(ax)
    ax.set_xlabel("lag $h=t-k$"); ax.set_title(f"Regime quantities: {prefix}"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, f"{prefix}_eta_kappa_vs_lag.png"), dpi=200); plt.close(fig)


def plot_eps(prefix, sw, outdir):
    eps = sw["eps"]
    plt.figure(figsize=(5.2, 4))
    plt.loglog(eps, sw["err1"], marker="o", label=r"$\|F-T_1\|_2$"); plt.loglog(eps, sw["err2"], marker="s", label=r"$\|F-T_2\|_2$")
    set_log_y(plt.gca())
    plt.xlabel(r"$\varepsilon$"); plt.ylabel("truncation error"); plt.title(f"Truncation error vs $\\varepsilon$: {prefix}")
    plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{prefix}_error_vs_eps.png"), dpi=200); plt.close()
    plt.figure(figsize=(5.2, 4))
    plt.loglog(eps, sw["C2"], marker="o", label=r"$C_2(\varepsilon)=\|F-T_1\|/\varepsilon^2$")
    plt.loglog(eps, sw["C3"], marker="s", ls="--", label=r"$C_3(\varepsilon)=\|F-T_2\|/\varepsilon^3$")
    set_log_y(plt.gca())
    plt.xlabel(r"$\varepsilon$"); plt.ylabel("rescaled remainder"); plt.title(f"Rescaled remainders: {prefix}")
    plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{prefix}_C2_C3_vs_eps.png"), dpi=200); plt.close()


def plot_perstep(prefix, ps, outdir):
    t = np.arange(1, len(ps["norm_T"]) + 1)
    fig, ax1 = plt.subplots(figsize=(6.5, 4))
    ax1.plot(t, ps["norm_T"], label=r"$\|T_j\|_2$"); ax1.plot(t, ps["norm_R"], label=r"$\|R_j\|_2$")
    ax1.set_xlabel("transition $j$"); ax1.set_ylabel("spectral norm")
    ax2 = ax1.twinx(); ax2.plot(t, ps["ratio"], ":", color="C2", label=r"$r_j$"); ax2.set_ylabel(r"$r_j$")
    l1, n1 = ax1.get_legend_handles_labels(); l2, n2 = ax2.get_legend_handles_labels()
    fig.legend(l1 + l2, n1 + n2, loc="upper right", fontsize=8); fig.suptitle(f"Per-step norms: {prefix}")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, f"{prefix}_norms_timeseries.png"), dpi=200); plt.close(fig)
    plt.figure(figsize=(5, 3.8)); plt.hist(ps["ratio"][np.isfinite(ps["ratio"])], bins=30)
    plt.xlabel(r"$r_j=\|R_j\|_2/\|T_j\|_2$"); plt.ylabel("count"); plt.title(f"Per-step ratios: {prefix}")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{prefix}_ratio_hist.png"), dpi=200); plt.close()


# --------------------------------------------------------------------------- #
# One configuration
# --------------------------------------------------------------------------- #

def regime_prefix(kind: str, alpha: float | None, gate_bias: float) -> str:
    return f"constant_a{alpha:g}" if kind == "constant" else f"{kind}_b{gate_bias:+g}"


def run_one(kind: str, T: int, H: int, ni: int, seed: int, mu: float,
            alpha: float | None, gate_bias: float, wr_spectral_norm: float | None,
            init_std: float, signal: str, lags: Sequence[int], sources: Sequence[int],
            eps_list: Sequence[float], fit_first: int, transport_lags: Sequence[int],
            outdir: str, make_plots: bool = True, verbose: bool = True, method: str | None = None) -> dict:
    os.makedirs(outdir, exist_ok=True)
    method = method or default_method()
    prefix = regime_prefix(kind, alpha, gate_bias)

    model = GatedRNN(kind, ni, H, seed=seed, alpha=alpha, gate_bias=gate_bias, init_std=init_std,
                     wr_spectral_norm=wr_spectral_norm)
    u = make_signal(T, ni, seed=seed, kind=signal)
    X = simulate(model, u)
    F = factor_lists(model, X, u)

    err_jac = check_jacobians(model, X, u, F, method)                                   # 1.
    tr = check_transport_order(model, X, u, F, transport_lags, method, k0=0)           # 2.
    sw = rx.epsilon_sweep(F["T"], F["R"], eps_list)                                     # 3.
    N = min(max(2, fit_first), len(eps_list))
    slope1 = rx.fit_loglog_slope(sw["eps"][:N], sw["err1"][:N])
    slope2, s2a, s2b = rx.fit_resolved_slope(sw["eps"], sw["err2"], order=3, window=N)
    lags = [h for h in lags if h <= T]; sources = [k for k in sources if k < T]
    records = lag_sweep(F, sources, lags, mu)                                           # 4.
    rows = regime_table(records, lags)
    ps = rx.per_step_ratios(F["T"], F["R"])
    finite_ratios = ps["ratio"][np.isfinite(ps["ratio"])]
    gates = np.array(F["gate"])

    summary = {
        "prefix": prefix, "kind": kind, "seed": seed, "T": T, "H": H, "ni": ni, "mu": mu,
        "alpha": alpha, "gate_bias": gate_bias, "wr_spectral_norm": wr_spectral_norm,
        "wr_spectral_norm_actual": float(np.linalg.norm(model.Wr, 2)),
        "signal": signal, "diff_method": method,
        "gate_mean": float(gates.mean()), "gate_min": float(gates.min()), "gate_max": float(gates.max()),
        "max_abs_err_onestep_jacobian_vs_direct": err_jac,
        "transport_check": tr,
        "max_err_ordered_vs_direct": max(tr["err_ordered"]) if tr["h"] else None,
        # relative errors are only meaningful while the transport has not decayed below the
        # differentiation noise floor (finite differences: ~1e-9 absolute); lags with
        # ||direct|| < TRANSPORT_FLOOR are excluded from the relative statistics
        "max_rel_err_ordered_vs_direct": max([e / n for e, n in zip(tr["err_ordered"], tr["norm_direct"]) if n > TRANSPORT_FLOOR] or [float("nan")]),
        # reversed-order control over lags >= 2 (at h = 1 both orders coincide trivially)
        "min_err_reversed_vs_direct": min([e for h, e in zip(tr["h"], tr["err_reversed"]) if h >= 2] or [float("nan")]),
        "min_rel_err_reversed_vs_direct": min([e / n for h, e, n in zip(tr["h"], tr["err_reversed"], tr["norm_direct"]) if h >= 2 and n > TRANSPORT_FLOOR] or [float("nan")]),
        "eps_identity_max_rel_err": float(sw["identity_rel_err"].max()),
        "eps_slope_first_order": slope1, "eps_slope_second_order": slope2,
        "eps_slope2_window": [float(sw["eps"][s2a]), float(sw["eps"][s2b - 1])],
        "ratio_median": float(np.median(finite_ratios)) if finite_ratios.size else None,
        "ratio_p90": float(np.percentile(finite_ratios, 90)) if finite_ratios.size else None,
        "ratio_max": float(finite_ratios.max()) if finite_ratios.size else None,
        "n_steps_with_zero_retention": int(np.sum(~np.isfinite(ps["ratio"]))),
        # at zero retention the polynomial has a single term of order h, so the eps-sweep
        # truncation errors scale as eps^h and the fitted slopes equal h rather than 2 and 3
        "retention_vanishes": bool(np.any(~np.isfinite(ps["ratio"]))),
        "lag_eta_lt_1": validated_horizon(rows, "eta", 1.0),
        "lag_eta_lt_log2": validated_horizon(rows, "eta", math.log(2)),
        "lag_coef_order0_rel_err_le_0.1": validated_horizon(rows, "coef_rel_err_order0_vs_retention_median", 0.1),
        "lag_coef_order1_rel_err_le_0.1": validated_horizon(rows, "coef_rel_err_order1_vs_retention_median", 0.1),
        "lag_coef_order0_rel_err_le_0.5": validated_horizon(rows, "coef_rel_err_order0_vs_retention_median", 0.5),
        "lag_coef_order1_rel_err_le_0.5": validated_horizon(rows, "coef_rel_err_order1_vs_retention_median", 0.5),
        "lag_matrix_order1_rel_err_le_0.1": validated_horizon(rows, "rel_matrix_err_order1", 0.1),
        # violated / unavailable are counted separately: a window whose ratios are undefined
        # (zero retention, eta = inf) is neither a pass nor a failure of the bound
        "bounds_violated": int(sum(1 for r in records if r["bound_check_available"] and
                                   (r["E2_over_bound"] > 1 + 1e-9 or r["K1_over_bound"] > 1 + 1e-9))),
        "bounds_unavailable": int(sum(1 for r in records if not r["bound_check_available"])),
        "n_windows": len(records),
    }

    with open(os.path.join(outdir, f"{prefix}_lag_profile.json"), "w") as f:
        json.dump({"summary": summary, "table": rows, "records": records,
                   "eps_sweep": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in sw.items()},
                   "per_step": {k: v.tolist() for k, v in ps.items()},
                   "gates": gates.tolist()}, f, indent=1)
    with open(os.path.join(outdir, f"{prefix}_summary.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["metric", "value"])
        for k_, v in summary.items():
            if k_ != "transport_check":
                w.writerow([k_, v])
        w.writerow([])
        if rows:
            cols = list(rows[0].keys()); w.writerow(cols)
            for r in rows:
                w.writerow([r[c] for c in cols])

    if make_plots:
        plot_lag_errors(prefix, rows, records, outdir); plot_diag_coeff(prefix, records, outdir)
        plot_eta_kappa(prefix, rows, outdir); plot_eps(prefix, sw, outdir); plot_perstep(prefix, ps, outdir)

    if verbose:
        print(f"\n[{prefix}] gates: mean={gates.mean():.3f} (min {gates.min():.3f}, max {gates.max():.3f}); "
              f"||W^r||_2={summary['wr_spectral_norm_actual']:.2f}; differentiation: {method}")
        print(f"[{prefix}] one-step Jacobian vs direct: {err_jac:.1e}")
        print(f"[{prefix}] transport vs direct, max-abs error (h: ordered / reversed control / ||direct||): " +
              ", ".join(f"{h}: {eo:.1e} / {er:.1e} / {nd:.1e}" for h, eo, er, nd in zip(tr["h"], tr["err_ordered"], tr["err_reversed"], tr["norm_direct"])))
        print(f"[{prefix}] eps sweep: identity err {summary['eps_identity_max_rel_err']:.1e}, slopes {slope1:.2f} (expect 2), "
              f"{slope2:.2f} (expect 3, window {summary['eps_slope2_window'][0]:.0e}..{summary['eps_slope2_window'][1]:.0e})")
        print(f"[{prefix}] per-step r_j: median {_g(summary['ratio_median'])}, p90 {_g(summary['ratio_p90'])}, max {_g(summary['ratio_max'])}"
              f"; steps with zero retention: {summary['n_steps_with_zero_retention']}")
        print(f"[{prefix}] largest tabulated lag with eta<1: {summary['lag_eta_lt_1']}, eta<log2: {summary['lag_eta_lt_log2']}; "
              f"coef rel err <=0.1: order0 {summary['lag_coef_order0_rel_err_le_0.1']}, order1 {summary['lag_coef_order1_rel_err_le_0.1']}; "
              f"<=0.5: order0 {summary['lag_coef_order0_rel_err_le_0.5']}, order1 {summary['lag_coef_order1_rel_err_le_0.5']}; "
              f"bounds violated: {summary['bounds_violated']}/{summary['n_windows']} "
              f"(unavailable: {summary['bounds_unavailable']})")
        print(f"[{prefix}]    h      eta     ||M||    rel0(M)  rel1(M)   coef0    coef1   offdiag  kappa_max E2/bound pos(ex) pos(hat)")
        for r in rows:
            print(f"[{prefix}] {r['h']:4d} " + " ".join(_g(v) for v in (
                r["eta"], _med(records, r["h"], "norm_M"), r["rel_matrix_err_order0"], r["rel_matrix_err_order1"],
                r["coef_rel_err_order0_vs_retention_median"], r["coef_rel_err_order1_vs_retention_median"],
                r["offdiag_fraction_M"], r["kappa_max"], r["E2_over_bound"],
                r["frac_exact_positive"], r["frac_hat_positive"])))
    return summary


def _g(x):
    return "   nan  " if x is None or not np.isfinite(x) else f"{x:8.2e}"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_list(s: str, typ=float):
    return [typ(x) for x in s.split(",") if x.strip() != ""]


def add_common_args(ap: argparse.ArgumentParser):
    ap.add_argument("--gates", nargs="+", default=list(GATE_KINDS), choices=GATE_KINDS)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.2, 0.5, 0.8],
                    help="constant-gate update rates (regimes)")
    ap.add_argument("--gate-bias", type=float, nargs="+", default=[-3.0, -1.0, 0.0, 2.0],
                    help="fixed gate pre-activation offsets (regimes) for scalar/multi gates")
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--input-dim", type=int, default=3)
    ap.add_argument("--mu", type=float, default=1.0, help="nominal step size multiplying the coefficients")
    ap.add_argument("--wr-spectral-norm", type=float, default=1.0,
                    help="rescale W^r to this spectral norm after init (<=0: keep the raw N(0,init_std^2) init)")
    ap.add_argument("--init-std", type=float, default=0.2)
    ap.add_argument("--signal", choices=["sinusoid", "white"], default="sinusoid")
    ap.add_argument("--lags", type=str, default=DEFAULT_LAGS)
    ap.add_argument("--sources", type=str, default="0,10,20,30,40,50", help="source times k for the lag sweep")
    ap.add_argument("--eps", type=str, default="1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1")
    ap.add_argument("--fit-first", type=int, default=4)
    ap.add_argument("--transport-lags", type=str, default="1,2,5,10,20,40",
                    help="lags at which the ordered/reversed products are checked against direct differentiation")
    ap.add_argument("--diff-method", choices=["auto", "autograd", "fd"], default="auto",
                    help="direct differentiation for the cross-checks: autograd (torch) or central finite differences")


def configs_from_args(args):
    cfgs = []
    for kind in args.gates:
        if kind == "constant":
            cfgs += [(kind, a, 0.0) for a in args.alphas]
        else:
            cfgs += [(kind, None, b) for b in args.gate_bias]
    return cfgs


def method_from_args(args) -> str:
    if args.diff_method == "auto":
        return default_method()
    if args.diff_method == "autograd" and not HAVE_TORCH:
        raise SystemExit("--diff-method autograd requires torch; use --diff-method fd")
    return args.diff_method


def main():
    ap = argparse.ArgumentParser(description="Single-seed validation of the Jacobian-product expansion and its first-order approximation.")
    add_common_args(ap)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default="results/matrixprodexp_check")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    lags = parse_list(args.lags, int); sources = parse_list(args.sources, int)
    eps_list = parse_list(args.eps); tlags = parse_list(args.transport_lags, int)
    wr = args.wr_spectral_norm if args.wr_spectral_norm > 0 else None
    method = method_from_args(args)
    for kind, alpha, b in configs_from_args(args):
        run_one(kind, args.T, args.hidden, args.input_dim, args.seed, args.mu, alpha, b, wr,
                args.init_std, args.signal, lags, sources, eps_list, args.fit_first, tlags,
                args.outdir, make_plots=not args.no_plots, verbose=True, method=method)


if __name__ == "__main__":
    main()
