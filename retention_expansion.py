#!/usr/bin/env python3
"""
retention_expansion.py -- numpy core for the retention/residual product expansion.

This module implements, without any torch dependency, the objects defined in
the revised theory (main text, Section "Time-scale coupling"; supplement,
"Scope and limitations of the first-order approximation"):

  per-step split          J_j = T_j + R_j,   T_j = I - Gamma_{j-1} (diagonal retention),
                                              R_j = Gamma_{j-1} D_{j-1} W^r + G_{j-1}
  exact transport         M_{t,k} = J_t J_{t-1} ... J_{k+1}      (later transition on the LEFT)
  retention product       Phi_{t,k} = T_t ... T_{k+1}
  one-insertion term      K1_{t,k} = sum_m Phi_{t,m} R_m Phi_{m-1,k}
  remainder               E2_{t,k} = M_{t,k} - Phi_{t,k} - K1_{t,k}     (>= 2 insertions)
  diagonal coefficients   gamma0_i = [Phi]_ii, gamma1_i = [K1]_ii,
                          mu*_i = mu [M]_ii (exact), muhat_i = mu (gamma0_i + gamma1_i)
  regime quantities       r_j = ||R_j||_2 / ||T_j||_2, eta = sum_j r_j,
                          A = prod_j ||T_j||_2, kappa_i = A / gamma0_i
  bounds                  ||K1||_2 <= A eta,  ||E2||_2 <= A (e^eta - 1 - eta)

All factor lists are CHRONOLOGICAL: factors[0] is the earliest transition
(k+1) and factors[-1] the latest (t).  Every product routine multiplies new
factors on the left, so that the returned matrix is J_t ... J_{k+1}.

The functions are deliberately simple (explicit loops, float64) so that they
can be checked line by line against the manuscript.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# Ordered products and insertion expansion
# --------------------------------------------------------------------------- #

def ordered_product(factors: Sequence[np.ndarray]) -> np.ndarray:
    """Return F_t ... F_{k+1} for chronological factors [F_{k+1}, ..., F_t].

    Later transitions multiply on the LEFT (BPTT / chain-rule order).
    The empty product is the identity.
    """
    if len(factors) == 0:
        raise ValueError("ordered_product needs at least one factor; use np.eye for the empty product")
    M = np.eye(factors[0].shape[0], dtype=np.float64)
    for F in factors:            # chronological order: earliest first
        M = F @ M                # new (later) factor on the left
    return M


def reversed_product(factors: Sequence[np.ndarray]) -> np.ndarray:
    """Return F_{k+1} ... F_t (earliest transition on the LEFT).

    This is the *wrong* order for BPTT transport and is provided only as a
    control, to demonstrate that the ordering matters.
    """
    M = np.eye(factors[0].shape[0], dtype=np.float64)
    for F in reversed(factors):
        M = F @ M
    return M


def insertion_coefficients(T_list: Sequence[np.ndarray], R_list: Sequence[np.ndarray],
                           max_order: int | None = None) -> List[np.ndarray]:
    """Coefficients K^(q) of the polynomial prod_j (T_j + eps R_j) = sum_q eps^q K^(q).

    K^(0) = Phi (retention product), K^(1) = one-insertion term, K^(2) = two
    insertions, ...  Factor lists are chronological; later factors multiply on
    the left, so no matrix is ever reordered.  If max_order is given, only the
    coefficients up to that order are tracked (cheaper).
    """
    n = T_list[0].shape[0]
    coeffs = [np.eye(n, dtype=np.float64)]
    for T, R in zip(T_list, R_list):
        top = len(coeffs) if max_order is None else min(len(coeffs), max_order)
        new = [np.zeros((n, n), dtype=np.float64) for _ in range(top + 1)]
        for q, K in enumerate(coeffs):
            if q < len(new):
                new[q] += T @ K
            if q + 1 < len(new):
                new[q + 1] += R @ K
        coeffs = new
    return coeffs


class IncrementalExpansion:
    """Track Phi, K1, K2 and the exact product incrementally over a growing horizon.

    Starting at source time k (empty products), calling step(T_j, R_j) for
    j = k+1, k+2, ... updates
        M   <- (T+R) M
        K0  <- T K0                (= Phi)
        K1  <- T K1 + R K0
        K2  <- T K2 + R K1
    in O(n^3) per step, so that all lags h = 1..t-k are obtained in one sweep.
    """

    def __init__(self, n: int):
        self.n = n
        I = np.eye(n, dtype=np.float64)
        self.M = I.copy()
        self.K0 = I.copy()
        self.K1 = np.zeros((n, n), dtype=np.float64)
        self.K2 = np.zeros((n, n), dtype=np.float64)
        self.h = 0
        # regime bookkeeping
        self.log_A = 0.0          # log prod ||T_j||_2
        self.eta = 0.0            # sum_j ||R_j||_2 / ||T_j||_2
        self.log_gamma0 = np.zeros(n, dtype=np.float64)   # per-neuron log retention product

    def step(self, T: np.ndarray, R: np.ndarray) -> None:
        self.M = (T + R) @ self.M
        self.K2 = T @ self.K2 + R @ self.K1
        self.K1 = T @ self.K1 + R @ self.K0
        self.K0 = T @ self.K0
        self.h += 1
        nT = spectral_norm(T)
        nR = spectral_norm(R)
        self.log_A += math.log(nT) if nT > 0 else -math.inf
        self.eta += (nR / nT) if nT > 0 else math.inf
        d = np.diag(T)
        with np.errstate(divide="ignore"):
            self.log_gamma0 += np.where(d > 0, np.log(np.where(d > 0, d, 1.0)), -np.inf)

    @property
    def E2(self) -> np.ndarray:
        """Exact remainder with at least two insertions (structurally zero for h <= 1)."""
        if self.h <= 1:
            return np.zeros_like(self.M)
        return self.M - self.K0 - self.K1

    @property
    def A(self) -> float:
        return math.exp(self.log_A) if np.isfinite(self.log_A) else 0.0


# --------------------------------------------------------------------------- #
# Norms, coefficients, bounds
# --------------------------------------------------------------------------- #

def spectral_norm(M: np.ndarray) -> float:
    return float(np.linalg.norm(M, 2))


def offdiag(M: np.ndarray) -> np.ndarray:
    return M - np.diag(np.diag(M))


def per_step_ratios(T_list: Sequence[np.ndarray], R_list: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
    """Per-step ||T_j||_2, ||R_j||_2 and r_j = ||R_j||_2/||T_j||_2 (inf if ||T_j|| = 0)."""
    nT = np.array([spectral_norm(T) for T in T_list])
    nR = np.array([spectral_norm(R) for R in R_list])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(nT > 0, nR / nT, np.inf)
    return {"norm_T": nT, "norm_R": nR, "ratio": r}


def _scaled_expm1_minus_x(eta: float) -> float:
    """Series for (e^eta - 1 - eta) / eta^2, used for 0 <= eta < 1."""
    term = total = 0.5
    for k in range(3, 81):
        term *= eta / k
        updated = total + term
        if updated == total:
            break
        total = updated
    return total


def expm1_minus_x(eta: float) -> float:
    """e^eta - 1 - eta evaluated without cancellation.

    Convergent series for eta < 1, expm1 otherwise; inf only on overflow.
    """
    if not np.isfinite(eta):
        return math.inf
    if eta <= 0:
        return 0.0
    if eta < 1.0:
        return (eta * _scaled_expm1_minus_x(eta)) * eta
    try:
        return math.expm1(eta) - eta
    except OverflowError:
        return math.inf


def log_expm1_minus_x(eta: float) -> float:
    """log(e^eta - 1 - eta), stable for all eta > 0 (large eta: eta + log1p(-(1+eta) e^-eta))."""
    if not np.isfinite(eta):
        return math.inf
    if eta <= 0:
        return -math.inf
    if eta < 1.0:
        # Do not form eta^2: it may underflow while its logarithm is finite.
        return 2.0 * math.log(eta) + math.log(_scaled_expm1_minus_x(eta))
    if eta < 30.0:
        return math.log(expm1_minus_x(eta))
    return eta + math.log1p(-(1.0 + eta) * math.exp(-eta))


def remainder_bounds(log_A: float, eta: float) -> Dict[str, float]:
    """Manuscript bounds ||K1|| <= A eta and ||E2|| <= A (e^eta - 1 - eta), from log A.

    Both bounds are also returned in the log domain so that ratios measured/bound can
    be formed without overflow (A can be tiny and e^eta huge at the same time).
    """
    if not np.isfinite(eta) or not np.isfinite(log_A):
        return {"bound_K1": math.inf, "bound_E2": math.inf, "log_bound_K1": math.inf, "log_bound_E2": math.inf}
    log_bK1 = log_A + math.log(eta) if eta > 0 else -math.inf
    log_bE2 = log_A + log_expm1_minus_x(eta)
    return {"bound_K1": _safe_exp(log_bK1), "bound_E2": _safe_exp(log_bE2),
            "log_bound_K1": log_bK1, "log_bound_E2": log_bE2}


def _safe_exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def nonnegative_stats_from_logs(log_values: Sequence[float | None]) -> Dict[str, object]:
    """Arithmetic median/IQR/min/max of nonnegative values supplied as natural logs.

    Percentiles use linear interpolation in the original value domain, evaluated
    with logaddexp. This is NOT the geometric interpolation obtained by taking
    percentiles of logs and exponentiating. Finite logs are retained even when
    their values overflow; -inf represents zero, and None/NaN/+inf are unavailable.
    Each log_* field is the logarithm of the corresponding arithmetic statistic.
    Unrepresentable values are returned as None, with finite log_* fields intact.
    """
    inputs = list(log_values)
    logs = np.sort(np.array([x for x in inputs if x is not None and
                            (np.isfinite(x) or x == -math.inf)], dtype=np.float64))
    result = {"n": int(logs.size), "n_unavailable": len(inputs) - int(logs.size),
              "n_overflow": sum(math.isinf(_safe_exp(x)) for x in logs)}
    for name, q in (("median", 0.5), ("q25", 0.25), ("q75", 0.75), ("min", 0.0), ("max", 1.0)):
        if not logs.size:
            result[name] = result["log_" + name] = None
            continue
        position = q * (logs.size - 1)
        i = int(math.floor(position))
        weight = position - i
        if weight == 0 or logs[i] == logs[i + 1]:
            log_value = float(logs[i])
        else:
            with np.errstate(under="ignore"):
                log_value = float(np.logaddexp(logs[i] + math.log1p(-weight),
                                              logs[i + 1] + math.log(weight)))
        value = _safe_exp(log_value)
        result[name] = value if math.isfinite(value) else None
        result["log_" + name] = log_value if math.isfinite(log_value) else None
    return result


def _log_ratio(value: float, log_bound: float) -> float:
    """value / exp(log_bound) computed in the log domain; nan if undefined."""
    if value <= 0 or not np.isfinite(log_bound):
        return 0.0 if (value == 0 and np.isfinite(log_bound)) else math.nan
    return _safe_exp(math.log(value) - log_bound)


def window_diagnostics(M: np.ndarray, K0: np.ndarray, K1: np.ndarray,
                       log_A: float, eta: float, mu: float = 1.0, h: int | None = None) -> Dict[str, object]:
    """All measured quantities and bounds for one window (t,k).

    log_A is log prod_j ||T_j||_2 (the bound prefactor in the log domain).  Returned
    relative errors use the retention scale mu*gamma0 as reference (manuscript
    convention); errors relative to the exact coefficient are reported separately and
    can be large under cancellation.  For a one-transition window (h == 1) the remainder
    is structurally zero and is set to exactly zero.
    """
    n = M.shape[0]
    E2 = np.zeros_like(M) if h == 1 else M - K0 - K1
    gamma0 = np.diag(K0).copy()
    gamma1 = np.diag(K1).copy()
    mu_exact = mu * np.diag(M)
    mu_hat = mu * (gamma0 + gamma1)
    mu_zero = mu * gamma0
    A = _safe_exp(log_A) if np.isfinite(log_A) else (0.0 if log_A == -math.inf else math.nan)

    nM, nK0, nK1, nE2 = spectral_norm(M), spectral_norm(K0), spectral_norm(K1), spectral_norm(E2)
    b = remainder_bounds(log_A, eta)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        kappa = np.where(gamma0 > 0, np.exp(log_A - np.log(np.where(gamma0 > 0, gamma0, 1.0))), np.inf) if np.isfinite(log_A) else np.full(n, np.nan)
        rel0_ret = np.abs(mu_exact - mu_zero) / np.abs(mu_zero)        # zeroth order, relative to retention
        rel1_ret = np.abs(mu_exact - mu_hat) / np.abs(mu_zero)         # first order, relative to retention
        rel1_exact = np.abs(mu_exact - mu_hat) / np.abs(mu_exact)      # relative to the exact coefficient
        g1_over_g0 = np.abs(gamma1) / np.abs(gamma0)

    fro = np.linalg.norm
    return {
        "h": h,
        "norm_M": nM, "norm_Phi": nK0, "norm_K1": nK1, "norm_E2": nE2,
        "rel_matrix_err_order0": spectral_norm(M - K0) / nM if nM > 0 else np.nan,
        "rel_matrix_err_order1": nE2 / nM if nM > 0 else np.nan,
        "offdiag_fraction_M": fro(offdiag(M)) / fro(M) if fro(M) > 0 else np.nan,
        "offdiag_fraction_K1": fro(offdiag(K1)) / fro(K1) if fro(K1) > 0 else np.nan,
        "A": A, "log_A": log_A, "eta": eta,
        "bound_K1": b["bound_K1"], "bound_E2": b["bound_E2"],
        "log_bound_K1": b["log_bound_K1"], "log_bound_E2": b["log_bound_E2"],
        "K1_over_bound": _log_ratio(nK1, b["log_bound_K1"]),
        "E2_over_bound": _log_ratio(nE2, b["log_bound_E2"]),
        # per-neuron arrays
        "gamma0": gamma0, "gamma1": gamma1,
        "mu_exact": mu_exact, "mu_hat": mu_hat, "mu_zero": mu_zero,
        "kappa": kappa,
        "abs_err_order0": np.abs(mu_exact - mu_zero),
        "abs_err_order1": np.abs(mu_exact - mu_hat),
        "rel_err_order0_vs_retention": rel0_ret,
        "rel_err_order1_vs_retention": rel1_ret,
        "rel_err_order1_vs_exact": rel1_exact,
        "gamma1_over_gamma0": g1_over_g0,
        "frac_exact_positive": float(np.mean(mu_exact > 0)),
        "frac_hat_positive": float(np.mean(mu_hat > 0)),
        "n": n,
    }


# --------------------------------------------------------------------------- #
# Closed-form diagonal coefficients (manuscript Eqs. constant_diagonal,
# scalar_diagonal, multi_diagonal) -- used for regression tests
# --------------------------------------------------------------------------- #

def closed_form_diagonals(gates: np.ndarray, R_diag: np.ndarray) -> Dict[str, np.ndarray]:
    """Closed-form gamma0_i and gamma1_i from per-step gate vectors and residual diagonals.

    gates:  array (h, n) with row j-1 holding g_{j-1} (chronological); for a
            scalar or constant gate pass the broadcast vector.
    R_diag: array (h, n) with row m-1 holding [R_m]_ii.

    gamma0_i = prod_j (1 - g_j^i)
    gamma1_i = sum_m [prod_{j>m}(1-g_j^i)] [R_m]_ii [prod_{j<m}(1-g_j^i)]
    """
    rho = 1.0 - gates
    h, n = rho.shape
    gamma0 = np.prod(rho, axis=0)
    gamma1 = np.zeros(n)
    for m in range(h):
        later = np.prod(rho[m + 1:], axis=0) if m + 1 < h else np.ones(n)
        earlier = np.prod(rho[:m], axis=0) if m > 0 else np.ones(n)
        gamma1 += later * R_diag[m] * earlier
    return {"gamma0": gamma0, "gamma1": gamma1}


# --------------------------------------------------------------------------- #
# Epsilon sweep (abstract polynomial identity on the new split)
# --------------------------------------------------------------------------- #

def epsilon_sweep(T_list: Sequence[np.ndarray], R_list: Sequence[np.ndarray],
                  eps_list: Sequence[float]) -> Dict[str, np.ndarray]:
    """Truncation errors of T_1 = K0 + eps K1 and T_2 = T_1 + eps^2 K2 against
    the exact ordered product prod_j (T_j + eps R_j), in the spectral norm.

    Also returns the exact polynomial evaluation sum_q eps^q K^(q) at each eps
    as an identity check (it must coincide with the ordered product to rounding).
    Cancellation between polynomial terms can amplify relative rounding error,
    especially at large eps; this is separate from the Taylor truncation error.
    """
    coeffs = insertion_coefficients(T_list, R_list)           # all orders (exact polynomial)
    K0, K1 = coeffs[0], coeffs[1]
    K2 = coeffs[2] if len(coeffs) > 2 else np.zeros_like(K0)
    err1, err2, ident = [], [], []
    for e in eps_list:
        F = ordered_product([T + e * R for T, R in zip(T_list, R_list)])
        T1 = K0 + e * K1
        T2 = T1 + (e ** 2) * K2
        P = sum((e ** q) * K for q, K in enumerate(coeffs))
        err1.append(spectral_norm(F - T1))
        err2.append(spectral_norm(F - T2))
        ident.append(spectral_norm(F - P) / max(spectral_norm(F), 1e-300))
    eps = np.asarray(eps_list, dtype=np.float64)
    err1 = np.asarray(err1); err2 = np.asarray(err2)
    with np.errstate(divide="ignore", invalid="ignore"):
        C2 = err1 / eps ** 2
        C3 = err2 / eps ** 3
    return {"eps": eps, "err1": err1, "err2": err2, "C2": C2, "C3": C3,
            "identity_rel_err": np.asarray(ident), "norm_K0": spectral_norm(K0),
            "norm_K1": spectral_norm(K1), "norm_K2": spectral_norm(K2)}


def fit_loglog_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of log y against log x over positive finite entries."""
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    ok = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return float("nan")
    X = np.column_stack([np.ones(ok.sum()), np.log(x[ok])])
    beta, *_ = np.linalg.lstsq(X, np.log(y[ok]), rcond=None)
    return float(beta[1])


def fit_resolved_slope(eps: np.ndarray, errs: np.ndarray, order: int, window: int):
    """Slope on the contiguous window (length `window`) where errs/eps**order is flattest.

    Used for the second-order residual, whose smallest-eps values sit in
    round-off and whose largest-eps values feel higher orders.  Returns
    (slope, start, end).
    """
    eps = np.asarray(eps, dtype=np.float64); errs = np.asarray(errs, dtype=np.float64)
    n = min(max(2, window), len(eps))
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = errs / eps ** order
    best = None
    for s in range(0, len(eps) - n + 1):
        w = scaled[s:s + n]; e = errs[s:s + n]
        if np.any(w <= 0) or np.any(e <= 0) or not np.all(np.isfinite(w)):
            continue
        score = float(np.std(np.log(w)))
        if best is None or score < best[0]:
            best = (score, s, s + n, fit_loglog_slope(eps[s:s + n], e))
    if best is None:
        return fit_loglog_slope(eps[:n], errs[:n]), 0, n
    return best[3], best[1], best[2]
