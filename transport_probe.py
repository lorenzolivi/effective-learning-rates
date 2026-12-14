#!/usr/bin/env python3
"""
transport_probe.py -- numpy probing core shared by the S1 and S2 experiments.

Everything here operates on *forward buffers* exported from a torch model
(states, pre-activations, gate values) as numpy arrays, so the analysis is
independent of torch and can be tested without it.  The objects follow the
paper's ordered-product convention:

  per-step split      J_j = T_j + R_j,  T_j = I - Gamma_{j-1},
                                        R_j = Gamma_{j-1} D_{j-1} W^r + G_{j-1}
  transport           M_{t,k} = J_t ... J_{k+1}          (later transition on the LEFT)
  retention product   Phi_{t,k} = T_t ... T_{k+1}
  one insertion       K1_{t,k} = sum_m Phi_{t,m} R_m Phi_{m-1,k}
  coefficients        mu*_i = mu [M]_ii (exact), gamma0_i = [Phi]_ii, gamma1_i = [K1]_ii,
                      muhat_i = mu (gamma0_i + gamma1_i)
  regime              r_j = ||R_j||/||T_j||, eta = sum r_j, A = prod ||T_j||, kappa_i = A/gamma0_i

Array conventions (B sequences, T transitions, H neurons):
  X   : (B, T+1, H)   states, X[:, j] = x_j, X[:, 0] = x_0
  As  : (B, T, H)     candidate pre-activations a_{j-1} used by transition j (index j-1)
  G   : (B, T, ng)    gate values g_{j-1} (ng = 1 scalar gate, ng = H multi-gate)
  AG  : (B, T, ng)    gate pre-activations (including any fixed offset)
  U   : (B, T, ni)    inputs u_{j-1}
Block arrays returned by `blocks_from_buffers` are (B, T, H, H) with index j-1 for
transition j, i.e. blocks[:, 0] is the transition x_0 -> x_1.

Main entry points:
  blocks_from_buffers(...)       analytic J, T, R, G blocks (batched)
  sweep_sources(...)             incremental M / Phi / K1 over lags, per-neuron diagnostics
  beyond_lag_test(...)           held-out prediction of mu* from retention vs lag only
  spectrum_metrics(...)          AI_r, CE_r, effective rank of a matrix
  bptt_gradients(...)            exact BPTT gradients from the ordered products (for
                                 the autograd cross-check of the gradient decomposition)
  gate_statistics(...), timescale_fits(...)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

KINDS = ("leaky", "scalar", "multigate", "plain")
# Bump when stored S1/S2 analysis quantities change, independently of training settings.
ANALYSIS_VERSION = 2


def validate_analysis_version(config, path):
    """Reject obsolete analysis outputs before aggregation, including single-seed groups."""
    version = config.get("analysis_version") if isinstance(config, dict) else None
    if version != ANALYSIS_VERSION:
        raise RuntimeError(f"{path} has analysis_version={version!r}; expected {ANALYSIS_VERSION}. "
                           "Re-run with --force or a fresh --out directory")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #

def blocks_from_buffers(kind: str, X: np.ndarray, As: np.ndarray, Wr: np.ndarray,
                        alpha: Optional[float] = None, G: Optional[np.ndarray] = None,
                        AG: Optional[np.ndarray] = None, Wrg: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Analytic per-step blocks for a batch of trajectories.

    kind: 'leaky' (constant gate alpha), 'scalar', 'multigate', or 'plain' (no gate:
    J = D W^r, T = 0, R = J -- the alpha = 1 endpoint).
    Returns dict with 'J', 'T', 'R', 'Gblock' of shape (B, T, H, H), 'gate' (B, T, H)
    and 'R_diag' (B, T, H).
    """
    X = np.asarray(X, dtype=np.float64); As = np.asarray(As, dtype=np.float64); Wr = np.asarray(Wr, dtype=np.float64)
    B, T, H = As.shape
    D = 1.0 - np.tanh(As) ** 2                              # (B,T,H)  phi'(a_{j-1})
    DW = D[..., None] * Wr[None, None, :, :]                # (B,T,H,H)  diag(D) W^r
    I = np.eye(H)
    if kind == "plain":
        gate = np.ones((B, T, H))
        Gb = np.zeros((B, T, H, H))
    elif kind == "leaky":
        assert alpha is not None
        gate = np.full((B, T, H), float(alpha))
        Gb = np.zeros((B, T, H, H))
    else:
        assert G is not None and AG is not None and Wrg is not None
        G = np.asarray(G, dtype=np.float64); AG = np.asarray(AG, dtype=np.float64); Wrg = np.asarray(Wrg, dtype=np.float64)
        sig = sigmoid(AG); dsig = sig * (1.0 - sig)         # (B,T,ng)
        d = np.tanh(As) - X[:, :-1, :]                      # (B,T,H)  phi(a_{j-1}) - x_{j-1}
        if kind == "scalar":
            gate = np.broadcast_to(G, (B, T, H)).copy()
            row = dsig * Wrg                                # (B,T,1)*(1,H) -> (B,T,H): sigma' W^{r,g}
            Gb = d[..., :, None] * row[..., None, :]        # rank-1 outer products (B,T,H,H)
        elif kind == "multigate":
            gate = G.copy()
            Jg = dsig[..., :, None] * Wrg[None, None, :, :] # (B,T,H,H): diag(sigma') W^{r,g}
            Gb = d[..., :, None] * Jg
        else:
            raise ValueError(kind)
    Tb = I[None, None] - gate[..., :, None] * I[None, None]  # I - diag(g)
    Rb = gate[..., :, None] * DW + Gb                        # diag(g) D W^r + G
    J = Tb + Rb
    return {"J": J, "T": Tb, "R": Rb, "Gblock": Gb, "gate": gate,
            "R_diag": np.einsum("btii->bti", Rb), "D": D, "T_is_diagonal": True}


# --------------------------------------------------------------------------- #
# Spectral metrics
# --------------------------------------------------------------------------- #

EPS64 = float(np.finfo(np.float64).eps)


def spectrum_keys(rs=(5, 10, 20)):
    return [f"AI{r}" for r in rs] + [f"CE{r}" for r in rs] + ["erank", "rank"]


def spectrum_metrics(M: np.ndarray, rs: Sequence[int] = (5, 10, 20)) -> Dict[str, float]:
    """Scale-free spectral metrics of one matrix: AI_r = s_1/s_r, CE_r = sum_{i<=r} s_i^2 / sum_i s_i^2,
    effective rank exp(H(s^2/sum s^2)), and the numerical rank (number of singular values above
    eps * max(m, n) relative to s_1, the LAPACK convention).

    The singular values are normalised by s_1 before anything is squared, so a matrix of size
    1e-200 or 1e+200 gives the same metrics as the identity-scaled one.  A ratio AI_r whose
    denominator s_r lies below the numerical-rank threshold is *unresolved* and reported as NaN
    (the "rank" entry says how many ratios are resolved); a matrix with non-finite entries or
    s_1 = 0 gives NaN for every metric and rank 0.
    """
    M = np.asarray(M, dtype=np.float64)
    out = {k: np.nan for k in spectrum_keys(rs)}
    out["rank"] = 0
    if M.size == 0 or not np.all(np.isfinite(M)):
        return out
    scale = float(np.max(np.abs(M)))
    if scale == 0:
        return out
    s = np.linalg.svd(M / scale, compute_uv=False)
    if s.size == 0 or not np.isfinite(s[0]) or s[0] <= 0:
        return out
    sn = s / s[0]
    rank = int(np.sum(sn > EPS64 * max(M.shape)))
    p = sn ** 2 / float(np.sum(sn ** 2))
    for r in rs:
        rr = min(max(1, r), s.size)
        out[f"AI{r}"] = float(1.0 / sn[rr - 1]) if rr <= rank else np.nan
        out[f"CE{r}"] = float(np.sum(p[:rr]))
    pp = p[p > 0]
    out["erank"] = float(np.exp(-np.sum(pp * np.log(pp))))
    out["rank"] = rank
    return out


def spectrum_metrics_batch(Ms: np.ndarray, rs=(5, 10, 20)) -> Dict[str, np.ndarray]:
    keys = spectrum_keys(rs)
    res = {k: np.full(Ms.shape[0], np.nan) for k in keys}
    for b in range(Ms.shape[0]):
        m = spectrum_metrics(Ms[b], rs)
        for k in keys:
            res[k][b] = m[k]
    return res


def vector_norms_and_directions(A: np.ndarray):
    """L2 norms and unit directions along the last axis, without squaring original scales.

    Zero vectors retain zero directions. Non-finite vectors have undefined directions;
    their norms are NaN if any entry is NaN, otherwise inf. A finite vector can have a
    representable unit direction even when its norm exceeds the float64 range.
    """
    A = np.asarray(A, dtype=np.float64)
    if A.shape[-1] == 0:
        return np.zeros(A.shape[:-1]), np.zeros_like(A)
    scale = np.max(np.abs(A), axis=-1, keepdims=True)
    finite = np.isfinite(scale)
    scaled = np.divide(A, scale, out=np.zeros_like(A), where=finite & (scale > 0))
    lengths = np.sqrt(np.sum(scaled * scaled, axis=-1, keepdims=True))
    directions = np.divide(scaled, lengths, out=np.zeros_like(A), where=lengths > 0)
    directions = np.where(finite, directions, np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.where(finite, scale * lengths, scale)
    return norms[..., 0], directions


def scaled_frobenius(A: np.ndarray) -> np.ndarray:
    """Frobenius norms of a stack (B,H,H) computed on max-abs-scaled copies, so that entries of
    size 1e-200 do not underflow when squared. NaN and infinite norms remain distinct."""
    A = np.asarray(A, dtype=np.float64)
    return vector_norms_and_directions(A.reshape(A.shape[0], -1))[0]


def spectral_norm_batch(A: np.ndarray) -> np.ndarray:
    """Largest singular value per matrix; NaN entries remain undefined rather than infinite."""
    out = np.full(A.shape[0], np.nan)
    for b in range(A.shape[0]):
        if np.any(np.isnan(A[b])):
            continue
        if np.any(np.isinf(A[b])):
            out[b] = np.inf
            continue
        out[b] = float(np.linalg.norm(A[b], 2))
    return out


def offdiag_fraction(M: np.ndarray) -> np.ndarray:
    """||M - diag(M)||_F / ||M||_F per matrix of a stack (B,H,H), scale-free (NaN for M = 0 or
    non-finite M)."""
    B, H, _ = M.shape
    I = np.eye(H)
    scale = np.abs(M).max(axis=(1, 2))
    out = np.full(B, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        for b in range(B):
            sc = scale[b]
            if not np.isfinite(sc) or sc == 0:
                continue
            Ms = M[b] / sc
            d = np.diag(Ms)
            out[b] = float(np.linalg.norm(Ms - d[:, None] * I) / np.linalg.norm(Ms))
    return out


# --------------------------------------------------------------------------- #
# Incremental sweeps
# --------------------------------------------------------------------------- #

def sweep_sources(blocks: Dict[str, np.ndarray], sources: Sequence[int], lags: Sequence[int],
                  mu: float = 1.0, spectra: bool = False, rs=(5, 10, 20),
                  max_t: Optional[int] = None) -> List[dict]:
    """Incremental expansion from each source k over t = k+1..T (batched over sequences).

    Returns one record per (k, h) with per-sequence / per-neuron arrays:
      mu_exact, gamma0, gamma1 (B,H); eta, log_A (B,); kappa (B,H);
      norm_M, norm_Phi, norm_K1, norm_E2 (B,); offdiag_frac_M (B,);
      and, if `spectra`, AI/CE/erank of Phi, diag(M) and M (B,) each.
    """
    J, Tb, Rb = blocks["J"], blocks["T"], blocks["R"]
    T_diag = bool(blocks.get("T_is_diagonal", False))
    B, T, H, _ = J.shape
    Tmax = T if max_t is None else min(T, max_t)
    lagset = set(int(h) for h in lags)
    I = np.eye(H)[None].repeat(B, 0)
    records = []
    for k in sources:
        if k >= Tmax:
            continue
        M = I.copy(); K0 = I.copy(); K1 = np.zeros_like(I)
        log_A = np.zeros(B); eta = np.zeros(B); log_g0 = np.zeros((B, H))
        for j in range(k + 1, Tmax + 1):
            Jj, Tj, Rj = J[:, j - 1], Tb[:, j - 1], Rb[:, j - 1]
            M = Jj @ M
            K1 = Tj @ K1 + Rj @ K0
            K0 = Tj @ K0
            if T_diag:   # spectral norm of a diagonal block without an SVD
                nT = np.abs(np.einsum("bii->bi", Tj)).max(axis=1)
            else:
                nT = np.linalg.norm(Tj, 2, axis=(1, 2))
            nR = np.linalg.norm(Rj, 2, axis=(1, 2))
            with np.errstate(divide="ignore", invalid="ignore"):
                log_A += np.where(nT > 0, np.log(np.where(nT > 0, nT, 1.0)), -np.inf)
                eta += np.where(nT > 0, nR / np.where(nT > 0, nT, 1.0), np.inf)
                dT = np.einsum("bii->bi", Tj)
                log_g0 += np.where(dT > 0, np.log(np.where(dT > 0, dT, 1.0)), -np.inf)
            h = j - k
            if h not in lagset:
                continue
            E2 = np.zeros_like(M) if h == 1 else M - K0 - K1
            mu_exact = mu * np.einsum("bii->bi", M)
            gamma0 = np.einsum("bii->bi", K0); gamma1 = np.einsum("bii->bi", K1)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                kappa = np.exp(log_A[:, None] - log_g0)
            diagM = np.einsum("bii->bi", M)
            # spectral norms: numpy's ord=2 uses an SVD, whose LAPACK driver rescales tiny/huge
            # matrices internally, so no explicit scaling is needed here
            rec = {"k": int(k), "t": int(j), "h": int(h),
                   "mu_exact": mu_exact, "mu_zero": mu * gamma0, "mu_hat": mu * (gamma0 + gamma1),
                   "gamma0": gamma0, "gamma1": gamma1, "kappa": kappa,
                   "eta": eta.copy(), "log_A": log_A.copy(),
                   "norm_M": spectral_norm_batch(M), "norm_Phi": spectral_norm_batch(K0),
                   "norm_K1": spectral_norm_batch(K1), "norm_E2": spectral_norm_batch(E2),
                   "norm_M_minus_Phi": spectral_norm_batch(M - K0),
                   "offdiag_frac_M": offdiag_fraction(M)}
            if spectra:
                for name, mat in (("Phi", K0), ("diagM", diagM[:, :, None] * I), ("M", M)):
                    for key, val in spectrum_metrics_batch(mat, rs).items():
                        rec[f"{name}_{key}"] = val
            records.append(rec)
    return records


def relative_errors(rec: dict) -> Dict[str, np.ndarray]:
    """Per-neuron relative errors of the zeroth- and first-order coefficients (reference:
    retention scale mu*gamma0, manuscript convention) and vs the exact coefficient."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r0 = np.abs(rec["mu_exact"] - rec["mu_zero"]) / np.abs(rec["mu_zero"])
        r1 = np.abs(rec["mu_exact"] - rec["mu_hat"]) / np.abs(rec["mu_zero"])
        r1x = np.abs(rec["mu_exact"] - rec["mu_hat"]) / np.abs(rec["mu_exact"])
    return {"rel0_vs_retention": r0, "rel1_vs_retention": r1, "rel1_vs_exact": r1x}


def summarize_by_lag(records: List[dict], lags: Sequence[int], seq_mask: Optional[np.ndarray] = None,
                     qs=(25, 50, 75)) -> Dict[int, dict]:
    """Pool records over sources, sequences (optionally a subset) and neurons; return per-lag
    quantiles of the coefficients, errors, eta, kappa, off-diagonal fraction, positivity.

    Quantiles are nearest-rank (see `_q`): infinite values (e.g. a relative error with a zero
    retention reference, eta at the plain endpoint, an overflowed norm) are kept and counted
    in "n_inf"; undefined values (NaN, e.g. 0/0) are excluded and counted in "n_undefined".
    """
    out = {}
    for h in lags:
        rs = [r for r in records if r["h"] == h]
        if not rs:
            continue
        def pool(key):
            vals = []
            for r in rs:
                v = np.asarray(r[key], dtype=np.float64)
                if seq_mask is not None:
                    v = v[seq_mask]
                vals.append(v.reshape(-1))
            return np.concatenate(vals) if vals else np.array([])
        d = {"n_windows": len(rs)}
        for key in ("mu_exact", "mu_zero", "mu_hat", "gamma1", "kappa"):
            d[key] = _q(pool(key), qs)
        for key in ("eta", "log_A", "norm_M", "norm_Phi", "norm_K1", "norm_E2", "norm_M_minus_Phi", "offdiag_frac_M"):
            d[key] = _q(pool(key), qs)
        errs = [relative_errors(r) for r in rs]
        for ek in ("rel0_vs_retention", "rel1_vs_retention", "rel1_vs_exact"):
            vals = []
            for e in errs:
                v = e[ek]
                if seq_mask is not None:
                    v = v[seq_mask]
                vals.append(v.reshape(-1))
            d[ek] = _q(np.concatenate(vals), qs)
        with np.errstate(invalid="ignore"):
            me = pool("mu_exact"); mh = pool("mu_hat")
            d["frac_exact_positive"] = float(np.mean(me > 0)) if me.size else np.nan
            d["frac_hat_positive"] = float(np.mean(mh > 0)) if mh.size else np.nan
        # matrix-level relative errors (pooled over windows and sequences)
        d["rel_matrix_err_order0"] = _q(_pool_ratio(rs, "norm_M_minus_Phi", "norm_M", seq_mask), qs)
        d["rel_matrix_err_order1"] = _q(_pool_ratio(rs, "norm_E2", "norm_M", seq_mask), qs)
        for key in [k_ for k_ in rs[0].keys() if k_.startswith(("Phi_", "diagM_", "M_"))]:
            d[key] = _q(pool(key), qs)
        out[int(h)] = d
    return out


def _pool_ratio(rs, num, den, seq_mask):
    """Pooled nonnegative norm ratios: positive/0 = inf; 0/0, inf/inf and NaN are undefined."""
    vals = []
    for r in rs:
        a = np.asarray(r[num], dtype=np.float64); b = np.asarray(r[den], dtype=np.float64)
        if seq_mask is not None:
            a = a[seq_mask]; b = b[seq_mask]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            v = a / b
        vals.append(v.reshape(-1))
    return np.concatenate(vals)


def nearest_rank(v: np.ndarray, qs=(25, 50, 75)) -> np.ndarray:
    """Nearest-rank quantiles (no interpolation) of a 1-d array that may contain +-inf; NaN
    must have been removed.  Returns an array with one entry per requested percentile."""
    vs = np.sort(np.asarray(v, dtype=np.float64).reshape(-1))
    if vs.size == 0:
        return np.full(len(qs), np.nan)
    # textbook nearest-rank: the ceil(q n)-th smallest value (1-based), clipped to [1, n]
    idx = [min(vs.size - 1, max(0, int(np.ceil(q / 100.0 * vs.size)) - 1)) for q in qs]
    return vs[idx]


def _q(v: np.ndarray, qs=(25, 50, 75)) -> dict:
    """Nearest-rank quantiles with explicit accounting: "n" valid values (finite or infinite),
    "n_inf" of which are infinite, "n_undefined" NaN values excluded, "n_total"."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    und = np.isnan(v); v = v[~und]
    d = {"q25": None, "median": None, "q75": None, "n": int(v.size), "n_inf": int(np.sum(np.isinf(v))),
         "n_undefined": int(und.sum()), "n_total": int(und.size)}
    if v.size == 0:
        return d
    p = nearest_rank(v, qs)
    d["q25"], d["median"], d["q75"] = float(p[0]), float(p[1]), float(p[2])
    return d


def distribution_summary(values: np.ndarray) -> dict:
    """Nearest-rank quantiles, scale-safe mean and explicit undefined/infinite counts."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    d = _q(values)
    valid = values[~np.isnan(values)]
    d["q05"], d["q95"] = map(float, nearest_rank(valid, (5, 95)))
    d["mean"] = np.nan
    if valid.size:
        scale = float(np.max(np.abs(valid)))
        with np.errstate(over="ignore", invalid="ignore"):
            d["mean"] = float(np.mean(valid / scale) * scale) if 0 < scale < np.inf else float(np.mean(valid))
    return d


def horizon(by_lag: Dict[int, dict], key: str, tol: float, stat: str = "median") -> int:
    """Largest tabulated lag such that by_lag[h][key][stat] <= tol at this and all smaller lags
    (an undefined or infinite statistic terminates the horizon)."""
    best = 0
    for h in sorted(by_lag):
        v = by_lag[h].get(key, {}).get(stat)
        if v is None or not np.isfinite(v) or v > tol:
            break
        best = h
    return best


# --------------------------------------------------------------------------- #
# Held-out "information beyond lag" test
# --------------------------------------------------------------------------- #

def beyond_lag_test(records: List[dict], fit_mask: np.ndarray, lags: Sequence[int]) -> Dict[int, dict]:
    """At each lag, predict the exact coefficient mu*_i(t,k) on held-out sequences.

    Predictors (fitted on the sequences with fit_mask == True, evaluated on the rest):
      lag-only     : constant c_h                              (mean of mu* on fit set)
      retention    : mu*  ~ a_h + b_h * mu gamma0_i            (OLS)  and the parameter-free
                     prediction mu gamma0_i itself
      first-order  : mu*  ~ a_h + b_h * muhat_i                (OLS)  and muhat_i itself
    Samples are (sequence, source, neuron) triples; sequences are the unit of the split.
    Returns per lag: held-out MSE of each predictor, relative reduction vs lag-only,
    held-out R^2, fitted slopes/intercepts, and an identifiability flag (the retention
    predictor is constant across neurons and windows for a constant gate).
    """
    fit_mask = np.asarray(fit_mask, dtype=bool); held = ~fit_mask
    out = {}
    for h in lags:
        rs = [r for r in records if r["h"] == h]
        if not rs:
            continue
        def stack(key, mask):
            return np.concatenate([np.asarray(r[key], dtype=np.float64)[mask].reshape(-1) for r in rs])
        y_f, y_h = stack("mu_exact", fit_mask), stack("mu_exact", held)
        x0_f, x0_h = stack("mu_zero", fit_mask), stack("mu_zero", held)
        x1_f, x1_h = stack("mu_hat", fit_mask), stack("mu_hat", held)
        ok_f = np.isfinite(y_f) & np.isfinite(x0_f) & np.isfinite(x1_f)
        ok_h = np.isfinite(y_h) & np.isfinite(x0_h) & np.isfinite(x1_h)
        n_dropped = int((~ok_f).sum() + (~ok_h).sum())
        y_f, x0_f, x1_f = y_f[ok_f], x0_f[ok_f], x1_f[ok_f]
        y_h, x0_h, x1_h = y_h[ok_h], x0_h[ok_h], x1_h[ok_h]
        if y_h.size < 4 or y_f.size < 4:
            continue
        var_h = float(np.var(y_h))
        mse_lag = float(np.mean((y_h - np.mean(y_f)) ** 2))
        d = {"n_fit": int(y_f.size), "n_held": int(y_h.size), "n_dropped_nonfinite": n_dropped,
             "mse_lag_only": mse_lag, "var_held": var_h}
        for name, xf, xh in (("retention", x0_f, x0_h), ("first_order", x1_f, x1_h)):
            m, sd = float(np.mean(xf)), float(np.std(xf))
            ident = sd > 1e-12 * (abs(m) + 1e-300)
            mse_direct = float(np.mean((y_h - xh) ** 2))
            if ident:
                # standardised predictor (fit-set mean/std, applied unchanged to the held-out
                # set) so that the least-squares solve does not drop a tiny-valued column
                zf = (xf - m) / sd; zh = (xh - m) / sd
                A = np.column_stack([np.ones_like(zf), zf])
                beta, *_ = np.linalg.lstsq(A, y_f, rcond=None)
                pred = beta[0] + beta[1] * zh
                mse_ols = float(np.mean((y_h - pred) ** 2))
                b = float(beta[1] / sd); a = float(beta[0] - beta[1] * m / sd)   # slope/intercept in original units
            else:
                mse_ols, a, b = np.nan, np.nan, np.nan
            d[name] = {"identifiable": bool(ident), "mse_direct": mse_direct,
                       "reduction_direct": 1.0 - mse_direct / mse_lag if mse_lag > 0 else np.nan,
                       "mse_ols": mse_ols,
                       "reduction_ols": (1.0 - mse_ols / mse_lag) if (ident and mse_lag > 0) else np.nan,
                       "r2_direct_held": 1.0 - mse_direct / var_h if var_h > 0 else np.nan,
                       "ols_intercept": a, "ols_slope": b}
        out[int(h)] = d
    return out


# --------------------------------------------------------------------------- #
# Exact BPTT gradients from the ordered products (autograd cross-check)
# --------------------------------------------------------------------------- #

def bptt_gradients(kind: str, blocks: Dict[str, np.ndarray], X: np.ndarray, U: np.ndarray,
                   As: np.ndarray, AG: Optional[np.ndarray], e_T: np.ndarray) -> Dict[str, np.ndarray]:
    """Gradient of a final-time loss E(x_T) w.r.t. the recurrent parameters, for ONE sequence,
    using v_k = M_{T,k}^T e_T obtained by the backward recursion v_{k-1} = J_k^T v_k and the
    local parameter derivatives (x_{k-1} held fixed):
        dE/dW^r_{ab}     = sum_k v_{k,a} g_{k-1,a} phi'_{k-1,a} x_{k-1,b}
        dE/dW^i_{ab}     = sum_k v_{k,a} g_{k-1,a} phi'_{k-1,a} u_{k-1,b}
        dE/dW^{r,g}_{ab} = sum_k v_{k,a} d_{k-1,a} sigma'_{k-1,a} x_{k-1,b}   (multi-gate)
        dE/dW^{r,g}_{1b} = sum_k sum_a v_{k,a} d_{k-1,a} sigma'_{k-1} x_{k-1,b} (scalar gate)
    and analogously for W^{i,g} with u_{k-1}.  X: (T+1,H), U: (T,ni), As: (T,H), AG: (T,ng).
    This is Eq. (gradient_transport) of the manuscript evaluated numerically; comparing it
    with autograd checks ordering, transposes and the local-derivative convention at once.
    """
    J = blocks["J"][0] if blocks["J"].ndim == 4 else blocks["J"]      # (T,H,H)
    gate = blocks["gate"][0] if blocks["gate"].ndim == 3 else blocks["gate"]
    T, H, _ = J.shape
    X = np.asarray(X, dtype=np.float64); U = np.asarray(U, dtype=np.float64); As = np.asarray(As, dtype=np.float64)
    D = 1.0 - np.tanh(As) ** 2
    # backward recursion for v_k = M_{T,k}^T e_T, k = T..1
    v = np.zeros((T + 1, H)); v[T] = np.asarray(e_T, dtype=np.float64).reshape(-1)
    for k in range(T, 0, -1):
        v[k - 1] = J[k - 1].T @ v[k]
    gWr = np.zeros((H, H)); gWi = np.zeros((H, U.shape[1]))
    for k in range(1, T + 1):
        w = v[k] * gate[k - 1] * D[k - 1]                              # (H,)
        gWr += np.outer(w, X[k - 1]); gWi += np.outer(w, U[k - 1])
    out = {"Wr": gWr, "Wi": gWi}
    if kind in ("scalar", "multigate"):
        AG = np.asarray(AG, dtype=np.float64); sig = sigmoid(AG); dsig = sig * (1 - sig)   # (T,ng)
        d = np.tanh(As) - X[:-1]                                     # (T,H)
        if kind == "multigate":
            gWrg = np.zeros((H, H)); gWig = np.zeros((H, U.shape[1]))
            for k in range(1, T + 1):
                w = v[k] * d[k - 1] * dsig[k - 1]
                gWrg += np.outer(w, X[k - 1]); gWig += np.outer(w, U[k - 1])
        else:
            gWrg = np.zeros((1, H)); gWig = np.zeros((1, U.shape[1]))
            for k in range(1, T + 1):
                s = float(np.sum(v[k] * d[k - 1])) * float(dsig[k - 1, 0])
                gWrg += s * X[k - 1][None, :]; gWig += s * U[k - 1][None, :]
        out["Wrg"] = gWrg; out["Wig"] = gWig
    return out


# --------------------------------------------------------------------------- #
# Gate statistics and (secondary) time-scale fits
# --------------------------------------------------------------------------- #

def gate_statistics(gate: np.ndarray) -> dict:
    """gate: (B,T,H). Nearest-rank quantiles over (b,t,i), plus neuron time-mean spread."""
    g = np.asarray(gate).reshape(-1)
    per_neuron = np.asarray(gate).mean(axis=(0, 1))
    stats = distribution_summary(g)
    med = stats["median"]
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = float(-1.0 / np.log1p(-med)) if med is not None else np.nan
    return {**stats,
            "neuron_mean_min": float(per_neuron.min()), "neuron_mean_max": float(per_neuron.max()),
            "implied_time_scale_median": tau}


def timescale_fits(records: List[dict], lags: Sequence[int], min_points: int = 4) -> dict:
    """Secondary diagnostic: for each (sequence, source, neuron), the run of lags over which the
    exact coefficient stays positive, and an exponential fit log mu* = c - h/tau over that run
    when it has at least `min_points` lags.  Returns the fraction of fittable series and
    quantiles of tau and of the gate-implied time scale for the same series."""
    lags = sorted(int(h) for h in lags)
    by_h = {h: [r for r in records if r["h"] == h] for h in lags}
    if not all(by_h[h] for h in lags):
        return {"n_series": 0}
    # align records by (k): use sources present at all lags
    ks = sorted(set(r["k"] for r in by_h[lags[0]]))
    taus, taus_gate, n_series, n_fittable, pos_run = [], [], 0, 0, []
    for k in ks:
        recs = {h: next((r for r in by_h[h] if r["k"] == k), None) for h in lags}
        if any(recs[h] is None for h in lags):
            continue
        Mx = np.stack([recs[h]["mu_exact"] for h in lags])       # (L,B,H)
        G0 = np.stack([recs[h]["gamma0"] for h in lags])
        L, B, H = Mx.shape
        for b in range(B):
            for i in range(H):
                y = Mx[:, b, i]; n_series += 1
                pos = (y > 0) & np.isfinite(y)
                run = 0
                while run < L and pos[run]:
                    run += 1
                pos_run.append(lags[run - 1] if run > 0 else 0)
                if run >= min_points:
                    n_fittable += 1
                    hh = np.array(lags[:run], dtype=float); ly = np.log(y[:run])
                    A = np.column_stack([np.ones_like(hh), hh])
                    beta, *_ = np.linalg.lstsq(A, ly, rcond=None)
                    if beta[1] < 0:
                        taus.append(-1.0 / beta[1])
                        g0 = G0[:run, b, i]
                        lg = np.log(np.clip(g0, 1e-300, None))
                        bg, *_ = np.linalg.lstsq(A, lg, rcond=None)
                        taus_gate.append(-1.0 / bg[1] if bg[1] < 0 else np.inf)
    taus = np.array(taus); taus_gate = np.array(taus_gate)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log(taus) - np.log(taus_gate)
    return {"n_series": n_series, "frac_fittable": n_fittable / max(1, n_series),
            "positive_run_lag": _q(np.array(pos_run, dtype=float)),
            "tau_exact": _q(taus), "tau_gate_implied": _q(taus_gate),
            "log_ratio_tau": _q(log_ratio)}
