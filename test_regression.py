#!/usr/bin/env python3
"""
Regression checks for the Jacobian / transport / retention-expansion computations.

Tests (each prints PASS/FAIL; the script exits non-zero if any test fails):

  1. Retention split: T_j + R_j equals the directly differentiated one-step Jacobian for
     the constant, scalar and multi-gate cells of matrixprodexp_check.py.
  2. Ordered transport: J_t ... J_{k+1} (later factor on the LEFT) equals the direct
     sensitivity dx_t/dx_k; the chronologically reversed product does not.
  3. Insertion expansion: the polynomial identity prod_j (T_j + eps R_j) = sum_q eps^q K^(q),
     the incremental recursion, and the eps^2 / eps^3 scaling of the truncation errors.
  4. Closed-form diagonal coefficients (constant, scalar, multi-gate) match diag(Phi) and
     diag(K1); the exact identity mu* - muhat = mu [E2]_ii holds.
  5. Norm bounds ||K1|| <= A eta and ||E2|| <= A (e^eta - 1 - eta) hold on random
     trajectories with heterogeneous gates; the invalid ||Phi||-prefactor bound is
     violated by the documented counterexample.
  6. Boundary cases: zero lag, one transition (first order exact), W^r = 0 and G = 0
     (transport equals retention), alpha = 1 (retention baseline vanishes, first order is
     zero for h >= 2 while the exact product is the ordinary-RNN product).
  6b. Stable evaluation of e^eta - 1 - eta (tiny and huge eta, log-domain prefactor) and
     the alpha = 1 endpoint run through matrixprodexp_check.run_one and
     matrixprodexp_robust.aggregate (all bound checks reported as unavailable).
  6c. Single- and multi-seed plots for the default high-gate scalar regime, including
     finite bounds near overflow and small positive values on logarithmic axes.
  6d. Arithmetic bound percentiles from logs, including overflowing values and zeros.
  7. [numpy] S1/S2 analysis paths on synthetic buffers: first order exact at h = 1, horizons,
     null intervention, beyond-lag identifiability, plain endpoint without retention, update
     spectra (SGD consistency, scale invariance), the multi-seed aggregation/figures of
     s1_robust.py and s2_robust.py on synthetic JSON, refusal of incompatible cached runs,
     scale-free spectral metrics (1e-200 .. 1e200) with unresolved ratios flagged, the
     standardised beyond-lag OLS on a 1e-22-valued predictor, and inf/undefined accounting.
  8. [torch] S1/S2 torch models (with fixed gate offset) vs the numpy blocks and the numpy
     BPTT gradients (Eq. gradient_transport) vs autograd.
  9. [torch] Tiny end-to-end S1 and S2 runs: checkpoint semantics (checkpoint c = state after
     c updates), saved states, stored configuration, matched conditions (same init and batch
     stream), SGD one-step update consistency (also under the clipped protocol), Adam
     preconditioning, transport spectra present; the same runs in float32.
  10. Publication summary validation, per-seed horizon aggregation and output generation.
  11. Reporting conventions, launcher/device scheduling, and gradient chunk equivalence.
  12. Tail-sum evaluation, independent references, and final-output transport.
  13. Release CLI safeguards for seed lists, missing outputs, and figure destinations.

Tests 1-6 (including 6b-6d) use torch autograd when torch is installed and central
finite differences otherwise (looser tolerance). The complete suite requires the
dependencies in requirements.txt; CUDA-specific tests skip when CUDA is unavailable.

Run:
  python test_regression.py
"""

import math
import sys

import numpy as np

import retention_expansion as rx
import matrixprodexp_check as mpc

try:
    import torch
    torch.set_default_dtype(torch.float64)
    HAVE_TORCH = True
except Exception:
    torch = None
    HAVE_TORCH = False

SEED = 42
METHOD = "autograd" if HAVE_TORCH else "fd"
TOL_DIRECT = 1e-9 if HAVE_TORCH else 1e-6      # direct differentiation vs analytic formulas
TOL_EXACT = 1e-11                               # identities that must hold to rounding


def _cells(T=12, H=8, ni=3, seed=SEED, gate_bias=0.0, alpha=0.3, wr=1.0):
    """Frozen trajectories and factor lists for the three cells."""
    out = {}
    for kind in ("constant", "scalar", "multi"):
        m = mpc.GatedRNN(kind, ni, H, seed=seed, alpha=alpha, gate_bias=gate_bias, wr_spectral_norm=wr)
        u = mpc.make_signal(T, ni, seed=seed, kind="white")
        X = mpc.simulate(m, u)
        out[kind] = (m, u, X, mpc.factor_lists(m, X, u))
    return out


def test_retention_split_vs_direct():
    print("=" * 60); print(f"TEST 1: retention split T_j + R_j vs direct one-step Jacobian ({METHOD})"); print("=" * 60)
    ok = True
    for kind, (m, u, X, F) in _cells().items():
        err = mpc.check_jacobians(m, X, u, F, METHOD)
        # G must vanish for the constant gate and have rank <= 1 for the scalar gate
        rank_ok = True
        if kind == "constant":
            rank_ok = all(np.abs(G).max() == 0 for G in F["G"])
        elif kind == "scalar":
            rank_ok = all(np.linalg.matrix_rank(G, tol=1e-12) <= 1 for G in F["G"])
        good = err < TOL_DIRECT and rank_ok
        ok &= good
        print(f"  [{kind:8s}] max |J_direct - (T_j + R_j)| = {err:.2e}; G structure ok: {rank_ok}  [{'PASS' if good else 'FAIL'}]")
    return ok


def test_ordered_vs_reversed_transport():
    print("=" * 60); print("TEST 2: ordered product = direct sensitivity; reversed product differs"); print("=" * 60)
    ok = True
    for kind, (m, u, X, F) in _cells(T=16).items():
        tr = mpc.check_transport_order(m, X, u, F, lags=[1, 2, 5, 10], method=METHOD, k0=2)
        rel_ord = max(e / n for e, n in zip(tr["err_ordered"], tr["norm_direct"]))
        rel_rev = min(e / n for h, e, n in zip(tr["h"], tr["err_reversed"], tr["norm_direct"]) if h >= 2)
        good = rel_ord < TOL_DIRECT and rel_rev > 1e-6
        ok &= good
        print(f"  [{kind:8s}] ordered: max rel err {rel_ord:.2e}; reversed (h>=2): min rel err {rel_rev:.2e}  [{'PASS' if good else 'FAIL'}]")
    return ok


def test_expansion_identity_and_scaling():
    print("=" * 60); print("TEST 3: polynomial identity, incremental recursion, eps scaling"); print("=" * 60)
    ok = True
    eps1 = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
    eps2 = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    for kind, (m, u, X, F) in _cells(T=10).items():
        Tl, Rl = F["T"], F["R"]
        coeffs = rx.insertion_coefficients(Tl, Rl)
        inc = rx.IncrementalExpansion(Tl[0].shape[0])
        for T_, R_ in zip(Tl, Rl):
            inc.step(T_, R_)
        e_inc = max(np.abs(inc.K0 - coeffs[0]).max(), np.abs(inc.K1 - coeffs[1]).max(), np.abs(inc.K2 - coeffs[2]).max(),
                    np.abs(inc.M - rx.ordered_product([a + b for a, b in zip(Tl, Rl)])).max())
        sw1 = rx.epsilon_sweep(Tl, Rl, eps1); sw2 = rx.epsilon_sweep(Tl, Rl, eps2 + [1.0])
        ident = max(sw1["identity_rel_err"].max(), sw2["identity_rel_err"].max())
        s1 = rx.fit_loglog_slope(sw1["eps"], sw1["err1"]); s2 = rx.fit_loglog_slope(np.array(eps2), sw2["err2"][:5])
        good = e_inc < TOL_EXACT and ident < 1e-12 and abs(s1 - 2) < 0.15 and abs(s2 - 3) < 0.15
        ok &= good
        print(f"  [{kind:8s}] recursion err {e_inc:.1e}; identity err {ident:.1e}; slopes {s1:.3f} (2), {s2:.3f} (3)  [{'PASS' if good else 'FAIL'}]")
    return ok


def test_closed_form_diagonals():
    print("=" * 60); print("TEST 4: closed-form diagonal coefficients and the exact identity"); print("=" * 60)
    ok = True
    mu = 0.05
    for kind, (m, u, X, F) in _cells(T=9).items():
        k, t = 1, 9
        Tl, Rl = F["T"][k:t], F["R"][k:t]
        coeffs = rx.insertion_coefficients(Tl, Rl, max_order=1)
        Phi, K1 = coeffs[0], coeffs[1]
        M = rx.ordered_product([a + b for a, b in zip(Tl, Rl)])
        cf = rx.closed_form_diagonals(np.array(F["gate"][k:t]), np.array(F["R_diag"][k:t]))
        e0 = np.abs(cf["gamma0"] - np.diag(Phi)).max(); e1 = np.abs(cf["gamma1"] - np.diag(K1)).max()
        mu_exact = mu * np.diag(M); mu_hat = mu * (cf["gamma0"] + cf["gamma1"])
        e_id = np.abs((mu_exact - mu_hat) - mu * np.diag(M - Phi - K1)).max()
        extra = ""
        if kind == "constant":   # alpha (1-alpha)^{h-1} sum_m (D_{m-1} W^r)_ii
            a = m.alpha; h = t - k
            closed = a * (1 - a) ** (h - 1) * sum(np.diag(F["R"][j - 1]) / a for j in range(k + 1, t + 1))
            e1c = np.abs(closed - np.diag(K1)).max(); extra = f"; constant-gate closed form err {e1c:.1e}"
            e1 = max(e1, e1c)
        good = e0 < TOL_EXACT and e1 < TOL_EXACT and e_id < TOL_EXACT
        ok &= good
        print(f"  [{kind:8s}] gamma0 err {e0:.1e}; gamma1 err {e1:.1e}; mu*-muhat=mu[E2]_ii err {e_id:.1e}{extra}  [{'PASS' if good else 'FAIL'}]")
    return ok


def test_bounds():
    print("=" * 60); print("TEST 5: norm bounds (valid) and the ||Phi||-prefactor bound (invalid)"); print("=" * 60)
    rng = np.random.default_rng(SEED)
    n, h, trials, viol = 6, 10, 200, 0
    for _ in range(trials):
        g = rng.uniform(0.02, 0.7, size=(h, n)); W = rng.normal(size=(n, n)); W *= rng.uniform(0.2, 1.2) / np.linalg.norm(W, 2)
        Tl = [np.diag(1 - g[j]) for j in range(h)]
        Rl = [np.diag(g[j]) @ np.diag(1 - np.tanh(rng.normal(size=n)) ** 2) @ W + 0.1 * rng.normal(size=(n, n)) for j in range(h)]
        inc = rx.IncrementalExpansion(n)
        for T_, R_ in zip(Tl, Rl):
            inc.step(T_, R_)
        d = rx.window_diagnostics(inc.M, inc.K0, inc.K1, inc.log_A, inc.eta, h=h)
        if d["K1_over_bound"] > 1 + 1e-9 or d["E2_over_bound"] > 1 + 1e-9:
            viol += 1
        # per-neuron relative bounds with kappa
        fin = np.isfinite(d["kappa"])
        if np.any(d["rel_err_order1_vs_retention"][fin] > d["kappa"][fin] * (math.exp(inc.eta) - 1 - inc.eta) + 1e-9):
            viol += 1
    # documented counterexample to the ||Phi|| prefactor (supplement, "Ordered expansion and a remainder bound")
    T1, T2 = np.diag([0.2, 0.8]), np.diag([0.8, 0.2]); E = np.array([[0, 1], [1, 0]]) * 0.1
    R1, R2 = T1 @ E, T2 @ E
    M = (T2 + R2) @ (T1 + R1); first = T2 @ T1 + T2 @ R1 + R2 @ T1
    rem = np.linalg.norm(M - first, 2)
    eta = np.linalg.norm(R1, 2) / np.linalg.norm(T1, 2) + np.linalg.norm(R2, 2) / np.linalg.norm(T2, 2)
    bad_bound = np.linalg.norm(T2 @ T1, 2) * (math.exp(eta) - 1 - eta)
    good_bound = np.linalg.norm(T1, 2) * np.linalg.norm(T2, 2) * (math.exp(eta) - 1 - eta)
    counter_ok = rem > bad_bound and rem <= good_bound
    good = viol == 0 and counter_ok
    print(f"  valid bounds violated in {viol}/{trials} random multi-gate windows; counterexample: remainder {rem:.4f} > "
          f"||Phi||-bound {bad_bound:.5f} and <= product-of-norms bound {good_bound:.4f}  [{'PASS' if good else 'FAIL'}]")
    return good


def test_boundary_cases():
    print("=" * 60); print("TEST 6: boundary cases"); print("=" * 60)
    ok = True
    H, ni, T = 6, 2, 6
    # zero lag and one transition
    m = mpc.GatedRNN("multi", ni, H, seed=SEED, gate_bias=0.0)
    u = mpc.make_signal(T, ni, seed=SEED, kind="white"); X = mpc.simulate(m, u); F = mpc.factor_lists(m, X, u)
    inc = rx.IncrementalExpansion(H)
    zero_ok = np.allclose(inc.K0, np.eye(H)) and np.abs(inc.K1).max() == 0 and np.allclose(inc.M, np.eye(H))
    inc.step(F["T"][0], F["R"][0])
    one_ok = np.abs(inc.E2).max() < TOL_EXACT
    print(f"  zero lag: Phi = I, K1 = 0, M = I: {zero_ok}; one transition: remainder = 0: {one_ok}")
    ok &= zero_ok and one_ok
    # W^r = 0 and G = 0 (constant gate): transport equals retention exactly
    m0 = mpc.GatedRNN("constant", ni, H, seed=SEED, alpha=0.3, wr_spectral_norm=None); m0.Wr[:] = 0.0
    X0 = mpc.simulate(m0, u); F0 = mpc.factor_lists(m0, X0, u)
    M0 = rx.ordered_product(F0["J"]); ret_ok = np.abs(M0 - (0.7 ** T) * np.eye(H)).max() < TOL_EXACT
    print(f"  W^r = 0, G = 0: M = (1-alpha)^h I: {ret_ok}")
    ok &= ret_ok
    # alpha = 1: T_j = 0; first order vanishes for h >= 2; exact product = ordinary RNN product
    m1 = mpc.GatedRNN("constant", ni, H, seed=SEED, alpha=1.0)
    X1 = mpc.simulate(m1, u); F1 = mpc.factor_lists(m1, X1, u)
    coeffs = rx.insertion_coefficients(F1["T"], F1["R"])
    plain = rx.ordered_product([np.diag(1 - np.tanh(m1.Wr @ X1[j - 1] + m1.Wi @ u[j - 1]) ** 2) @ m1.Wr for j in range(1, T + 1)])
    a1_ok = (np.abs(coeffs[0]).max() == 0 and np.abs(coeffs[1]).max() == 0 and
             np.abs(coeffs[T] - plain).max() < TOL_EXACT and np.abs(rx.ordered_product(F1["J"]) - plain).max() < TOL_EXACT)
    print(f"  alpha = 1 (h = {T}): Phi = K1 = 0, only the order-{T} term survives and equals the plain-RNN product: {a1_ok}")
    ok &= a1_ok
    # diagonal residual accumulation: T = rho I, R = r rho I -> M = rho^h (1+r)^h, first order rho^h (1 + h r)
    rho, r, h = 0.9, 0.2, 8
    Tl = [rho * np.eye(2)] * h; Rl = [r * rho * np.eye(2)] * h
    c = rx.insertion_coefficients(Tl, Rl, max_order=1)
    acc_ok = (np.allclose(rx.ordered_product([a + b for a, b in zip(Tl, Rl)]), rho ** h * (1 + r) ** h * np.eye(2)) and
              np.allclose(c[0] + c[1], rho ** h * (1 + h * r) * np.eye(2)))
    print(f"  diagonal residual accumulation identity: {acc_ok}")
    ok &= acc_ok
    print(f"  [{'PASS' if ok else 'FAIL'}]")
    return ok


def test_bound_evaluation_and_endpoint_integration():
    print("=" * 60); print("TEST 6b: stable bound evaluation and the alpha = 1 endpoint through the pipeline"); print("=" * 60)
    ok = True
    # e^eta - 1 - eta must be positive and accurate for tiny eta, and finite in the log domain
    # for combinations that overflow a naive evaluation
    v = rx.expm1_minus_x(1e-8); ref = 0.5e-16 + 1e-24 / 6
    small_ok = v > 0 and abs(v - ref) / ref < 1e-12
    b = rx.remainder_bounds(math.log(1e-30), 700.0)
    big_ok = np.isfinite(b["bound_E2"]) and abs(b["log_bound_E2"] - (math.log(1e-30) + 700.0)) < 1e-6
    b2 = rx.remainder_bounds(-300.0, 900.0)
    big_ok &= np.isfinite(b2["bound_E2"]) and b2["bound_E2"] > 0
    b3 = rx.remainder_bounds(-0.2, 709.5)
    big_ok &= math.isclose(b3["bound_E2"], math.exp(709.3), rel_tol=1e-12)
    big_ok &= math.isclose(rx.expm1_minus_x(709.5), math.expm1(709.5) - 709.5, rel_tol=1e-12)
    big_ok &= math.isinf(rx.expm1_minus_x(710.0)) and math.isinf(rx.remainder_bounds(0.0, 710.0)["bound_E2"])
    for eta in (1e-170, 1e-300, np.nextafter(0.0, 1.0)):
        expected = 2 * math.log(eta) - math.log(2)
        small_ok &= math.isclose(rx.log_expm1_minus_x(eta), expected, abs_tol=1e-12)
    small_ok &= math.isclose(rx.remainder_bounds(700.0, 1e-170)["bound_E2"],
                            math.exp(700.0 + 2 * math.log(1e-170) - math.log(2)), rel_tol=1e-12)
    print(f"  e^eta-1-eta at eta=1e-8: {v:.3e} (positive, accurate: {small_ok}); log-domain bounds finite: {big_ok}")
    ok &= small_ok and big_ok
    # alpha = 1 (zero retention): the single-seed run and the multi-seed aggregation must complete,
    # with every bound check reported as unavailable rather than passed or violated
    import tempfile, json, os
    import matrixprodexp_robust as mpr
    with tempfile.TemporaryDirectory() as tmp:
        per_seed = []
        for seed in (0, 1):
            sdir = os.path.join(tmp, "per_seed", f"seed{seed}")
            summ = mpc.run_one("constant", 8, 4, 2, seed, 1.0, 1.0, 0.0, 1.0, 0.2, "white",
                               [1, 2, 4, 8], [0, 2], [1e-3, 1e-2, 1e-1, 1.0], 3, [1, 2, 4],
                               sdir, make_plots=False, verbose=False, method=METHOD)
            with open(os.path.join(sdir, "constant_a1_lag_profile.json")) as f:
                per_seed.append(json.load(f))
        agg = mpr.aggregate("constant_a1", per_seed, [1, 2, 4, 8], tmp, make_plots=True)
        end_ok = (agg["bounds_unavailable_total"] == agg["n_windows_total"] and agg["bounds_violated_total"] == 0
                  and agg["ratio_median"] is None and summ["n_steps_with_zero_retention"] == 8)
        print(f"  alpha = 1: {agg['n_windows_total']} windows, {agg['bounds_unavailable_total']} unavailable bound checks, "
              f"{agg['bounds_violated_total']} violations, aggregation and plots completed: {end_ok}")
        ok &= end_ok
    print(f"  [{'PASS' if ok else 'FAIL'}]")
    return ok


def test_wide_range_plots():
    print("=" * 60); print("TEST 6c: wide-range logarithmic plots and the high-gate scalar pipeline"); print("=" * 60)
    import argparse
    import json
    import os
    import tempfile
    import warnings
    import matplotlib.pyplot as plt
    import matrixprodexp_robust as mpr

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fig, ax = plt.subplots()
        values = np.array([1e-310, 0.0, 1e308])
        line, = ax.plot([1, 2, 3], values)
        mpc.set_log_y(ax)
        fig.canvas.draw()
        ticks = ax.yaxis.get_majorticklocs()
        ok = (np.array_equal(line.get_ydata(), values) and np.all(np.isfinite(ticks)) and
              np.all(ticks > 0) and ax.get_ylim()[0] <= values[0] and ax.get_ylim()[1] >= values[2])
        plt.close(fig)

        parser = argparse.ArgumentParser()
        mpc.add_common_args(parser)
        args = parser.parse_args([])
        lags = mpc.parse_list(args.lags, int)
        prefix = "scalar_b+2"
        with tempfile.TemporaryDirectory() as tmp:
            per_seed = []
            for seed in (0, 1, 4):
                sdir = os.path.join(tmp, f"seed{seed}")
                mpc.run_one("scalar", args.T, args.hidden, args.input_dim, seed, args.mu, None, 2.0,
                            args.wr_spectral_norm, args.init_std, args.signal, lags,
                            mpc.parse_list(args.sources, int), mpc.parse_list(args.eps), args.fit_first,
                            mpc.parse_list(args.transport_lags, int), sdir,
                            make_plots=(seed in (0, 4)), verbose=False, method=METHOD)
                with open(os.path.join(sdir, f"{prefix}_lag_profile.json")) as f:
                    per_seed.append(json.load(f))
            agg = mpr.aggregate(prefix, per_seed, lags, tmp, make_plots=True)
            record = next(r for r in per_seed[0]["records"] if r["k"] == 0 and r["h"] == 96)
            ok &= (record["bound_E2"] > 1e280 and record["bound_check_available"] and
                   agg["bounds_violated_total"] == 0 and agg["bounds_unavailable_total"] == 0)
            stat = agg["lag_stats"]["96"]["bound_E2"]
            ok &= (agg["bound_E2_overflow_total"] > 0 and stat["n"] == 3 and
                   stat["q75"] is None and stat["log_q75"] > math.log(np.finfo(float).max))
            fig, ax = plt.subplots()
            mpr._band(ax, [96], {96: {"bound_E2": stat}}, "bound_E2", "bound", log_coordinates=True)
            fig.canvas.draw()
            ok &= math.isclose(ax.lines[0].get_ydata()[0], stat["log_median"] / math.log(10), rel_tol=1e-12)
            ok &= ax.get_ylim()[1] >= stat["log_q75"] / math.log(10)
            plt.close(fig)
            for path in (os.path.join(tmp, "seed0", f"{prefix}_lag_errors.png"),
                         os.path.join(tmp, "seed4", f"{prefix}_lag_errors.png"),
                         os.path.join(tmp, f"{prefix}_robust_lag_errors.png")):
                ok &= os.path.getsize(path) > 0
    print(f"  data preserved from 1e-310 to 1e308; scalar seeds 0, 1, 4 include overflowing bounds in plots: [{'PASS' if ok else 'FAIL'}]")
    return bool(ok)


def test_log_domain_bound_statistics():
    print("=" * 60); print("TEST 6d: arithmetic bound statistics without overflow censoring"); print("=" * 60)
    ok = True
    for values in ([1, 100], [0, 1, 4, 9, 100], [1e-100, 1e-50, 2.0, 1e100]):
        logs = [math.log(x) if x else -math.inf for x in values]
        st = rx.nonnegative_stats_from_logs(logs)
        for name, q in (("median", 50), ("q25", 25), ("q75", 75), ("min", 0), ("max", 100)):
            ok &= math.isclose(st[name], float(np.percentile(values, q)), rel_tol=1e-12, abs_tol=0)
    huge = 310 * math.log(10)
    st = rx.nonnegative_stats_from_logs([0.0, math.log(4), math.log(9), huge])
    ok &= (st["n"] == 4 and st["n_overflow"] == 1 and st["n_unavailable"] == 0 and
           math.isclose(st["median"], 6.5, rel_tol=1e-12) and st["q75"] is None and
           math.isclose(st["log_q75"], huge + math.log(0.25), rel_tol=1e-12))
    st = rx.nonnegative_stats_from_logs([math.log(1e308)] * 2)
    ok &= math.isclose(st["median"], 1e308, rel_tol=1e-12)
    st = rx.nonnegative_stats_from_logs([1000.0, 1001.0])
    ok &= (st["n"] == 2 and st["n_overflow"] == 2 and st["median"] is None and
           math.isclose(st["log_median"], 1000 + math.log((1 + math.e) / 2), rel_tol=1e-12))
    st = rx.nonnegative_stats_from_logs([-math.inf, -math.inf])
    ok &= st["n"] == 2 and st["median"] == 0.0
    st = rx.nonnegative_stats_from_logs([None, math.inf, math.nan])
    ok &= st["n"] == 0 and st["n_unavailable"] == 3 and st["median"] is None
    print(f"  linear percentiles match NumPy; overflow retained; zeros and unavailable values distinguished: [{'PASS' if ok else 'FAIL'}]")
    return bool(ok)


# --------------------------------------------------------------------------- #
# torch-only tests (S1 models and legacy predictors)
# --------------------------------------------------------------------------- #

def _simulate_numpy(kind, rng, B, T, H, ni, alpha=1.0, bias=0.0, scale=1.0):
    """numpy forward buffers for the S1/S2 model family (same layout as the torch models)."""
    Wr = rng.normal(size=(H, H)) / np.sqrt(H) * scale; Wi = rng.normal(size=(H, ni)) / np.sqrt(ni)
    ng = None if kind in ("leaky", "plain") else (1 if kind == "scalar" else H)
    Wrg = None if ng is None else rng.normal(size=(ng, H)) / np.sqrt(H)
    Wig = None if ng is None else rng.normal(size=(ng, ni)) / np.sqrt(ni)
    U = rng.uniform(size=(B, T, ni))
    X = np.zeros((B, T + 1, H)); As = np.zeros((B, T, H))
    G = None if ng is None else np.zeros((B, T, ng)); AG = None if ng is None else np.zeros((B, T, ng))
    x = np.zeros((B, H))
    for t in range(T):
        a = x @ Wr.T + U[:, t] @ Wi.T; phi = np.tanh(a)
        if ng is None:
            g = 1.0 if kind == "plain" else alpha
        else:
            ag = x @ Wrg.T + U[:, t] @ Wig.T + bias; g = 1.0 / (1.0 + np.exp(-ag)); G[:, t] = g; AG[:, t] = ag
        x = g * phi + (1 - g) * x; X[:, t + 1] = x; As[:, t] = a
    return {"X": X, "As": As, "G": G, "AG": AG, "U": U}, Wr, Wrg


def test_s1_s2_numpy_paths():
    print("=" * 60); print("TEST 7 [numpy]: S1/S2 analysis paths on synthetic buffers"); print("=" * 60)
    import os, json, tempfile
    import s1
    import s2
    import s1_robust, s2_robust
    import transport_probe as tp
    ok = True
    rng = np.random.default_rng(SEED)
    B, T, H, ni = 6, 30, 12, 4
    lags = [1, 2, 4, 8, 16]; sources = [0, 5, 10]; fit = np.zeros(B, bool); fit[:3] = True
    # (a) S1 probe: first order exact at h = 1, horizons consistent, intervention with identical records is null
    for kind, alpha, bias in (("leaky", 0.1, 0.0), ("scalar", 1.0, -3.0), ("multigate", 1.0, -3.0)):
        buf, Wr, Wrg = _simulate_numpy(kind, rng, B, T, H, ni, alpha, bias)
        summ, recs, blocks = s1.probe_from_buffers(kind, buf, Wr, alpha, Wrg, fit, sources, lags, 1e-2)
        r1 = summ["by_lag_all"][1]["rel1_vs_retention"]["median"]
        good = r1 is not None and r1 < TOL_EXACT; ok &= good
        hz = summ["horizons"]; good_h = hz["rel1_le_0.1"] >= 1 and hz["rel0_le_0.5"] >= hz["rel0_le_0.1"]; ok &= good_h
        cmp_ = s1.compare_intervention(recs, recs, lags)
        null = all(abs(cmp_[h]["measured_logratio"]["median"]) < TOL_EXACT and abs(cmp_[h]["pred0_logratio"]["median"]) < TOL_EXACT
                   for h in cmp_); ok &= null
        bl = summ["beyond_lag"]; ident = bl[4]["retention"]["identifiable"]
        good_b = (ident == (kind != "leaky")) and bl[1]["first_order"]["mse_direct"] < TOL_EXACT; ok &= good_b
        print(f"  [S1 {kind}] rel1(h=1) = {r1:.1e}; horizons rel1<=0.1: {hz['rel1_le_0.1']}, rel0<=0.1: {hz['rel0_le_0.1']}; "
              f"null intervention {null}; beyond-lag identifiable={ident}, first-order exact at h=1 "
              f"[{'PASS' if good and good_h and null and good_b else 'FAIL'}]")
    # (b) S2 transport summary: plain endpoint has no retention component; gated models do
    buf, Wr, _ = _simulate_numpy("plain", rng, B, T, H, ni)
    ts, _, _ = s2.transport_summary("leaky", buf, Wr, 1.0, None, sources, lags, 1.0)
    d4 = ts["by_lag"][4]
    good = d4["mu_zero"]["median"] == 0.0 and d4["Phi_AI10"]["median"] is None and d4["Phi_AI10"]["n_undefined"] == d4["Phi_AI10"]["n_total"] \
        and d4["M_AI10"]["median"] is not None and d4["eta"]["median"] == np.inf and d4["eta"]["n_inf"] == d4["eta"]["n_total"] \
        and d4["rel0_vs_retention"]["median"] == np.inf and d4["kappa"]["median"] is None
    ok &= good; print(f"  [S2 plain] Phi undefined (counted), M spectra present, eta and rel0 infinite (counted), kappa undefined "
                      f"[{'PASS' if good else 'FAIL'}]")
    buf, Wr, Wrg = _simulate_numpy("multigate", rng, B, T, H, ni, bias=-2.0)
    ts, _, _ = s2.transport_summary("multigate", buf, Wr, 1.0, Wrg, sources, lags, 1.0)
    d = ts["by_lag"][2]
    good = d["Phi_CE10"]["median"] is not None and 0 < d["Phi_CE10"]["median"] <= 1 and d["diagM_erank"]["median"] > 1 \
        and d["offdiag_frac_M"]["median"] < 1; ok &= good
    print(f"  [S2 multigate] Phi/diagM/M spectra at h=2: Phi CE10 {d['Phi_CE10']['median']:.3f}, diagM erank {d['diagM_erank']['median']:.2f}, "
          f"offdiag {d['offdiag_frac_M']['median']:.3f} [{'PASS' if good else 'FAIL'}]")
    # (c) update spectra: SGD consistency, cosine, normalized rows, scale invariance of AI/CE/erank
    G = rng.normal(size=(20, 50)) * np.exp(rng.normal(size=(1, 50))); D = -1e-2 * G
    us = s2.update_spectra(G, G[:, :10], D, D[:, :10], mu_sgd=1e-2)
    good = us["sgd_consistency_rel"] < TOL_EXACT and abs(us["cosine_update_grad"] + 1) < TOL_EXACT
    for key in ("AI10", "CE10", "erank"):
        good &= abs(us["grad_all"]["raw_covariance"][key] - us["update_all"]["raw_covariance"][key]) < 1e-9 * max(1.0, abs(us["grad_all"]["raw_covariance"][key]))
    ok &= good; print(f"  [S2 updates] SGD consistency {us['sgd_consistency_rel']:.1e}, cosine {us['cosine_update_grad']:.6f}, scale-invariant metrics [{'PASS' if good else 'FAIL'}]")
    # (d) aggregation + figures on synthetic JSON (both experiments)
    with tempfile.TemporaryDirectory() as tmp:
        o1 = os.path.join(tmp, "s1"); os.makedirs(os.path.join(o1, "json"))
        for seed in (1, 2):
            for kind, alpha, bias in (("leaky", 0.1, 0.0), ("multigate", 1.0, -3.0)):
                rr = np.random.default_rng(seed)
                cfg1 = {"task": "adding", "model": kind, "regime": "retention", "alpha": alpha, "gate_bias": bias, "T": T, "Btrain": 4,
                        "Bprobe": B, "ni": ni, "nh": H, "no": 1, "mu": 1e-2, "steps": 20, "checkpoints": [0, 20], "lags": lags,
                        "sources": sources, "deltas": [-1.0, 1.0], "dtype": "float64", "analysis_version": tp.ANALYSIS_VERSION}
                res = {"task": "adding", "model": kind, "regime": "retention", "alpha": alpha, "gate_bias": bias, "seed": seed, "T": T,
                       "nh": H, "ni": ni, "mu": 1e-2, "steps": 20, "Btrain": 4, "Bprobe": B, "n_fit_sequences": 3, "n_held_sequences": 3,
                       "sources": sources, "lags": lags, "deltas": [-1.0, 1.0], "checkpoints": [0, 20], "loss": list(rr.uniform(size=20)),
                       "config": cfg1, "per_ckpt": {}, "intervention": {}, "bptt_check": {"Wr": 1e-12, "Wi": 1e-12}}
                for c in (0, 20):
                    buf, Wr, Wrg = _simulate_numpy(kind, rr, B, T, H, ni, alpha, bias)
                    summ, recs, _ = s1.probe_from_buffers(kind, buf, Wr, alpha, Wrg, fit, sources, lags, 1e-2)
                    summ["probe_loss"] = 0.5; res["per_ckpt"][str(c)] = summ
                for dlt in (-1.0, 1.0):
                    a2 = s1.sigmoid(s1.logit(alpha) + dlt) if kind == "leaky" else alpha
                    b2 = bias if kind == "leaky" else bias + dlt
                    buf2, Wr2, Wrg2 = _simulate_numpy(kind, np.random.default_rng(seed), B, T, H, ni, a2, b2)
                    s2_, recs2, _ = s1.probe_from_buffers(kind, buf2, Wr2, a2, Wrg2, fit, sources, lags, 1e-2, False, False)
                    res["intervention"][str(dlt)] = {"per_lag": s1.compare_intervention(recs, recs2, lags), "gate_stats": s2_["gate_stats"],
                                                     "by_lag_all": s2_["by_lag_all"], "horizons": s2_["horizons"], "alpha_or_bias": 0.0}
                with open(s1_robust.json_path(o1, "adding", kind, "retention", seed), "w") as f:
                    json.dump(s1.sanitize(res), f, default=s1.json_default)
        g1 = s1_robust.load_results(o1); s1_robust.write_tables(g1, o1); s1_robust.make_figures(g1, o1)
        n1 = len(os.listdir(os.path.join(o1, "figures")))
        good1 = os.path.exists(os.path.join(o1, "s1_summary.csv")) and os.path.exists(os.path.join(o1, "s1_by_lag.csv")) and n1 >= 10
        o2 = os.path.join(tmp, "s2"); os.makedirs(os.path.join(o2, "json"))
        conds = ["plain_sgd", "plain_adam", "multigate_sgd", "multigate_adam"]
        for seed in (1, 2):
            cfg2 = {"task": "adding", "conditions": conds, "T": T, "B": 4, "Bprobe": B, "M": 20, "ni": ni, "nh": H, "no": 1, "iters": 10,
                    "checkpoints": [0, 10], "lags": lags, "sources": sources, "lr_sgd": 1e-2, "lr_adam": 1e-3, "grad_clip": 0.0,
                    "gate_bias": 0.0, "dtype": "float64", "analysis_version": tp.ANALYSIS_VERSION}
            res = {"task": "adding", "seed": seed, "T": T, "nh": H, "ni": ni, "B": 4, "Bprobe": B, "M": 20, "iters": 10, "checkpoints": [0, 10],
                   "lags": lags, "sources": sources, "lr_sgd": 1e-2, "lr_adam": 1e-3, "grad_clip": 0.0, "gate_bias": 0.0, "dtype": "float64",
                   "config": cfg2, "conditions": conds, "per_condition": {}}
            for cond in conds:
                arch, opt = cond.split("_"); kind = "leaky" if arch == "plain" else arch
                rr = np.random.default_rng(seed * 7 + conds.index(cond))
                cres = {"arch": arch, "opt": opt, "loss": list(rr.uniform(size=10)), "grad_norm_preclip": list(rr.uniform(size=10)), "per_ckpt": {}}
                for c in (0, 10):
                    buf, Wr, Wrg = _simulate_numpy(kind, rr, B, T, H, ni)
                    tsum, _, _ = s2.transport_summary(kind, buf, Wr, 1.0, Wrg, sources, lags, 1.0)
                    Gm = rr.normal(size=(20, 60)); Dm = -1e-2 * Gm if opt == "sgd" else -1e-3 * np.sign(Gm)
                    tsum["probe_loss"] = 0.4; tsum["updates"] = s2.update_spectra(Gm, Gm[:, :10], Dm, Dm[:, :10], 1e-2 if opt == "sgd" else None)
                    tsum["bptt_check"] = {"Wr": 1e-12, "Wi": 1e-12}; cres["per_ckpt"][str(c)] = tsum
                res["per_condition"][cond] = cres
            with open(s2_robust.json_path(o2, "adding", seed), "w") as f:
                json.dump(s1.sanitize(res), f, default=s1.json_default)
        g2 = s2_robust.load_results(o2); s2_robust.write_tables(g2, o2); s2_robust.make_figures(g2, o2)
        n2 = len(os.listdir(os.path.join(o2, "figures")))
        good2 = all(os.path.exists(os.path.join(o2, f)) for f in ("s2_summary.csv", "s2_by_lag.csv", "s2_paired_ratios.csv")) and n2 >= 10
        # (e) incompatible cached runs are refused (aggregation and reuse)
        with open(s2_robust.json_path(o2, "adding", 2)) as f:
            bad = json.load(f)
        bad["config"]["iters"] = 999; bad["seed"] = 3
        with open(s2_robust.json_path(o2, "adding", 3), "w") as f:
            json.dump(bad, f)
        try:
            s2_robust.load_results(o2); refused = False
        except RuntimeError:
            refused = True
        diffs = s1.config_mismatch(bad["config"], cfg2, s2.CONFIG_KEYS)
        good_e = refused and diffs == ["iters: stored=999 requested=10"] and not s1.config_mismatch(cfg2, dict(cfg2), s2.CONFIG_KEYS)
        os.remove(s2_robust.json_path(o2, "adding", 3))
        print(f"  [config] incompatible cached run refused by the aggregator; mismatch report {diffs} [{'PASS' if good_e else 'FAIL'}]")
    ok &= good1 and good2 and good_e
    print(f"  [aggregation] S1: {n1} figures + 2 tables; S2: {n2} figures + 3 tables [{'PASS' if good1 and good2 else 'FAIL'}]")
    # (f) numerics: scale-free spectra, unresolved ratios, tiny-valued OLS predictor, inf/undefined accounting
    import transport_probe as tp
    m_small, m_one, m_big = (tp.spectrum_metrics(sc * np.eye(20)) for sc in (1e-200, 1.0, 1e200))
    good_f = all(abs(m[k] - v) < 1e-12 for m in (m_small, m_one, m_big) for k, v in (("AI10", 1.0), ("CE10", 0.5), ("erank", 20.0)))
    graded = tp.spectrum_metrics(np.diag([1.0, 1e-3, 1e-8, 1e-17, 0.0]), rs=(2, 3, 4))
    good_f &= abs(graded["AI2"] - 1e3) < 1e-6 and abs(graded["AI3"] - 1e8) < 1.0 and np.isnan(graded["AI4"]) and graded["rank"] == 3
    good_f &= abs(tp.offdiag_fraction(1e-200 * np.array([[[1.0, 1.0], [0.0, 1.0]]]))[0] - 1 / np.sqrt(3)) < 1e-12
    xs = 1e-22 * (1 + 0.3 * rng.normal(size=(8, 5))); recs = [{"k": 0, "h": 4, "mu_exact": 3 * xs, "mu_zero": xs, "mu_hat": 1.001 * xs}]
    fm = np.zeros(8, bool); fm[:4] = True
    bl = tp.beyond_lag_test(recs, fm, [4])[4]["retention"]
    good_f &= abs(bl["reduction_ols"] - 1.0) < 1e-9 and abs(bl["ols_slope"] - 3.0) < 1e-6
    q = tp._q(np.array([1.0, np.inf, 2.0, np.nan, np.inf]))
    good_f &= q["median"] == 2.0 and q["q75"] == np.inf and q["n"] == 4 and q["n_inf"] == 2 and q["n_undefined"] == 1 and q["n_total"] == 5
    a = s1_robust.across_seeds([1.0, "inf", None, 3.0], boot=False)
    good_f &= a["median"] == 3.0 and a["q75"] == np.inf and a["n"] == 3 and a["n_inf"] == 1 and a["n_undefined"] == 1
    good_f &= s1_robust._fmt(a).endswith("n=3/4 (1 inf)") and tp.horizon({1: {"e": {"median": 0.1}}, 2: {"e": {"median": np.inf}}}, "e", 1.0) == 1
    ok &= good_f
    print(f"  [numerics] scale-free spectra (1e-200 .. 1e200), unresolved AI flagged (rank {graded['rank']}), OLS on 1e-22 predictor: "
          f"reduction {bl['reduction_ols']:.6f}, slope {bl['ols_slope']:.4f}; inf/undefined accounting [{'PASS' if good_f else 'FAIL'}]")
    return bool(ok)


def test_s1_models_vs_autograd():
    print("=" * 60); print("TEST 8 [torch]: S1/S2 torch models vs numpy blocks and BPTT gradients"); print("=" * 60)
    if not HAVE_TORCH:
        print("  SKIPPED (torch not installed)"); return True
    import s1
    torch.manual_seed(SEED)
    T, B, ni, nh, no = 10, 2, 3, 8, 1
    ok = True
    for kind, alpha, bias in (("leaky", 0.3, 0.0), ("plain", 1.0, 0.0), ("scalar", 1.0, -2.0), ("multigate", 1.0, -2.0)):
        model = s1.build_model(kind, ni, nh, no, alpha, bias)
        u = torch.randn(B, T, ni); y = torch.randn(B, no)
        buf = s1.forward_buffers_numpy(model, u); Wr, Wrg = s1.model_weights_numpy(model)
        blocks = s1.blocks_from_model_buffers(model.kind, buf, Wr, model.alpha, Wrg)
        x = torch.zeros(B, nh); err = 0.0
        for j in range(T):
            x_in = x.detach().clone().requires_grad_(True)
            x_next, *_ = model.step(x_in, u[:, j])
            for b in range(B):
                J_auto = torch.stack([torch.autograd.grad(x_next[b, i], x_in, retain_graph=True)[0][b] for i in range(nh)])
                err = max(err, float(np.abs(J_auto.numpy() - blocks["J"][b, j]).max()))
            x = x_next.detach()
        errs = s1.bptt_autograd_check(model, u, y)
        good = err < 1e-9 and max(errs.values()) < 1e-8; ok &= good
        print(f"  [{kind:9s}] max |J_autograd - J_numpy| = {err:.1e}; BPTT gradient rel err {max(errs.values()):.1e}  [{'PASS' if good else 'FAIL'}]")
    return ok


def test_s1_s2_runs_and_checkpoint_semantics():
    print("=" * 60); print("TEST 9 [torch]: S1/S2 single-seed runs (tiny), checkpoint semantics, matched conditions"); print("=" * 60)
    if not HAVE_TORCH:
        print("  SKIPPED (torch not installed)"); return True
    import argparse, os, tempfile
    import s1
    import s2
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        a = argparse.Namespace(task="adding", model="multigate", regime="retention", alpha=None, gate_bias=None, T=12, Btrain=4, Bprobe=4,
                               ni=4, nh=8, no=1, mu=1e-2, steps=3, checkpoints="0,2", lags="1,2,4", sources="0,4", deltas="-1,1",
                               device="cpu", float32=False, no_save_states=False, verbose=False, seed=3, out=os.path.join(tmp, "s1"))
        r = s1.run(a)
        good_cfg = not s1.config_mismatch(r["config"], s1.expected_config(a))
        good = sorted(int(c) for c in r["per_ckpt"]) == [0, 2, 3] and len(r["loss"]) == 3 and max(r["bptt_check"].values()) < 1e-8
        # checkpoint 0 = initialization: the probe loss equals the loss of a freshly initialized model on the probe batch
        s1.set_seed(3); m0 = s1.build_model("multigate", 4, 8, 1, 1.0, -3.0)
        U, Y = s1.make_batch("adding", 12, 4, 4, torch.device("cpu"), torch.Generator().manual_seed(3 + 999))
        l0 = float(np.mean((s1.forward_buffers_numpy(m0, U)["y_hat"] - s1.to_numpy(Y)) ** 2))
        good &= abs(l0 - r["per_ckpt"]["0"]["probe_loss"]) < 1e-12
        # saved state at the last checkpoint reproduces the run's final model (3 updates)
        st = torch.load(os.path.join(tmp, "s1", "states", "s1_adding_multigate_retention_seed3_iter3.pt"))
        good &= st["iter"] == 3 and "Wr.weight" in st["model"]
        good &= ("-1.0" in r["intervention"]) and ("1.0" in r["intervention"]) and (1 in r["intervention"]["1.0"]["per_lag"])
        good &= good_cfg and r["config"]["dtype"] == "float64"
        ok &= good; print(f"  [S1 run] checkpoints {sorted(r['per_ckpt'])}, loss entries {len(r['loss'])}, ckpt-0 probe loss matches init, "
                          f"saved state found, config stored, bptt {max(r['bptt_check'].values()):.1e} [{'PASS' if good else 'FAIL'}]")
        b = argparse.Namespace(task="adding", conditions=None, T=12, B=4, Bprobe=3, M=4, ni=6, nh=8, no=1, iters=3, checkpoints="0,3",
                               lags="1,2,4", sources=None, n_sources=3, lr_sgd=1e-2, lr_adam=1e-3, grad_clip=0.0, gate_bias=0.0,
                               device="cpu", float32=False, no_save_states=True, verbose=False, seed=5, out=os.path.join(tmp, "s2"))
        r2 = s2.run(b)
        pc = r2["per_condition"]
        good = set(pc) == set(s2.ALL_CONDITIONS) and all(len(pc[c]["loss"]) == 3 and sorted(int(k) for k in pc[c]["per_ckpt"]) == [0, 3] for c in pc)
        good &= not s1.config_mismatch(r2["config"], s2.expected_config(b), s2.CONFIG_KEYS)
        # matched conditions: same first-batch loss for the same architecture (same init, same batch stream)
        for arch in ("plain", "scalar", "multigate"):
            good &= abs(pc[f"{arch}_sgd"]["loss"][0] - pc[f"{arch}_adam"]["loss"][0]) < 1e-12
        good &= abs(pc["plain_sgd"]["loss"][0] - pc["multigate_sgd"]["loss"][0]) > 1e-12
        # SGD one-step updates equal -mu g; Adam updates differ; BPTT checks tight
        for c in pc:
            up = pc[c]["per_ckpt"]["3"]["updates"]
            if c.endswith("sgd"):
                good &= up["sgd_consistency_rel"] < 1e-9
            else:
                good &= up["cosine_update_grad"] < 0 and up["cosine_update_grad"] > -1 + 1e-6
            good &= max(pc[c]["per_ckpt"]["3"]["bptt_check"].values()) < 1e-8
            good &= pc[c]["per_ckpt"]["3"]["by_lag"][2]["M_AI10"]["median"] is not None
            good &= up["clip_applied"] is False and up["frac_update_entries_near_resolution"] < 0.5
            good &= 0 <= up["frac_update_entries_zero"] <= up["frac_update_entries_near_resolution"]
        ok &= good
        print(f"  [S2 run] six conditions, matched first-batch losses, SGD update consistency, Adam updates preconditioned, "
              f"transport spectra present, config stored [{'PASS' if good else 'FAIL'}]")
        # clipped protocol: the probe reproduces the clip (SGD update = -mu * clipped gradient), and the config records it
        bc = argparse.Namespace(**{**vars(b), "grad_clip": 1e-3, "conditions": ["scalar_sgd"], "out": os.path.join(tmp, "s2clip")})
        r3 = s2.run(bc)
        up = r3["per_condition"]["scalar_sgd"]["per_ckpt"]["3"]["updates"]
        good = up["clip_applied"] and up["frac_clipped"] > 0 and up["sgd_consistency_rel"] < 1e-9 and r3["config"]["grad_clip"] == 1e-3
        ok &= good
        print(f"  [S2 clipped] probe applies the training clip (fraction clipped {up['frac_clipped']:.2f}), SGD consistency "
              f"{up['sgd_consistency_rel']:.1e} [{'PASS' if good else 'FAIL'}]")
        # float32 protocol: same semantics with single-precision tolerances, resolution diagnostic reported
        torch.set_default_dtype(torch.float32)
        try:
            b32 = argparse.Namespace(**{**vars(b), "float32": True, "conditions": ["plain_sgd", "plain_adam"], "out": os.path.join(tmp, "s2f32")})
            r4 = s2.run(b32)
            pc4 = r4["per_condition"]
            good = r4["config"]["dtype"] == "float32" and abs(pc4["plain_sgd"]["loss"][0] - pc4["plain_adam"]["loss"][0]) < 1e-6
            up4 = pc4["plain_sgd"]["per_ckpt"]["3"]["updates"]
            good &= up4["sgd_consistency_rel"] < 1e-4 and up4["dtype"] == "float32" and 0.0 <= up4["frac_update_entries_near_resolution"] <= 1.0
            good &= max(pc4["plain_sgd"]["per_ckpt"]["3"]["bptt_check"].values()) < 1e-3
            a32 = argparse.Namespace(**{**vars(a), "float32": True, "out": os.path.join(tmp, "s1f32")})
            r5 = s1.run(a32)
            good &= r5["config"]["dtype"] == "float32" and max(r5["bptt_check"].values()) < 1e-3 and sorted(int(c) for c in r5["per_ckpt"]) == [0, 2, 3]
        finally:
            torch.set_default_dtype(torch.float64)
        ok &= good
        print(f"  [float32] S1/S2 runs in single precision: SGD consistency {up4['sgd_consistency_rel']:.1e}, near-resolution update entries "
              f"{up4['frac_update_entries_near_resolution']:.3f}, bptt {max(pc4['plain_sgd']['per_ckpt']['3']['bptt_check'].values()):.1e} "
              f"[{'PASS' if good else 'FAIL'}]")
    return bool(ok)


def test_publication_summary():
    import unittest
    import test_matrixprodexp_summary
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_matrixprodexp_summary)
    return unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()


def test_s1_s2_reporting():
    import unittest
    import test_s1_s2_reporting as reporting
    suite = unittest.defaultTestLoader.loadTestsFromModule(reporting)
    import test_s1_s2_summary as publication
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(publication))
    return unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()


def test_gpu_support():
    import unittest
    import test_gpu_support as gpu_support
    suite = unittest.defaultTestLoader.loadTestsFromModule(gpu_support)
    return unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()


def test_tailsum_followup():
    if not HAVE_TORCH:
        print("Tail-sum training/evaluation tests skipped (torch unavailable)")
        return True
    import unittest
    import test_s1_tailsum
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_s1_tailsum)
    return unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()


def test_release_checks():
    import unittest
    import test_release_checks as release
    suite = unittest.defaultTestLoader.loadTestsFromModule(release)
    return unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()


if __name__ == "__main__":
    results = [
        test_retention_split_vs_direct(),
        test_ordered_vs_reversed_transport(),
        test_expansion_identity_and_scaling(),
        test_closed_form_diagonals(),
        test_bounds(),
        test_boundary_cases(),
        test_bound_evaluation_and_endpoint_integration(),
        test_wide_range_plots(),
        test_log_domain_bound_statistics(),
        test_s1_s2_numpy_paths(),
        test_s1_models_vs_autograd(),
        test_s1_s2_runs_and_checkpoint_semantics(),
        test_publication_summary(),
        test_s1_s2_reporting(),
        test_gpu_support(),
        test_tailsum_followup(),
        test_release_checks(),
    ]
    print("=" * 60)
    if all(results):
        print("ALL TESTS PASSED" + ("" if HAVE_TORCH else " (torch-only tests skipped)"))
        sys.exit(0)
    print("SOME TESTS FAILED"); sys.exit(1)
