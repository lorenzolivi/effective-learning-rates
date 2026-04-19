#!/usr/bin/env python3
"""
Regression checks for the Jacobian / sensitivity / gate-product computations.

Five tests:
  1. Autograd vs analytic one-step Jacobian (scalar-gate and multi-gate models)
  2. Gate-product predictor indexing: GP[t,k] should have exactly (t-k) gate factors
  3. Matrix-product expansion factors: A_j + B_j matches the exact Jacobian
  4. Second-order expansion: errs1 scales as ε^2, errs2 scales as ε^3
  5. Lag-only baseline: fit_lag_only_baseline recovers planted exponential decay

Run:
  python test_regression.py
"""

import sys
import torch
import torch.nn as nn
import numpy as np

# ---- import from the project files ----
from s1_effective_lr import (
    LeakyRNN, ScalarGateRNN, MultiGateRNN,
    compute_J_blocks, gate_product_predictor, d_tanh,
    fit_lag_only_baseline,
)
from matrixprodexp_check import (
    BaseCell, GateScalar, GateMulti, build_factors, make_signal,
    compute_errors, fit_slope,
)

torch.set_default_dtype(torch.float64)
DEVICE = "cpu"
SEED = 42
TOL = 1e-6


def test_autograd_vs_analytic():
    """
    Test 1: For each gated model, compute ∂x_j / ∂x_{j-1} via autograd
    and compare to the analytic Jacobian from compute_J_blocks.
    """
    print("=" * 60)
    print("TEST 1: autograd vs analytic one-step Jacobian")
    print("=" * 60)
    torch.manual_seed(SEED)
    T, B, ni, nh, no = 10, 1, 3, 8, 1

    for kind, ModelClass in [("scalar", ScalarGateRNN), ("multigate", MultiGateRNN)]:
        model = ModelClass(ni, nh, no).double().to(DEVICE)
        u = torch.randn(B, T, ni, dtype=torch.float64, device=DEVICE)

        # -- analytic Jacobians via compute_J_blocks --
        with torch.no_grad():
            X, As, Phis, G, AG, _ = model.forward_full(u)
        Js_analytic = compute_J_blocks(model, X, As, G, AG)

        # -- autograd Jacobians --
        # Re-run forward step by step, computing Jacobian at each transition
        x = torch.zeros(B, nh, dtype=torch.float64, device=DEVICE)
        max_err = 0.0
        for j in range(T):
            # x is x_{j} (state before this step)
            x_in = x.detach().clone().requires_grad_(True)
            x_next, _, _, _, _ = model.step(x_in, u[:, j])
            # Compute full Jacobian ∂x_next / ∂x_in for batch element 0
            J_auto = torch.zeros(nh, nh, dtype=torch.float64)
            for i in range(nh):
                grad = torch.autograd.grad(
                    x_next[0, i], x_in, retain_graph=True
                )[0][0]  # (nh,)
                J_auto[i, :] = grad

            J_ana = Js_analytic[j][0]  # (nh, nh)
            err = (J_auto - J_ana).abs().max().item()
            max_err = max(max_err, err)
            x = x_next.detach()

        status = "PASS" if max_err < TOL else "FAIL"
        print(f"  [{kind}] max |J_autograd - J_analytic| = {max_err:.2e}  [{status}]")
        if max_err >= TOL:
            print(f"    *** FAILED: tolerance {TOL}")
            return False

    print("  All autograd vs analytic checks passed.\n")
    return True


def test_gate_product_indexing():
    """
    Test 2: For scalar-gate and multi-gate, verify that GP[t, k] contains
    exactly (t - k) gate factors.  At k = t, GP should be 1.0 (zero factors).
    For leaky, GP[t,k] = alpha^(t-k).
    """
    print("=" * 60)
    print("TEST 2: gate-product predictor indexing")
    print("=" * 60)
    torch.manual_seed(SEED)
    T, B, ni, nh, no = 10, 2, 3, 8, 1

    # --- leaky ---
    alpha = 0.8
    model_l = LeakyRNN(ni, nh, no, alpha=alpha).double().to(DEVICE)
    GP_l = gate_product_predictor(model_l, None, T, B, DEVICE, alpha=alpha)
    ok = True
    for t in range(T):
        for k in range(t + 1):
            expected = alpha ** (t - k)
            actual = GP_l[0, t, k].item()
            if abs(actual - expected) > 1e-12:
                print(f"  [leaky] GP[{t},{k}] = {actual}, expected {expected}")
                ok = False
    print(f"  [leaky] alpha^(t-k) check: {'PASS' if ok else 'FAIL'}")

    # --- scalar gate ---
    model_s = ScalarGateRNN(ni, nh, no).double().to(DEVICE)
    u = torch.randn(B, T, ni, dtype=torch.float64, device=DEVICE)
    with torch.no_grad():
        _, _, _, G_s, _, _ = model_s.forward_full(u)
    g_s = G_s.squeeze(-1)  # (B, T)
    GP_s = gate_product_predictor(model_s, G_s, T, B, DEVICE)

    ok_s = True
    for t in range(T):
        for k in range(t + 1):
            # Expected: product of g_{k+1} * g_{k+2} * ... * g_t  (t-k factors)
            expected = 1.0
            for m in range(k + 1, t + 1):
                expected *= g_s[0, m].item()
            actual = GP_s[0, t, k].item()
            if abs(actual - expected) > 1e-10:
                print(f"  [scalar] GP[{t},{k}] = {actual:.6e}, expected {expected:.6e} "
                      f"(diff={abs(actual-expected):.2e})")
                ok_s = False
    # Also check zero-lag: GP[t,t] should be 1.0 (zero factors)
    for t in range(T):
        if abs(GP_s[0, t, t].item() - 1.0) > 1e-12:
            print(f"  [scalar] GP[{t},{t}] = {GP_s[0,t,t].item()}, expected 1.0")
            ok_s = False
    print(f"  [scalar] gate-product factor count: {'PASS' if ok_s else 'FAIL'}")

    # --- multi-gate ---
    model_m = MultiGateRNN(ni, nh, no).double().to(DEVICE)
    with torch.no_grad():
        _, _, _, G_m, _, _ = model_m.forward_full(u)
    GP_m = gate_product_predictor(model_m, G_m, T, B, DEVICE)

    ok_m = True
    for t in range(T):
        for k in range(t + 1):
            # Expected: mean over neurons of product g^{(i)}_{k+1} * ... * g^{(i)}_t
            prod = torch.ones(nh, dtype=torch.float64)
            for m in range(k + 1, t + 1):
                prod *= G_m[0, m, :]
            expected = prod.mean().item()
            actual = GP_m[0, t, k].item()
            if abs(actual - expected) > 1e-10:
                print(f"  [multi] GP[{t},{k}] = {actual:.6e}, expected {expected:.6e}")
                ok_m = False
    print(f"  [multi] gate-product factor count: {'PASS' if ok_m else 'FAIL'}")

    passed = ok and ok_s and ok_m
    if passed:
        print("  All gate-product indexing checks passed.\n")
    return passed


def test_matrixprodexp_exact_jacobian():
    """
    Test 3: For matrixprodexp_check.py's build_factors, verify that
    A_j + B_j matches the exact (autograd) per-step Jacobian.
    """
    print("=" * 60)
    print("TEST 3: Matrix-product expansion — A_j + B_j vs autograd Jacobian")
    print("=" * 60)
    torch.manual_seed(SEED)
    T, H, ni = 10, 8, 3

    for gate_type in ["scalar", "multi"]:
        cell = BaseCell(ni, H).double().to(DEVICE)
        gate = (GateScalar(ni, H) if gate_type == "scalar"
                else GateMulti(ni, H)).double().to(DEVICE)
        scalar_gate = (gate_type == "scalar")
        u = make_signal(T=T, B=1, ni=ni, seed=SEED, device=DEVICE)

        A_list, B_list = build_factors(cell, gate, u, device=DEVICE, scalar_gate=scalar_gate)

        # Autograd Jacobians for comparison
        phi = torch.tanh
        h = torch.zeros(1, H, dtype=torch.float64, device=DEVICE)
        max_err = 0.0
        for j in range(T):
            h_in = h.detach().clone().requires_grad_(True)
            a = cell.preact(u[j], h_in)
            x = phi(a)
            g = gate(u[j], h_in)
            if scalar_gate and g.size(1) == 1:
                g = g.expand(1, H)
            h_next = g * x + (1.0 - g) * h_in

            J_auto = torch.zeros(H, H, dtype=torch.float64)
            for i in range(H):
                grad = torch.autograd.grad(
                    h_next[0, i], h_in, retain_graph=True
                )[0][0]
                J_auto[i, :] = grad

            J_approx = A_list[j] + B_list[j]  # exact factorization: J = A + B
            err = (J_auto - J_approx).abs().max().item()
            max_err = max(max_err, err)
            h = h_next.detach()

        status = "PASS" if max_err < TOL else "FAIL"
        print(f"  [{gate_type}] max |J_autograd - (A_j + B_j)| = {max_err:.2e}  [{status}]")
        if max_err >= TOL:
            print(f"    *** FAILED: tolerance {TOL}")
            return False

    print("  All matrix-product expansion checks passed.\n")
    return True


def test_second_order_scaling():
    """
    Test 4: Verify that the first-order truncation error scales as ε^2
    and the second-order truncation error scales as ε^3.

    Uses small ε values where higher-order terms are negligible,
    fits log-log slope, and checks it is close to the expected integer.
    """
    print("=" * 60)
    print("TEST 4: Second-order expansion — error scaling")
    print("=" * 60)
    torch.manual_seed(SEED)
    T, H, ni = 10, 8, 3
    # First-order residual (ε²) is well-resolved at small ε.
    # Second-order residual (ε³) needs a wider window to stay above
    # the floating-point noise floor in float64.
    eps_list_order1 = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
    eps_list_order2 = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    SLOPE_TOL = 0.15  # allow ±0.15 from integer slope

    for gate_type in ["scalar", "multi"]:
        cell = BaseCell(ni, H).double().to(DEVICE)
        gate = (GateScalar(ni, H) if gate_type == "scalar"
                else GateMulti(ni, H)).double().to(DEVICE)
        scalar_gate = (gate_type == "scalar")
        u = make_signal(T=T, B=1, ni=ni, seed=SEED, device=DEVICE)
        A_list, B_list = build_factors(cell, gate, u, device=DEVICE, scalar_gate=scalar_gate)

        errs1, _, F0, L1, L2 = compute_errors(A_list, B_list, eps_list_order1)
        _, errs2, _, _, _ = compute_errors(A_list, B_list, eps_list_order2)

        slope1 = fit_slope(np.array(eps_list_order1), errs1)
        slope2 = fit_slope(np.array(eps_list_order2), errs2)

        ok1 = abs(slope1 - 2.0) < SLOPE_TOL
        ok2 = abs(slope2 - 3.0) < SLOPE_TOL
        s1 = "PASS" if ok1 else "FAIL"
        s2 = "PASS" if ok2 else "FAIL"
        print(f"  [{gate_type}] first-order slope  = {slope1:.4f} (expect ≈ 2.0) [{s1}]")
        print(f"  [{gate_type}] second-order slope = {slope2:.4f} (expect ≈ 3.0) [{s2}]")
        if not (ok1 and ok2):
            return False

    print("  All second-order scaling checks passed.\n")
    return True


def test_lag_only_baseline():
    """
    Test 5: Verify fit_lag_only_baseline on synthetic data where
    S_{t,k} = exp(c + lambda * h) exactly (h = t - k).

    Plant lambda = -0.3, c = 1.0, and check that:
      (a) the recovered lambda is close to the planted value,
      (b) R^2 ≈ 1.0 (perfect fit on exact exponential data).

    Also verify the same-support property: the function uses the
    GP-trimmed mask, so we construct a matching GP tensor and confirm
    the fit still recovers the planted parameters.
    """
    print("=" * 60)
    print("TEST 5: lag-only baseline on planted exponential decay")
    print("=" * 60)

    lam_true = -0.3
    c_true = 1.0
    B, T = 2, 15

    # Build synthetic S where log S = c + lambda * h
    S = torch.zeros(B, T, T, dtype=torch.float64)
    for b in range(B):
        for t in range(T):
            for k in range(t):
                h = t - k
                S[b, t, k] = np.exp(c_true + lam_true * h)

    # Build a GP tensor (positive everywhere for k <= t) so the trim mask
    # includes all valid pairs.  Use GP = exp(-0.1 * h) as a generic predictor.
    GP = torch.zeros(B, T, T, dtype=torch.float64)
    for b in range(B):
        for t in range(T):
            for k in range(t + 1):
                GP[b, t, k] = np.exp(-0.1 * (t - k))

    lam_fit, r2_fit = fit_lag_only_baseline(S, GP, trim=0.01)

    lam_ok = abs(lam_fit - lam_true) < 1e-10
    r2_ok = abs(r2_fit - 1.0) < 1e-10
    s_lam = "PASS" if lam_ok else "FAIL"
    s_r2 = "PASS" if r2_ok else "FAIL"
    print(f"  lambda_fit = {lam_fit:.10f}, expected {lam_true}  [{s_lam}]")
    print(f"  R^2_fit    = {r2_fit:.10f}, expected 1.0       [{s_r2}]")

    if not (lam_ok and r2_ok):
        return False

    print("  Lag-only baseline check passed.\n")
    return True


if __name__ == "__main__":
    results = []
    results.append(test_autograd_vs_analytic())
    results.append(test_gate_product_indexing())
    results.append(test_matrixprodexp_exact_jacobian())
    results.append(test_second_order_scaling())
    results.append(test_lag_only_baseline())

    print("=" * 60)
    if all(results):
        print("ALL TESTS PASSED")
        sys.exit(0)
    else:
        print("SOME TESTS FAILED")
        sys.exit(1)
