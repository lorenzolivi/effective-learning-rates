#!/usr/bin/env python3
"""
S1: Effective learning rates along trained trajectories (single seed).

Trains one RNN (leaky / scalar gate / multi-gate) with plain SGD at a fixed step size mu on a
sequence task and, at selected checkpoints, measures on a fixed probe batch the objects defined
in the theory:

  exact coefficient      mu*_i(t,k)   = mu [M_{t,k}]_ii,  M_{t,k} = J_t ... J_{k+1}
  zeroth order           mu gamma0_i  = mu prod_j (1 - g_j^i)          (retention product)
  first order            muhat_i      = mu (gamma0_i + gamma1_i)
  regime                 eta_{t,k}, kappa_i, gate distribution, off-diagonal fraction

together with
  * a held-out "information beyond lag" test: predict mu*_i(t,k) on held-out probe sequences
    from the retention product (and from the first-order coefficient) against a lag-only
    constant; sequences are the unit of the fit/held-out split;
  * a gate intervention at the final checkpoint: shift the gate pre-activation (or the logit of
    alpha) by delta at fixed weights, re-simulate the probe trajectory, and compare the measured
    change of mu* with the change predicted at zeroth and first order;
  * secondary time-scale fits (signed profiles are preserved; only positive runs are fitted);
  * an autograd cross-check of the BPTT gradient decomposition on one probe sequence;
  * the training loss at every iteration.

The 'tailsum' task sums the final six values of input channel one. It
also records prediction MSE on an independent --Beval batch, paired constant and
last-input-only reference errors, and transport windows ending at the readout.
These diagnostics do not consume training RNG state. 'short' remains an alias.

Settings (fixed, non-trainable; CLI/configuration keys in parentheses):
  comparison setting ('current')        -> alpha = 0.8, gate offset b = 0
  retention-biased setting ('retention') -> alpha = 0.1, gate offset b = -3
The offset is added to the gate pre-activation and is identical throughout training; the gate
weights themselves are trained, so the realized gate distribution is reported per checkpoint.

Checkpoint semantics: checkpoint c is the model state after exactly c SGD updates; checkpoint 0
is the initialization; the last checkpoint is always `steps`.  States are saved to
<out>/states/ (torch .pt) unless --no-save-states.

All analysis is done in numpy (transport_probe.py); torch is used for training, the forward
buffers and the autograd cross-check.  Figures are produced by s1_robust.py (one panel per
file, 400 dpi); this script writes JSON only.
Use --device cuda[:index] for CUDA training/forward buffers. Initialization and
data sampling stay on CPU so the seeded batch stream is shared across backends.

Usage:
  python s1.py --task adding --model multigate --regime retention --seed 1 --out results/s1/tmp
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transport_probe as tp
from experiment_runtime import prepare_device, runtime_metadata

try:  # torch is needed for training only; the numpy analysis below imports without it
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    HAVE_TORCH = False

REGIMES = {"current": {"alpha": 0.8, "gate_bias": 0.0},
           "retention": {"alpha": 0.1, "gate_bias": -3.0}}
# Keep saved configuration keys stable; use these names in all displayed labels.
SETTING_LABELS = {"current": "comparison setting", "retention": "retention-biased setting"}
DEFAULT_LAGS = "1,2,3,4,6,8,12,16,24,32,48,64"
DEFAULT_SOURCES = "0,8,16,24,32,40,48,56"
TAILSUM_LENGTH = 6
TAILSUM_EVAL_SEED_OFFSET = 1999


def canonical_task(task):
    """Keep the earlier CLI name readable without creating two task identities."""
    return "tailsum" if task == "short" else task


# ------------------------------- Utilities -------------------------------- #

def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def to_numpy(x):
    return None if x is None else x.detach().cpu().numpy().astype(np.float64)


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


# ------------------------------- Data tasks -------------------------------- #

def make_batch_adding(T, B, ni_base, device, gen):
    x = torch.rand((B, T, ni_base), generator=gen, device=device)
    m = torch.zeros((B, T, 1), device=device)
    idx1 = torch.randint(0, T // 2, (B,), generator=gen, device=device)
    idx2 = torch.randint(T // 2, T, (B,), generator=gen, device=device)
    m[torch.arange(B, device=device), idx1, 0] = 1.0
    m[torch.arange(B, device=device), idx2, 0] = 1.0
    u = torch.cat([x, m], dim=-1)
    y = (x[..., 0:1] * m).sum(dim=1)
    return u, y


def make_batch_recall(T, B, ni_base, device, gen, K=5):
    x = torch.rand((B, T, ni_base), generator=gen, device=device)
    m = torch.zeros((B, T, 1), device=device)
    third = max(3, T // 3)
    idxs = torch.stack([torch.randperm(third, generator=gen, device=device)[:K] for _ in range(B)], dim=0)
    m[torch.arange(B, device=device).unsqueeze(1), idxs, 0] = 1.0
    u = torch.cat([x, m], dim=-1)
    y = (x[..., 0:1] * m).sum(dim=1)
    return u, y


def make_batch_sinmix(T, B, ni_base, device, gen):
    t = torch.linspace(0, 1, T, device=device).view(1, T, 1).expand(B, -1, -1)
    f1 = torch.rand((B, 1, 1), generator=gen, device=device) * 6 + 1
    f2 = torch.rand((B, 1, 1), generator=gen, device=device) * 6 + 1
    p1 = torch.rand((B, 1, 1), generator=gen, device=device) * 2 * np.pi
    p2 = torch.rand((B, 1, 1), generator=gen, device=device) * 2 * np.pi
    s1 = torch.sin(2 * np.pi * f1 * t + p1)
    s2 = torch.sin(2 * np.pi * f2 * t + p2)
    noise = torch.randn((B, T, max(0, ni_base - 2)), generator=gen, device=device) * 0.1
    x = torch.cat([s1, s2, noise], dim=-1)
    m = torch.zeros((B, T, 1), device=device)
    u = torch.cat([x, m], dim=-1)
    early = slice(0, T // 4); late = slice(3 * T // 4, T)
    y = (s1[:, late, 0].mean(1, keepdim=True) - s1[:, early, 0].mean(1, keepdim=True)
         + s2[:, early, 0].mean(1, keepdim=True) - s2[:, late, 0].mean(1, keepdim=True))
    return u, y


def make_batch_tailsum(T, B, ni_base, device, gen, L=TAILSUM_LENGTH):
    """Sum the final L values of channel one; other uniform channels are distractors."""
    if T < L or L < 1 or ni_base < 1:
        raise ValueError("Tail-sum requires T >= L >= 1 and at least one signal channel")
    x = torch.rand((B, T, ni_base), generator=gen, device=device)
    m = torch.zeros((B, T, 1), device=device)
    u = torch.cat([x, m], dim=-1)
    y = x[:, T - L:T, 0:1].sum(dim=1)
    return u, y


make_batch_short = make_batch_tailsum  # Compatibility for earlier imports.


def make_batch(task, T, B, ni_total, device, gen):
    """Draw from the explicit generator, then transfer the batch to the model device."""
    ni_base = ni_total - 1
    source = gen.device
    with torch.no_grad():
        if task == "adding":
            u, y = make_batch_adding(T, B, ni_base, source, gen)
        elif task == "recall":
            u, y = make_batch_recall(T, B, ni_base, source, gen, K=5)
        elif task == "sinmix":
            u, y = make_batch_sinmix(T, B, ni_base, source, gen)
        elif canonical_task(task) == "tailsum":
            u, y = make_batch_tailsum(T, B, ni_base, source, gen)
        else:
            raise ValueError(task)
        return u.to(device), y.to(device)


# -------------------------------- Models ---------------------------------- #

if HAVE_TORCH:

    class LeakyRNN(nn.Module):
        """x_{t+1} = alpha tanh(W^r x_t + W^i u_t) + (1 - alpha) x_t, linear readout of x_T."""
        kind = "leaky"

        def __init__(self, ni, nh, no, alpha: float, gate_bias: float = 0.0):
            super().__init__()
            self.Wr = nn.Linear(nh, nh, bias=False)
            self.Wi = nn.Linear(ni, nh, bias=False)
            self.Wo = nn.Linear(nh, no, bias=False)
            self.alpha = float(alpha)
            self.register_buffer("gate_bias", torch.tensor(float(gate_bias)))  # unused by the leaky model

        def step(self, x, u):
            a = self.Wr(x) + self.Wi(u)
            phi = torch.tanh(a)
            return self.alpha * phi + (1 - self.alpha) * x, a, phi, None, None

        def forward_full(self, u):
            B, T, _ = u.shape
            x = torch.zeros(B, self.Wr.out_features, device=u.device, dtype=u.dtype)
            X, As, Phis, Gs, AGs = [x], [], [], [], []
            for t in range(T):
                x, a, phi, g, ag = self.step(x, u[:, t])
                X.append(x); As.append(a); Phis.append(phi)
                if g is not None:
                    Gs.append(g); AGs.append(ag)
            X = torch.stack(X, 1)
            y_hat = self.Wo(X[:, -1, :])
            G = torch.stack(Gs, 1) if Gs else None
            AG = torch.stack(AGs, 1) if AGs else None
            return X, torch.stack(As, 1), torch.stack(Phis, 1), G, AG, y_hat

        def forward(self, u):
            """Final readout without materializing the diagnostic buffer stacks."""
            x = u.new_zeros((u.shape[0], self.Wr.out_features))
            for t in range(u.shape[1]):
                x, *_ = self.step(x, u[:, t])
            return self.Wo(x)

    class ScalarGateRNN(LeakyRNN):
        """Shared scalar update gate g_t = sigmoid(W^{r,g} x_t + W^{i,g} u_t + b), b fixed."""
        kind = "scalar"

        def __init__(self, ni, nh, no, gate_bias: float = 0.0):
            super().__init__(ni, nh, no, alpha=1.0, gate_bias=gate_bias)
            self.Wrg = nn.Linear(nh, 1, bias=False)
            self.Wig = nn.Linear(ni, 1, bias=False)

        def step(self, x, u):
            a = self.Wr(x) + self.Wi(u)
            phi = torch.tanh(a)
            ag = self.Wrg(x) + self.Wig(u) + self.gate_bias
            g = torch.sigmoid(ag)
            return g * phi + (1 - g) * x, a, phi, g, ag

    class MultiGateRNN(ScalarGateRNN):
        """Neuron-wise update gates g_t = sigmoid(W^{r,g} x_t + W^{i,g} u_t + b), b fixed."""
        kind = "multigate"

        def __init__(self, ni, nh, no, gate_bias: float = 0.0):
            LeakyRNN.__init__(self, ni, nh, no, alpha=1.0, gate_bias=gate_bias)
            self.Wrg = nn.Linear(nh, nh, bias=False)
            self.Wig = nn.Linear(ni, nh, bias=False)

    def build_model(kind, ni, nh, no, alpha, gate_bias=0.0):
        """kind 'plain' is the alpha = 1 endpoint of the leaky model (x_{t+1} = tanh(W^r x_t + W^i u_t)).
        Wr, Wi, Wo are created first in every class, so for a fixed torch seed all architectures
        share the same initial candidate/readout weights."""
        if kind == "leaky":
            return LeakyRNN(ni, nh, no, alpha, gate_bias)
        if kind == "plain":
            return LeakyRNN(ni, nh, no, 1.0, gate_bias)
        if kind == "scalar":
            return ScalarGateRNN(ni, nh, no, gate_bias)
        if kind == "multigate":
            return MultiGateRNN(ni, nh, no, gate_bias)
        raise ValueError(kind)


# ------------------------------ Probing (numpy) ----------------------------- #

def blocks_from_model_buffers(kind, buf, Wr, alpha, Wrg):
    if kind == "leaky":
        return tp.blocks_from_buffers("leaky", buf["X"], buf["As"], Wr, alpha=alpha)
    return tp.blocks_from_buffers(kind, buf["X"], buf["As"], Wr, G=buf["G"], AG=buf["AG"], Wrg=Wrg)


def probe_from_buffers(kind, buf, Wr, alpha, Wrg, fit_mask, sources, lags, mu,
                       with_beyond_lag=True, with_timescales=True):
    """All S1 measurements from numpy forward buffers (torch-free).

    buf: dict with X (B,T+1,H), As (B,T,H), G, AG (B,T,ng or None).
    Returns (summary, records, blocks).
    """
    blocks = blocks_from_model_buffers(kind, buf, Wr, alpha, Wrg)
    T = buf["As"].shape[1]
    lags_v = [int(h) for h in lags if h <= T]
    records = tp.sweep_sources(blocks, sources, lags_v, mu=mu, spectra=False)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    out = {
        "lags": lags_v,
        "by_lag_all": tp.summarize_by_lag(records, lags_v),
        "by_lag_held": tp.summarize_by_lag(records, lags_v, seq_mask=~fit_mask),
        "gate_stats": tp.gate_statistics(blocks["gate"]),
    }
    out["horizons"] = {
        "eta_lt_1": tp.horizon(out["by_lag_all"], "eta", 1.0),
        "rel0_le_0.1": tp.horizon(out["by_lag_all"], "rel0_vs_retention", 0.1),
        "rel1_le_0.1": tp.horizon(out["by_lag_all"], "rel1_vs_retention", 0.1),
        "rel0_le_0.5": tp.horizon(out["by_lag_all"], "rel0_vs_retention", 0.5),
        "rel1_le_0.5": tp.horizon(out["by_lag_all"], "rel1_vs_retention", 0.5),
        "matrix1_le_0.1": tp.horizon(out["by_lag_all"], "rel_matrix_err_order1", 0.1),
    }
    if with_beyond_lag:
        out["beyond_lag"] = tp.beyond_lag_test(records, fit_mask, lags_v)
    if with_timescales:
        out["timescales"] = tp.timescale_fits(records, lags_v)
    return out, records, blocks


def compare_intervention(base_records, new_records, lags):
    """Measured vs predicted change of the diagonal coefficients under a gate shift.

    For every (sequence, source, neuron) sample at lag h where mu* and muhat are positive before
    and after the shift (mu gamma0 is always positive):
        measured  = log(mu*_delta / mu*_0)
        pred0     = log(gamma0_delta / gamma0_0)        (zeroth order, re-simulated gates)
        pred1     = log(muhat_delta / muhat_0)          (first order, re-simulated trajectory)
    Returns per lag the quantiles of the three log-ratios, of |pred - measured| for both
    orders, the sign agreement of the zeroth-order prediction, and the usable sample fraction.
    """
    base_by = {(r["k"], r["h"]): r for r in base_records}
    out = {}
    for h in lags:
        meas, p0, p1, n_tot = [], [], [], 0
        for r in new_records:
            if r["h"] != h:
                continue
            b = base_by.get((r["k"], r["h"]))
            if b is None:
                continue
            n_tot += int(np.asarray(r["mu_exact"]).size)
            ok = (r["mu_exact"] > 0) & (b["mu_exact"] > 0) & (r["mu_hat"] > 0) & (b["mu_hat"] > 0)
            meas.append(np.log(r["mu_exact"][ok] / b["mu_exact"][ok]))
            p0.append(np.log(r["mu_zero"][ok] / b["mu_zero"][ok]))
            p1.append(np.log(r["mu_hat"][ok] / b["mu_hat"][ok]))
        if n_tot == 0:
            continue
        meas = np.concatenate(meas); p0 = np.concatenate(p0); p1 = np.concatenate(p1)
        out[int(h)] = {"n_usable": int(meas.size), "n_total": int(n_tot),
                       "measured_logratio": tp._q(meas), "pred0_logratio": tp._q(p0), "pred1_logratio": tp._q(p1),
                       "abs_dev_pred0": tp._q(np.abs(p0 - meas)), "abs_dev_pred1": tp._q(np.abs(p1 - meas)),
                       "sign_agreement_pred0": float(np.mean(np.sign(p0) == np.sign(meas))) if meas.size else None}
    return out


# ------------------------------ Probing (torch) ----------------------------- #

def forward_buffers_numpy(model, U):
    with torch.no_grad():
        X, As, Phis, G, AG, y_hat = model.forward_full(U)
    return {"X": to_numpy(X), "As": to_numpy(As), "G": to_numpy(G), "AG": to_numpy(AG),
            "U": to_numpy(U), "y_hat": to_numpy(y_hat)}


def model_weights_numpy(model):
    Wr = to_numpy(model.Wr.weight)
    Wrg = None if model.kind == "leaky" else to_numpy(model.Wrg.weight)
    return Wr, Wrg


def probe_checkpoint(model, U_probe, fit_mask, sources, lags, mu, with_beyond_lag=True, with_timescales=True):
    buf = forward_buffers_numpy(model, U_probe)
    Wr, Wrg = model_weights_numpy(model)
    summ, records, blocks = probe_from_buffers(model.kind, buf, Wr, model.alpha, Wrg, fit_mask, sources, lags, mu,
                                               with_beyond_lag, with_timescales)
    summ["y_hat"] = buf["y_hat"]
    return summ, records, blocks


def final_time_transport(blocks, mu, max_lag=TAILSUM_LENGTH):
    """Secondary windows ending at the readout; do not change the pooled S1 probe."""
    T = blocks["J"].shape[1]
    lags = list(range(1, min(T, max_lag) + 1))
    records = []
    for h in lags:
        records.extend(tp.sweep_sources(blocks, [T - h], [h], mu=mu))
    return {"t": T, "lags": lags, "sources": [T - h for h in lags],
            "by_lag": tp.summarize_by_lag(records, lags)}


def evaluate_tailsum(model, u_cpu, y_cpu, batch_size=256):
    """Task error against two population-optimal references on identical unseen sequences.

    Evaluation uses no random operations. Differences are model minus reference
    squared errors, paired by sequence; a negative mean favors the model.
    """
    if batch_size < 1 or len(u_cpu) < 2:
        raise ValueError("Evaluation needs a positive batch size and at least two sequences")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            pred = torch.cat([model(u.to(device)).cpu() for u in u_cpu.split(batch_size)])
    finally:
        model.train(was_training)
    y = to_numpy(y_cpu).reshape(-1)
    pred = to_numpy(pred).reshape(-1)
    current = to_numpy(u_cpu[:, -1, 0]).reshape(-1) + (TAILSUM_LENGTH - 1) / 2
    errors = {"model": (pred - y) ** 2,
              "constant": (TAILSUM_LENGTH / 2 - y) ** 2,
              "last_input": (current - y) ** 2}
    if not all(np.isfinite(v).all() for v in errors.values()):
        raise FloatingPointError("Non-finite Tail-sum evaluation errors")
    result = {"n": len(y), "mse": float(errors["model"].mean()),
              "population_constant_mse": TAILSUM_LENGTH / 12,
              "population_last_input_mse": (TAILSUM_LENGTH - 1) / 12}
    for name in ("constant", "last_input"):
        reference = float(errors[name].mean())
        difference = errors["model"] - errors[name]
        result[name + "_mse"] = reference
        result[name + "_ratio"] = result["mse"] / reference if reference > 0 else np.nan
        result[name + "_difference"] = float(difference.mean())
        result[name + "_difference_se"] = float(difference.std(ddof=1) / np.sqrt(len(y)))
    return result


def intervention(model, U_probe, fit_mask, sources, lags, mu, deltas, base_records):
    """Shift the gate pre-activation (or logit alpha) by delta at fixed weights, re-simulate the
    probe trajectory and compare the measured and predicted changes of mu* (see
    compare_intervention).  The model is restored afterwards."""
    res = {}
    orig_bias = float(model.gate_bias.item()); orig_alpha = model.alpha
    for delta in deltas:
        if model.kind == "leaky":
            model.alpha = sigmoid(logit(orig_alpha) + delta)
        else:
            model.gate_bias.fill_(orig_bias + delta)
        summ, recs, _ = probe_checkpoint(model, U_probe, fit_mask, sources, lags, mu, False, False)
        summ.pop("y_hat", None)
        res[str(delta)] = {"per_lag": compare_intervention(base_records, recs, summ["lags"]),
                           "gate_stats": summ["gate_stats"], "by_lag_all": summ["by_lag_all"],
                           "horizons": summ["horizons"],
                           "alpha_or_bias": model.alpha if model.kind == "leaky" else float(model.gate_bias.item())}
    model.alpha = orig_alpha
    model.gate_bias.fill_(orig_bias)
    return res


def bptt_autograd_check(model, U_probe, y_probe, seq=0):
    """Compare the numpy BPTT gradient (ordered products + local derivatives, Eq. gradient_transport)
    with autograd on one probe sequence for the loss E = ||y_hat - y||^2 at the final step."""
    model.zero_grad(set_to_none=True)
    u = U_probe[seq:seq + 1]; y = y_probe[seq:seq + 1]
    with torch.enable_grad():
        X, As, Phis, G, AG, y_hat = model.forward_full(u)
        loss = ((y_hat - y) ** 2).sum()
        loss.backward()
    grads = {n: to_numpy(p.grad) for n, p in model.named_parameters()}
    buf = {"X": to_numpy(X), "As": to_numpy(As), "G": to_numpy(G), "AG": to_numpy(AG), "U": to_numpy(u)}
    Wr, Wrg = model_weights_numpy(model)
    blocks = blocks_from_model_buffers(model.kind, buf, Wr, model.alpha, Wrg)
    e_T = (2.0 * to_numpy(y_hat - y)[0]) @ to_numpy(model.Wo.weight)      # dE/dx_T, shape (H,)
    g = tp.bptt_gradients(model.kind, {"J": blocks["J"][0], "gate": blocks["gate"][0]},
                          buf["X"][0], buf["U"][0], buf["As"][0], None if buf["AG"] is None else buf["AG"][0], e_T)
    pairs = [("Wr.weight", "Wr"), ("Wi.weight", "Wi")]
    if model.kind != "leaky":
        pairs += [("Wrg.weight", "Wrg"), ("Wig.weight", "Wig")]
    errs = {}
    for pn, gn in pairs:
        ref = grads[pn]
        errs[gn] = float(np.abs(ref - g[gn]).max() / max(1e-300, np.abs(ref).max()))
    model.zero_grad(set_to_none=True)
    return errs


# --------------------------------- Run ------------------------------------ #

def parse_int_list(s):
    return [int(v) for v in str(s).split(",") if v.strip() != ""]


def run(args) -> dict:
    args.task = canonical_task(args.task)
    torch.set_default_dtype(torch.float32 if getattr(args, "float32", False) else torch.float64)
    set_seed(args.seed)
    device = prepare_device(args.device, getattr(args, "float32", False))
    reg = REGIMES[args.regime]
    alpha = args.alpha if args.alpha is not None else reg["alpha"]
    gate_bias = args.gate_bias if args.gate_bias is not None else reg["gate_bias"]

    gen_train = torch.Generator().manual_seed(args.seed + 123)
    gen_probe = torch.Generator().manual_seed(args.seed + 999)
    model = build_model(args.model, args.ni, args.nh, args.no, alpha, gate_bias).to(device)
    optim = torch.optim.SGD(model.parameters(), lr=args.mu, foreach=False)

    ckpts = sorted(set(c for c in parse_int_list(args.checkpoints) if 0 <= c <= args.steps) | {args.steps})
    lags = [h for h in parse_int_list(args.lags) if h <= args.T]
    sources = [k for k in parse_int_list(args.sources) if k < args.T]
    deltas = [float(d) for d in str(args.deltas).split(",") if d.strip() != ""]
    U_probe, Y_probe = make_batch(args.task, args.T, args.Bprobe, args.ni, device, gen_probe)
    Y_probe_np = to_numpy(Y_probe)
    fit_mask = np.zeros(args.Bprobe, dtype=bool); fit_mask[: args.Bprobe // 2] = True   # first half fits, second half held out

    tag = f"{args.task}_{args.model}_{args.regime}_seed{args.seed}"
    os.makedirs(args.out, exist_ok=True)
    state_dir = os.path.join(args.out, "states")
    if not args.no_save_states:
        os.makedirs(state_dir, exist_ok=True)

    config = run_config(args, alpha, gate_bias, ckpts, lags, sources, deltas, str(torch.get_default_dtype()).replace("torch.", ""))
    if args.task == "tailsum":
        diag = config["task_diagnostics"]
        gen_eval = torch.Generator().manual_seed(args.seed + diag["eval_seed_offset"])
        U_eval, Y_eval = make_batch("tailsum", args.T, diag["n_eval"], args.ni, "cpu", gen_eval)
    result = {"task": args.task, "model": args.model, "regime": args.regime, "alpha": alpha,
              "gate_bias": gate_bias, "seed": args.seed, "T": args.T, "nh": args.nh, "ni": args.ni,
              "mu": args.mu, "steps": args.steps, "Btrain": args.Btrain, "Bprobe": args.Bprobe,
              "dtype": config["dtype"], "config": config, "runtime": runtime_metadata(device),
              "n_fit_sequences": int(fit_mask.sum()), "n_held_sequences": int((~fit_mask).sum()),
              "sources": sources, "lags": lags, "deltas": deltas, "checkpoints": ckpts,
              "loss": [], "per_ckpt": {}, "intervention": {}, "bptt_check": {}}

    t0 = time.time()
    final_records = None
    for it in range(args.steps + 1):
        if it in ckpts:                                   # probe BEFORE the update: state after `it` updates
            summ, records, blocks = probe_checkpoint(model, U_probe, fit_mask, sources, lags, args.mu)
            summ["probe_loss"] = float(np.mean((summ.pop("y_hat") - Y_probe_np) ** 2))
            if args.task == "tailsum":
                summ["task_evaluation"] = evaluate_tailsum(model, U_eval, Y_eval, diag["eval_batch_size"])
                summ["final_time_transport"] = final_time_transport(blocks, args.mu)
            result["per_ckpt"][str(it)] = summ
            if not args.no_save_states:
                torch.save({"model": model.state_dict(), "iter": it, "alpha": alpha, "gate_bias": gate_bias,
                            "task": args.task, "model_kind": args.model, "regime": args.regime, "seed": args.seed},
                           os.path.join(state_dir, f"s1_{tag}_iter{it}.pt"))
            if it == args.steps:
                final_records = records
            if args.verbose:
                hz = summ["horizons"]; gs = summ["gate_stats"]
                print(f"[{tag}] iter {it:4d}: probe loss {summ['probe_loss']:.4f}; gate median {gs['median']:.3f}; "
                      f"horizons eta<1: {hz['eta_lt_1']}, rel1<=0.1: {hz['rel1_le_0.1']}, rel0<=0.1: {hz['rel0_le_0.1']}",
                      flush=True)
        if it == args.steps:
            break
        U_tr, Y_tr = make_batch(args.task, args.T, args.Btrain, args.ni, device, gen_train)
        y_hat = model(U_tr)
        loss = F.mse_loss(y_hat, Y_tr)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        result["loss"].append(float(loss.item()))

    # intervention and gradient cross-check at the final state (after `steps` updates)
    result["intervention"] = intervention(model, U_probe, fit_mask, sources, lags, args.mu, deltas, final_records)
    result["bptt_check"] = bptt_autograd_check(model, U_probe, Y_probe)
    result["runtime_sec"] = time.time() - t0

    with open(os.path.join(args.out, f"s1_{tag}.json"), "w") as f:
        json.dump(sanitize(result), f, indent=1, default=json_default)
    if args.verbose:
        print(f"[{tag}] bptt check (max rel err): {result['bptt_check']}; runtime {result['runtime_sec']:.1f}s", flush=True)
    return result


CONFIG_KEYS = ("task", "model", "regime", "alpha", "gate_bias", "T", "Btrain", "Bprobe", "ni", "nh", "no", "mu", "steps",
               "checkpoints", "lags", "sources", "deltas", "dtype", "analysis_version", "training_backend", "task_diagnostics")


def run_config(args, alpha, gate_bias, ckpts, lags, sources, deltas, dtype):
    """Configuration metadata stored with every run and checked before a run is reused."""
    task = canonical_task(args.task)
    config = {"task": task, "model": args.model, "regime": args.regime, "alpha": float(alpha), "gate_bias": float(gate_bias),
            "T": int(args.T), "Btrain": int(args.Btrain), "Bprobe": int(args.Bprobe), "ni": int(args.ni), "nh": int(args.nh),
            "no": int(args.no), "mu": float(args.mu), "steps": int(args.steps), "checkpoints": [int(c) for c in ckpts],
            "lags": [int(h) for h in lags], "sources": [int(k) for k in sources], "deltas": [float(d) for d in deltas],
            "dtype": str(dtype), "analysis_version": tp.ANALYSIS_VERSION,
            "training_backend": str(args.device).split(":")[0]}
    if task == "tailsum":
        n_eval = int(getattr(args, "Beval", 4096))
        batch_size = int(getattr(args, "eval_batch_size", 256))
        if args.T < TAILSUM_LENGTH or args.ni < 2 or n_eval < 2 or batch_size < 1:
            raise ValueError("Tail-sum requires T >= 6, ni >= 2, Beval >= 2, and eval-batch-size >= 1")
        config["task_diagnostics"] = {"version": 1, "tail_length": TAILSUM_LENGTH,
                                      "n_eval": n_eval, "eval_batch_size": batch_size,
                                      "eval_seed_offset": TAILSUM_EVAL_SEED_OFFSET,
                                      "final_time_lags": list(range(1, TAILSUM_LENGTH + 1))}
    return config


def expected_config(args):
    """The config a run with `args` would produce (without running it), for cache validation."""
    reg = REGIMES[args.regime]
    alpha = args.alpha if args.alpha is not None else reg["alpha"]
    gate_bias = args.gate_bias if args.gate_bias is not None else reg["gate_bias"]
    ckpts = sorted(set(c for c in parse_int_list(args.checkpoints) if 0 <= c <= args.steps) | {args.steps})
    lags = [h for h in parse_int_list(args.lags) if h <= args.T]
    sources = [k for k in parse_int_list(args.sources) if k < args.T]
    deltas = [float(d) for d in str(args.deltas).split(",") if d.strip() != ""]
    return run_config(args, alpha, gate_bias, ckpts, lags, sources, deltas,
                      "float32" if getattr(args, "float32", False) else "float64")


def config_mismatch(stored: dict, expected: dict, keys=CONFIG_KEYS) -> list:
    """Keys whose stored and expected values differ (missing keys count as differences)."""
    diffs = []
    for k in keys:
        # Earlier validated runs used CPU and serial per-sample gradients.
        default = {"training_backend": "cpu", "grad_chunk_size": 1}.get(k, "<missing>")
        a, b = stored.get(k, default) if stored else "<missing>", expected.get(k, default)
        if isinstance(a, list) and isinstance(b, list):
            same = len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
        else:
            same = _close(a, b)
        if not same:
            diffs.append(f"{k}: stored={a!r} requested={b!r}")
    return diffs


def _close(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-15)
    return a == b


def sanitize(o):
    """Recursively convert numpy scalars/arrays for JSON: NaN (undefined) -> None, +-inf -> the
    strings "inf"/"-inf" (parsed back by the aggregators), so that infinite and undefined
    values stay distinguishable in the stored results."""
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, np.ndarray):
        return sanitize(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        if math.isnan(v):
            return None
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return v
    return o


def json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        v = float(o)
        if math.isnan(v):
            return None
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return v
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    raise TypeError(type(o))


def add_args(ap):
    ap.add_argument("--task", default="adding", choices=["adding", "recall", "sinmix", "tailsum", "short"],
                    help="short is a compatibility alias for tailsum (sum of the final six inputs)")
    ap.add_argument("--model", default="multigate", choices=["leaky", "scalar", "multigate"])
    ap.add_argument("--regime", default="retention", choices=list(REGIMES),
                    help="setting: current = comparison; retention = retention-biased")
    ap.add_argument("--alpha", type=float, default=None, help="override the setting's alpha (leaky model)")
    ap.add_argument("--gate-bias", type=float, default=None, help="override the setting's fixed gate offset")
    ap.add_argument("--T", type=int, default=80)
    ap.add_argument("--Btrain", type=int, default=64)
    ap.add_argument("--Bprobe", type=int, default=64, help="probe sequences; first half fits, second half is held out")
    ap.add_argument("--Beval", type=int, default=4096, help="independent task-evaluation sequences, tailsum only")
    ap.add_argument("--eval-batch-size", type=int, default=256, help="forward batch size for tailsum task evaluation")
    ap.add_argument("--ni", type=int, default=4)
    ap.add_argument("--nh", type=int, default=64)
    ap.add_argument("--no", type=int, default=1)
    ap.add_argument("--mu", type=float, default=1e-2)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--checkpoints", type=str, default="0,50,200,400,600,800")
    ap.add_argument("--lags", type=str, default=DEFAULT_LAGS)
    ap.add_argument("--sources", type=str, default=DEFAULT_SOURCES)
    ap.add_argument("--deltas", type=str, default="-1,1", help="gate pre-activation shifts for the intervention")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--float32", action="store_true", help="train and probe in float32 (default: float64)")
    ap.add_argument("--no-save-states", action="store_true")
    ap.add_argument("--verbose", action="store_true")


def main():
    ap = argparse.ArgumentParser(description="S1 single-seed run")
    add_args(ap)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    args.verbose = True
    run(args)


if __name__ == "__main__":
    main()
