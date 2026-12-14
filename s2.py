#!/usr/bin/env python3
"""
S2: Joint anisotropy of transport and updates (single seed).

Six matched conditions on one task: {plain, scalar gate, multi-gate} x {SGD(mu), Adam(lr)}.
For a given seed, all conditions share (i) the initial candidate/readout weights W^r, W^i, W^o
(same torch seed; the gated models add gate weights), (ii) the mini-batch stream (the training
generator is re-seeded identically for every condition), (iii) the probe batch and the
gradient-probe set.  Checkpoint c is the state after exactly c updates (c = 0: initialization);
model and optimizer states are saved at every checkpoint.

At each checkpoint and condition we measure, on the fixed probe batch:
  * transport anisotropy vs lag: AI_r = s_1/s_r (r in {5,10,20}), CE_r, effective rank of the
    ordered transport M_{t,k}, of its diagonal part diag(M_{t,k}) and of the retention product
    Phi_{t,k}; off-diagonal fraction of M; the regime index eta; the diagonal coefficients
    mu*, mu gamma0, muhat (same sweep as S1, shared numpy core transport_probe.py);
  * update anisotropy from per-sample gradients on the gradient-probe set (M_gc sequences):
    spectra of the matrix of per-sample gradients G (raw and direction-normalized rows;
    centered = covariance and uncentered = second moment), for all parameters and for the
    common W^r block;
  * conditional one-step update anisotropy: for every gradient-probe sample, one optimizer
    step from a clone of the current model+optimizer state, giving the realized parameter
    change Delta theta_m; spectra as above.  The training clipping policy (if any) is applied
    to the per-sample gradient before the step.  For SGD Delta theta = -mu g exactly
    (consistency check reported, using the clipped gradient when enabled); Adam combines
    the sample gradient with the checkpoint's first- and second-moment state.
    The fractions of zero and near-resolution
    update entries are reported (runs are float64 by
    default; --float32 reproduces the single-precision protocol);
  * an autograd cross-check of the BPTT gradient decomposition (numpy ordered products vs
    torch.autograd) on two probe sequences;
  * training loss and pre-clip gradient norm at every iteration; probe loss per checkpoint.

Tasks: adding, delaysum, movingavg, ar2, psmnist (T=784, torchvision), narma10/narma20 (kept
for reference, not part of the reported runs).

Figures are produced by s2_robust.py (one panel per file, 400 dpi); this script writes JSON.
Use --device cuda[:index] for CUDA training and --grad-chunk-size 16 for independent
batched gradient evaluation; NumPy transport/spectral diagnostics remain on CPU.

Usage:
  python s2.py --task adding --seed 1 --out results/s2/tmp
  python s2.py --task adding --conditions plain_adam scalar_sgd --seed 1 --out results/s2/tmp
  python s2.py --task psmnist --T 784 --lags 1,2,4,8,16,32,64,128,256,512 --Bprobe 16 \
      --seed 1 --out results/s2/psmnist
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transport_probe as tp
from experiment_runtime import prepare_device, runtime_metadata
from s1 import HAVE_TORCH, to_numpy, sanitize, json_default, parse_int_list, blocks_from_model_buffers

if HAVE_TORCH:
    import torch
    import torch.nn.functional as F
    from s1 import build_model, set_seed

ARCHS = ("plain", "scalar", "multigate")
OPTS = ("sgd", "adam")
ALL_CONDITIONS = [f"{a}_{o}" for a in ARCHS for o in OPTS]
DEFAULT_LAGS = "1,2,4,8,12,16,24,32,40"
RS = (5, 10, 20)


# ------------------------------- Data tasks -------------------------------- #
# All generators draw on the CPU from an explicit torch.Generator and move the batch to `device`.

def make_adding_batch(T, B, ni_total, gen):
    ni_base = ni_total - 1
    x = torch.rand((B, T, ni_base), generator=gen)
    m = torch.zeros((B, T, 1))
    idx1 = torch.randint(0, T // 2, (B,), generator=gen)
    idx2 = torch.randint(T // 2, T, (B,), generator=gen)
    m[torch.arange(B), idx1, 0] = 1.0
    m[torch.arange(B), idx2, 0] = 1.0
    u = torch.cat([x, m], dim=-1)
    y = (x[..., 0:1] * m).sum(dim=1)
    return u, y


def make_narma_batch(T, B, ni_total, gen, order=10):
    """NARMA-10: y_{t+1} = 0.3 y_t + 0.05 y_t sum_{i<10} y_{t-i} + 1.5 u_{t-9} u_t + 0.1 (target y_T);
    NARMA-20 variant: 0.1 y_t + 0.04 y_t sum_{i<20} y_{t-i} + 1.5 u_{t-19} u_t + 0.2.  Reference only."""
    u1 = 0.5 * torch.rand((B, T), generator=gen)
    u = torch.zeros((B, T, ni_total)); u[:, :, 0] = u1
    y = torch.zeros(B, T + 1)
    a, b, c = (0.3, 0.05, 0.1) if order == 10 else (0.1, 0.04, 0.2)
    for t in range(T):
        lo = max(0, t - order + 1)
        s = y[:, lo:t + 1].sum(dim=1)
        u_lag = u1[:, t - order + 1] if t - order + 1 >= 0 else torch.zeros_like(u1[:, t])
        y[:, t + 1] = a * y[:, t] + b * y[:, t] * s + 1.5 * u_lag * u1[:, t] + c
    return u, y[:, -1].unsqueeze(1)


def make_movingavg_batch(T, B, ni_total, gen, W=8):
    u = torch.rand((B, T, ni_total), generator=gen); u[:, :, 1:] = 0.0
    W = min(W, T)
    return u, u[:, T - W:T, 0].mean(dim=1, keepdim=True)


def make_delaysum_batch(T, B, ni_total, gen, delays=(4, 12, 24, 36)):
    u = torch.rand((B, T, ni_total), generator=gen); u[:, :, 1:] = 0.0
    d = np.asarray(delays, dtype=int); w = np.ones(len(d)) / len(d)
    idxs = np.clip(T - 1 - d, 0, T - 1)
    y = torch.zeros(B, 1)
    for wi, idx in zip(w, idxs):
        y = y + float(wi) * u[:, int(idx), 0:1]
    return u, y


def make_ar2_batch(T, B, ni_total, gen, a1=1.6, a2=-0.7, noise_std=0.05):
    """Latent AR(2) target x_T with independent uniform distractors: a negative control,
    not a system-identification task, because the inputs do not expose the process."""
    u = torch.rand((B, T, ni_total), generator=gen)
    x = torch.zeros(B, T + 1)
    eps = noise_std * torch.randn((B, T + 1), generator=gen)
    x[:, 0] = eps[:, 0]; x[:, 1] = a1 * x[:, 0] + eps[:, 1]
    for t in range(1, T):
        x[:, t + 1] = a1 * x[:, t] + a2 * x[:, t - 1] + eps[:, t + 1]
    return u, x[:, -1].unsqueeze(1)


_PSMNIST_CACHE = {}


def ensure_mnist_downloaded():
    """Download once in the parent process before starting concurrent workers."""
    import torchvision
    root = os.path.expanduser(os.environ.get("MNIST_ROOT", "~/.cache/mnist"))
    torchvision.datasets.MNIST(root=root, train=True, download=True)
    return root


def make_psmnist_batch(T, B, ni_total, gen):
    """Permuted sequential MNIST as a regression surrogate (label/9 under MSE), pixel sequence on
    channel 0, remaining channels zero; fixed seed-independent permutation (seed 1234)."""
    if int(T) != 784:
        raise ValueError(f"psMNIST requires T=784, got T={T}")
    if "images" not in _PSMNIST_CACHE:
        import torchvision
        root = ensure_mnist_downloaded()
        ds = torchvision.datasets.MNIST(root=root, train=True, download=False)
        N = len(ds)
        # Cache bytes; normalize each sampled batch in the run's dtype, as ToTensor did.
        images = ds.data.reshape(N, 784)
        perm = torch.randperm(784, generator=torch.Generator().manual_seed(1234))
        _PSMNIST_CACHE["images"] = images[:, perm].contiguous(); _PSMNIST_CACHE["labels"] = ds.targets
        print(f"[psmnist] loaded MNIST (N={N}) with the fixed pixel permutation", flush=True)
    images, labels = _PSMNIST_CACHE["images"], _PSMNIST_CACHE["labels"]
    idx = torch.randint(0, images.shape[0], (B,), generator=gen)
    u = torch.zeros(B, 784, ni_total)
    u[:, :, 0] = images[idx].to(torch.get_default_dtype()).div_(255.0)
    y = (labels[idx].float() / 9.0).unsqueeze(1)
    return u, y


def make_batch(task, T, B, ni, device, gen):
    with torch.no_grad():
        if task == "adding":
            u, y = make_adding_batch(T, B, ni, gen)
        elif task == "narma10":
            u, y = make_narma_batch(T, B, ni, gen, order=10)
        elif task == "narma20":
            u, y = make_narma_batch(T, B, ni, gen, order=20)
        elif task == "movingavg":
            u, y = make_movingavg_batch(T, B, ni, gen, W=8)
        elif task == "delaysum":
            u, y = make_delaysum_batch(T, B, ni, gen, delays=(4, 12, 24, 36))
        elif task == "ar2":
            u, y = make_ar2_batch(T, B, ni, gen)
        elif task == "psmnist":
            u, y = make_psmnist_batch(T, B, ni, gen)
        else:
            raise ValueError(task)
        dt = torch.get_default_dtype()
        return u.to(device=device, dtype=dt), y.to(device=device, dtype=dt)


# ------------------------------ Numpy analysis ----------------------------- #

def transport_summary(kind, buf, Wr, alpha, Wrg, sources, lags, mu, rs=RS):
    """Lag-resolved transport spectra and coefficients from forward buffers (torch-free)."""
    blocks = blocks_from_model_buffers(kind, buf, Wr, alpha, Wrg)
    T = buf["As"].shape[1]
    lags_v = [int(h) for h in lags if h <= T]
    records = tp.sweep_sources(blocks, sources, lags_v, mu=mu, spectra=True, rs=rs)
    by_lag = tp.summarize_by_lag(records, lags_v)
    out = {"lags": lags_v, "by_lag": by_lag, "gate_stats": tp.gate_statistics(blocks["gate"]),
           "horizons": {"eta_lt_1": tp.horizon(by_lag, "eta", 1.0),
                        "rel1_le_0.1": tp.horizon(by_lag, "rel1_vs_retention", 0.1),
                        "rel0_le_0.1": tp.horizon(by_lag, "rel0_vs_retention", 0.1)}}
    return out, records, blocks


def matrix_spectra(G, rs=RS):
    """Spectral metrics of a sample matrix G (M x P) in four conventions:
    raw / direction-normalized rows  x  uncentered (second moment) / centered (covariance)."""
    G = np.asarray(G, dtype=np.float64)
    norms, Gn = tp.vector_norms_and_directions(G)
    # A common rescaling preserves spectra and prevents overflow during column centering.
    scale = float(np.max(np.abs(G))) if G.size else 0.0
    raw = G / scale if 0 < scale < np.inf else G
    out = {}
    for pre, A in (("raw", raw), ("normalized", Gn)):
        out[f"{pre}_second_moment"] = tp.spectrum_metrics(A, rs)
        with np.errstate(invalid="ignore", over="ignore"):
            centered = A - A.mean(axis=0, keepdims=True) if A.shape[0] else A
        out[f"{pre}_covariance"] = tp.spectrum_metrics(centered, rs)
    out["row_norm"] = tp.distribution_summary(norms)
    out["shape"] = [int(G.shape[0]), int(G.shape[1])]
    return out


def update_spectra(G_all, G_wr, D_all, D_wr, mu_sgd=None, G_clipped=None):
    """Spectra of per-sample gradients and per-sample one-step updates (all params and W^r block).

    G_all holds the raw per-sample gradients; D_all the realized one-step parameter changes
    (which include the training clipping policy when active).  For SGD, D = -mu * G_clipped
    exactly, which is verified (`sgd_consistency_rel`); for Adam the cosine between D and G
    quantifies how far the preconditioned update departs from the gradient direction.
    """
    out = {"grad_all": matrix_spectra(G_all), "grad_wr": matrix_spectra(G_wr),
           "update_all": matrix_spectra(D_all), "update_wr": matrix_spectra(D_wr)}
    with np.errstate(divide="ignore", invalid="ignore"):
        G = np.asarray(G_all, dtype=np.float64); D = np.asarray(D_all, dtype=np.float64)
        Gc = G if G_clipped is None else np.asarray(G_clipped)
        _, gu = tp.vector_norms_and_directions(G.reshape(-1))
        _, du = tp.vector_norms_and_directions(D.reshape(-1))
        valid = np.all(np.isfinite(gu)) and np.all(np.isfinite(du)) and np.any(gu) and np.any(du)
        out["cosine_update_grad"] = float(np.clip(np.dot(gu, du), -1.0, 1.0)) if valid else None
        if mu_sgd is not None:
            expected = -mu_sgd * Gc
            scale = float(np.max(np.abs(expected)))
            if np.any(~np.isfinite(D)) or not np.isfinite(scale):
                err = np.nan
            elif scale == 0:
                err = 0.0 if np.all(D == 0) else np.inf
            else:
                with np.errstate(over="ignore"):
                    err = float(np.max(np.abs(D / scale - expected / scale)))
            out["sgd_consistency_rel"] = err
    return out


# ------------------------------ Torch probing ------------------------------ #

def forward_buffers_numpy(model, U):
    with torch.no_grad():
        X, As, Phis, G, AG, y_hat = model.forward_full(U)
    return {"X": to_numpy(X), "As": to_numpy(As), "G": to_numpy(G), "AG": to_numpy(AG), "U": to_numpy(U), "y_hat": to_numpy(y_hat)}


def model_weights_numpy(model):
    Wr = to_numpy(model.Wr.weight)
    Wrg = None if model.kind == "leaky" else to_numpy(model.Wrg.weight)
    return Wr, Wrg


def flat_params(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def flat_grads(model):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().reshape(-1) for p in model.parameters()])


def wr_slice(model):
    """Index range of W^r inside the flattened parameter vector."""
    off = 0
    for n, p in model.named_parameters():
        if n == "Wr.weight":
            return slice(off, off + p.numel())
        off += p.numel()
    raise KeyError("Wr.weight")


def per_sample_gradients_and_updates(model, opt, U, Y, grad_clip=0.0, grad_chunk_size=1):
    """Per-sample gradients g_m and one-step parameter changes Delta theta_m (from a clone of the
    current model + optimizer state) for every sequence in (U, Y); loss (y_hat - y)^2 per sample.

    The training clipping policy is reproduced: if grad_clip > 0 the per-sample gradient is
    clipped to that global norm before the optimizer step (as it would be if the sample were
    the whole mini-batch).  Returns (G_raw, G_clipped, D, info) with info = {'frac_clipped',
    'frac_update_entries_near_resolution', 'frac_update_entries_zero'}. Near-resolution
    means |D| <= eps * |theta|, a relative-precision proxy, not an exact ULP threshold.
    It includes true zero updates and representable small changes; it is not a measure
    of updates lost to rounding. Zero changes are also counted separately.

    With grad_chunk_size > 1, torch.func.vmap computes independent sample gradients
    in bounded chunks. Optimizer steps remain separate and start from the same
    checkpoint state. Chunking does not average gradients or change the probe loss.
    """
    if grad_chunk_size < 1:
        raise ValueError("grad_chunk_size must be positive")
    model_state = copy.deepcopy(model.state_dict()); opt_state = copy.deepcopy(opt.state_dict())
    theta0 = flat_params(model).clone()
    do_clip = grad_clip is not None and grad_clip > 0 and math.isfinite(grad_clip)
    G, Gc, D = [], [], []
    clipped = []
    if grad_chunk_size > 1:
        from torch.func import functional_call, grad, vmap
        params = {n: p.detach().clone() for n, p in model.named_parameters()}
        buffers = {n: b.detach().clone() for n, b in model.named_buffers()}

        def sample_loss(parameters, fixed_buffers, u, y):
            pred = functional_call(model, (parameters, fixed_buffers), (u.unsqueeze(0),))
            return ((pred - y.unsqueeze(0)) ** 2).sum()

        batch_grad = vmap(grad(sample_loss), in_dims=(None, None, 0, 0), randomness="error")
    try:
        for start in range(0, U.shape[0], grad_chunk_size):
            end = min(start + grad_chunk_size, U.shape[0])
            if grad_chunk_size > 1:
                grads = batch_grad(params, buffers, U[start:end], Y[start:end])
            for m in range(start, end):
                model.zero_grad(set_to_none=True)
                if grad_chunk_size == 1:
                    with torch.enable_grad():
                        # Keep the original serial reference path for comparison.
                        y_hat = model.forward_full(U[m:m + 1])[-1]
                        loss = ((y_hat - Y[m:m + 1]) ** 2).sum()
                        loss.backward()
                else:
                    for name, p in model.named_parameters():
                        p.grad = grads[name][m - start].detach().clone()
                G.append(flat_grads(model).clone())
                if do_clip:
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    clipped.append(gn > grad_clip)
                Gc.append(flat_grads(model).clone())
                opt.step()                              # one step from the checkpoint state
                D.append(flat_params(model) - theta0)
                model.load_state_dict(model_state)
                opt.load_state_dict(copy.deepcopy(opt_state))
    finally:
        # Probing must not leave a partially stepped model behind, even on failure.
        model.load_state_dict(model_state)
        opt.load_state_dict(opt_state)
        model.zero_grad(set_to_none=True)
    Dm = torch.stack(D)
    threshold = torch.finfo(theta0.dtype).eps * theta0.abs()
    near_resolution = float((Dm.abs() <= threshold[None, :]).to(torch.float64).mean().item())
    zero = float((Dm == 0).to(torch.float64).mean().item())
    info = {"clip_applied": bool(do_clip), "grad_clip": float(grad_clip) if do_clip else 0.0,
            "frac_clipped": float(torch.stack(clipped).double().mean().item()) if clipped else 0.0,
            "grad_chunk_size": int(grad_chunk_size),
            "frac_update_entries_near_resolution": near_resolution, "frac_update_entries_zero": zero,
            "dtype": str(theta0.dtype).replace("torch.", "")}
    return (torch.stack(G).cpu().numpy().astype(np.float64), torch.stack(Gc).cpu().numpy().astype(np.float64),
            Dm.cpu().numpy().astype(np.float64), info)


def bptt_autograd_check(model, U_probe, Y_probe, seqs=(0, 1)):
    errs = {}
    Wr, Wrg = model_weights_numpy(model)
    for s in seqs:
        if s >= U_probe.shape[0]:
            continue
        model.zero_grad(set_to_none=True)
        u = U_probe[s:s + 1]; y = Y_probe[s:s + 1]
        with torch.enable_grad():
            X, As, Phis, G, AG, y_hat = model.forward_full(u)
            loss = ((y_hat - y) ** 2).sum(); loss.backward()
        grads = {n: to_numpy(p.grad) for n, p in model.named_parameters()}
        buf = {"X": to_numpy(X), "As": to_numpy(As), "G": to_numpy(G), "AG": to_numpy(AG), "U": to_numpy(u)}
        blocks = blocks_from_model_buffers(model.kind, buf, Wr, model.alpha, Wrg)
        e_T = (2.0 * to_numpy(y_hat - y)[0]) @ to_numpy(model.Wo.weight)
        g = tp.bptt_gradients(model.kind, {"J": blocks["J"][0], "gate": blocks["gate"][0]}, buf["X"][0], buf["U"][0],
                              buf["As"][0], None if buf["AG"] is None else buf["AG"][0], e_T)
        pairs = [("Wr.weight", "Wr"), ("Wi.weight", "Wi")] + ([] if model.kind == "leaky" else [("Wrg.weight", "Wrg"), ("Wig.weight", "Wig")])
        for pn, gn in pairs:
            ref = grads[pn]
            e = float(np.abs(ref - g[gn]).max() / max(1e-300, np.abs(ref).max()))
            errs[gn] = max(errs.get(gn, 0.0), e)
    model.zero_grad(set_to_none=True)
    return errs


def probe_condition(model, opt, arch, U_probe, Y_probe, U_gc, Y_gc, sources, lags, mu_sgd, grad_clip=0.0, grad_chunk_size=1):
    buf = forward_buffers_numpy(model, U_probe)
    Wr, Wrg = model_weights_numpy(model)
    kind = "leaky" if arch == "plain" else arch
    # mu = 1: the transport coefficients are reported as [M]_ii, [Phi]_ii, ... (optimizer-independent)
    tsum, _, _ = transport_summary(kind, buf, Wr, model.alpha, Wrg, sources, lags, 1.0)
    tsum["probe_loss"] = float(np.mean((buf["y_hat"] - to_numpy(Y_probe)) ** 2))
    G, Gc, D, info = per_sample_gradients_and_updates(model, opt, U_gc, Y_gc, grad_clip, grad_chunk_size)
    sl = wr_slice(model)
    tsum["updates"] = update_spectra(G, G[:, sl], D, D[:, sl], mu_sgd=mu_sgd, G_clipped=Gc)
    tsum["updates"].update(info)
    tsum["bptt_check"] = bptt_autograd_check(model, U_probe, Y_probe)
    return tsum


# --------------------------------- Run ------------------------------------ #

def default_sources(T, lags, n=5):
    hmax = max(h for h in lags if h <= T)
    return sorted(set(int(round(v)) for v in np.linspace(0, T - hmax, n)))


CONFIG_KEYS = ("task", "conditions", "T", "B", "Bprobe", "M", "ni", "nh", "no", "iters", "checkpoints", "lags", "sources",
               "lr_sgd", "lr_adam", "grad_clip", "gate_bias", "dtype", "analysis_version", "training_backend", "grad_chunk_size")


def expected_config(args) -> dict:
    """Configuration metadata of a run with `args` (stored in the JSON; checked before reuse)."""
    conditions = list(args.conditions) if args.conditions else list(ALL_CONDITIONS)
    if len(set(conditions)) != len(conditions):
        raise ValueError("Conditions must be distinct")
    for c in conditions:
        if c not in ALL_CONDITIONS:
            raise ValueError(f"unknown condition {c}; choose from {ALL_CONDITIONS}")
    ckpts = sorted(set(c for c in parse_int_list(args.checkpoints) if 0 <= c <= args.iters) | {args.iters})
    lags = [h for h in parse_int_list(args.lags) if 0 < h <= args.T]
    sources = parse_int_list(args.sources) if args.sources else default_sources(args.T, lags, args.n_sources)
    sources = [k for k in sources if k < args.T]
    do_clip = args.grad_clip is not None and args.grad_clip > 0 and math.isfinite(args.grad_clip)
    chunk = int(getattr(args, "grad_chunk_size", 1))
    if chunk < 1:
        raise ValueError("--grad-chunk-size must be positive")
    return {"task": args.task, "conditions": conditions, "T": int(args.T), "B": int(args.B), "Bprobe": int(args.Bprobe),
            "M": int(args.M), "ni": int(args.ni), "nh": int(args.nh), "no": int(args.no), "iters": int(args.iters),
            "checkpoints": [int(c) for c in ckpts], "lags": [int(h) for h in lags], "sources": [int(k) for k in sources],
            "lr_sgd": float(args.lr_sgd), "lr_adam": float(args.lr_adam), "grad_clip": float(args.grad_clip) if do_clip else 0.0,
            "gate_bias": float(args.gate_bias), "dtype": "float32" if getattr(args, "float32", False) else "float64",
            "analysis_version": tp.ANALYSIS_VERSION, "training_backend": str(args.device).split(":")[0],
            "grad_chunk_size": chunk}


def run(args) -> dict:
    torch.set_default_dtype(torch.float32 if getattr(args, "float32", False) else torch.float64)
    device = prepare_device(args.device, getattr(args, "float32", False))
    config = expected_config(args)
    conditions, ckpts, lags, sources = config["conditions"], config["checkpoints"], config["lags"], config["sources"]
    do_clip = config["grad_clip"] > 0

    # shared probe batch and gradient-probe set (identical across conditions)
    U_probe, Y_probe = make_batch(args.task, args.T, args.Bprobe, args.ni, device, torch.Generator().manual_seed(args.seed + 999))
    U_gc, Y_gc = make_batch(args.task, args.T, args.M, args.ni, device, torch.Generator().manual_seed(args.seed + 555))

    tag = f"{args.task}_seed{args.seed}"
    os.makedirs(args.out, exist_ok=True)
    state_dir = os.path.join(args.out, "states")
    if not args.no_save_states:
        os.makedirs(state_dir, exist_ok=True)
    result = {"task": args.task, "seed": args.seed, "T": args.T, "nh": args.nh, "ni": args.ni, "B": args.B,
              "Bprobe": args.Bprobe, "M": args.M, "iters": args.iters, "checkpoints": ckpts, "lags": lags, "sources": sources,
              "lr_sgd": args.lr_sgd, "lr_adam": args.lr_adam, "grad_clip": config["grad_clip"],
              "gate_bias": args.gate_bias, "dtype": config["dtype"], "config": config, "runtime": runtime_metadata(device),
              "conditions": conditions, "per_condition": {}}

    t0 = time.time()
    for cond in conditions:
        arch, optname = cond.split("_")
        set_seed(args.seed)                                        # same init per architecture
        model = build_model(arch, args.ni, args.nh, args.no, alpha=1.0, gate_bias=args.gate_bias).to(device)
        if optname == "sgd":
            opt = torch.optim.SGD(model.parameters(), lr=args.lr_sgd, foreach=False); mu_sgd = args.lr_sgd
        else:
            opt = torch.optim.Adam(model.parameters(), lr=args.lr_adam, foreach=False); mu_sgd = None
        gen_train = torch.Generator().manual_seed(args.seed + 123)   # same batch stream per condition
        cres = {"arch": arch, "opt": optname, "loss": [], "grad_norm_preclip": [], "per_ckpt": {}}
        for it in range(args.iters + 1):
            if it in ckpts:                                        # probe BEFORE the update
                tc = time.time()
                cres["per_ckpt"][str(it)] = probe_condition(model, opt, arch, U_probe, Y_probe, U_gc, Y_gc, sources, lags, mu_sgd,
                                                            config["grad_clip"], config["grad_chunk_size"])
                if not args.no_save_states:
                    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "iter": it, "arch": arch,
                                "opt": optname, "task": args.task, "seed": args.seed},
                               os.path.join(state_dir, f"s2_{tag}_{cond}_iter{it}.pt"))
                if args.verbose:
                    p = cres["per_ckpt"][str(it)]
                    ua = p["updates"]["update_all"]["raw_covariance"]; ga = p["updates"]["grad_all"]["raw_covariance"]
                    print(f"[{tag}] {cond:15s} iter {it:5d}: probe loss {p['probe_loss']:.4f}; gate median {p['gate_stats']['median']:.3f}; "
                          f"AI10 grad {ga['AI10']:.3g} / update {ua['AI10']:.3g}; CE10 update {ua['CE10']:.3f}; "
                          f"bptt {max(p['bptt_check'].values()):.1e}; ({time.time() - tc:.0f}s)", flush=True)
            if it == args.iters:
                break
            U_tr, Y_tr = make_batch(args.task, args.T, args.B, args.ni, device, gen_train)
            y_hat = model(U_tr)
            loss = F.mse_loss(y_hat, Y_tr)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=(config["grad_clip"] if do_clip else float("inf"))).item())
            opt.step()
            cres["loss"].append(float(loss.item())); cres["grad_norm_preclip"].append(gn)
        result["per_condition"][cond] = cres
    result["runtime_sec"] = time.time() - t0
    with open(os.path.join(args.out, f"s2_{tag}.json"), "w") as f:
        json.dump(sanitize(result), f, indent=1, default=json_default)
    if args.verbose:
        print(f"[{tag}] done in {result['runtime_sec']:.0f}s", flush=True)
    return result


def add_args(ap):
    ap.add_argument("--task", default="adding", choices=["adding", "delaysum", "movingavg", "ar2", "psmnist", "narma10", "narma20"])
    ap.add_argument("--conditions", type=str, nargs="+", default=None, help=f"subset of {ALL_CONDITIONS} (default: all)")
    ap.add_argument("--T", type=int, default=120)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--Bprobe", type=int, default=32, help="probe sequences for the transport sweep")
    ap.add_argument("--M", type=int, default=256, help="gradient-probe sequences (rows of G)")
    ap.add_argument("--ni", type=int, default=6)
    ap.add_argument("--nh", type=int, default=64)
    ap.add_argument("--no", type=int, default=1)
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--checkpoints", type=str, default="0,400,800,1200")
    ap.add_argument("--lags", type=str, default=DEFAULT_LAGS)
    ap.add_argument("--sources", type=str, default=None, help="source steps k (default: n_sources equispaced in [0, T-max lag])")
    ap.add_argument("--n-sources", type=int, default=5)
    ap.add_argument("--lr_sgd", "--lr-sgd", dest="lr_sgd", type=float, default=1e-2)
    ap.add_argument("--lr_adam", "--lr-adam", dest="lr_adam", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=0.0, help="global grad-norm clip before each update (0 = none)")
    ap.add_argument("--gate-bias", type=float, default=0.0, help="fixed offset added to the gate pre-activation")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--grad-chunk-size", type=int, default=1,
                    help="independent per-sample gradients per vmap chunk (1 = serial; try 16 on CUDA)")
    ap.add_argument("--float32", action="store_true", help="train and probe in float32 (default: float64)")
    ap.add_argument("--no-save-states", action="store_true")
    ap.add_argument("--verbose", action="store_true")


def main():
    ap = argparse.ArgumentParser(description="S2 single-seed run")
    add_args(ap)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    args.verbose = True
    run(args)


if __name__ == "__main__":
    main()
