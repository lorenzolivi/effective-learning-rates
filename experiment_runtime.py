"""Device setup and spawned, one-process-per-GPU experiment scheduling."""

import os
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp
import platform
import shutil


def validate_seed_list(seeds):
    """Reject empty, repeated, or negative seeds before scheduling output writers."""
    seeds = list(seeds)
    if not seeds or any(not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("Seeds must be nonnegative integers and the seed list must not be empty")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct; duplicate seeds would write the same output file")
    return seeds


def automatic_device():
    """Prefer CUDA when usable, but keep macOS on CPU for float64 experiments."""
    if platform.system() == "Darwin":
        return "cpu"
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if shutil.which("nvidia-smi"):
        raise RuntimeError(
            "NVIDIA tooling is present but PyTorch cannot use CUDA. Check the active "
            "environment/GPU allocation, or explicitly set DEVICE=cpu; refusing a "
            "silent CPU fallback.")
    return "cpu"


def validate_device(device, float32=False):
    import torch
    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; install a CUDA-enabled PyTorch build or use --device cpu")
        index = dev.index if dev.index is not None else 0
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f"CUDA index {index} is outside the visible GPU list")
        dev = torch.device("cuda", index)
    elif dev.type == "mps":
        if not float32:
            raise ValueError("MPS does not support float64; use CPU/CUDA or explicitly select --float32")
        if not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable on this host")
    elif dev.type != "cpu":
        raise ValueError("Use cpu, cuda[:index], or mps (float32 only)")
    return dev


def prepare_device(device, float32=False):
    """Configure CUDA before its first matrix operation; do not enable AMP or TF32."""
    import torch
    dev = validate_device(device, float32)
    if dev.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    return dev


def runtime_metadata(device):
    import torch
    return {"device": str(device), "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "data_rng": "cpu", "analysis_backend": "numpy_cpu",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def execution_devices(device, gpus, workers, float32=False):
    """GPU IDs are local to CUDA_VISIBLE_DEVICES; each gets one exclusive worker."""
    if workers < 1:
        raise ValueError("--workers must be positive")
    if gpus is not None:
        if str(device) != "cuda":
            raise ValueError("--gpus requires --device cuda (without an index)")
        if not gpus or len(set(gpus)) != len(gpus) or any(i < 0 for i in gpus):
            raise ValueError("--gpus must contain distinct nonnegative visible GPU indices")
        if workers not in (1, len(gpus)):
            raise ValueError("With --gpus, omit --workers or set it to the number of GPUs")
        return [str(validate_device(f"cuda:{i}", float32)) for i in gpus]
    dev = validate_device(device, float32)
    if dev.type != "cpu" and workers != 1:
        raise ValueError("Use one worker for a single accelerator, or --device cuda --gpus 0 1 ...")
    return [str(dev)] * workers


def _execute(worker, cfg, device):
    return worker({**cfg, "device": device})


def run_jobs(worker, configs, devices):
    """Schedule the next run on the first free device; never fork a CUDA context.

    Each single-worker executor owns one device for its lifetime. Only one pending
    job per executor is submitted, so a failed job prevents further dispatch.
    """
    if not devices:
        raise ValueError("At least one execution device is required")
    if len(devices) == 1 and devices[0] == "cpu":
        for cfg in configs:
            yield _execute(worker, cfg, devices[0])
        return
    iterator = iter(configs)
    executors = []
    pending = {}
    try:
        for dev in devices:
            cfg = next(iterator, None)
            if cfg is None:
                break
            pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            executors.append(pool)
            pending[pool.submit(_execute, worker, cfg, dev)] = (pool, dev)
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            # Check the whole completed set before submitting more work.
            completed = [(future.result(), pending.pop(future)) for future in done]
            for result, (pool, dev) in completed:
                yield result
                cfg = next(iterator, None)
                if cfg is not None:
                    pending[pool.submit(_execute, worker, cfg, dev)] = (pool, dev)
    finally:
        for future in pending:
            future.cancel()
        for pool in executors:
            pool.shutdown(wait=True, cancel_futures=True)
