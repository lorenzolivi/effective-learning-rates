#!/usr/bin/env python3
"""CPU equivalence tests plus optional CUDA smoke tests; --require-cuda fails if absent."""

import argparse
import copy
import os
from pathlib import Path
import sys
import shlex
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

import experiment_runtime as runtime
import s1
import s2

if s1.HAVE_TORCH:
    import torch

CUDA_DEVICE = "cuda:0"
CUDA_REQUESTED = "--require-cuda" in sys.argv or os.environ.get("RUN_CUDA_TESTS") == "1"


def echo_job(cfg):
    return cfg["index"], cfg["device"], os.getpid()


@unittest.skipUnless(s1.HAVE_TORCH, "PyTorch is not installed")
class DeviceTests(unittest.TestCase):
    def test_automatic_device(self):
        with patch.object(runtime.platform, "system", return_value="Darwin"), \
                patch.object(torch.cuda, "is_available") as available:
            self.assertEqual(runtime.automatic_device(), "cpu")
            available.assert_not_called()
        with patch.object(runtime.platform, "system", return_value="Linux"), \
                patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(runtime.automatic_device(), "cuda")
        with patch.object(runtime.platform, "system", return_value="Linux"), \
                patch.object(torch.cuda, "is_available", return_value=False), \
                patch.object(runtime.shutil, "which", return_value=None):
            self.assertEqual(runtime.automatic_device(), "cpu")
        with patch.object(runtime.platform, "system", return_value="Linux"), \
                patch.object(torch.cuda, "is_available", return_value=False), \
                patch.object(runtime.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                self.assertRaisesRegex(RuntimeError, "silent CPU fallback"):
            runtime.automatic_device()

    def test_device_assignment_and_validation(self):
        with patch.object(runtime, "validate_device", side_effect=lambda d, f=False: torch.device(d)):
            self.assertEqual(runtime.execution_devices("cpu", None, 3), ["cpu"] * 3)
            self.assertEqual(runtime.execution_devices("cuda", [2, 0], 1), ["cuda:2", "cuda:0"])
            for dev, ids, workers in (("cuda", None, 2), ("cpu", [0], 1),
                                       ("cuda", [0, 0], 1), ("cuda", [-1], 1),
                                       ("cuda", [0, 1], 3), ("cpu", None, 0)):
                with self.subTest(dev=dev, ids=ids, workers=workers), self.assertRaises(ValueError):
                    runtime.execution_devices(dev, ids, workers)
        with patch.object(torch.cuda, "is_available", return_value=False), self.assertRaisesRegex(ValueError, "unavailable"):
            runtime.validate_device("cuda")
        with self.assertRaisesRegex(ValueError, "float64"):
            runtime.validate_device("mps")

    def test_spawned_scheduler(self):
        jobs = [{"index": i} for i in range(5)]
        out = list(runtime.run_jobs(echo_job, jobs, ["cpu", "cpu"]))
        self.assertEqual(sorted(r[0] for r in out), list(range(5)))
        self.assertEqual({r[1] for r in out}, {"cpu"})
        self.assertEqual(len({r[2] for r in out}), 2)
        self.assertNotIn(os.getpid(), {r[2] for r in out})

    def test_cache_backend_and_chunk_isolation(self):
        parser = argparse.ArgumentParser(); s2.add_args(parser)
        args = parser.parse_args([])
        cpu = s2.expected_config(args)
        legacy = {k: v for k, v in cpu.items() if k not in ("training_backend", "grad_chunk_size")}
        self.assertFalse(s1.config_mismatch(legacy, cpu, s2.CONFIG_KEYS))
        args.device = "cuda:3"
        gpu = s2.expected_config(args)
        self.assertTrue(any("training_backend" in d for d in s1.config_mismatch(cpu, gpu, s2.CONFIG_KEYS)))
        args.grad_chunk_size = 16
        self.assertTrue(any("grad_chunk_size" in d for d in s1.config_mismatch(gpu, s2.expected_config(args), s2.CONFIG_KEYS)))

    def test_launcher_cli_and_preflight_match(self):
        import s1_robust as r1
        import s2_robust as r2

        class Parsed(Exception):
            pass

        parse = argparse.ArgumentParser.parse_args
        for device, gpu_list in (("cpu", ""), ("cuda", "0"), ("cuda", "2 0")):
            env = {**os.environ, "DEVICE": device, "GPUS": gpu_list, "PYTHON": sys.executable,
                   "OUT_ROOT": "results/launcher_test", "GRAD_CHUNK_SIZE": "1" if device == "cpu" else "16",
                   "WORKERS": "2", "PSMNIST_WORKERS": "2", "NUM_SEEDS": "20"}
            output = subprocess.run(["bash", "run_final_experiments.sh", "all", "--dry-run"],
                                    env=env, check=True, capture_output=True, text=True).stdout
            configs = []
            for line in output.splitlines():
                words = shlex.split(line)
                for name, module in (("s1_robust.py", r1), ("s2_robust.py", r2)):
                    if name not in words:
                        continue
                    args = words[words.index(name) + 1:]

                    def capture(parser, *a, **kw):
                        ns = parse(parser, args)
                        configs.append((name, ns))
                        raise Parsed()

                    with patch.object(argparse.ArgumentParser, "parse_args", capture), self.assertRaises(Parsed):
                        module.main()
            self.assertEqual(len(configs), 6)
            for name, ns in configs:
                self.assertEqual(ns.device, device)
                self.assertFalse(ns.float32)
                if name == "s1_robust.py":
                    self.assertEqual(ns.tasks, ["adding", "sinmix", "tailsum"])
                    self.assertEqual(ns.Bprobe, 64)
                    self.assertEqual(ns.Beval, 4096)
                    self.assertEqual(ns.out, "results/launcher_test/s1")
                if device == "cuda":
                    selected = [int(g) for g in gpu_list.split()]
                    self.assertIn(ns.gpus, (selected[:1], selected))
                if name == "s2_robust.py":
                    self.assertEqual(ns.conditions, s2.ALL_CONDITIONS)
            ps = [ns for name, ns in configs if name == "s2_robust.py" and ns.tasks == ["psmnist"] and ns.grad_clip == 0]
            self.assertEqual(len(ps), 2)
            for ns in ps:
                ns.task = "psmnist"
            self.assertEqual(s2.expected_config(ps[0]), s2.expected_config(ps[1]))


class LauncherTests(unittest.TestCase):
    """Exercise the actual shell launcher without running experiments or using GPUs."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="launcher test ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / "results"
        stub = self.root / "python-stub"
        stub.write_text(f"#!{sys.executable}\n" + '''import os, sys
if sys.argv[1] == "-B":
    del sys.argv[1]
if sys.argv[1] == "-c":
    if "automatic_device" in sys.argv[2]:
        print(os.environ.get("STUB_DEVICE", "cpu"))
else:
    print("STUB executed " + sys.argv[2], flush=True)
    if sys.argv[2] == os.environ.get("STUB_FAIL"):
        sys.exit(17)
''')
        stub.chmod(0o755)
        overrides = ("PYTHON", "DEVICE", "GPUS", "WORKERS", "PSMNIST_WORKERS",
                     "NUM_SEEDS", "OUT_ROOT", "GRAD_CHUNK_SIZE", "FINAL_EXPERIMENTS_BACKGROUND")
        self.env = {k: v for k, v in os.environ.items() if k not in overrides}
        self.env.update(PYTHON=str(stub), OUT_ROOT=str(self.out))

    def launch(self, *args):
        return subprocess.run(["bash", str(Path(__file__).with_name("run_final_experiments.sh")), *args],
                              env=self.env, capture_output=True, text=True, timeout=30)

    def test_automatic_defaults_and_dry_run(self):
        for device in ("cpu", "cuda"):
            self.env["STUB_DEVICE"] = device
            result = self.launch("--detach", "--dry-run")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"{device} float64, 20 seeds", result.stdout)
            self.assertIn("Phase: all", result.stdout)
            self.assertIn("s2_psmnist_clipped", result.stdout)
            self.assertIn("gradient chunk=" + ("1" if device == "cpu" else "16"), result.stdout)
            self.assertIn("--workers 8" if device == "cpu" else "--gpus 0", result.stdout)
            if device == "cpu":
                self.assertIn("--workers 4", result.stdout)
            self.assertFalse(self.out.exists())
        del self.env["OUT_ROOT"]
        for device in ("cpu", "cuda"):
            self.env["STUB_DEVICE"] = device
            result = self.launch("--dry-run")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("output=results,", result.stdout)
            self.assertNotIn("results/dgx", result.stdout)
            for name in ("s1", "s2", "s2_psmnist", "s2_clipped", "s2_psmnist_clipped"):
                self.assertIn(f"--out results/{name} ", result.stdout)

    def test_foreground_logging_and_failure_status(self):
        result = self.launch("preflight")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.out / "run.exit").read_text().strip(), "0")
        self.assertTrue((self.out / "run.pid").read_text().strip().isdigit())
        self.assertFalse((self.out / ".run_final.lock").exists())
        self.assertIn("STUB executed s2_robust.py", (self.out / "run.log").read_text())
        self.assertIn("STUB executed test_regression.py", (self.out / "logs/regression.log").read_text())
        self.env["STUB_FAIL"] = "test_regression.py"
        result = self.launch()
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertEqual((self.out / "run.exit").read_text().strip(), "17")
        self.assertNotIn("STUB executed s1_robust.py", result.stdout)
        self.assertFalse((self.out / ".run_final.lock").exists())

    def test_detached_logging_and_completion(self):
        result = self.launch("robustness", "--detach")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Started PID", result.stdout)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            status = self.out / "run.exit"
            if status.exists() and status.read_text().strip() == "0" and not (self.out / ".run_final.lock").exists():
                break
            time.sleep(.05)
        else:
            self.fail("Detached stub did not complete")
        self.assertEqual((self.out / "run.pid").read_text().strip(), result.stdout.split()[2])
        self.assertIn("phase=robustness exit=0", (self.out / "run.log").read_text())
        self.assertIn("STUB executed s2_robust.py", (self.out / "logs/s2_psmnist_clipped.log").read_text())

    def test_invalid_options_and_output_lock(self):
        for args in (("oops",), ("main", "all")):
            self.assertEqual(self.launch(*args).returncode, 2)
        self.env.update(DEVICE="cuda", GPUS="0 0")
        self.assertEqual(self.launch("--dry-run").returncode, 2)
        self.env.update(DEVICE="cpu", GPUS="")
        (self.out / ".run_final.lock").mkdir(parents=True)
        result = self.launch("--detach")
        self.assertEqual(result.returncode, 1)
        self.assertIn("locked", result.stderr)
        self.assertFalse((self.out / "run.pid").exists())


@unittest.skipUnless(s1.HAVE_TORCH, "PyTorch is not installed")
class GradientChunkTests(unittest.TestCase):
    def setUp(self):
        self.old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(52)
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_default_dtype(self.old_dtype)

    def assert_tree_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.assert_tree_equal(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_tree_equal(x, y)
        else:
            self.assertEqual(a, b)

    def test_readout_only_matches_full_buffers(self):
        for arch in ("leaky", "plain", "scalar", "multigate"):
            model = s1.build_model(arch, 3, 8, 1, .2, -1.)
            u = torch.randn(4, 10, 3)
            y_full = model.forward_full(u)[-1]
            g_full = torch.autograd.grad(y_full.square().sum(), tuple(model.parameters()))
            y = model(u)
            grads = torch.autograd.grad(y.square().sum(), tuple(model.parameters()))
            torch.testing.assert_close(y, y_full, rtol=0, atol=0)
            for a, b in zip(grads, g_full):
                torch.testing.assert_close(a, b, rtol=1e-13, atol=1e-14)

    def test_training_matches_buffer_reference(self):
        for arch in ("leaky", "plain", "scalar", "multigate"):
            for optimizer in (torch.optim.SGD, torch.optim.Adam):
                model = s1.build_model(arch, 3, 8, 1, .2, -1.)
                reference = copy.deepcopy(model)
                opt = optimizer(model.parameters(), lr=.01, foreach=False)
                ref_opt = optimizer(reference.parameters(), lr=.01, foreach=False)
                for _ in range(4):
                    u, y = torch.randn(4, 12, 3), torch.randn(4, 1)
                    opt.zero_grad(); ((model(u) - y) ** 2).mean().backward(); opt.step()
                    ref_opt.zero_grad()
                    ((reference.forward_full(u)[-1] - y) ** 2).mean().backward(); ref_opt.step()
                self.assert_tree_equal(model.state_dict(), reference.state_dict())
                self.assert_tree_equal(opt.state_dict(), ref_opt.state_dict())

    def compare_probe(self, device="cpu", dtype=torch.float64 if s1.HAVE_TORCH else None):
        torch.set_default_dtype(dtype)
        for arch in ("plain", "scalar", "multigate"):
            for optimizer in (torch.optim.SGD, torch.optim.Adam):
                for clip in (0., .001):
                    with self.subTest(device=device, arch=arch, optimizer=optimizer.__name__, clip=clip):
                        model = s1.build_model(arch, 3, 8, 1, 1., 0.).to(device)
                        opt = optimizer(model.parameters(), lr=.01, foreach=False)
                        u, y = torch.randn(5, 9, 3).to(device), torch.randn(5, 1).to(device)
                        for _ in range(2):
                            opt.zero_grad(); ((model(u) - y) ** 2).mean().backward(); opt.step()
                        state, os_ = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())
                        serial = s2.per_sample_gradients_and_updates(model, opt, u, y, clip, 1)
                        chunked = s2.per_sample_gradients_and_updates(model, opt, u, y, clip, 3)
                        tol = 1e-11 if dtype == torch.float64 else 2e-5
                        for a, b in zip(serial[:3], chunked[:3]):
                            np.testing.assert_allclose(a, b, rtol=tol, atol=tol * .01)
                        self.assertEqual(serial[3]["frac_clipped"], chunked[3]["frac_clipped"])
                        self.assert_tree_equal(model.state_dict(), state)
                        self.assert_tree_equal(opt.state_dict(), os_)

    def test_chunked_gradients_updates_and_state_restoration(self):
        self.compare_probe()
        self.compare_probe(dtype=torch.float32)

    def test_probe_restores_state_after_exception(self):
        model = s1.build_model("scalar", 3, 8, 1, 1., 0.)
        opt = torch.optim.Adam(model.parameters(), lr=.01)
        before, opt_before = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())
        step = opt.step

        def failing_step():
            step()
            raise RuntimeError("injected failure")

        with patch.object(opt, "step", side_effect=failing_step), self.assertRaisesRegex(RuntimeError, "injected"):
            s2.per_sample_gradients_and_updates(model, opt, torch.randn(2, 4, 3), torch.randn(2, 1), grad_chunk_size=2)
        self.assert_tree_equal(model.state_dict(), before)
        self.assert_tree_equal(opt.state_dict(), opt_before)

    def test_mnist_vectorization_preserves_original_pixels(self):
        import torchvision
        from torchvision.transforms.functional import to_tensor

        class Dataset:
            data = (torch.arange(4 * 784) % 256).to(torch.uint8).reshape(4, 28, 28)
            targets = torch.tensor([0, 3, 6, 9])

            def __len__(self):
                return 4

        perm = torch.randperm(784, generator=torch.Generator().manual_seed(1234))
        with patch.object(s2, "_PSMNIST_CACHE", {}), patch.object(s2, "ensure_mnist_downloaded", return_value="unused"), \
                patch.object(torchvision.datasets, "MNIST", return_value=Dataset()):
            for dtype in (torch.float64, torch.float32, torch.float64):
                torch.set_default_dtype(dtype)
                u, y = s2.make_psmnist_batch(784, 5, 6, torch.Generator().manual_seed(71))
                indices = torch.randint(0, 4, (5,), generator=torch.Generator().manual_seed(71))
                expected = torch.stack([to_tensor(Dataset.data[i].numpy()).reshape(-1)[perm] for i in indices])
                torch.testing.assert_close(u[:, :, 0], expected, rtol=0, atol=0)
                self.assertEqual(torch.count_nonzero(u[:, :, 1:]).item(), 0)
                torch.testing.assert_close(y[:, 0], Dataset.targets[indices].float() / 9, rtol=0, atol=0)


@unittest.skipUnless(CUDA_REQUESTED and s1.HAVE_TORCH and torch.cuda.is_available(),
                     "CUDA tests require --require-cuda (or RUN_CUDA_TESTS=1) and a CUDA device")
class CudaTests(GradientChunkTests):
    def test_cuda_probe_equivalence(self):
        device = runtime.prepare_device(CUDA_DEVICE)
        self.compare_probe(device)

    def test_cuda_cpu_batches_and_end_to_end_runs(self):
        device = runtime.prepare_device(CUDA_DEVICE)
        for task in ("adding", "sinmix"):
            cpu = s1.make_batch(task, 12, 4, 4, "cpu", torch.Generator().manual_seed(123))
            gpu = s1.make_batch(task, 12, 4, 4, device, torch.Generator().manual_seed(123))
            for a, b in zip(cpu, gpu):
                torch.testing.assert_close(a, b.cpu(), rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = argparse.ArgumentParser(); s1.add_args(p1)
            a = p1.parse_args(["--T", "12", "--nh", "8", "--steps", "2", "--Bprobe", "4", "--Btrain", "4",
                               "--lags", "1,2,4", "--sources", "0,4", "--checkpoints", "0,2"])
            p2 = argparse.ArgumentParser(); s2.add_args(p2)
            b = p2.parse_args(["--T", "12", "--nh", "8", "--iters", "2", "--Bprobe", "3", "--B", "4", "--M", "5",
                               "--lags", "1,2,4", "--sources", "0,4", "--checkpoints", "0,2", "--grad-chunk-size", "3"])
            for mod, args in ((s1, a), (s2, b)):
                args.seed = 7
                args.out = str(Path(tmp) / mod.__name__ / "cpu")
                cpu = mod.run(args)
                args.device = str(device); args.out = str(Path(tmp) / mod.__name__ / "cuda")
                gpu = mod.run(args)
                self.assertEqual(gpu["config"]["training_backend"], "cuda")
                if mod is s1:
                    np.testing.assert_allclose(cpu["loss"], gpu["loss"], rtol=1e-8, atol=1e-10)
                    self.assertLess(max(gpu["bptt_check"].values()), 1e-8)
                else:
                    for cond in s2.ALL_CONDITIONS:
                        c, g = cpu["per_condition"][cond], gpu["per_condition"][cond]
                        np.testing.assert_allclose(c["loss"], g["loss"], rtol=1e-8, atol=1e-10)
                        self.assertLess(max(g["per_ckpt"]["2"]["bptt_check"].values()), 1e-8)
                        if cond.endswith("sgd"):
                            self.assertLess(g["per_ckpt"]["2"]["updates"]["sgd_consistency_rel"], 1e-8)
                for path in Path(args.out, "states").glob("*.pt"):
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    self.assertTrue(all(v.device.type == "cpu" for v in saved["model"].values()))


if __name__ == "__main__":
    if "--cuda-device" in sys.argv:
        i = sys.argv.index("--cuda-device")
        CUDA_DEVICE = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    if "--require-cuda" in sys.argv:
        sys.argv.remove("--require-cuda")
        if not s1.HAVE_TORCH or not torch.cuda.is_available():
            sys.exit("CUDA smoke tests requested, but CUDA is unavailable")
    unittest.main(verbosity=2)
