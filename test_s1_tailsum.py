"""Tail-sum definitions, independent evaluation, and training invariance."""

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import s1
import transport_probe as tp


class TailSumTests(unittest.TestCase):
    def setUp(self):
        self.old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_default_dtype(self.old_dtype)

    def args(self, out, task="tailsum"):
        ap = argparse.ArgumentParser()
        s1.add_args(ap)
        args = ap.parse_args(["--task", task, "--T", "8", "--nh", "4",
                             "--Btrain", "4", "--Bprobe", "4", "--Beval", "16",
                             "--eval-batch-size", "5", "--steps", "2",
                             "--checkpoints", "0,2", "--sources", "0,2", "--lags", "1,2,4"])
        args.seed, args.out = 7, out
        return args

    def test_default_protocol_includes_all_three_tasks(self):
        import s1_robust

        with patch("sys.argv", ["s1_robust.py"]), \
                patch.object(s1_robust, "run_jobs", return_value=[]) as jobs, \
                patch.object(s1_robust.os, "makedirs"), \
                patch.object(s1_robust, "load_results", return_value={}), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            # Scheduling is mocked; the wrapper must reject the absent outputs.
            with self.assertRaises(SystemExit) as error:
                s1_robust.main()
            self.assertEqual(error.exception.code, 2)
        configs = jobs.call_args.args[1]
        self.assertEqual(len(configs), 360)
        self.assertEqual({c["task"] for c in configs}, {"adding", "sinmix", "tailsum"})
        for config in configs:
            self.assertEqual(config["Bprobe"], 64)
            self.assertEqual(config["Beval"], 4096)
            self.assertEqual(config["out"], "results/s1")

    def test_combined_runner_uses_the_shared_s1_directory(self):
        import run_all_robust

        with patch("sys.argv", ["run_all_robust.py", "--skip-s2", "--skip-matrixprodexp"]), \
                patch.object(run_all_robust, "run_cmd", return_value=0) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            run_all_robust.main()
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--tasks") + 1:cmd.index("--models")],
                         ["adding", "sinmix", "tailsum"])
        self.assertEqual(cmd[cmd.index("--out") + 1], "results/s1")

    def test_target_and_alias(self):
        batches = [s1.make_batch(task, 8, 32, 4, "cpu", torch.Generator().manual_seed(12))
                   for task in ("tailsum", "short")]
        u, y = batches[0]
        torch.testing.assert_close(y, u[:, -6:, :1].sum(1))
        self.assertTrue(torch.all(u[:, :, -1] == 0))
        for a, b in zip(*batches):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            s1.make_batch("tailsum", 5, 2, 4, "cpu", torch.Generator())

    def test_paired_references_and_evaluation_rng(self):
        class LastInput(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.offset = torch.nn.Parameter(torch.tensor(2.5))

            def forward(self, u):
                return u[:, -1, :1] + self.offset

        model = LastInput()
        u, y = s1.make_batch("tailsum", 8, 1000, 4, "cpu", torch.Generator().manual_seed(10))
        state = torch.random.get_rng_state().clone()
        a = s1.evaluate_tailsum(model, u, y, batch_size=7)
        b = s1.evaluate_tailsum(model, u, y, batch_size=1000)
        self.assertEqual(a, b)
        torch.testing.assert_close(torch.random.get_rng_state(), state, rtol=0, atol=0)
        self.assertTrue(model.training)
        self.assertEqual(a["last_input_ratio"], 1)
        self.assertEqual(a["last_input_difference"], 0)
        self.assertAlmostEqual(a["constant_mse"], float(((y - 3) ** 2).mean()))
        self.assertEqual(a["population_constant_mse"], .5)
        self.assertEqual(a["population_last_input_mse"], 5 / 12)

    def test_final_time_windows(self):
        model = s1.build_model("multigate", 4, 4, 1, .1, -3)
        u, _ = s1.make_batch("tailsum", 8, 3, 4, "cpu", torch.Generator().manual_seed(2))
        buf = s1.forward_buffers_numpy(model, u)
        wr, wrg = s1.model_weights_numpy(model)
        blocks = s1.blocks_from_model_buffers(model.kind, buf, wr, model.alpha, wrg)
        d = s1.final_time_transport(blocks, .01)
        self.assertEqual(d["sources"], [7, 6, 5, 4, 3, 2])
        for h in d["lags"]:
            rec = tp.sweep_sources(blocks, [8 - h], [h], mu=.01)[0]
            prod = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
            for j in range(8 - h, 8):
                prod = blocks["J"][:, j] @ prod
            np.testing.assert_allclose(rec["mu_exact"], .01 * np.diagonal(prod, axis1=-2, axis2=-1))
            self.assertEqual(d["by_lag"][h]["n_windows"], 1)

    def test_config_alias_and_diagnostic_changes(self):
        a = self.args("unused")
        b = self.args("unused", "short")
        self.assertEqual(s1.expected_config(a), s1.expected_config(b))
        b.Beval += 1
        self.assertTrue(s1.config_mismatch(s1.expected_config(a), s1.expected_config(b)))
        a.task = "adding"
        old = s1.expected_config(a)
        self.assertNotIn("task_diagnostics", old)
        a.Beval += 100
        self.assertFalse(s1.config_mismatch(old, s1.expected_config(a)))

    def test_all_conditions_and_diagnostics_leave_training_unchanged(self):
        for model in ("leaky", "scalar", "multigate"):
            for regime in ("current", "retention"):
                with self.subTest(model=model, regime=regime), tempfile.TemporaryDirectory() as d:
                    a = self.args(d + "/full", "short")
                    a.model, a.regime = model, regime
                    full = s1.run(a)
                    a.out = d + "/control"
                    with patch.object(s1, "evaluate_tailsum", return_value={}), patch.object(s1, "final_time_transport", return_value={}):
                        control = s1.run(a)
                    self.assertEqual(full["task"], "tailsum")
                    self.assertEqual(full["loss"], control["loss"])
                    for c in ("0", "2"):
                        self.assertEqual(full["per_ckpt"][c]["probe_loss"], control["per_ckpt"][c]["probe_loss"])
                        self.assertEqual(full["per_ckpt"][c]["task_evaluation"]["n"], 16)
                    self.assertLess(max(full["bptt_check"].values()), 1e-10)
                    tag = f"s1_tailsum_{model}_{regime}_seed7_iter2.pt"
                    state = torch.load(d + "/full/states/" + tag, weights_only=True)
                    ctrl = torch.load(d + "/control/states/" + tag, weights_only=True)
                    self.assertEqual(state["iter"], 2)
                    for key in state["model"]:
                        torch.testing.assert_close(state["model"][key], ctrl["model"][key], rtol=0, atol=0)

    def test_summary_uses_saved_paired_errors_and_checks_references(self):
        from s1_s2_summary import tailsum_tables, baselines
        with tempfile.TemporaryDirectory() as d:
            args = self.args(d)
            run = json.loads(json.dumps(s1.sanitize(s1.run(args))))
        group = {("tailsum", args.model, args.regime): [run]}
        table = tailsum_tables(group)
        final = table[args.model + "/" + args.regime]["per_ckpt"]["2"]
        e = run["per_ckpt"]["2"]["task_evaluation"]
        self.assertEqual(final["last_input_ratio"]["median"], e["mse"] / e["last_input_mse"])
        self.assertEqual(final["n_below_last_input"], int(e["mse"] < e["last_input_mse"]))
        # Baseline-only S1 reporting has no MNIST/torchvision dependency.
        probe_ref = baselines({("tailsum", "leaky", "current"): [run]}, {})
        _, y = s1.make_batch("tailsum", 8, 4, 4, "cpu", torch.Generator().manual_seed(7 + 999))
        self.assertEqual(probe_ref["s1"]["tailsum"]["7"], float(((y - 3) ** 2).mean()))
        run["per_ckpt"]["2"]["task_evaluation"]["constant_mse"] += .1
        with self.assertRaisesRegex(ValueError, "not matched"):
            tailsum_tables(group)


if __name__ == "__main__":
    unittest.main()
