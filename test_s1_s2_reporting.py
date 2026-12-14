#!/usr/bin/env python3
"""Regression tests for S1/S2 numerical diagnostics, cache reuse and report accounting."""

import argparse
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import s1
import s1_robust as r1
import s2
import s2_robust as r2
import transport_probe as tp


class NumericalDiagnosticsTests(unittest.TestCase):
    def test_all_spectrum_conventions_are_scale_free(self):
        ref = s2.matrix_spectra(np.eye(20))
        for scale in (1e-200, 1e200, 1e308):
            with self.subTest(scale=scale):
                out = s2.matrix_spectra(scale * np.eye(20))
                for conv in ("raw_second_moment", "raw_covariance", "normalized_second_moment", "normalized_covariance"):
                    for metric in tp.spectrum_keys():
                        np.testing.assert_allclose(out[conv][metric], ref[conv][metric], rtol=1e-12, equal_nan=True)
                self.assertEqual(out["row_norm"]["median"], scale)

    def test_cosine_with_tiny_and_large_gradients(self):
        for scale in (1e-200, 1e-100, 1e200):
            with self.subTest(scale=scale):
                g = scale * np.eye(20)
                out = s2.update_spectra(g, g, -.01 * g, -.01 * g, mu_sgd=.01)
                self.assertAlmostEqual(out["cosine_update_grad"], -1., places=14)
                self.assertEqual(out["sgd_consistency_rel"], 0.)

    def test_zero_nonfinite_and_overflowing_norms(self):
        rows = np.array([[0., 0.], [np.nan, 1.], [np.inf, 1.], [1.7e308, 1.7e308]])
        norms, directions = tp.vector_norms_and_directions(rows)
        np.testing.assert_allclose(norms, [0., np.nan, np.inf, np.inf], equal_nan=True)
        np.testing.assert_array_equal(directions[0], [0., 0.])
        self.assertTrue(np.isnan(directions[1:3]).all())
        np.testing.assert_allclose(directions[3], np.ones(2) / np.sqrt(2))
        matrices = np.array([[[np.nan]], [[np.inf]]])
        np.testing.assert_allclose(tp.scaled_frobenius(matrices), [np.nan, np.inf], equal_nan=True)
        np.testing.assert_allclose(tp.spectral_norm_batch(matrices), [np.nan, np.inf], equal_nan=True)
        recs = [{"a": np.array([1., 0., 1., np.inf]), "b": np.array([0., 0., np.nan, np.inf])}]
        np.testing.assert_allclose(tp._pool_ratio(recs, "a", "b", None), [np.inf, np.nan, np.nan, np.nan], equal_nan=True)
        out = s2.update_spectra(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)), mu_sgd=.01)
        self.assertIsNone(out["cosine_update_grad"])
        self.assertEqual(out["sgd_consistency_rel"], 0.)

    def test_diagnostic_quantiles_use_nearest_rank(self):
        self.assertIs(r1.nearest_rank, tp.nearest_rank)
        self.assertEqual(tp.gate_statistics(np.array([.1, .9]).reshape(1, 2, 1))["median"], .1)
        self.assertEqual(s2.matrix_spectra(np.diag([1., 9.]))["row_norm"]["median"], 1.)
        d = tp.distribution_summary([1., np.nan, np.inf])
        self.assertEqual((d["n"], d["n_total"], d["n_inf"], d["n_undefined"]), (2, 3, 1, 1))
        self.assertEqual(tp.gate_statistics(np.zeros((1, 2, 1)))["implied_time_scale_median"], np.inf)
        self.assertEqual(tp.gate_statistics(np.ones((1, 2, 1)))["implied_time_scale_median"], 0.)


class ReportingTests(unittest.TestCase):
    def test_paired_counts_survive_csv_formatting(self):
        a = np.array([1., np.inf, np.inf, np.nan])
        with patch.object(r2, "per_seed_update", side_effect=[a, np.ones(4)]):
            d = r2.paired_log_ratio([{}] * 4, "a", "b", 0, "update_all", "raw_covariance", "AI10")
        self.assertEqual((d["n"], d["n_total"], d["n_inf"], d["n_undefined"]), (3, 4, 2, 1))
        self.assertEqual(d["median"], np.inf)
        self.assertAlmostEqual(d["frac_gt_1"], 2 / 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.csv"
            r1._write_csv(path, [r2.paired_ratio_fields(d)])
            with path.open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row["n_seeds"], "4")
            self.assertEqual(row["n_valid"], "3")
            self.assertEqual(row["n_undefined"], "1")
            self.assertEqual(row["n_inf"], "2")
            self.assertTrue(row["median_ratio"].startswith("inf"))
            self.assertIn("n=3/4 (2 inf)", row["ci95_ratio"])

    def test_log_ratios_avoid_intermediate_overflow(self):
        for a, b, expected in ((1e200, 1e-200, 400 * np.log(10)), (0., 1., -np.inf),
                               (0., 0., np.nan), (np.inf, np.inf, np.nan), (-1., 1., np.nan)):
            with self.subTest(a=a, b=b), patch.object(r2, "per_seed_update", side_effect=[np.array([a]), np.array([b])]):
                d = r2.paired_log_ratio([{}], "a", "b", 0, "update_all", "raw_covariance", "AI10")
                np.testing.assert_allclose(d["median"], expected, equal_nan=True)
                self.assertEqual(d["n_total"], 1)
                self.assertEqual(d["n_undefined"], int(np.isnan(expected)))

    def test_gate_band_is_across_seed_iqr(self):
        plt = r1._plt()
        run = {"config": {"checkpoints": [0]}, "per_ckpt": {"0": {"gate_stats": {"median": .4, "q25": .1, "q75": .9}}}}
        try:
            with patch.object(r1, "_save"), patch.object(r1, "plot_series", wraps=r1.plot_series) as plot:
                r1.fig_gates(plt, {("adding", "multigate", "retention"): [run]}, "adding", "retention", "unused.png")
                for values in plot.call_args.args[2:5]:
                    np.testing.assert_array_equal(values, [.4])
        finally:
            plt.close("all")

    def test_obsolete_analysis_and_incomplete_payloads_are_rejected(self):
        for wrapper in (r1, r2):
            with self.subTest(wrapper=wrapper.__name__), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "json"
                root.mkdir()
                path = root / ("s1_test.json" if wrapper is r1 else "s2_test.json")
                run = {"task": "adding", "model": "multigate", "regime": "retention", "seed": 1,
                       "config": {"analysis_version": tp.ANALYSIS_VERSION - 1}}
                path.write_text(json.dumps(run))
                with self.assertRaisesRegex(RuntimeError, "analysis_version"):
                    wrapper.load_results(tmp)
                run["config"] = {"analysis_version": tp.ANALYSIS_VERSION, "checkpoints": [0, 1], "conditions": ["plain_sgd"]}
                run.update(per_ckpt={"0": {}}, per_condition={"plain_sgd": {"per_ckpt": {"0": {}}}})
                path.write_text(json.dumps(run))
                with self.assertRaisesRegex(RuntimeError, "checkpoints"):
                    wrapper.load_results(tmp)

    def test_s2_aggregation_checks_backend_and_chunk_size(self):
        self.assertIs(r2.S2_CONFIG_KEYS, s2.CONFIG_KEYS)
        parser = argparse.ArgumentParser()
        s2.add_args(parser)
        config = s2.expected_config(parser.parse_args([]))
        for key, value in (("training_backend", "cuda"), ("grad_chunk_size", 16)):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "json"
                root.mkdir()
                for seed in (1, 2):
                    cfg = {**config, **({key: value} if seed == 2 else {})}
                    run = {"task": "adding", "seed": seed, "config": cfg,
                           "per_condition": {c: {"per_ckpt": {str(k): {} for k in cfg["checkpoints"]}}
                                             for c in cfg["conditions"]}}
                    (root / f"s2_adding_seed{seed}.json").write_text(json.dumps(run))
                with self.assertRaisesRegex(RuntimeError, key):
                    r2.load_results(tmp)

    @unittest.skipUnless(s1.HAVE_TORCH, "cache workers require torch")
    def test_force_bypasses_matching_mismatched_and_corrupt_caches(self):
        for core, wrapper in ((s1, r1), (s2, r2)):
            with self.subTest(wrapper=wrapper.__name__), tempfile.TemporaryDirectory() as tmp:
                parser = argparse.ArgumentParser()
                core.add_args(parser)
                cfg = {**vars(parser.parse_args([])), "out": tmp, "seed": 1, "force": False, "threads": 1}
                expected = core.expected_config(argparse.Namespace(**cfg))
                args = (tmp, cfg["task"], cfg["model"], cfg["regime"], 1) if core is s1 else (tmp, cfg["task"], 1)
                path = Path(wrapper.json_path(*args))
                path.parent.mkdir()
                path.write_text(json.dumps({"config": expected}))
                with patch.object(core, "run") as run, patch("torch.set_num_threads"):
                    wrapper.run_single_seed(cfg)
                    run.assert_not_called()
                    wrapper.run_single_seed({**cfg, "force": True})
                    run.assert_called_once()
                    bad = {**expected, "nh": expected["nh"] + 1}
                    path.write_text(json.dumps({"config": bad}))
                    with self.assertRaisesRegex(RuntimeError, "nh"):
                        wrapper.run_single_seed(cfg)
                    wrapper.run_single_seed({**cfg, "force": True})
                    self.assertEqual(run.call_count, 2)
                    path.write_text("incomplete JSON")
                    wrapper.run_single_seed({**cfg, "force": True})
                    self.assertEqual(run.call_count, 3)

    @unittest.skipUnless(s1.HAVE_TORCH, "update probe requires torch")
    def test_near_resolution_includes_resolvable_changes_and_zeros(self):
        import torch

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([1.5, 2.], dtype=torch.float64))

            def forward_full(self, u):
                y = self.weight[0] * u + 0 * self.weight[1]
                return None, None, None, None, None, y

        model = TinyModel()
        before = model.weight.detach().clone()
        opt = torch.optim.SGD(model.parameters(), lr=torch.finfo(torch.float64).eps)
        _, _, d, info = s2.per_sample_gradients_and_updates(model, opt, torch.ones((1, 1), dtype=torch.float64),
                                                          torch.ones((1, 1), dtype=torch.float64))
        self.assertNotEqual(d[0, 0], 0.)
        self.assertEqual(info["frac_update_entries_near_resolution"], 1.)
        self.assertEqual(info["frac_update_entries_zero"], .5)
        self.assertTrue(torch.equal(before, model.weight))
        self.assertNotIn("frac_update_entries_unresolved", info)


if __name__ == "__main__":
    unittest.main()
