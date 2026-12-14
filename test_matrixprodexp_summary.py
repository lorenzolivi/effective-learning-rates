"""Tests for publication post-processing; no saved experimental data are required."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import matrixprodexp_summary as summary


def fixture_document(prefix, kind, setting):
    metadata = dict(T=100, H=8, ni=3, mu=1.0, signal="sinusoid", diff_method="autograd",
                    wr_spectral_norm=1.0, wr_spectral_norm_actual=1.0)
    seeds = []
    for seed, horizon in enumerate((1, 4)):
        s = dict(metadata, prefix=prefix, kind=kind, seed=seed,
                 alpha=setting if kind == "constant" else None,
                 gate_bias=0.0 if kind == "constant" else setting, gate_mean=0.05,
                 bounds_violated=0, bounds_unavailable=0, n_windows=3,
                 eps_slope_first_order=2.0, eps_slope_second_order=3.0,
                 max_abs_err_onestep_jacobian_vs_direct=1e-16,
                 max_rel_err_ordered_vs_direct=1e-15, eps_identity_max_rel_err=2e-14)
        s.update({key: horizon for key in summary.HORIZONS.values()})
        seeds.append(s)
    a = dict(prefix=prefix, kind=kind, alpha=seeds[0]["alpha"], gate_bias=seeds[0]["gate_bias"],
             n_seeds=2, seeds=[0, 1], lags=[1, 2, 4], eps=[1e-4, 1e-2, 1.0],
             gate_mean={"median": 0.05}, ratio_median=0.06, n_windows_total=6,
             bounds_violated_total=0, bounds_unavailable_total=0,
             eps_identity_max_rel_err_le_0p1=2e-14,
             horizons={key: dict(per_seed=[1, 4], median=2.5, min=1, max=4)
                       for key in summary.HORIZONS.values()}, lag_stats={})
    for key in ("C2", "C3"):
        for q, value in (("median", 0.1), ("q25", 0.08), ("q75", 0.12)):
            a[f"eps_{key}_{q}"] = [value] * 3
    for h in a["lags"]:
        a["lag_stats"][str(h)] = {key: dict(median=0.0 if h == 1 else 0.05,
                                          q25=0.0 if h == 1 else 0.04,
                                          q75=0.0 if h == 1 else 0.06, n=2)
                                  for key in summary.PLOT_KEYS}
        a["lag_stats"][str(h)]["n_windows"] = 2
    return {"aggregate": a, "per_seed_summaries": seeds}


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for regime in summary.REGIMES:
            path = self.root / f"{regime[0]}_robust_data.json"
            path.write_text(json.dumps(fixture_document(*regime)))

    def modify(self, fn):
        path = self.root / "scalar_b-3_robust_data.json"
        d = json.loads(path.read_text())
        fn(d)
        path.write_text(json.dumps(d))

    def test_report_uses_per_seed_horizons_and_preserves_fractional_medians(self):
        results = summary.load_results(self.root, 2)
        report = summary.build_report(results)
        self.assertEqual(report["checks"]["windows"], 72)
        self.assertEqual(report["checks"]["slope_first_order_range"], [2.0, 2.0])
        self.assertEqual(report["regimes"][0]["horizons"]["diagonal_order1"]["median"], 2.5)
        self.assertIn("2.5 [1]", summary.latex_table(report))
        self.assertIn("median across seeds of the mean gate", summary.latex_table(report))
        self.assertIn("Jacobian-product expansion", summary.latex_table(report))
        self.assertIn(r"\label{tab:product_expansion_accuracy}", summary.latex_table(report))
        self.assertIn("noisy-sinusoid drive", summary.latex_table(report))
        # Pooled errors pass at h=4, but the median of per-seed horizons is 2.5.
        self.assertNotEqual(report["regimes"][0]["horizons"]["diagonal_order1"]["median"], 4)

    def test_documented_noisy_sinusoid_drive(self):
        import numpy as np
        from matrixprodexp_check import make_signal

        rng = np.random.default_rng(10000 + 7)
        phases = rng.normal(size=3)
        noise = rng.normal(scale=0.05, size=(100, 3))
        coordinate = np.linspace(0, 12, 100)
        expected = np.sin(coordinate[:, None] * [0.03, 0.06, 0.09] + phases) + noise
        np.testing.assert_allclose(make_signal(100, 3, seed=7), expected, rtol=0, atol=1e-15)

    def test_table_identifies_the_recorded_drive(self):
        report = summary.build_report(summary.load_results(self.root, 2))
        report["configuration"]["signal"] = "white"
        self.assertIn("white-noise drive", summary.latex_table(report))
        self.assertNotIn("noisy-sinusoid drive", summary.latex_table(report))

    def test_publication_panel_filenames(self):
        self.assertEqual(summary.PANEL_FILES, {
            "c2": "product_expansion_C2_vs_eps.png",
            "c3": "product_expansion_C3_vs_eps.png",
            "diagonal": "product_expansion_diagonal_error_vs_lag.png",
            "matrix": "product_expansion_matrix_error_vs_lag.png",
        })

    def test_missing_regime_rejected(self):
        (self.root / "scalar_b-3_robust_data.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            summary.load_results(self.root, 2)

    def test_duplicate_and_incomplete_seeds_rejected(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summary.load_results(self.root, 20)
        self.modify(lambda d: d["per_seed_summaries"][1].update(seed=0))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summary.load_results(self.root, 2)

    def test_mismatched_metadata_rejected(self):
        self.modify(lambda d: d["per_seed_summaries"][1].update(H=16))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            summary.load_results(self.root, 2)

    def test_mismatched_epsilon_grid_rejected(self):
        self.modify(lambda d: d["aggregate"].update(eps=[1e-5, 1e-2, 1.0]))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            summary.load_results(self.root, 2)

    def test_incomplete_lag_statistics_rejected(self):
        self.modify(lambda d: d["aggregate"]["lag_stats"]["2"][summary.DIAGONAL_KEYS[0]].update(n=1))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summary.load_results(self.root, 2)

    def test_stale_horizons_rejected(self):
        self.modify(lambda d: d["aggregate"]["horizons"][summary.HORIZONS["diagonal_order1"]].update(median=4))
        with self.assertRaisesRegex(ValueError, "stale horizon"):
            summary.load_results(self.root, 2)

    def test_nonfinite_curve_rejected(self):
        self.modify(lambda d: d["aggregate"].update(eps_C3_median=[None, 0.1, 0.1]))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            summary.load_results(self.root, 2)

    def test_reversed_quartiles_rejected(self):
        self.modify(lambda d: d["aggregate"].update(eps_C2_q25=[0.2] * 3))
        with self.assertRaisesRegex(ValueError, "quartile"):
            summary.load_results(self.root, 2)

    def test_output_generation_preserves_sources_and_masks_structural_zero(self):
        import matplotlib.pyplot as plt
        paths = sorted(self.root.glob("*_robust_data.json"))
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        results = summary.load_results(self.root, 2)
        figures = summary.make_figures(results)
        self.assertEqual(set(figures), set(summary.PANEL_FILES))
        self.assertEqual(figures["diagonal"].axes[0].get_ylabel(), r"$e_q^{(i)}$")
        self.assertTrue(figures["matrix"].axes[0].lines[0].get_ydata().mask[0])
        for fig in figures.values():
            self.assertEqual(len(fig.axes), 1)
            self.assertEqual(fig.axes[0].get_title(), "")
            plt.close(fig)
        summary.main(["--in-dir", str(self.root), "--expected-seeds", "2"])
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        self.assertEqual(before, after)
        out = self.root / "publication"
        for name in (*summary.PANEL_FILES.values(), "product_expansion_summary.json", "product_expansion_accuracy.tex"):
            self.assertGreater((out / name).stat().st_size, 100)
        self.assertTrue(all(name.startswith("product_expansion_") for name in summary.PANEL_FILES.values()))
        self.assertFalse((out / "product_expansion_summary.pdf").exists())
        self.assertFalse((out / "product_expansion_summary.png").exists())
        from PIL import Image
        for name in summary.PANEL_FILES.values():
            with Image.open(out / name) as image:
                self.assertEqual(image.size, (2080, 1500))
                for dpi in image.info["dpi"]:
                    self.assertAlmostEqual(dpi, 400, delta=0.1)
        report = json.loads((out / "product_expansion_summary.json").read_text())
        self.assertEqual(report["figure"], {"format": "png", "dpi": 400,
                                            "panels": summary.PANEL_FILES})
        self.assertEqual(report["regimes"][0]["source"]["sha256"], before["constant_a0.05_robust_data.json"])


if __name__ == "__main__":
    unittest.main()
