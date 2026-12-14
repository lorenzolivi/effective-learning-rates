"""Checks for publication-only aggregation; no training or MNIST download."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np

import s1_s2_summary as publication
from s1 import SETTING_LABELS
from s1_s2_summary import ratio_summary, fully_resolved_mask, validate_seeds, validate_clipped_pairs, validate_publication_protocol, validate_s1_groups, TRANSPORT_LABELS


class SummaryTests(unittest.TestCase):
    def test_setting_names_are_shared_without_changing_config_keys(self):
        self.assertEqual(SETTING_LABELS, {
            "current": "comparison setting", "retention": "retention-biased setting"})
        self.assertIs(publication.SETTING_LABELS, publication.a1.SETTING_LABELS)

    def test_full_setting_legend_is_below_the_data(self):
        fig, ax = publication.panel("Sinmix", "Diagnostic")
        for setting in SETTING_LABELS.values():
            for model in publication.MODELS:
                ax.plot([1, 2], [1, 2], label=f"{publication.LABELS[model]}, {setting}")
        with tempfile.TemporaryDirectory() as out:
            publication.save(fig, ax, Path(out), "settings")
        fig.canvas.draw()
        box = ax.get_legend().get_window_extent(fig.canvas.get_renderer())
        self.assertLess(box.y1, ax.bbox.y0)
        self.assertGreaterEqual(box.x0, 0)
        self.assertLessEqual(box.x1, fig.bbox.width)
        self.assertGreaterEqual(box.y0, 0)

    def test_all_s1_panel_labels_use_manuscript_setting_names(self):
        probe = {"probe_loss": 1., "gate_stats": {"median": .1},
                 "horizons": {"rel0_le_0.1": 2, "rel1_le_0.1": 4},
                 "task_evaluation": {"constant_ratio": .5, "last_input_ratio": .6},
                 "final_time_transport": {"by_lag": {
                     str(h): {f"rel{q}_vs_retention": {"median": .05} for q in (0, 1)}
                     for h in range(1, 7)}}}
        run = {"seed": 1, "checkpoints": [0, 800], "loss": [1.] * 800,
               "per_ckpt": {"0": probe, "800": probe}}
        groups = {("tailsum", model, regime): [run]
                  for model in publication.MODELS for regime in SETTING_LABELS}
        report = {"baselines": {"s1": {"tailsum": {"1": 1.}}}}
        captured = []

        def check_panel(fig, ax, out, name, **kwargs):
            labels = [ax.get_title(), *ax.get_legend_handles_labels()[1]]
            for label in labels:
                self.assertNotRegex(label, r"\bcurrent\b|retention regime|retention setting")
            if "_current_" in name:
                self.assertIn("comparison setting", ax.get_title())
            elif "_retention_" in name or "intervention" in name:
                self.assertIn("retention-biased setting", ax.get_title())
            else:
                for label in labels[1:]:
                    self.assertTrue(any(setting in label for setting in SETTING_LABELS.values()), label)
            captured.append(name)
            publication.plt.close(fig)

        data = ([1, 2], np.array([[.1, .2]]))
        with patch.object(publication, "save", side_effect=check_panel), \
                patch.object(publication.a1, "per_seed_lag_values", return_value=data), \
                patch.object(publication.a1, "per_seed_beyond_lag", return_value=data), \
                patch.object(publication.a1, "per_seed_intervention", return_value=data):
            publication.s1_panels(groups, Path("unused"), report)
            publication.tailsum_panels(groups, Path("unused"))
        self.assertEqual(len(captured), 22)

    def test_full_s1_protocol_requires_tailsum(self):
        groups = {(t, m, r): [] for t in ("adding", "sinmix", "tailsum")
                  for m in ("leaky", "scalar", "multigate") for r in ("current", "retention")}
        validate_s1_groups(groups)
        del groups["tailsum", "scalar", "retention"]
        with self.assertRaisesRegex(ValueError, "Incomplete S1"):
            validate_s1_groups(groups)
        only = {k: v for k, v in groups.items() if k[0] == "sinmix"}
        validate_s1_groups(only, tasks=["sinmix"])

    def test_transport_labels_use_renderable_manuscript_notation(self):
        from matplotlib.mathtext import MathTextParser
        self.assertEqual(TRANSPORT_LABELS, {
            "M": r"$\mathcal{M}$", "diagM": r"$\operatorname{diag}\mathcal{M}$", "Phi": r"$\Phi$"})
        parser = MathTextParser("agg")
        for label in TRANSPORT_LABELS.values():
            parser.parse(label, dpi=400)

    def test_ratios_are_paired(self):
        d = ratio_summary([2, 8, 3], [1, 4, 1.5])
        self.assertAlmostEqual(d["median"], 2)
        self.assertAlmostEqual(d["ci_lo"], 2)
        self.assertEqual(d["n_above_one"], 3)
        with self.assertRaises(ValueError):
            ratio_summary([1, np.nan], [1, 1])

    def test_partial_resolution_is_not_plotted(self):
        def run(missing):
            return {"lags": [1, 2], "per_condition": {"plain_sgd": {"per_ckpt": {"1200": {"by_lag": {
                "1": {"M_AI10": {"n_undefined": 0}},
                "2": {"M_AI10": {"n_undefined": missing}},
            }}}}}}
        np.testing.assert_array_equal(fully_resolved_mask([run(0), run(1)], "plain_sgd", 1200, "M_AI10"), [True, False])

    def test_duplicate_or_missing_seeds_fail(self):
        validate_seeds({"group": [{"seed": 1}, {"seed": 2}]}, expected=2)
        with self.assertRaises(ValueError):
            validate_seeds({"group": [{"seed": 1}, {"seed": 1}]}, expected=2)

    def test_clipping_is_the_only_protocol_difference(self):
        base = {"seed": 1, "config": {"grad_clip": 0.0, "iters": 1200}}
        control = {"seed": 1, "config": {"grad_clip": 1.0, "iters": 1200}}
        validate_clipped_pairs({"task": [base]}, {"task": [control]})
        control["config"]["iters"] = 800
        with self.assertRaises(ValueError):
            validate_clipped_pairs({"task": [base]}, {"task": [control]})

    def test_changed_training_length_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unexpected steps"):
            validate_publication_protocol({("adding", "scalar", "current"): [
                {"config": {"steps": 400}}]}, {})


if __name__ == "__main__":
    unittest.main()
