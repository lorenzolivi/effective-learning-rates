"""Release-facing CLI and output-safety checks; no training or downloads."""

import argparse
import contextlib
import importlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiment_runtime import validate_seed_list


class ReleaseChecks(unittest.TestCase):
    def test_seed_validation(self):
        self.assertEqual(validate_seed_list(range(3)), [0, 1, 2])
        for seeds in ([], [1, 1], [-1], [1.5]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                validate_seed_list(seeds)

    def run_invalid_cli(self, module, argv, message):
        stderr = io.StringIO()
        with patch("sys.argv", [module, *argv]), contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as error:
                importlib.import_module(module).main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn(message, stderr.getvalue())

    def test_duplicate_seeds_fail_before_scheduling(self):
        for module in ("s1_robust", "s2_robust", "matrixprodexp_robust", "run_all_robust"):
            with self.subTest(module=module):
                self.run_invalid_cli(module, ["--seeds", "1", "1"], "distinct")

    def test_empty_seed_range_fails(self):
        for module in ("s1_robust", "s2_robust", "matrixprodexp_robust", "run_all_robust"):
            with self.subTest(module=module):
                self.run_invalid_cli(module, ["--num-seeds", "0"], "must not be empty")

    def test_empty_s1_s2_plot_directory_is_an_error(self):
        with tempfile.TemporaryDirectory() as root:
            for module in ("s1_robust", "s2_robust"):
                with self.subTest(module=module):
                    self.run_invalid_cli(module, ["--plot-only", "--out", root], "no S")

    def test_matrix_plot_only_requires_every_requested_seed(self):
        with tempfile.TemporaryDirectory() as root:
            first = Path(root) / "per_seed" / "seed0"
            first.mkdir(parents=True)
            # Preflight must discover the missing seed before reading or overwriting anything.
            source = first / "constant_a0.05_lag_profile.json"
            source.write_text("unread sentinel")
            self.run_invalid_cli("matrixprodexp_robust", [
                "--plot-only", "--out", root, "--seeds", "0", "1",
                "--gates", "constant", "--alphas", "0.05"], "missing 1 requested per-seed files")
            self.assertEqual(source.read_text(), "unread sentinel")
            self.assertEqual(list(Path(root).glob("*_robust*")), [])

    def test_summary_paths_do_not_require_latex(self):
        from s1_s2_summary import build_parser, default_figure_directory
        args = build_parser().parse_args(["--results", "results/custom"])
        self.assertEqual(default_figure_directory(args.results), Path("results/custom/paper_summary/figures"))
        self.assertEqual(default_figure_directory("results/s1", s1_only=True), Path("results/s1/summary/figures"))
        args = build_parser().parse_args(["--figures", "custom-panels"])
        self.assertEqual(args.figures, Path("custom-panels"))

    def test_duplicate_conditions_fail(self):
        import s2
        parser = argparse.ArgumentParser()
        s2.add_args(parser)
        args = parser.parse_args(["--conditions", "plain_sgd", "plain_sgd"])
        with self.assertRaisesRegex(ValueError, "Conditions must be distinct"):
            s2.expected_config(args)


if __name__ == "__main__":
    unittest.main()
