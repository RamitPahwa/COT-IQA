import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cotiqa import evaluation as ev


class ParserTests(unittest.TestCase):
    def test_direct_accepts_only_bare_scale_values(self):
        self.assertEqual(ev.parse_direct("3.5"), 3.5)
        self.assertEqual(ev.parse_direct(" <answer>4</answer> "), 4.0)
        self.assertIsNone(ev.parse_direct("6"))
        self.assertIsNone(ev.parse_direct("0.5"))
        self.assertIsNone(ev.parse_direct("The score is 3.5"))
        self.assertIsNone(ev.parse_direct(""))

    def test_reasoning_requires_exactly_one_answer_block(self):
        good = "<think>Sharp subject, noisy sky.</think><answer>3.25</answer>"
        self.assertEqual(ev.parse_reasoning(good), 3.25)
        self.assertIsNone(ev.parse_reasoning("<think>Sharp subject.</think> the score is 3"))
        self.assertIsNone(ev.parse_reasoning("<answer>3</answer><answer>4</answer>"))
        self.assertIsNone(ev.parse_reasoning("<answer>7</answer>"))
        self.assertIsNone(ev.parse_reasoning("<answer>about 3</answer>"))
        self.assertIsNone(ev.parse_reasoning("<think>cut off mid sentence"))

    def test_parse_output_dispatch_and_unknown_mode(self):
        self.assertEqual(ev.parse_output("2", "direct"), 2.0)
        with self.assertRaises(ValueError):
            ev.parse_output("2", "saliency")

    def test_coverage_counts_failures_without_filling(self):
        self.assertEqual(ev.coverage([1.0, None, 2.0, None]),
                         {"total": 4, "valid": 2, "coverage": 0.5})


class MetricTests(unittest.TestCase):
    def test_perfect_monotone_prediction(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(ev.srcc(y, y * 2 + 1), 1.0)
        self.assertAlmostEqual(ev.plcc(y, y * 2 + 1), 1.0)

    def test_constant_prediction_is_nan_not_zero(self):
        y = np.array([1.0, 2.0, 3.0])
        self.assertTrue(np.isnan(ev.srcc(y, np.ones(3))))

    def test_grouped_bootstrap_resamples_whole_groups(self):
        rng = np.random.default_rng(0)
        y = rng.uniform(1, 5, size=40)
        p = y + rng.normal(0, 0.5, size=40)
        groups = np.repeat(np.arange(10).astype(str), 4)
        out = ev.grouped_bootstrap(y, p, groups, n_boot=200, seed=3)
        self.assertLess(out["srcc"]["ci95_low"], out["srcc"]["point"])
        self.assertGreater(out["srcc"]["ci95_high"], out["srcc"]["point"])

    def test_paired_difference_uses_only_shared_valid_examples(self):
        labels = [1.0, 2.0, 3.0, 4.0, 5.0, 2.5]
        a = [1.0, None, 3.0, 4.0, 5.0, 2.0]
        b = [1.0, 2.0, 3.0, None, 5.0, 2.0]
        groups = ["a", "b", "c", "d", "e", "f"]
        out = ev.paired_difference(labels, a, b, groups, n_boot=50)
        self.assertEqual(out["n_shared_valid"], 4)


if __name__ == "__main__":
    unittest.main()
