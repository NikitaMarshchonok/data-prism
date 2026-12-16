import json
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from flask import Flask, render_template
from vibedash.i18n import install as install_i18n

from src.core.adapters import prediction_findings
from src.model_selection import (
    RecentMean, _climb, _permutation_p, _row_losses, _score, choose_scheme, choose_threshold,
    error_reduction_interval, expected_calibration_error, repeat_count, repeated_holdout_interval, select_model,
)
from src.model_selection_quality import _cubic, _customers, _drifting, _risky, _rows
from vibedash.audit_report import build_audit_report_context
from vibedash.data_profile_cases import CASES
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.prediction_task import parse_costs
from vibedash.spec import VizSpec

ROOT = Path(__file__).resolve().parents[1]


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


class SchemeTest(unittest.TestCase):
    def test_time_beats_groups_beats_random(self):
        frame = pd.DataFrame({"id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5], "date": ["2025-01-01"] * 10})
        self.assertEqual(choose_scheme(frame, time_column="date", group_column="id")[0], "time")
        self.assertEqual(choose_scheme(frame, group_column="id")[0], "group")
        self.assertEqual(choose_scheme(frame.assign(id=range(10)), group_column="id")[0], "random")
        # Five folds cannot each hold out whole units when there are only two of them.
        self.assertEqual(choose_scheme(frame.head(3), group_column="id")[0], "random")

    def test_group_split_keeps_units_apart_and_stops_the_leak(self):
        frame = _customers(np.random.default_rng(4))
        honest = _quiet(select_model, frame, "churned", group_column="customer")
        leaky = _quiet(select_model, frame, "churned", group_column="customer", scheme="random")
        self.assertEqual(honest["scheme"], "group")
        self.assertFalse(honest["supported"])
        self.assertTrue(leaky["supported"])  # the model recognises customers: a leak, not skill
        self.assertNotIn("customer", honest["features"])

    def test_time_split_trains_on_the_past(self):
        frame = _drifting(np.random.default_rng(5))
        report = _quiet(select_model, frame, "sales", time_column="date")
        self.assertEqual(report["scheme"], "time")
        self.assertFalse(report["supported"])
        self.assertEqual(report["ladder"][0]["title"], "mean of the latest 10% of training rows")

    def test_shifts_keep_autocorrelation_in_the_null(self):
        rng = np.random.default_rng(0)
        hits = 0
        for seed in range(30):
            truth, prediction = np.cumsum(rng.normal(size=80)), np.cumsum(rng.normal(size=80))
            observed = -np.mean(np.abs(truth - prediction))
            hits += _permutation_p("regression", truth, prediction, None, observed, seed, ordered=True) <= 0.05
        self.assertLessEqual(hits, 4)

    def test_recent_mean(self):
        self.assertEqual(RecentMean(share=0.5).fit(None, [1, 1, 3, 5]).predict([0, 0]).tolist(), [4.0, 4.0])


class LadderTest(unittest.TestCase):
    def test_one_standard_error_rule(self):
        scores = {"baseline": np.array([0.0, 0.0, 0.0, 0.0]), "linear": np.array([0.1, -0.1, 0.05, -0.05]),
                  "boosting": np.array([1.0, 1.1, 0.9, 1.0])}
        chosen, steps = _climb(scores, ["baseline", "linear", "boosting"])
        self.assertEqual(chosen, "boosting")
        self.assertFalse(steps[0]["taken"])
        self.assertEqual(steps[1]["from"], "baseline")

    def test_ladder_matches_the_truth(self):
        expected = {"linear": "linear", "nonlinear": "boosting", "noise": "baseline"}
        for kind, rung in expected.items():
            with self.subTest(kind=kind):
                report = _quiet(select_model, _rows(np.random.default_rng(7), kind), "y")
                self.assertEqual(report["model"], rung)
                self.assertEqual(report["supported"], kind != "noise")
                json.dumps(report, allow_nan=False)


class ProbabilityTest(unittest.TestCase):
    def test_calibration_fixes_a_misspecified_model(self):
        report = _quiet(select_model, _cubic(np.random.default_rng(1)), "event")
        calibration = report["calibration"]
        self.assertTrue(calibration["used"])
        self.assertLess(calibration["holdout_ece_after"], calibration["holdout_ece_before"])

    def test_costs_move_the_threshold_and_save_money(self):
        report = _quiet(select_model, _risky(np.random.default_rng(2)), "bad",
                        costs={"false_positive": 1, "false_negative": 10})
        threshold = report["threshold"]
        self.assertLess(threshold["value"], 0.3)
        self.assertAlmostEqual(threshold["theory"], 1 / 11)
        costs = threshold["holdout_cost_per_row"]
        self.assertLess(costs["chosen"], costs["at_0.5"])

    def test_threshold_minimises_cost(self):
        probability = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
        outcome = np.array([0, 0, 1, 1, 1])
        self.assertEqual(choose_threshold(probability, outcome, {"false_positive": 1, "false_negative": 1}), 0.3)

    def test_calibration_error(self):
        self.assertAlmostEqual(expected_calibration_error(np.array([0.5, 0.5]), np.array([0, 1])), 0.0)
        self.assertAlmostEqual(expected_calibration_error(np.array([0.9, 0.9]), np.array([0, 0])), 0.9)

    def test_bad_costs_and_small_data_are_errors(self):
        frame = _risky(np.random.default_rng(3))
        self.assertEqual(select_model(frame, "bad", costs={"false_positive": -1, "false_negative": 1})["status"], "error")
        self.assertEqual(select_model(frame.head(30), "bad")["status"], "error")


class ScoreRangeTest(unittest.TestCase):
    """One holdout is one sample of rows: the score comes with a range, and on small tables from many holdouts."""

    def test_row_losses_average_to_the_score(self):
        rng = np.random.default_rng(1)
        y = rng.normal(size=50)
        self.assertAlmostEqual(_row_losses("regression", y, y + 0.3).mean(), -_score("regression", y, y + 0.3))
        outcome, probability = rng.integers(0, 2, 80), rng.uniform(0.05, 0.95, 80)
        self.assertAlmostEqual(_row_losses("classification", outcome, probability).mean(),
                               -_score("classification", outcome, probability, [0, 1]), places=6)
        labels = np.array(["a", "b", "c"])[rng.integers(0, 3, 60)]
        probabilities = rng.dirichlet([1, 1, 1], 60)
        self.assertAlmostEqual(_row_losses("classification", labels, probabilities, ["a", "b", "c"]).mean(),
                               -_score("classification", labels, probabilities, ["a", "b", "c"]), places=6)

    def test_the_bootstrap_range_holds_the_estimate_and_resamples_units_or_blocks(self):
        rng = np.random.default_rng(2)
        model, baseline = rng.exponential(0.6, 200), rng.exponential(1.0, 200)
        for scheme, groups in (("random", None), ("group", np.repeat(np.arange(40), 5)), ("time", None)):
            with self.subTest(scheme=scheme):
                result = error_reduction_interval(model, baseline, scheme=scheme, groups=groups)
                self.assertAlmostEqual(result["estimate"], 1 - model.sum() / baseline.sum())
                self.assertLess(result["low"], result["estimate"])
                self.assertGreater(result["high"], result["estimate"])
        self.assertIsNone(error_reduction_interval(model[:5], baseline[:5])["low"])

    def test_repeated_holdouts_use_the_corrected_interval(self):
        result = repeated_holdout_interval([0.2, 0.3, 0.25, 0.35, 0.15], 20, 80)
        values = np.array([0.2, 0.3, 0.25, 0.35, 0.15])
        half = 2.7764451 * values.std(ddof=1) * np.sqrt(1 / 5 + 20 / 80)
        self.assertAlmostEqual(result["estimate"], 0.25)
        self.assertAlmostEqual(result["low"], 0.25 - half, places=5)
        self.assertAlmostEqual(result["high"], 0.25 + half, places=5)
        self.assertIsNone(repeated_holdout_interval([0.2, 0.3], 20, 80)["low"])
        self.assertEqual([repeat_count(300, "random"), repeat_count(7_000, "group"), repeat_count(80_000, "random"),
                          repeat_count(300, "time")], [10, 5, 1, 1])

    def test_a_small_table_gets_ten_holdouts_and_a_shaky_gain_is_not_supported(self):
        frame = _rows(np.random.default_rng(3), "linear", 400)
        report = _quiet(select_model, frame, "y")
        repeats = report["holdout"]["repeats"]
        self.assertEqual(repeats["count"], 10)
        self.assertLess(repeats["low"], repeats["estimate"])
        self.assertIn("holdouts of other rows", report["summary"])
        effect = prediction_findings(report)[0].effect
        self.assertEqual((effect.estimate, effect.low), (repeats["estimate"], repeats["low"]))
        shaky = dict(repeats, low=-0.05)
        with mock.patch("src.model_selection.repeated_holdout_interval", return_value=shaky):
            self.assertFalse(_quiet(select_model, frame, "y")["supported"])


class DashboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = next(case for case in CASES if case.name == "ohm_law_lab").build(np.random.default_rng(0))
        with mock.patch("vibedash.generator_bridge.AnomalySegmentationEngine") as patterns:
            patterns.return_value.analyze.return_value = {"status": "insufficient_data"}
            cls.data = _quiet(generate_dashboard_data, frame, VizSpec(title="Lab"), prompt="Predict current from voltage")

    def test_router_runs_the_prediction(self):
        self.assertEqual(self.data["task_route"]["task"], "predict")
        prediction = self.data["prediction"]
        self.assertEqual((prediction["status"], prediction["target"], prediction["model"]), ("ok", "current_mA", "linear"))
        finding = next(item for item in self.data["findings"]["findings"] if item["engine"] == "predict")
        self.assertEqual(finding["verdict"], "better")
        self.assertTrue(any(check["name"].startswith("validated on") for check in finding["checks"]))

    def test_report_section(self):
        app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
        install_i18n(app)
        for endpoint in ["analysis_history", "decision_cases", "export", "audit_report", "index"]:
            app.add_url_rule("/" + endpoint, endpoint="vibedash." + endpoint, view_func=lambda: "")
        report = build_audit_report_context({"dashboard_data": self.data, "prompt": "x"})
        with app.test_request_context("/"):
            html = render_template("vibedash_audit_report.html", report=report, report_css="")
        self.assertIn("Prediction per row", html)
        self.assertIn("Model ladder", html)

    def test_costs_from_the_question(self):
        self.assertEqual(parse_costs("A missed default costs 10 times a false alarm"),
                         {"false_positive": 1.0, "false_negative": 10.0})
        self.assertEqual(parse_costs("пропуск дефолта в 5 раз дороже")["false_negative"], 5.0)
        self.assertIsNone(parse_costs("Which clients will default?"))

    def test_unanswered_report(self):
        finding = prediction_findings({"contract": "prediction-v2", "status": "needs_target", "summary": "Which?"})[0]
        self.assertEqual((finding.status, finding.verdict), ("blocked", "not_answered"))


if __name__ == "__main__":
    unittest.main()
