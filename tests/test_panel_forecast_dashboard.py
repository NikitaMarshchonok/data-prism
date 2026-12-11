import json
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from flask import Flask, render_template
from vibedash.i18n import install as install_i18n

from src.core.adapters import panel_forecast_findings
from src.panel_forecast import default_settings, global_forecast
from src.panel_forecast_intervals import _choose, conformal_quantiles, forecast_panel_with_intervals
from src.panel_forecast_quality import _random_walks
from vibedash.audit_report import build_audit_report_context
from vibedash.data_profile import profile_data
from vibedash.data_profile_cases import CASES
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.panel_forecast_task import parse_horizon, run_panel_forecast
from vibedash.spec import VizSpec

ROOT = Path(__file__).resolve().parents[1]
SIMPLE = ("naive", "seasonal_naive", "naive2", "theta")


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _case(name):
    frame = next(case for case in CASES if case.name == name).build(np.random.default_rng(0))
    return frame


class ConformalTest(unittest.TestCase):
    def test_quantile_uses_the_finite_sample_rank(self):
        scores = np.arange(1, 10, dtype=float)[:, None]  # 9 scores
        self.assertEqual(conformal_quantiles(scores, 0.8)[0], 8.0)  # rank ceil(10 * 0.8) = 8
        self.assertTrue(np.isinf(conformal_quantiles(scores, 0.95)[0]))  # rank 10 > 9 scores: open

    def test_widths_never_shrink_with_the_step(self):
        scores = np.array([[3.0, 1.0, 2.0]] * 30)
        self.assertEqual(conformal_quantiles(scores, 0.8).tolist(), [3.0, 3.0, 3.0])

    def test_intervals_cover_the_stated_share_on_random_walks(self):
        rng = np.random.default_rng(3)
        inside = {0.8: [], 0.95: []}
        for seed in range(12):
            full = _random_walks(rng, series=40, length=150)
            history, future = [values[:-14] for values in full], np.vstack([values[-14:] for values in full])
            result = forecast_panel_with_intervals(history, horizon=14, period=7, methods=SIMPLE, seed=seed)
            for level in inside:
                bounds = result["intervals"][f"{level:.2f}"]
                inside[level].append(np.mean((future >= bounds["lower"]) & (future <= bounds["upper"])))
        self.assertTrue(0.74 <= np.mean(inside[0.8]) <= 0.87, np.mean(inside[0.8]))
        self.assertTrue(0.91 <= np.mean(inside[0.95]) <= 0.99, np.mean(inside[0.95]))

    def test_the_check_does_not_count_open_intervals(self):
        full = _random_walks(np.random.default_rng(0), series=4, length=80)
        result = forecast_panel_with_intervals(full, horizon=7, period=7, windows=3, methods=SIMPLE)
        self.assertEqual(result["check"]["calibration_scores_per_step"], 8)
        self.assertNotIn("0.95", result["check"]["coverage"])
        self.assertEqual(result["check"]["unchecked_levels"], [0.95])

    def test_bounds_are_ordered_and_cut_at_zero(self):
        full = _random_walks(np.random.default_rng(1), series=30, length=120)
        result = forecast_panel_with_intervals(full, horizon=7, period=7, methods=SIMPLE)
        narrow, wide = result["intervals"]["0.80"], result["intervals"]["0.95"]
        self.assertTrue(np.all(wide["lower"] <= narrow["lower"]) and np.all(narrow["lower"] <= result["point"]))
        self.assertTrue(np.all(result["point"] <= narrow["upper"]) and np.all(narrow["upper"] <= wide["upper"]))
        self.assertTrue(np.all(wide["lower"] >= 0))

    def test_global_model_is_used_only_when_reliably_better(self):
        rng = np.random.default_rng(0)
        simple = rng.uniform(1.0, 2.0, 40)
        methods = ("naive", "global_gbm")
        worse = {"naive": simple, "global_gbm": simple * rng.uniform(0.9, 1.1, 40)}
        better = {"naive": simple, "global_gbm": simple * 0.7}
        self.assertEqual(_choose(worse, methods, 0)[0], "naive")
        self.assertEqual(_choose(better, methods, 0)[0], "global_gbm")

    def test_global_model_trains_on_series_shorter_than_its_season(self):
        frame = _case("retail_store_weeks")
        panel = [group["Weekly_Sales"].to_numpy()[:28] for _, group in frame.groupby("Store")]
        forecasts, _ = _quiet(global_forecast, panel, 8, default_settings(8, 52))
        self.assertEqual(len(forecasts), 12)


class HorizonTest(unittest.TestCase):
    def test_horizons_in_english_and_russian(self):
        cases = {("next 8 weeks", "weekly"): 8, ("на месяц вперёд", "daily"): 30, ("через две недели", "daily"): 14,
                 ("next quarter", "weekly"): 13, ("tomorrow", "hourly"): 24, ("на 30 дней", "daily"): 30,
                 ("a 12-week outlook", "weekly"): 12, ("next month", "monthly"): 1}
        for (question, resolution), steps in cases.items():
            with self.subTest(question=question):
                self.assertEqual(parse_horizon(question, resolution)[0], steps)
        self.assertIsNone(parse_horizon("forecast sales", "daily"))


class TaskTest(unittest.TestCase):
    def _run(self, frame, question, **options):
        return _quiet(run_panel_forecast, frame, _quiet(profile_data, frame, prompt=question), question, **options)

    def test_forecast_for_every_store(self):
        frame = _case("retail_store_weeks")
        report = self._run(frame, "What will each store sell in the next 8 weeks?")
        json.dumps(report, allow_nan=False)
        self.assertEqual((report["status"], report["target"], report["units"], report["horizon"]),
                         ("ok", "Weekly_Sales", 12, 8))
        self.assertEqual(report["horizon_source"], "question")
        gaps = np.diff(pd.to_datetime(report["dates"])).astype("timedelta64[D]").astype(int)
        self.assertTrue(np.all(gaps == 7))
        self.assertEqual(pd.Timestamp(report["dates"][0]) - pd.Timestamp(report["last_observed"]), pd.Timedelta(days=7))
        row = report["forecasts"][0]
        self.assertEqual(len(row["point"]), 8)
        self.assertTrue(all(low <= point <= high for low, point, high in zip(row["lower_80"], row["point"], row["upper_80"])))

    def test_asks_which_measure_when_several_fit(self):
        report = self._run(_case("football_players"), "Forecast every player for next month")
        self.assertEqual(report["status"], "needs_target")
        self.assertEqual(set(report["candidates"]), {"minutes", "distance_km", "sprints"})

    def test_incomplete_series_are_left_out_and_counted(self):
        frame = _case("russian_shop_sales")
        frame = frame[~((frame["магазин"] == "Тула") & (frame["дата"] == "2025-02-01"))]
        frame = frame[~((frame["магазин"] == "Пермь") & (frame["дата"] >= "2025-03-25"))]
        report = self._run(frame, "Спрогнозируй продажи по каждому магазину на неделю вперёд")
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["units"], 3)
        self.assertEqual(report["dropped"], {"missing_periods": 1, "ended_early": 1})

    def test_too_long_horizon_is_refused_with_one_that_fits(self):
        report = self._run(_case("retail_store_weeks"), "Forecast weekly sales for each store for the next 2 years")
        self.assertEqual(report["status"], "insufficient_data")
        self.assertLess(report["longest_horizon"], report["horizon"])


class DashboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = _case("football_players")
        with mock.patch("vibedash.generator_bridge.AnomalySegmentationEngine") as patterns:
            patterns.return_value.analyze.return_value = {"status": "insufficient_data"}
            cls.data = _quiet(generate_dashboard_data, frame, VizSpec(title="Players"),
                              prompt="Forecast sprints for every player for the next 4 weeks")
            cls.other = _quiet(generate_dashboard_data, frame, VizSpec(title="Players"),
                               prompt="Is distance related to sprints?")

    def test_the_router_runs_the_forecast(self):
        self.assertEqual(self.data["task_route"]["task"], "forecast_panel")
        self.assertEqual(self.data["panel_forecast"]["status"], "ok")
        self.assertNotIn("panel_forecast", self.other)

    def test_the_forecast_has_a_finding_with_coverage_checks(self):
        finding = next(item for item in self.data["findings"]["findings"] if item["engine"] == "panel_forecast")
        self.assertEqual(finding["status"], "answered")
        self.assertTrue(any("interval coverage" in check["name"] for check in finding["checks"]))
        self.assertNotIn("Point forecasts only: no prediction intervals.", finding["limitations"])

    def test_the_report_has_a_forecast_section(self):
        app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
        install_i18n(app)
        for endpoint in ["analysis_history", "decision_cases", "export", "audit_report", "index"]:
            app.add_url_rule("/" + endpoint, endpoint="vibedash." + endpoint, view_func=lambda: "")
        report = build_audit_report_context({"dashboard_data": self.data, "prompt": "x"})
        with app.test_request_context("/"):
            html = render_template("vibedash_audit_report.html", report=report, report_css="")
        self.assertIn("Forecast for every series", html)
        self.assertIn("80%:", html)


class AdapterTest(unittest.TestCase):
    def test_unanswered_reports(self):
        finding = panel_forecast_findings({"status": "needs_target", "summary": "Which measure?"})[0]
        self.assertEqual((finding.status, finding.verdict, finding.headline), ("blocked", "not_answered", "Which measure?"))

    def test_forecast_without_a_model_comparison_is_observed(self):
        full = _random_walks(np.random.default_rng(2), series=20, length=100)
        result = forecast_panel_with_intervals(full, horizon=7, period=7, methods=SIMPLE)
        report = {"status": "ok", "summary": "A forecast.", "method": result["method"], "best_baseline": None,
                  "comparisons": {}, "check": result["check"], "target": "sales"}
        finding = panel_forecast_findings(report)[0]
        self.assertEqual((finding.verdict, finding.evidence), ("observed", "weak"))
        self.assertTrue(finding.checks)


if __name__ == "__main__":
    unittest.main()
