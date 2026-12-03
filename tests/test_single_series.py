import json
import unittest

import numpy as np
import pandas as pd
from scipy import stats

from src.serial_windows import contrast_levels, full_rank, series_windows, window_inputs
from vibedash.decision_brief import build_decision_brief
from vibedash.group_quality import _daily_series, _monthly_series, _weekly_series, evaluate_single_series
from vibedash.plain_language import explain_statistics
from vibedash.segment_time_engine import SegmentTimeEngine
from vibedash.statistical_engine import StatisticalValidationEngine
from vibedash.temporal_engine import TemporalAnalysisEngine


def _orders(rng, days=120):
    rows = []
    for day in range(days):
        for hour in np.sort(rng.uniform(8.0, 22.0, int(rng.integers(6, 12)))):
            rows.append((
                pd.Timestamp("2025-03-01") + pd.Timedelta(days=day) + pd.Timedelta(hours=float(hour)),
                rng.choice(["App", "Web"]),
                float(rng.gamma(2.0, 30.0)),
            ))
    return pd.DataFrame(rows, columns=["Ordered at", "Channel", "Amount"])


class SeriesWindowTests(unittest.TestCase):
    def test_window_grain_follows_the_length_of_the_history(self):
        rng = np.random.default_rng(1)
        cases = [
            (_daily_series(rng), "Date", "daily", "month", {"trend", "yearly season", "day of week"}),
            (_daily_series(rng, days=120), "Date", "daily", "week", {"trend", "day of week"}),
            (_weekly_series(rng), "Date", "weekly", "quarter", {"trend", "yearly season"}),
            (_monthly_series(rng), "Month", "monthly", "year", {"trend", "yearly season"}),
            (_orders(rng), "Ordered at", "sub-daily", "week", {"trend", "day of week"}),
        ]
        for frame, column, resolution, grain, patterns in cases:
            with self.subTest(grain=grain, resolution=resolution):
                design = series_windows(frame, column)
                self.assertEqual(design["resolution"], resolution)
                self.assertEqual(design["grain"], grain)
                self.assertGreaterEqual(design["usable_windows"], 8)
                self.assertEqual(set(design["patterns"]), patterns)

    def test_short_or_coarse_histories_have_no_windows(self):
        rng = np.random.default_rng(2)
        self.assertIsNone(series_windows(_daily_series(rng, days=40), "Date"))
        self.assertIsNone(series_windows(pd.DataFrame({"Year": np.arange(1990, 2025)}), "Year"))
        same_day = pd.DataFrame({"Date": [pd.Timestamp("2025-01-01")] * 100})
        self.assertIsNone(series_windows(same_day, "Date"))

    def test_rows_without_a_date_are_left_out(self):
        frame = _daily_series(np.random.default_rng(3))
        frame.loc[frame.index[:5], "Date"] = pd.NaT
        design = series_windows(frame, "Date")
        mask, windows, nuisance = window_inputs(design, frame.index)
        self.assertEqual(design["rows_without_time"], 5)
        self.assertEqual(int((~mask).sum()), 5)
        self.assertEqual(len(windows), len(nuisance))

    def test_nuisance_columns_are_reduced_to_full_rank(self):
        frame = _weekly_series(np.random.default_rng(4))
        design = series_windows(frame, "Date")
        _, windows, nuisance = window_inputs(design, frame.index)
        reduced = full_rank(np.column_stack([nuisance, nuisance[:, :1], np.ones(len(nuisance))]), windows)
        self.assertEqual(reduced.shape[1], nuisance.shape[1])

    def test_levels_need_windows_shared_with_another_level(self):
        labels = np.array(["A", "A", "B", "B", "A", "C", "C", "C"])
        windows = np.array([0, 0, 0, 1, 1, 2, 2, 2])
        self.assertEqual(contrast_levels(labels, windows, ["A", "B", "C"], 2), ["A", "B"])


class SingleSeriesEngineTests(unittest.TestCase):
    def test_a_shared_trend_is_not_reported_as_a_relationship(self):
        frame = _daily_series(np.random.default_rng(5))
        report = StatisticalValidationEngine(frame).analyze(max_results=20)
        test = next(item for item in report["tests"] if item["columns"] == ["Revenue", "Visitors"])
        # A row-level test calls this pooled correlation highly significant.
        self.assertLess(stats.pearsonr(frame["Revenue"], frame["Visitors"])[1], 1e-3)
        self.assertLess(abs(test["effect_size"]["value"]), 0.15)
        self.assertEqual(test["effect_size"]["value"], test["estimates"]["within_window_r"])
        self.assertFalse(test["significant"])
        self.assertIn("Within-month correlation", test["method"])
        self.assertIn("would read r=", test["limitations"][0])
        self.assertEqual(test["estimates"]["window_count"], 12)
        json.dumps(report, allow_nan=False)

    def test_report_describes_the_design(self):
        report = StatisticalValidationEngine(_daily_series(np.random.default_rng(6))).analyze()
        design = report["design"]
        self.assertEqual(design["unit"], "time_window")
        self.assertEqual(design["window_grain"], "month")
        self.assertEqual(design["usable_windows"], 12)
        self.assertIn(["Revenue", "Promo"], design["tested_pairs"])
        self.assertIn("as one series", report["summary"])
        self.assertTrue(any("Errors are clustered by month" in note for note in report["methodology_notes"]))

    def test_a_promotion_lift_is_found_within_months(self):
        report = StatisticalValidationEngine(_daily_series(np.random.default_rng(7), lift=0.8)).analyze(max_results=20)
        test = next(item for item in report["tests"] if item["columns"] == ["Revenue", "Promo"])
        self.assertTrue(test["significant"])
        self.assertEqual(test["method"], "Mean difference within months, month-clustered (CR2; trend, season, weekday removed)")
        self.assertGreater(test["estimates"]["group_b_mean"], test["estimates"]["group_a_mean"])
        self.assertIn("group_a_windows", test["estimates"])

    def test_weekend_promotions_do_not_look_like_a_lift(self):
        flagged = 0
        for seed in range(20):
            frame = _daily_series(np.random.default_rng(100 + seed), promo="weekend")
            report = StatisticalValidationEngine(frame).analyze(max_results=20)
            test = next((item for item in report["tests"] if item["columns"] == ["Revenue", "Promo"]), None)
            flagged += bool(test and test["significant"])
        self.assertLessEqual(flagged, 3)

    def test_a_column_that_only_changes_between_windows_is_not_tested(self):
        frame = _daily_series(np.random.default_rng(8))
        frame["Half"] = np.where(frame["Date"].dt.month <= 6, "H1", "H2")
        report = StatisticalValidationEngine(frame).analyze(max_results=50)
        self.assertFalse(any("Half" in test["columns"] for test in report["tests"]))
        self.assertTrue(any(note.startswith("Half was not tested") for note in report["methodology_notes"]))

    def test_groups_side_by_side_on_the_same_day_are_left_to_the_segment_comparison(self):
        frame = _orders(np.random.default_rng(9))
        report = StatisticalValidationEngine(frame).analyze(max_results=20)
        self.assertEqual(report["design"]["unit"], "time_window")
        self.assertFalse(any("Channel" in test["columns"] for test in report["tests"]))
        self.assertTrue(any(note.startswith("Channel was compared in the segment comparison") for note in report["methodology_notes"]))

    def test_segment_comparison_skips_pairs_already_tested(self):
        frame = _daily_series(np.random.default_rng(10))
        frame["Weather"] = np.random.default_rng(11).choice(["Sun", "Rain", "Cloud"], len(frame))
        validation = StatisticalValidationEngine(frame).analyze(max_results=50)
        temporal = TemporalAnalysisEngine(frame).analyze()
        alone = SegmentTimeEngine(frame, temporal).analyze()
        together = SegmentTimeEngine(frame, temporal, statistical_validation=validation).analyze()
        tested = {frozenset(pair) for pair in validation["design"]["tested_pairs"]}
        self.assertTrue(any(frozenset((test["measure"], test["segment_column"])) in tested for test in alone["tests"]))
        self.assertFalse(any(frozenset((test["measure"], test["segment_column"])) in tested for test in together.get("tests") or []))

    def test_plain_explanation_mentions_comparing_within_the_window(self):
        report = StatisticalValidationEngine(_daily_series(np.random.default_rng(12))).analyze()
        meaning = explain_statistics(report)["meaning"]
        self.assertIn("compared only with other days of the same month", meaning)
        self.assertIn("12 months", meaning)

    def test_short_series_explain_what_is_missing(self):
        report = StatisticalValidationEngine(_daily_series(np.random.default_rng(13), days=40)).analyze()
        self.assertEqual(report["status"], "inference_withheld")
        self.assertTrue(report["series_too_short"])
        self.assertIn("history is too short", report["summary"])
        self.assertIn("history is too short", explain_statistics(report)["headline"])
        brief = build_decision_brief({"statistical_validation": report}, {})
        self.assertTrue(any(item["title"].startswith("Collect a longer history") for item in brief["priorities"]))


class SingleSeriesQualityGateTests(unittest.TestCase):
    def test_false_alarms_and_detection_meet_thresholds(self):
        report = evaluate_single_series(seeds=150)
        failed = [item for item in report["scenarios"] if not item["passed"]]
        self.assertEqual(failed, [])
        for item in report["scenarios"]:
            if item["metric"] == "false_alarm":
                self.assertGreater(item["naive_rate"], 0.25, item["name"])


if __name__ == "__main__":
    unittest.main()
