import json
import unittest

import numpy as np
import pandas as pd

from src.repeated_entities import panel_periods
from vibedash.group_quality import _players_by_match, evaluate_entities_over_time
from vibedash.plain_language import explain_statistics
from vibedash.segment_time_engine import SegmentTimeEngine
from vibedash.statistical_engine import MIN_ENTITIES, StatisticalValidationEngine
from vibedash.temporal_engine import TemporalAnalysisEngine


def _codes(frame, column):
    return pd.Series(pd.factorize(frame[column])[0], index=frame.index)


def _shared_trend(rng, players=24, matches=30):
    dates = pd.date_range("2025-01-04", periods=matches, freq="7D")
    trend = np.linspace(0.0, 3.0, matches)[None, :]
    return pd.DataFrame({
        "Player": np.repeat([f"P{index}" for index in range(players)], matches),
        "Date": np.tile(dates, players),
        "Sprints": (trend + rng.normal(0, 0.5, (players, matches))).ravel(),
        "Passes": (trend + rng.normal(0, 0.5, (players, matches))).ravel(),
    })


class PanelPeriodTests(unittest.TestCase):
    def test_balanced_panels_use_the_exact_date(self):
        frame = _players_by_match(np.random.default_rng(1))
        panel = panel_periods(frame, "Date", _codes(frame, "Player"))
        self.assertEqual(panel["grain"], "exact")
        self.assertEqual(panel["periods"], 25)
        self.assertGreaterEqual(panel["covered_share"], 0.9)

    def test_irregular_visits_move_to_a_coarser_period(self):
        rng = np.random.default_rng(2)
        rows = []
        for patient in range(20):
            for day in rng.choice(365, 8, replace=False):
                rows.append((f"PT{patient}", pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(day))))
        frame = pd.DataFrame(rows, columns=["patient", "visit"])
        panel = panel_periods(frame, "visit", _codes(frame, "patient"))
        self.assertIn(panel["grain"], {"week", "month"})

    def test_entities_that_are_never_observed_together_have_no_periods(self):
        frame = pd.DataFrame({
            "Store": np.repeat([f"S{index}" for index in range(10)], 12),
            "Date": np.concatenate([pd.date_range(f"{2000 + index}-01-01", periods=12, freq="MS") for index in range(10)]),
        })
        self.assertIsNone(panel_periods(frame, "Date", _codes(frame, "Store")))

    def test_integer_seasons_and_missing_times(self):
        frame = pd.DataFrame({
            "Player": np.tile([f"P{index}" for index in range(10)], 6),
            "Season": np.repeat([2019, 2020, 2021, 2022, 2023, None], 10),
        })
        panel = panel_periods(frame, "Season", _codes(frame, "Player"))
        self.assertEqual(panel["grain"], "exact")
        self.assertEqual(panel["rows_without_time"], 10)
        self.assertEqual(panel["codes"].nunique(), 5 + 10)


class EntitiesOverTimeEngineTests(unittest.TestCase):
    def test_entities_followed_over_time_are_tested_within_periods(self):
        report = StatisticalValidationEngine(_players_by_match(np.random.default_rng(3))).analyze(max_results=20)
        self.assertEqual(report["status"], "ok")
        design = report["design"]
        self.assertEqual(design["unit"], "entity_time")
        self.assertEqual(design["entity_column"], "Player")
        self.assertEqual(design["time_column"], "Date")
        self.assertEqual(design["period_grain"], "exact")
        self.assertIn("Date", report["summary"])
        for test in report["tests"]:
            self.assertFalse({"Player", "Date"} & set(test["columns"]))
            self.assertIn("period", test["method"])
        json.dumps(report)

    def test_a_shared_trend_is_not_reported_as_a_relationship(self):
        frame = _shared_trend(np.random.default_rng(4))
        pooled = np.corrcoef(frame["Sprints"], frame["Passes"])[0, 1]
        test = StatisticalValidationEngine(frame).analyze()["tests"][0]
        self.assertGreater(pooled, 0.7)
        self.assertLess(abs(test["estimates"]["within_period_r"]), 0.1)
        self.assertEqual(test["effect_size"]["value"], test["estimates"]["within_period_r"])
        self.assertFalse(test["significant"])
        self.assertIn("pooled r=", test["limitations"][0])

    def test_columns_set_for_a_whole_team_at_once_are_not_tested(self):
        rng = np.random.default_rng(5)
        frame = _players_by_match(rng)
        home = {(team, date): rng.choice(["Home", "Away"]) for team in ("Red", "Blue") for date in frame["Date"].unique()}
        frame["Venue"] = [home[(team, date)] for team, date in zip(frame["Team"], frame["Date"])]
        report = StatisticalValidationEngine(frame).analyze(max_results=50)
        self.assertTrue(report["tests"])
        self.assertTrue(all("Venue" not in test["columns"] for test in report["tests"]))
        self.assertTrue(any(note.startswith("Venue was not tested") for note in report["methodology_notes"]))

    def test_dated_rows_without_an_entity_are_tested_as_one_series(self):
        rng = np.random.default_rng(6)
        frame = pd.DataFrame({
            "Date": pd.date_range("2025-01-01", periods=200),
            "Revenue": rng.normal(100, 10, 200),
            "Visitors": rng.normal(50, 5, 200),
        })
        report = StatisticalValidationEngine(frame).analyze()
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["design"]["unit"], "time_window")
        short = StatisticalValidationEngine(frame.iloc[:40]).analyze()
        self.assertEqual(short["reason"], "temporal_design_unverified")
        self.assertTrue(short["series_too_short"])
        self.assertTrue(any("no column here repeats an entity" in note for note in short["methodology_notes"]))

    def test_entities_never_observed_together_stay_withheld(self):
        rng = np.random.default_rng(7)
        frame = pd.DataFrame({
            "Store": np.repeat([f"S{index}" for index in range(10)], 12),
            "Date": np.concatenate([pd.date_range(f"{2000 + index}-01-01", periods=12, freq="MS") for index in range(10)]),
            "Revenue": rng.normal(100, 10, 120),
            "Visitors": rng.normal(50, 5, 120),
        })
        report = StatisticalValidationEngine(frame).analyze()
        self.assertEqual(report["reason"], "temporal_design_unverified")
        self.assertTrue(any("rarely observed in the same period" in note for note in report["methodology_notes"]))

    def test_dated_data_with_too_few_entities_is_withheld(self):
        frame = _players_by_match(np.random.default_rng(8))
        frame = frame[frame["Player"].isin([f"P{index}" for index in range(MIN_ENTITIES - 2)])]
        report = StatisticalValidationEngine(frame).analyze()
        self.assertEqual(report["reason"], "too_few_entities")

    def test_plain_explanation_mentions_comparing_within_periods(self):
        report = StatisticalValidationEngine(_players_by_match(np.random.default_rng(9))).analyze()
        self.assertIn("within the same date", explain_statistics(report)["meaning"])

    def test_segments_over_time_leave_groups_of_entities_to_clustered_tests(self):
        frame = _players_by_match(np.random.default_rng(10))
        temporal = TemporalAnalysisEngine(frame).analyze()
        segments = SegmentTimeEngine(frame, temporal).analyze()
        self.assertTrue(all(test.get("segment_column") != "Team" for test in segments.get("tests") or []))
        self.assertIn("entity-clustered", segments["summary"])


class EntitiesOverTimeQualityGateTests(unittest.TestCase):
    def test_false_alarms_and_detection_meet_thresholds(self):
        report = evaluate_entities_over_time(seeds=150)
        failed = [item for item in report["scenarios"] if not item["passed"]]
        self.assertEqual(failed, [])
        for item in report["scenarios"]:
            if item["metric"] == "false_alarm":
                self.assertGreater(item["naive_rate"], 0.25, item["name"])


if __name__ == "__main__":
    unittest.main()
