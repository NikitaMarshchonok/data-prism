"""Fixes found by the blind exam (``vibedash/holdout_cases.py``), each rebuilt on a small table.

The exam itself needs the network (``evaluate_real_data.py --holdout``); these tests keep each cause
fixed in CI without downloading anything.
"""

import unittest
import warnings

import numpy as np
import pandas as pd

from src.column_semantics import profile_dataframe_columns
from src.model_selection import choose_scheme, select_model
from src.repeated_entities import detect_entity_column
from src.table_reader import convert_decimal_years, read_table
from vibedash import statistical_engine
from vibedash.holdout_cases import CASES, DATASETS, WRITTEN
from vibedash.real_data_cases import DATASETS as DEVELOPMENT
from vibedash.real_data_cases import Case, score

warnings.simplefilter("ignore")


def _roles(frame):
    return {column: profile["role"] for column, profile in profile_dataframe_columns(frame).items()}


class ExamTests(unittest.TestCase):
    def test_the_exam_is_separate_from_the_development_set(self):
        self.assertEqual(WRITTEN, "2026-12-12")
        self.assertGreaterEqual(len(CASES), 29)
        self.assertFalse(set(DATASETS) & set(DEVELOPMENT))
        self.assertFalse({item.url for item in DATASETS.values()} & {item.url for item in DEVELOPMENT.values()})
        for case in CASES:
            self.assertIn(case.dataset, DATASETS)
        self.assertTrue(all(len(item.sha256) == 64 and item.url.startswith("https://") for item in DATASETS.values()))

    def test_the_verdict_is_scored(self):
        case = Case("cars", "Is dist related to speed?", "associations", "dist", also="speed",
                    verdict="association", sign=1)
        right = {"task": "associations", "route_status": "routed", "headline": "dist and speed move together",
                 "caution": "", "answer_subjects": [["speed", "dist"]], "answer_verdicts": ["association"],
                 "answer_effects": [{"estimate": 0.8, "scale": "correlation"}]}
        self.assertEqual(score(case, right), "correct")
        self.assertEqual(score(case, dict(right, answer_verdicts=["no_reliable_difference"])), "wrong")
        self.assertEqual(score(case, dict(right, answer_effects=[{"estimate": -0.8, "scale": "correlation"}])), "wrong")
        season = Case("nottem", "Does value follow a seasonal cycle?", "trends", "value", verdict="detected",
                      anywhere=True)
        cycle = dict(right, task="trends", answer_subjects=[["value"], ["value"]],
                     answer_verdicts=["no_reliable_difference", "detected"])
        self.assertEqual(score(season, cycle), "correct")


class DecimalYearTests(unittest.TestCase):
    def test_r_time_series_exports_become_monthly_and_quarterly_dates(self):
        months = pd.DataFrame({"time": 1920 + np.arange(24) / 12, "value": np.arange(24.0)})
        frame, converted = convert_decimal_years(months)
        self.assertEqual(converted, ["time"])
        self.assertEqual(str(frame["time"].iloc[0].date()), "1920-01-01")
        self.assertEqual(str(frame["time"].iloc[13].date()), "1921-02-01")
        quarters = pd.DataFrame({"time": 1960 + np.arange(8) / 4, "value": np.arange(8.0)})
        frame, _ = convert_decimal_years(quarters)
        self.assertEqual([str(value.date()) for value in frame["time"].iloc[:5]],
                         ["1960-01-01", "1960-04-01", "1960-07-01", "1960-10-01", "1961-01-01"])

    def test_ordinary_numbers_are_left_alone(self):
        cases = {
            "whole years": pd.DataFrame({"year": [1871, 1872, 1873, 1874], "flow": [1.0, 2.0, 3.0, 4.0]}),
            "not a time name": pd.DataFrame({"price": 1920 + np.arange(12) / 12, "flow": np.arange(12.0)}),
            "seconds": pd.DataFrame({"time": [0.5, 1.25, 2.0, 3.75], "flow": [1.0, 2.0, 3.0, 4.0]}),
            "odd fractions": pd.DataFrame({"time": [1920.37, 1920.61, 1921.02, 1921.9], "flow": [1.0, 2.0, 3.0, 4.0]}),
        }
        for name, frame in cases.items():
            with self.subTest(name):
                self.assertEqual(convert_decimal_years(frame)[1], [])

    def test_the_reader_reports_it(self):
        csv = "rownames,time,value\n" + "\n".join(f"{i + 1},{1973 + i / 12},{9000 + i}" for i in range(24))
        result = read_table(csv.encode())
        self.assertEqual(result.report.get("decimal_dates"), ["time"])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result.frame["time"]))


class RoleTests(unittest.TestCase):
    def test_a_rank_of_titles_is_a_category_and_a_numeric_rank_is_a_position(self):
        frame = pd.DataFrame({"rank": ["Prof", "AsstProf", "AssocProf"] * 20, "salary": np.arange(60.0) * 1000,
                              "place": np.arange(60)})
        self.assertEqual(_roles(frame)["rank"], "category")
        self.assertEqual(_roles(frame.assign(rank=np.arange(1, 61)))["rank"], "identifier")

    def test_consecutive_measures_are_not_row_numbers(self):
        women = pd.DataFrame({"height": np.arange(58, 73), "weight": 115 + 3.45 * np.arange(15)})
        self.assertEqual(_roles(women)["height"], "measure")
        self.assertEqual(_roles(women.assign(row=np.arange(1, 16)))["row"], "identifier")

    def test_a_yes_no_column_named_like_an_entity_is_not_an_entity(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame({"student": rng.choice(["Yes", "No"], 400), "balance": rng.normal(800, 200, 400)})
        self.assertIsNone(detect_entity_column(frame, profile_dataframe_columns(frame)))
        many = frame.assign(student=[f"s{i % 40}" for i in range(400)])
        self.assertIsNotNone(detect_entity_column(many, profile_dataframe_columns(many)))


class SplitTests(unittest.TestCase):
    def test_too_few_units_fall_back_to_random_rows(self):
        frame = pd.DataFrame({"unit": ["a", "b"] * 50, "y": np.arange(100)})
        scheme, reason = choose_scheme(frame, group_column="unit")
        self.assertEqual(scheme, "random")
        self.assertIn("only 2 units", reason)
        self.assertEqual(choose_scheme(frame.assign(unit=[f"u{i % 10}" for i in range(100)]), group_column="unit")[0],
                         "group")

    def test_prediction_with_a_two_value_group_runs(self):
        rng = np.random.default_rng(1)
        balance = rng.normal(800, 400, 600)
        frame = pd.DataFrame({"student": rng.choice(["Yes", "No"], 600), "balance": balance,
                              "default": np.where(balance + rng.normal(0, 200, 600) > 1500, "Yes", "No")})
        report = select_model(frame, "default", group_column="student")
        self.assertEqual(report["status"], "ok", report.get("summary"))


class HeavyTailTests(unittest.TestCase):
    Engine = statistical_engine.StatisticalValidationEngine

    def test_heavy_tailed_positive_measures_are_compared_on_the_log_scale(self):
        rng = np.random.default_rng(0)
        self.assertTrue(self.Engine._log_scale([rng.lognormal(0, 2, 40), rng.lognormal(0, 2, 60)]))
        self.assertFalse(self.Engine._log_scale([rng.normal(10, 1, 40), rng.normal(10, 1, 60)]))
        self.assertFalse(self.Engine._log_scale([rng.lognormal(0, 2, 40), -rng.lognormal(0, 2, 60)]))

    def test_log_scale_keeps_false_alarms_and_finds_the_difference(self):
        rng = np.random.default_rng(3)
        welch = statistical_engine.welch_independent_summary
        alarms = hits = 0
        for _ in range(400):
            same = rng.lognormal(0, 2, 40), rng.lognormal(0, 2, 60)
            alarms += welch(np.log(same[0]), np.log(same[1])).p_value < 0.05
            shifted = rng.lognormal(0, 2, 40), rng.lognormal(1, 2, 60)
            hits += welch(np.log(shifted[0]), np.log(shifted[1])).p_value < 0.05
        self.assertLess(alarms / 400, 0.08)
        self.assertGreater(hits / 400, 0.5)

    def test_the_engine_reports_the_scale(self):
        rng = np.random.default_rng(5)
        frame = pd.DataFrame({"method": np.repeat(["a", "b", "c"], 60),
                              "period": np.concatenate([rng.lognormal(mean, 2, 60) for mean in (0, 1.5, 0)])})
        report = self.Engine(frame, column_profiles=profile_dataframe_columns(frame)).analyze()
        test = next(item for item in report["tests"] if item["columns"] == ["period", "method"])
        self.assertIn("log values", test["method"])
        self.assertEqual(test["estimates"]["scale"], "log")
        self.assertTrue(test["significant"])
        self.assertTrue(any("heavy-tailed" in text for text in test["limitations"]))


if __name__ == "__main__":
    unittest.main()
