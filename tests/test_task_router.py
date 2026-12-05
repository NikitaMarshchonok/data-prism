import json
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

from src.core.catalog import TASKS
from vibedash.change_effect_engine import parse_change_dates
from vibedash.data_profile import profile_data
from vibedash.data_profile_cases import CASES
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.spec import VizSpec
from vibedash.task_router import ROUTE_CONTRACT, STATUSES, route_task, safe_route_task
from vibedash.task_router_cases import (
    ALL_CASES, FIRST_RUN_SCORES, HOLDOUT_2_CASES, HOLDOUT_CASES, ROUTE_CASES, evaluate,
)

#: Every set has been used to fix the rules, so it is a regression check now;
#: FIRST_RUN_SCORES keeps the honest estimate on new wording.
MIN_ACCURACY = 0.95
MAX_WRONG_ROUTE_SHARE = 0.02


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _profile(name, question=""):
    case = next(case for case in CASES if case.name == name)
    return _quiet(profile_data, case.build(np.random.default_rng(0)), prompt=question)


class EvaluationSetTest(unittest.TestCase):
    def test_the_set_is_large_and_covers_every_task_and_status(self):
        self.assertGreaterEqual(len(ALL_CASES), 50)
        self.assertEqual({case.task for case in ALL_CASES} - {None}, set(TASKS))
        self.assertEqual({case.status for case in ALL_CASES}, set(STATUSES))
        self.assertTrue(any(any("а" <= letter <= "я" for letter in case.question.lower()) for case in ALL_CASES))
        self.assertEqual(len({(case.question, case.data, case.explicit) for case in ALL_CASES}), len(ALL_CASES))

    def test_router_meets_the_threshold(self):
        for seed in (0, 1):
            with self.subTest(seed=seed):
                report = _quiet(evaluate, seed=seed)
                self.assertGreaterEqual(report["accuracy"], MIN_ACCURACY, report["failures"])
                self.assertLessEqual(report["wrong_routes"] / report["cases"], MAX_WRONG_ROUTE_SHARE,
                                     report["failures"])

    def test_first_run_scores_are_kept(self):
        self.assertEqual(FIRST_RUN_SCORES["holdout"]["cases"], len(HOLDOUT_CASES))
        self.assertEqual(FIRST_RUN_SCORES["holdout_2"]["cases"], len(HOLDOUT_2_CASES))
        self.assertGreater(len(ROUTE_CASES), len(HOLDOUT_CASES))


class RouteRulesTest(unittest.TestCase):
    def test_routes_are_strict_json_with_known_values(self):
        profile = _profile("retail_store_weeks")
        for question in ("", "Forecast each store", "Why did sales drop?", "Hello"):
            route = route_task(profile, question)
            json.dumps(route, allow_nan=False)
            self.assertEqual(route["contract"], ROUTE_CONTRACT)
            self.assertIn(route["status"], STATUSES)
            self.assertTrue(route["task"] is None or route["task"] in TASKS)

    def test_explicit_choice_wins_over_the_question(self):
        route = route_task(_profile("retail_store_weeks"), "Why did sales drop?", task="trends")
        self.assertEqual((route["task"], route["source"]), ("trends", "explicit"))

    def test_forecast_variant_follows_the_data(self):
        self.assertEqual(route_task(_profile("retail_store_weeks"), "Forecast sales")["task"], "forecast_panel")
        self.assertEqual(route_task(_profile("saas_daily_metrics"), "Forecast sales")["task"], "forecast_series")

    def test_routes_name_engines_and_where_they_run(self):
        route = route_task(_profile("retail_store_weeks"), "Forecast each store")
        self.assertEqual([engine["name"] for engine in route["engines"]], ["panel_forecast"])
        self.assertEqual(route["engines"][0]["availability"], "dashboard")
        self.assertEqual(route_task(_profile("saas_daily_metrics"), "")["workflow_task"], "descriptive_analysis")

    def test_unsupported_data_offers_what_the_data_can_answer(self):
        route = route_task(_profile("bank_loans"), "Did version B win?")
        self.assertEqual(route["status"], "not_supported_by_data")
        self.assertIn("associations", route["alternatives"])
        self.assertNotIn("experiment", route["alternatives"])

    def test_two_main_questions_ask_which_first(self):
        route = route_task(_profile("retail_store_weeks"), "Forecast sales and tell me why they dropped")
        self.assertEqual(route["status"], "needs_clarification")
        self.assertEqual(route["alternatives"], ["forecast", "change_drivers"])

    def test_staggered_variants_are_not_an_experiment(self):
        days = pd.date_range("2025-01-01", periods=60, freq="D")
        frame = pd.DataFrame({"date": np.repeat(days, 50).strftime("%Y-%m-%d"),
                              "variant": np.repeat(["control"] * 30 + ["treatment"] * 30, 50),
                              "converted": np.random.default_rng(0).integers(0, 2, 3000)})
        route = route_task(_quiet(profile_data, frame), "Which variant won?")
        self.assertEqual(route["status"], "not_supported_by_data")
        self.assertIn("different times", route["reasons"][-1])

    def test_confirmed_target_beats_the_question(self):
        profile = dict(_profile("bank_loans"), target="income")
        route = route_task(profile, "Which clients will default?")
        self.assertEqual((route["target"], route["target_source"]), ("income", "confirmed"))

    def test_russian_stems_do_not_match_inside_words(self):
        route = route_task(_profile("customer_survey"), "Отличается ли удовлетворённость между возрастными группами?")
        self.assertEqual(route["task"], "associations")

    def test_ordinal_dates_are_read(self):
        self.assertEqual(str(parse_change_dates("since May 1st 2025")[0]["date"].date()), "2025-05-01")
        self.assertEqual(str(parse_change_dates("from the 3rd of March 2024")[0]["date"].date()), "2024-03-03")

    def test_failure_gives_an_error_route(self):
        with mock.patch("vibedash.task_router.route_task", side_effect=RuntimeError("boom")):
            route = safe_route_task({}, "Forecast")
        self.assertTrue(route["error"])
        self.assertIn("boom", route["reasons"][0])


class DashboardTest(unittest.TestCase):
    def test_dashboard_carries_the_route(self):
        case = next(case for case in CASES if case.name == "promotion_question")
        with mock.patch("vibedash.generator_bridge.AnomalySegmentationEngine") as patterns:
            patterns.return_value.analyze.return_value = {"status": "insufficient_data"}
            result = _quiet(generate_dashboard_data, case.build(np.random.default_rng(0)), VizSpec(title="Orders"),
                            prompt=case.prompt)
        self.assertEqual((result["task_route"]["task"], result["task_route"]["status"]), ("change_effect", "routed"))
        json.dumps(result["task_route"], allow_nan=False)

    def test_empty_dashboard_carries_a_route(self):
        result = _quiet(generate_dashboard_data, pd.DataFrame(), VizSpec(title="Empty"))
        self.assertEqual(result["task_route"]["task"], "describe")


if __name__ == "__main__":
    unittest.main()
