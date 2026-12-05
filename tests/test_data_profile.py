import json
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

from src.core.catalog import DATA_SHAPES, TASKS
from src.semantic_contract import infer_semantic_contract, profiles_from_semantic_contract
from vibedash.data_profile import PROFILE_CONTRACT, profile_data, safe_profile_data
from vibedash.data_profile_cases import CASES, lookup
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.spec import VizSpec


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _case(name):
    return next(case for case in CASES if case.name == name)


class DomainCasesTest(unittest.TestCase):
    def test_every_domain_case_gets_its_shape_and_facts(self):
        self.assertGreaterEqual(len({case.domain.split(" ")[0] for case in CASES}), 6)
        for seed in (0, 1, 2):
            for case in CASES:
                with self.subTest(case=case.name, seed=seed):
                    profile = _quiet(profile_data, case.build(np.random.default_rng(seed)), prompt=case.prompt)
                    self.assertEqual(profile["primary_shape"], case.primary)
                    for path, expected in case.expect.items():
                        self.assertEqual(lookup(profile, path), expected, path)

    def test_every_case_covers_every_shape(self):
        self.assertEqual({case.primary for case in CASES}, set(DATA_SHAPES))

    def test_profiles_are_strict_json_with_known_shapes_and_tasks(self):
        for case in CASES:
            with self.subTest(case=case.name):
                profile = _quiet(profile_data, case.build(np.random.default_rng(0)), prompt=case.prompt)
                json.dumps(profile, allow_nan=False)
                self.assertEqual(profile["contract"], PROFILE_CONTRACT)
                self.assertTrue({item["shape"] for item in profile["shapes"]} <= set(DATA_SHAPES))
                self.assertTrue(set(profile["tasks"]) <= set(TASKS))
                self.assertEqual(profile["tasks"], [task for task in TASKS if task in profile["tasks"]])
                self.assertTrue(all(item["reasons"] for item in profile["shapes"]))


class ProfileRulesTest(unittest.TestCase):
    def test_empty_table(self):
        profile = profile_data(pd.DataFrame())
        self.assertIsNone(profile["primary_shape"])
        self.assertEqual(profile["tasks"], [])
        self.assertEqual(profile["warnings"], ["The table is empty."])

    def test_ordinary_groups_are_not_an_experiment(self):
        profile = _quiet(profile_data, _case("customer_survey").build(np.random.default_rng(0)))
        self.assertIsNone(profile["experiment"])
        self.assertNotIn("experiment", profile["tasks"])

    def test_variants_that_ran_at_different_times_are_before_after(self):
        days = pd.date_range("2025-01-01", periods=60, freq="D")
        frame = pd.DataFrame({"date": np.repeat(days, 50).strftime("%Y-%m-%d"),
                              "variant": np.repeat(["control"] * 30 + ["treatment"] * 30, 50),
                              "converted": np.random.default_rng(0).integers(0, 2, 3000)})
        profile = _quiet(profile_data, frame)
        self.assertEqual(profile["experiment"]["column"], "variant")
        self.assertTrue(profile["experiment"]["ran_at_different_times"])
        self.assertNotIn("experiment", [item["shape"] for item in profile["shapes"]])
        self.assertIn("before_after", [item["shape"] for item in profile["shapes"]])

    def test_short_series_is_low_confidence(self):
        frame = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=5, freq="D").strftime("%Y-%m-%d"),
                              "sales": [1.0, 2.0, 3.0, 4.0, 5.0]})
        profile = _quiet(profile_data, frame)
        series = next(item for item in profile["shapes"] if item["shape"] == "time_series")
        self.assertEqual(series["confidence"], "low")
        self.assertNotIn("forecast_series", profile["tasks"])

    def test_numeric_time_warns(self):
        profile = _quiet(profile_data, _case("variable_star_light_curve").build(np.random.default_rng(0)))
        self.assertTrue(any("is a number, not a date" in warning for warning in profile["warnings"]))
        self.assertTrue(any("uneven" in warning for warning in profile["warnings"]))

    def test_gaps_and_duplicate_cells_warn(self):
        frame = _case("russian_shop_sales").build(np.random.default_rng(0))
        frame = frame[frame["дата"] != "2025-02-01"]
        frame = pd.concat([frame, frame.iloc[:3]], ignore_index=True)
        profile = _quiet(profile_data, frame)
        self.assertEqual(profile["entity"]["duplicate_cells"], 3)
        self.assertGreaterEqual(profile["time"]["gaps"], 1)
        self.assertTrue(any("repeat the same" in warning for warning in profile["warnings"]))
        self.assertTrue(any("gap" in warning for warning in profile["warnings"]))

    def test_prediction_needs_a_confirmed_target(self):
        frame = _case("bank_loans").build(np.random.default_rng(0))
        inferred = _quiet(profile_data, frame)
        self.assertNotIn("predict", inferred["tasks"])
        self.assertIn("No target column is confirmed; prediction needs one.", inferred["warnings"])

        contract = infer_semantic_contract(frame, confirmed=True)
        for column in contract["columns"]:
            if column["name"] == "default":
                column.update(is_target=True, exclude_from_predictors=True)
        profiles = profiles_from_semantic_contract(frame, contract)
        confirmed = _quiet(profile_data, frame, column_profiles=profiles, confirmed=True)
        self.assertEqual(confirmed["target"], "default")
        self.assertEqual(confirmed["roles_source"], "confirmed")
        self.assertIn("predict", confirmed["tasks"])

    def test_failure_gives_an_error_profile(self):
        frame = _case("saas_daily_metrics").build(np.random.default_rng(0))
        with mock.patch("vibedash.data_profile._entity", side_effect=RuntimeError("boom")):
            profile = safe_profile_data(frame)
        self.assertTrue(profile["error"])
        self.assertEqual(profile["rows"], len(frame))
        self.assertIn("boom", profile["warnings"][0])


class DashboardTest(unittest.TestCase):
    def test_dashboard_carries_the_profile(self):
        frame = _case("retail_store_weeks").build(np.random.default_rng(0))
        with mock.patch("vibedash.generator_bridge.AnomalySegmentationEngine") as patterns:
            patterns.return_value.analyze.return_value = {"status": "insufficient_data"}
            result = _quiet(generate_dashboard_data, frame, VizSpec(title="Sales"))
        self.assertEqual(result["data_profile"]["primary_shape"], "panel")
        self.assertEqual(result["data_profile"]["roles_source"], "inferred")
        json.dumps(result["data_profile"], allow_nan=False)

    def test_empty_dashboard_carries_an_empty_profile(self):
        result = _quiet(generate_dashboard_data, pd.DataFrame(), VizSpec(title="Empty"))
        self.assertIsNone(result["data_profile"]["primary_shape"])


if __name__ == "__main__":
    unittest.main()
