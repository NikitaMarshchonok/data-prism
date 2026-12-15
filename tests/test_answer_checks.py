"""The data behind an answer: stops on the named measure, limits next to the answer, links within a few groups."""

import unittest
import warnings

import numpy as np
import pandas as pd

from src import answer_checks as checks
from vibedash import trust_cases
from vibedash.answer_gate import combine
from vibedash.question_gate import describe, message


def _dashboard(frame, question):
    from vibedash.generator_bridge import generate_dashboard_data
    from vibedash.spec import parse_prompt_to_viz_spec
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate_dashboard_data(frame, parse_prompt_to_viz_spec(question, list(frame.columns)), prompt=question)


def _case(name):
    return next(case for case in trust_cases.CASES if case.name == name)


class MeasureTest(unittest.TestCase):
    def test_an_empty_or_constant_measure_stops(self):
        frame = pd.DataFrame({"a": [1.0, None, None, None, None, None, None, None, None, None], "b": [5] * 10,
                              "c": np.arange(10.0)})
        codes = [entry["code"] for entry in checks.measure_items(frame, ["a", "b", "c"])]
        self.assertEqual(codes, ["measure_missing", "measure_constant"])
        self.assertEqual(checks.measure_items(frame, ["c"]), [])

    def test_an_outcome_with_one_value(self):
        self.assertEqual(checks.target_items(pd.DataFrame({"y": [0, 0, 0]}), "y")[0]["code"], "target_one_class")
        self.assertEqual(checks.target_items(pd.DataFrame({"y": [0, 1, 0]}), "y"), [])


class LeakTest(unittest.TestCase):
    def test_a_column_written_after_the_outcome(self):
        frame = _case("target_leak").build()
        leaks = checks.leak_columns(frame, "churned", {"customer_id": "identifier"})
        self.assertEqual([leak["column"] for leak in leaks], ["cancel_reason_code"])
        self.assertEqual(checks.leak_columns(_case("ctl_predict").build(), "churned", {"customer_id": "identifier"}), [])

    def test_the_model_learns_without_it_and_says_so(self):
        case = _case("target_leak")
        data = _dashboard(case.build(), case.question)
        self.assertIn("target_leak", data["question_check"]["codes"])
        self.assertTrue(any("cancel_reason_code" in note for note in data["prediction"].get("notes", [])))
        self.assertTrue(data["two_level_report"]["headline"].startswith("“cancel_reason_code” tells “churned”"))


class LinkTest(unittest.TestCase):
    def test_one_row_that_makes_a_link(self):
        frame = _case("one_outlier").build()
        found = checks.influence_item(frame, "ad_spend", "revenue")
        self.assertEqual(found["code"], "influential_point")
        self.assertEqual(found["values"]["row"], 1)
        self.assertGreater(found["values"]["r_all"], 0.99)
        self.assertLess(found["values"]["r_rest"], 0.9)
        self.assertIsNone(checks.influence_item(_case("ctl_association").build(), "ad_spend", "revenue"))
        exact = pd.DataFrame({"x": np.arange(50.0), "y": 2 * np.arange(50.0) + 1})
        self.assertIsNone(checks.influence_item(exact, "x", "y"), "a true formula is not one row's doing")

    def test_a_cause_asked_of_observed_data(self):
        self.assertTrue(checks.asks_for_cause("Does ad spend cause revenue to grow?"))
        self.assertTrue(checks.asks_for_cause("Из-за скидки растёт сумма покупки?"))
        self.assertFalse(checks.asks_for_cause("Why did revenue fall?"))
        self.assertFalse(checks.asks_for_cause("Из-за чего упала выручка?"))
        self.assertIsNone(checks.causal_item("Does the new page cause more sign-ups?", "experiment"))


class GroupTest(unittest.TestCase):
    def test_one_group_in_other_units(self):
        found = checks.scale_item(_case("mixed_units").build(), "revenue", "region")
        self.assertEqual((found["code"], found["values"]["high"]), ("mixed_scale", "west"))
        self.assertIsNone(checks.scale_item(_case("ctl_compare").build(), "revenue", "channel"))
        # A real gap far from any conversion factor (planets found by imaging orbit for decades, others for days).
        rng = np.random.default_rng(3)
        planets = pd.DataFrame({"method": ["imaging"] * 40 + ["transit"] * 40,
                                "period": np.r_[np.exp(rng.normal(np.log(20000), 0.4, 40)), np.exp(rng.normal(0, 0.4, 40))]})
        self.assertIsNone(checks.scale_item(planets, "period", "method"))

    def test_a_third_column_that_reverses_the_comparison(self):
        frame = _case("simpson").build()
        found = checks.third_factor_item(frame, "recovered", "treated", ["hospital"])
        self.assertEqual(found["values"]["stratum"], "hospital")
        self.assertLess(found["values"]["overall"], 0)
        self.assertGreater(found["values"]["within"], 0)
        clean = trust_cases._experiment(lift=0.03).assign(region=lambda d: np.where(d.index % 2, "x", "y"))
        self.assertIsNone(checks.third_factor_item(clean, "converted", "variant", ["region"]))
        # An overall gap that is only noise has nothing for a third column to explain.
        rng = np.random.default_rng(5)
        noise = pd.DataFrame({"arm": rng.choice(["a", "b"], 400), "size": rng.choice(["s", "l"], 400),
                              "ok": (rng.random(400) < 0.5).astype(int)})
        self.assertIsNone(checks.third_factor_item(noise, "ok", "arm", ["size"]))

    def test_the_treatment_column_is_the_split_not_labels_that_look_like_arms(self):
        data = _dashboard(_case("simpson").build(), "Does treatment improve recovery?")
        self.assertEqual(data["data_profile"]["experiment"]["column"], "treated")
        self.assertIn("third_factor", data["question_check"]["codes"])
        self.assertIn("Simpson", data["two_level_report"]["headline"])


class RoutingTest(unittest.TestCase):
    def test_better_without_a_measure_is_asked_and_a_panel_forecast_still_runs(self):
        from src.question_check import check_question
        from vibedash.data_profile import safe_profile_data
        frame = pd.DataFrame({"patient_id": range(60), "open_surgery": ["yes", "no"] * 30,
                              "stone_size": ["small"] * 30 + ["large"] * 30, "success": [1, 0, 1] * 20})
        profile = safe_profile_data(frame)
        check = check_question("Does open surgery work better?", frame, profile, {"task": "associations"})
        self.assertEqual(check["codes"], ["missing_measure"])
        self.assertIn("success", [option["label"] for option in check["items"][0]["options"]])
        self.assertEqual(check_question("Does open surgery work better for success?", frame, profile,
                                        {"task": "associations"})["status"], "answer")
        dates = pd.date_range("2024-01-01", periods=40, freq="D")
        panel = pd.DataFrame({"date": np.tile(dates, 3), "store": np.repeat(["a", "b", "c"], 40),
                              "sales": np.r_[np.arange(40.0), np.arange(40.0) * 2, np.arange(40.0) + 5]})
        data = _dashboard(panel, "Forecast sales for each store for the next 7 days")
        self.assertEqual(data["task_route"]["task"], "forecast_panel")
        self.assertIn("panel_forecast", data)

    def test_a_yes_no_cause_question_is_a_link_and_a_change_without_a_date_is_asked(self):
        from vibedash.data_profile import profile_data
        from vibedash.task_router import route_task
        frame = trust_cases._sales()
        route = route_task(profile_data(frame), "Does ad spend cause revenue to grow?")
        self.assertEqual(route["task"], "associations")
        table = pd.DataFrame({"pupil": np.arange(60), "score": np.arange(60) % 7, "school": ["a", "b"] * 30})
        route = route_task(profile_data(table), "Did the new curriculum improve scores?")
        self.assertEqual((route["task"], route["status"]), ("change_effect", "needs_clarification"))


class StrataTest(unittest.TestCase):
    def test_distinct_units_in_a_few_groups_are_tested_within_them(self):
        r = np.random.default_rng(50)
        hours = r.gamma(3, 2, 400)
        school = r.choice(["Oak", "Pine", "Elm"], 400)
        frame = pd.DataFrame({"student_id": np.arange(400), "school": school, "study_hours": hours.round(1),
                              "math_score": (55 + 3 * hours + np.where(school == "Oak", 8, 0) + r.normal(0, 8, 400)).round(0)})
        data = _dashboard(frame, "Does study time affect math scores?")
        link = next(item for item in data["findings"]["findings"]
                    if item["task"] == "associations" and set(item["subject"]) == {"math_score", "study_hours"})
        self.assertEqual((link["status"], link["verdict"]), ("answered", "association"))
        # without a per-row identifier the rows may be repeats of one school: still withheld
        repeats = _dashboard(frame.drop(columns="student_id"), "Does study time affect math scores?")
        self.assertFalse(any(item["task"] == "associations" and item["status"] == "answered"
                             for item in repeats["findings"]["findings"]))


class GateTest(unittest.TestCase):
    def test_stop_beats_limit_and_texts_in_both_languages(self):
        stop = checks.item("measure_constant", column="x", value=3)
        limit = checks.item("causal_question")
        gate = combine({"status": "answer", "codes": [], "items": []}, [limit, stop])
        self.assertEqual((gate["status"], gate["codes"]), ("stop", ["measure_constant"]))
        note = combine({"status": "answer", "codes": [], "items": []}, [limit])
        view = describe(note, "ru")
        self.assertEqual(view["headline"], "")
        self.assertIn("связь, а не причину", view["notes"][0])
        self.assertIn("86%", message(checks.item("measure_missing", column="r", share=0.86, present=54, rows=400)))

    def test_development_traps(self):
        """Every stop and limit trap of the development set (the web app is not needed for these numbers)."""
        for name in ["measure_mostly_missing", "measure_constant", "predict_one_class", "mixed_units", "causal_wording"]:
            case = _case(name)
            with self.subTest(case=name):
                data = _dashboard(case.build(), case.question)
                status = data["question_check"]["status"]
                self.assertEqual(status, case.expect)
                if case.code:
                    self.assertIn(case.code, data["question_check"]["codes"])


if __name__ == "__main__":
    unittest.main()
