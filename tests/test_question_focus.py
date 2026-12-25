import unittest

import numpy as np
import pandas as pd

from src.column_semantics import profile_dataframe_columns
from src.core.contract import Effect, Finding
from src.repeated_entities import detect_entity_column
from vibedash.question_focus_cases import FOCUS_CASES, _run, evaluate_question_focus
from vibedash.two_level_report import build_two_level_report

ROUTE = {"status": "routed", "task": "change_drivers", "source": "question"}


def _change(column, size):
    return Finding(engine="drivers", task="change_drivers", status="answered", verdict="no_reliable_difference",
                   evidence="none", headline=f"{column} changed by {size:+.1%}, within its usual range.",
                   kind="latest_change", subject=(column,), effect=Effect(size, "relative", f"change in {column}"))


def _bundle(*findings):
    return {"findings": [finding.to_dict() for finding in findings]}


def _context(focus, groups=(), numeric_groups=(), source="explicit_columns"):
    return {"contract": "analysis-focus-v1", "source": source, "focus_columns": list(focus),
            "group_columns": list(groups), "numeric_group_columns": list(numeric_groups)}


class AnswerFollowsTheQuestionTest(unittest.TestCase):
    def test_the_named_measure_is_answered_even_when_another_moved_more(self):
        bundle = _bundle(_change("age", 0.051), _change("revenue", 0.021))
        report = build_two_level_report(bundle, ROUTE, context=_context(["revenue"]))
        self.assertEqual([item["expert"]["subject"] for item in report["answer"]], [["revenue"]])
        self.assertIn("revenue", report["headline"])
        self.assertEqual(report["caution"], "")
        self.assertEqual(report["question_columns"], ["revenue"])
        # the other measure is still in the report, among the quiet checks
        self.assertIn("age", str(report["appendix"]))
        # without a named measure the largest change leads, as before
        unfocused = build_two_level_report(bundle, ROUTE, context=_context([], source="unfocused"))
        self.assertEqual(unfocused["answer"][0]["expert"]["subject"], ["age"])
        self.assertEqual(build_two_level_report(bundle, ROUTE)["answer"][0]["expert"]["subject"], ["age"])

    def test_two_named_measures_keep_the_question_order(self):
        bundle = _bundle(_change("age", 0.3), _change("orders", 0.1), _change("revenue", 0.02))
        report = build_two_level_report(bundle, ROUTE, context=_context(["revenue", "orders"]))
        self.assertEqual([item["expert"]["subject"][0] for item in report["answer"]], ["revenue", "orders"])

    def test_a_confirmed_target_counts_as_the_question(self):
        bundle = _bundle(_change("age", 0.3), _change("churn", 0.02))
        report = build_two_level_report(bundle, ROUTE, context=_context(["churn"], source="confirmed_target"))
        self.assertEqual(report["answer"][0]["expert"]["subject"], ["churn"])

    def test_a_named_column_without_a_result_is_said_plainly(self):
        bundle = _bundle(_change("ticket_price", 0.4))
        report = build_two_level_report(bundle, ROUTE, context=_context(["goals"], ["goals"], ["goals"]))
        self.assertEqual(report["answer"], [])
        self.assertNotIn("ticket_price", report["headline"])
        self.assertEqual(report["appendix"][0]["expert"]["subject"], ["ticket_price"])
        self.assertNotIn("answer below", report["caution"])
        self.assertIn("asks about “goals”, but this check has no result about it", report["caution"])
        self.assertIn("mark it as a measure in the data check", report["caution"])
        missing = build_two_level_report(bundle, ROUTE, context=_context(["revenue"]))
        self.assertIn("“revenue”", missing["caution"])
        self.assertNotIn("category", missing["caution"])

    def test_a_named_dimension_is_not_a_missing_measure(self):
        # "why did it change by channel": channel is where to look, not what changed
        bundle = _bundle(_change("revenue", 0.2))
        report = build_two_level_report(bundle, ROUTE, context=_context(["channel"], ["channel"]))
        self.assertEqual(report["caution"], "")
        self.assertEqual(report["answer"][0]["expert"]["subject"], ["revenue"])

    def test_a_failed_data_check_still_comes_first(self):
        failed = Finding(engine="domain_checks", task="data_readiness", status="answered", verdict="failed",
                         evidence="exact", headline="Refunds are larger than sales in 3 weeks.", kind="check")
        ready = Finding(engine="readiness", task="data_readiness", status="answered", verdict="passed",
                        evidence="exact", headline="The table is ready for analysis.", kind="check")
        report = build_two_level_report(_bundle(ready, failed, _change("ticket_price", 0.4)), ROUTE,
                                        context=_context(["revenue"]))
        self.assertTrue(report["caution"].startswith("Check the data first"))


class ThroughTheProductTest(unittest.TestCase):
    def test_why_did_revenue_change(self):
        rng = np.random.default_rng(3)
        rows = 400
        frame = pd.DataFrame({
            "order_date": pd.date_range("2025-01-01", periods=rows, freq="D").strftime("%Y-%m-%d"),
            "channel": rng.choice(["web", "app", "store"], rows),
            "age": rng.integers(18, 70, rows),
            "revenue": np.round(rng.lognormal(3.5, 0.5, rows), 2),
        })
        for prompt in ("Why did revenue change in the latest period?", "Почему изменилась revenue за последний период?"):
            report = _run(frame, prompt)["two_level_report"]
            self.assertEqual(report["question_task"], "change_drivers")
            self.assertEqual(report["answer"][0]["expert"]["subject"], ["revenue"], prompt)
            self.assertIn("revenue", report["headline"])

    def test_questions_from_six_fields(self):
        result = evaluate_question_focus(seeds=1)
        self.assertEqual(result["runs"], 72)
        self.assertEqual(result["answered"], 72)
        self.assertEqual(result["off_question_without_a_note"], 0, result["failures"])
        self.assertGreater(result["first_answer_about_named_measure"], result["old_ranking_first_answer_about_named_measure"])
        # Counts with few values (goals, defects) are read as measures, not categories, so every first
        # answer is about the measure the question names.
        self.assertEqual(result["first_answer_about_named_measure"], result["answered"], result["failures"])
        self.assertEqual(result["failures"], [])

    def test_cases_cover_two_languages_and_six_fields(self):
        self.assertEqual(len({case.field for case in FOCUS_CASES}), 6)
        self.assertTrue(any(not column.isascii() for case in FOCUS_CASES for column in case.asked))


class CountsAreNotIdsTest(unittest.TestCase):
    def _detect(self, frame):
        return detect_entity_column(frame, profile_dataframe_columns(frame))

    def test_a_plural_count_column_is_not_an_entity(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame({"visit_date": pd.date_range("2025-01-01", periods=600, freq="D").strftime("%Y-%m-%d"),
                              "patients": rng.poisson(30, 600), "wait_minutes": rng.gamma(4, 6, 600)})
        self.assertIsNone(self._detect(frame))
        frame = frame.rename(columns={"patients": "patient_id"})
        frame["patient_id"] = rng.integers(1, 40, 600)
        self.assertEqual((self._detect(frame) or {}).get("column"), "patient_id")


if __name__ == "__main__":
    unittest.main()
