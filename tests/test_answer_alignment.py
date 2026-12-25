"""Keep a requested calculation separate from other evidence in the same report."""

import unittest
from unittest.mock import patch

import pandas as pd

from evaluate_business_exam_v3 import frozen, observe
from evaluation.business_exam_v3 import QUESTIONS
from src.direct_answers import calculate
from src.question_check import safe_check_question
from vibedash.direct_answers import direct_finding
from vibedash.question_gate import check_upload
from vibedash.task_router import route_task
from vibedash.two_level_report import build_two_level_report


class AnswerAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "TechnicianID": ["T1", "T2", "T1", "T3"] * 6,
            "Team": ["Control", "Model", "Control", "Forecast"] * 6,
            "Hours": [10, 20, 30, 40] * 6,
        })

    def test_filter_values_cannot_take_over_a_calculation(self):
        for label, expected in (("Control", 240), ("Model", 120), ("Forecast", 240)):
            with self.subTest(label=label):
                gate = check_upload(self.frame, f"Total Hours where Team = {label}")
                self.assertEqual(gate["status"], "answer", gate)
                result = calculate(self.frame, gate["calculation"])
                self.assertEqual((result["measure"], result["rows"][0]["value"]), ("Hours", expected))
        frame = self.frame.replace({"Team": {"Model": "Tomorrow"}})
        gate = check_upload(frame, "Total Hours where Team = Tomorrow")
        self.assertEqual(calculate(frame, gate["calculation"])["rows"][0]["value"], 120)

    def test_resolve_only_unambiguous_plural_entities(self):
        question = "Count distinct technicians where Team = Control"
        gate = check_upload(self.frame, question)
        self.assertEqual(gate["status"], "answer", gate)
        result = calculate(self.frame, gate["calculation"])
        self.assertEqual((result["measure"], result["rows"][0]["value"]), ("TechnicianID", 1))
        for frame in (self.frame.assign(TechnicianKey=self.frame.TechnicianID),
                      self.frame.assign(Technician=self.frame.Team),
                      self.frame.rename(columns={"TechnicianID": "StaffID"})):
            check = check_upload(frame, question)
            self.assertEqual(check["codes"], ["metric_column"])
            self.assertNotIn("calculation", check)

    def test_do_not_discard_unknown_events_or_count_rows_as_people(self):
        for question in ("How many technicians had at least two failed inspections?",
                         "How many different technicians completed a second visit?",
                         "How many different workers returned for a second visit?",
                         "How many drivers took an early shift?", "How many control units failed?",
                         "How many models failed?", "Сколько вариантов прошло проверку?"):
            with self.subTest(question=question):
                gate = check_upload(self.frame, question)
                self.assertEqual(gate["status"], "ask", gate)
                self.assertNotIn("calculation", gate)
                if "technicians" in question:
                    self.assertEqual(gate["items"][0]["values"]["identifier"], "TechnicianID")

    def test_real_explanations_forecasts_and_combined_requests_stay_separate(self):
        for question in ("What drove revenue growth?", "Which are the main drivers of sales?",
                         "Explain the latest drop in revenue", "Почему упала выручка?"):
            self.assertEqual(route_task({}, question)["task"], "change_drivers")
        self.assertEqual(route_task({}, "How many orders will we receive tomorrow?")["task"], "forecast_series")
        route = route_task({}, "Total revenue and forecast sales next month")
        self.assertEqual(route["status"], "needs_clarification")
        self.assertNotIn("calculation", route)
        gate = check_upload(self.frame, "Total Hours and forecast Hours next month")
        self.assertEqual(gate["codes"], ["several_tasks"])
        self.assertEqual(gate["items"][0]["options"], [])

    def test_unparsed_prefix_cannot_turn_a_count_into_a_correlation(self):
        for question in ("Across all shifts combined, how many different drivers worked?",
                         "За весь сезон, сколько вариантов прошло проверку?"):
            gate = check_upload(self.frame, question)
            self.assertEqual(gate["codes"], ["count_scope"])
            self.assertNotIn("calculation", gate)
        route = route_task({"roles": {"Hours": "measure", "Team": "category"}},
                           "Hours by Team where Team = Control")
        self.assertIn("calculation", route)
        self.assertEqual(route["task"], "describe")

    def test_failed_question_check_does_not_authorize_an_answer(self):
        with patch("src.question_check.check_question", side_effect=ValueError("internal detail")):
            gate = safe_check_question("What drove returns?", self.frame, {})
        self.assertEqual(gate["status"], "ask")
        self.assertNotIn("internal detail", str(gate))

    def test_direct_evidence_must_match_the_calculation(self):
        question = "Total Hours where Team = Control"
        plan = check_upload(self.frame, question)["calculation"]
        direct = dict(calculate(self.frame, plan), unit="hours")
        current = direct_finding(direct).to_dict()
        stale = direct_finding(dict(calculate(self.frame.assign(Hours=1), plan), unit="hours")).to_dict()
        overview = dict(stale, kind="summary", headline="An unrelated observation about Hours.")
        route = dict(task="describe", status="routed", source="question", calculation=plan)
        gate = dict(status="answer", calculation=plan, direct_answer=direct, rechecked=True)
        for language in ("en", "ru"):
            other_plan = check_upload(self.frame, "Total Hours where Team = Model")["calculation"]
            all_teams = check_upload(self.frame, "Total Hours")["calculation"]
            for evidence, check in (([stale, overview], gate), ([current, overview], {"status": "answer"}),
                                    ([current, overview], dict(gate, calculation=all_teams)),
                                    ([current, overview], dict(gate, calculation=None)),
                                    ([current, overview], dict(gate, calculation=other_plan))):
                report = build_two_level_report({"findings": evidence}, route, gate=check, language=language)
                self.assertEqual(report["answer"], [])
                self.assertNotIn("rechecked", report["gate"])
                self.assertEqual(len(report["appendix"]), 2)
                self.assertNotIn("unrelated", report["headline"])
            report = build_two_level_report({"findings": [stale, current]}, route, gate=gate, language=language)
            self.assertEqual([card["expert"]["headline"] for card in report["answer"]], [current["headline"]])
            self.assertEqual(report["highlights"], [])

    def test_transit_questions_through_upload_and_rendered_preview(self):
        raw = frozen()[0]["transit"]
        for index, explicit, expected in (
            (3, "Count distinct drivers where Route = Express in April 2026", 23),
            (7, "Count DriverID with at least 2 rows where DelayMinutes > 15", 21),
        ):
            question = QUESTIONS["transit"][index][1]
            with self.subTest(question=question):
                for wording in (question, explicit):
                    answer = observe(raw, wording)
                    self.assertEqual((answer["preflight"], answer["status"]), ("answer", "answer"))
                    self.assertIn("DriverID", answer["headline"])
                    self.assertNotIn("Seats", answer["headline"])
                    self.assertTrue(answer["answered"] and answer["rechecked"] and answer["notice"])
                    self.assertEqual(answer["direct"]["rows"][0]["value"], expected)
        held = observe(raw, "How many different drivers had an unusually bad shift?")
        self.assertEqual((held["preflight"], held["status"]), ("ask", "ask"))
        self.assertIn("DriverID", held["headline"])
        self.assertNotIn("Seats", held["headline"])
        self.assertFalse(held["answered"] or held["direct"] or held["rechecked"] or held["notice"])
