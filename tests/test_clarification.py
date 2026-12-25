"""One upload, one choice at a time, and the same calculation in the report."""

from io import BytesIO
import json
import unittest
from unittest.mock import patch

import pandas as pd

from evaluate_cross_domain import ask
from src.semantic_contract import infer_semantic_contract
from vibedash.clarification import InvalidReply, review
import web_app


class ClarificationTests(unittest.TestCase):
    def setUp(self):
        self.orders = pd.DataFrame({
            "OrderID": range(24),
            "Region": ["East", "West", "East", "West"] * 6,
            "Plan": ["Pro", "Pro", "Basic", "Basic"] * 6,
            "Channel": ["Basic", "Pro", "Basic", "Pro"] * 6,
            "NetMetric": [11.5, 20, 50, 40] * 6,
            "GrossMetric": [12.5, 25, 70, 50] * 6,
            "OrderDate": ["2026-01-05", "2026-02-07"] * 12,
            "ShipDate": ["2026-02-06", "2026-01-21"] * 12,
        })
        self.projects = pd.DataFrame({
            "LineID": range(24),
            "ProjectID": [f"P{i // 2}" for i in range(24)],
            "Budget": [100, 100, 150, 150, 200, 200] * 4,
            "Cost": [70, 50, 60, 80, 170, 260] * 4,
        })

    def turn(self, question, code=None, answer=None, *, frame=None, language="en", limit=100, draft=None):
        reply = {"code": code, "answer": answer} if code else None
        return review(self.orders if frame is None else frame, question, language,
                      reply=reply, row_limit=limit, contract=draft)

    def test_three_web_turns_preserve_rank_and_scope_then_match_the_dashboard(self):
        raw = self.orders.to_csv(index=False).encode()
        question = "Bottom 2 Regions by Metric for Pro"
        steps = [("filter_ambiguous", "Plan"), ("ambiguous_measure", "NetMetric"),
                 ("ambiguous_operation", "average")]
        with web_app.app.test_client() as client, patch("vibedash.routes.analysis_job_dispatcher.submit") as submit:
            def post(reply=""):
                response = client.post("/vibedash/question-check", data={
                    "prompt": question, "datafile": (BytesIO(raw), "orders.csv"),
                    "clarification": reply, "semantic_contract": json.dumps(infer_semantic_contract(self.orders)),
                })
                self.assertEqual(response.status_code, 200, response.get_json())
                self.assertTrue(response.cache_control.no_store)
                return response.get_json()

            result = post()
            for code, answer in steps:
                self.assertNotIn("preview", result)
                self.assertEqual(result["follow_up"]["code"], code)
                options = {o["label"]: o["question"] for o in result["follow_up"]["choices"]}
                result = post(json.dumps({"code": code, "answer": answer}))
                question = result["resolved_question"]
                self.assertEqual(question, options[answer])
            submit.assert_not_called()
        self.assertEqual(question, "Bottom 2 Regions by average NetMetric for Plan = Pro")
        self.assertNotIn("follow_up", result)
        headline = result["preview"]["headline"]
        self.assertRegex(headline, r"East.*11\.50.*West.*20")
        self.assertEqual(ask(raw, question)["headline"], headline)

    def test_dates_and_categories_produce_different_populations(self):
        for axis, total in [("OrderDate", 369), ("ShipDate", 360)]:
            result = self.turn("Total NetMetric in January 2026", "filter_date", axis)
            self.assertIn(f"{axis} = January 2026", result["resolved_question"])
            self.assertIn(f"— {total}.", result["preview"]["headline"])
        for column, total in [("Plan", 189), ("Channel", 360)]:
            result = self.turn("Total NetMetric for Pro", "filter_ambiguous", column)
            self.assertIn(f"— {total}.", result["preview"]["headline"])
        self.assertNotIn("follow_up", self.turn("Total NetMetric for Pro or Basic"))

    def test_group_choice_leaves_the_named_measure_and_period_intact(self):
        question = "Total NetMetric by Area where OrderDate = 2026-01"
        result = self.turn(question, "group_column", "Plan")
        self.assertEqual(result["resolved_question"], question.replace("Area", "Plan"))
        self.assertRegex(result["preview"]["headline"], r"Basic.*300.*Pro.*69")

    def test_two_budget_interpretations_and_russian_wording(self):
        question = "How many projects exceeded their budget?"
        for choice, count in [("One budget per ID", 8), ("Budget per row", 4)]:
            result = self.turn(question, "budget_grain", choice, frame=self.projects)
            self.assertIn(f"— {count}.", result["preview"]["headline"])
            report = ask(self.projects.to_csv(index=False).encode(), result["resolved_question"])
            self.assertEqual(report["headline"], result["preview"]["headline"])
        result = self.turn("Сколько проектов превысили бюджет?", "budget_grain",
                           "Один бюджет на ID", language="ru", frame=self.projects)
        self.assertIn("Проектов с перерасходом — 8.", result["preview"]["headline"])
        self.assertIn("единственным", result["preview"]["detail"])

    def test_cannot_allocate_one_budget_to_several_regions(self):
        frame = self.projects.assign(Region=["East", "West"] * 12)
        result = self.turn("How many projects exceeded their budget by Region?",
                           "budget_grain", "One budget per ID", frame=frame)
        self.assertEqual(result["question_check"]["codes"], ["duplicate_conflict"])
        self.assertNotIn("preview", result)

    def test_budget_reply_keeps_the_chosen_date_axis(self):
        data = self.projects.assign(OrderDate=["2026-01-01"] * 24, ShipDate=["2026-02-01"] * 24)
        question = "How many projects exceeded their budget in January 2026?"
        turn = self.turn(question, "filter_date", "OrderDate", frame=data)
        self.assertEqual(turn["follow_up"]["code"], "budget_grain")
        result = self.turn(turn["resolved_question"], "budget_grain", "One budget per ID", frame=data)
        self.assertIn("OrderDate = January 2026", result["resolved_question"])
        self.assertIn("— 8.", result["preview"]["headline"])
        stopped = self.turn(question, "filter_date", "ShipDate", frame=data)
        self.assertEqual(stopped["question_check"]["status"], "stop")
        self.assertNotIn("preview", stopped)

    def test_draft_units_and_limits_are_enforced_before_preview(self):
        draft = infer_semantic_contract(self.orders)
        next(c for c in draft["columns"] if c["name"] == "NetMetric")["unit"] = "percent"
        result = self.turn("NetMetric by Region", draft=draft)
        self.assertEqual(result["follow_up"]["code"], "rate_operation")
        self.assertEqual([o["label"] for o in result["follow_up"]["choices"]], ["average", "median"])
        self.assertFalse(draft["confirmed"])
        result = self.turn("NetMetric by Region", "ambiguous_operation", "average", limit=12)
        self.assertEqual(result["question_check"]["codes"], ["partial_table"])
        self.assertNotIn("preview", result)

    def test_old_or_malformed_replies_do_not_become_questions(self):
        for code, answer in [("ambiguous_measure", "average"), ("ambiguous_operation", "total Revenue"),
                             ("ambiguous_operation", 0), ("ambiguous_operation", None)]:
            with self.assertRaises(InvalidReply):
                self.turn("NetMetric by Region", code, answer)
        with self.assertRaises(InvalidReply):
            self.turn("Metric by Region", "ambiguous_measure", "NetMetric",
                      frame=self.orders.drop(columns=["NetMetric"]))
        with web_app.app.test_client() as client:
            for raw in ["[", "null", "{}", "[]", "x" * 2049,
                        '{"code":"ambiguous_operation","answer":"average","question":"Total Revenue"}']:
                response = client.post("/vibedash/question-check", data={
                    "datafile": (BytesIO(self.orders.to_csv(index=False).encode()), "data.csv"),
                    "prompt": "NetMetric by Region", "clarification": raw})
                self.assertEqual(response.status_code, 422)
                self.assertNotIn("preview", response.get_json())
