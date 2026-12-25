"""Inject wrong results between calculation and release, including plausible ones."""

from copy import deepcopy
from io import BytesIO
import json
import math
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src.calculation_verification import Disagreement, verify_calculation
from src.column_semantics import profile_dataframe_columns
from src.direct_answers import calculate
from tests import test_revenue_scenarios as sales
from tests import test_revenue_factors as factors
from vibedash.clarification import review
from vibedash.direct_answers import add_calculation
from vibedash.question_gate import check_upload, describe


def corrupt(frame, plan):
    result = calculate(frame, plan)
    result["rows"][0]["value"] = 987654321
    return result


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.orders = pd.DataFrame({
            "OrderID": range(24), "Plan": ["Plus", "Plus", "Pro", "Pro"] * 6,
            "Region": ["West", "East", "East", "West"] * 6,
            "CustomerID": ["A", "B", "A", "C"] * 6,
            "Revenue": [10., 20., 70., 90.] * 6,
            "WaitMinutes": [15., 20., 35., 80.] * 6,
            "Date": pd.to_datetime(["2024-01-31", "2024-02-01", "2024-02-19", "2024-02-29"] * 6),
        }, index=[4, 3, 2, 1] * 6)

    def run_question(self, text, frame=None):
        frame = self.orders if frame is None else frame
        gate = check_upload(frame, text)
        add_calculation(gate, frame, profile_dataframe_columns(frame), {})
        return gate

    def assert_held(self, gate, code="calculation_mismatch"):
        self.assertEqual(gate["status"], "stop", gate)
        self.assertEqual(gate["codes"], [code])
        for field in ("direct_answer", "calculation", "rechecked"):
            self.assertNotIn(field, gate)
        self.assertIn("withheld", describe(gate)["headline"])
        self.assertIn("скрыт", describe(gate, "ru")["headline"])

    def test_replay_without_production_reducers_and_detect_wrong_values(self):
        original = self.orders.copy()
        for question in ("Total Revenue by Region", "Which region had the highest revenue?",
                         "Count distinct CustomerID", "P90 WaitMinutes", "Median WaitMinutes",
                         "How many rows where WaitMinutes > 80?",
                         "What share of total Revenue came from Pro in February 2024?",
                         "What percentage of rows in February 2024 had WaitMinutes > 35?"):
            with self.subTest(question=question):
                check = self.run_question(question)
                self.assertTrue(describe(check).get("rechecked"), check)
                plan = check["calculation"]
                result = calculate(self.orders, plan)
                with (patch("src.direct_answers.filter_rows", side_effect=AssertionError),
                      patch.object(pd.Series, "groupby", side_effect=AssertionError),
                      patch.object(pd.Series, "quantile", side_effect=AssertionError)):
                    verify_calculation(self.orders, plan, result)
                with patch("vibedash.direct_answers.calculate", side_effect=corrupt):
                    self.assert_held(self.run_question(question))
        pd.testing.assert_frame_equal(self.orders, original)

    def test_wrong_population_even_with_same_size_and_mutated_filter(self):
        question = "Total Revenue for Pro"
        with patch("src.direct_answers.filter_rows", return_value=self.orders[self.orders.Plan == "Plus"]):
            self.assert_held(self.run_question(question))

        def change_plan(frame, plan):
            plan["filters"][0]["values"] = ["Plus"]
            return calculate(frame, plan)

        with patch("vibedash.direct_answers.calculate", side_effect=change_plan):
            self.assert_held(self.run_question(question))

    def test_seeded_tables_accept_clean_results_and_reject_small_changes(self):
        questions = ("Total Revenue by Region", "Average Revenue by Region", "Median Revenue",
                     "Top 2 regions by Revenue", "P90 Revenue by Region",
                     "What share of total Revenue came from Pro?", "Total Revenue for Pro")
        plans = {text: check_upload(self.orders, text)["calculation"] for text in questions}
        rng = Random(1024)
        for trial in range(75):
            n = rng.randint(10, 600)
            frame = pd.DataFrame({
                "Region": rng.choices(["West", "East", "North", "South"], k=n),
                "Revenue": [rng.randint(1, 100000) / 100 for _ in range(n)],
                "Plan": rng.choices(["Pro", "Pro", "Free", "Plus"], k=n),
            })
            for question, plan in plans.items():
                with self.subTest(trial=trial, question=question):
                    answer = calculate(frame, plan)
                    verify_calculation(frame, plan, answer)
                    answer["rows"][0]["value"] += .01
                    with self.assertRaises(Disagreement):
                        verify_calculation(frame, plan, answer)

    def test_identical_share_is_insufficient_when_evidence_disagrees(self):
        plan = check_upload(self.orders, "What percentage of rows in February 2024 had WaitMinutes > 35?")["calculation"]
        answer = calculate(self.orders, plan)
        for field in ("numerator", "denominator"):
            answer["rows"][0][field] *= 2
        with self.assertRaises(Disagreement):
            verify_calculation(self.orders, plan, answer)

    def test_real_loss_of_precision_and_small_values(self):
        # In ordinary floating arithmetic the middle dollar can disappear.
        frame = pd.DataFrame({"Revenue": [1e16, 1., -1e16]})
        plan = check_upload(frame, "Total Revenue")["calculation"]
        candidate = calculate(frame, plan)
        running = 0.
        for value in frame.Revenue:
            running += value
        candidate["rows"][0]["value"] = running
        with self.assertRaises(Disagreement):
            verify_calculation(frame, plan, candidate)
        small = frame.assign(Revenue=[1e-14, 0., 0.])
        with self.assertRaises(Disagreement):
            verify_calculation(small, plan, candidate)
        verify_calculation(small, plan, calculate(small, plan))

    def test_stale_scenario_cannot_reuse_an_older_complete_month(self):
        frame = sales.sample()
        gate = check_upload(frame, sales.QUESTION)
        later = frame[frame.Month == "2025-02"].assign(Month="2025-03", Revenue=15000)
        updated = pd.concat([frame, later], ignore_index=True)
        gate["direct_answer"]["total"] = len(updated)
        with patch("vibedash.question_gate.revenue_scenario", return_value=gate):
            self.assert_held(check_upload(updated, sales.QUESTION))

    def test_ties_hidden_groups_nonfinite_and_missing_data(self):
        frame = self.orders.assign(Revenue=[10., 20., 70., 80.] * 6)
        plan = check_upload(frame, "Which region had the highest revenue?")["calculation"]
        answer = calculate(frame, plan)
        self.assertEqual(len(answer["rows"]), 2)
        for edit in (lambda a: a["rows"].pop(), lambda a: a.update(group_count=3),
                     lambda a: a.update(matched=23), lambda a: a["rows"][0].update(value=math.nan),
                     lambda a: a["rows"][0].update(value=math.inf), lambda a: a["rows"][0].pop("count")):
            changed = deepcopy(answer)
            edit(changed)
            with self.assertRaises(Disagreement):
                verify_calculation(frame, plan, changed)

    def test_intermediate_entity_amount_even_when_count_is_correct(self):
        projects = self.orders.assign(ProjectID=[f"P{i // 2}" for i in range(24)],
                                      Cost=[70, 50, 60, 80] * 6, Budget=[40, 60, 65, 85] * 6)
        question = "Count ProjectID with total Cost > total Budget"
        gate = self.run_question(question, projects)
        self.assertTrue(gate.get("rechecked"), gate)
        self.assertEqual(gate["direct_answer"]["rows"][0]["value"], 6)

        def wrong_total(frame, plan):
            answer = calculate(frame, plan)
            answer["rows"][0]["right_total"] += 1
            return answer

        with patch("vibedash.direct_answers.calculate", side_effect=wrong_total):
            self.assert_held(self.run_question(question, projects))

    def test_offsetting_cent_errors_in_segments_and_nested_factors(self):
        frame = factors.sample()
        for level in range(3):
            with self.subTest(level=level):
                gate = check_upload(frame, factors.QUESTION)
                self.assertTrue(gate.pop("rechecked"))
                rows = gate["direct_answer"]["rows"]
                if level == 0:
                    rows[0]["contribution"] += .01
                    rows[1]["contribution"] -= .01
                else:
                    pair = rows[0]["factors"]
                    if level == 2:
                        pair = pair[0]["components"]
                    pair[0]["impact_cents"] += 1
                    pair[1]["impact_cents"] -= 1
                with patch("vibedash.question_gate.revenue_change", return_value=gate):
                    self.assert_held(check_upload(frame, factors.QUESTION))

    def test_internally_consistent_but_incorrect_scenario(self):
        frame = sales.sample()
        gate = check_upload(frame, sales.QUESTION)
        self.assertTrue(gate.pop("rechecked"))
        scenario = gate["direct_answer"]["scenario"]
        scenario["cents"] += 1
        scenario["delta"] += 1
        with patch("vibedash.question_gate.revenue_scenario", return_value=gate):
            self.assert_held(check_upload(frame, sales.QUESTION))

    def test_verifier_failure_never_publishes_or_leaks_details(self):
        with patch("vibedash.direct_answers.verify_calculation", side_effect=RuntimeError("private data")):
            gate = self.run_question("Total Revenue")
        self.assert_held(gate, "verification_unavailable")
        self.assertNotIn("private data", str(gate))

    def test_clarification_preview_requires_verification(self):
        frame = self.orders.rename(columns={"Revenue": "NetMetric"})

        def turn():
            return review(frame, "NetMetric by Region", "en", row_limit=100,
                          reply=dict(code="ambiguous_operation", answer="average"))

        result = turn()
        self.assertIn("preview", result)
        self.assertTrue(result["question_check"]["rechecked"])
        with patch("vibedash.direct_answers.calculate", side_effect=corrupt):
            blocked = turn()
        self.assertNotIn("preview", blocked)
        self.assertNotIn("rechecked", blocked["question_check"])
        self.assertEqual(blocked["question_check"]["codes"], ["calculation_mismatch"])

    def test_web_report_and_export_withhold_the_answer_without_a_fallback(self):
        import web_app
        from flask import render_template

        raw = self.orders.to_csv(index=False).encode()

        def upload():
            return dict(prompt="Total Revenue by Region", datafile=(BytesIO(raw), "orders.csv"))

        with (TemporaryDirectory() as root, patch.dict(web_app.app.config, {"UPLOAD_FOLDER": root}),
              patch("vibedash.routes.save_session_data") as save, web_app.app.test_client() as client):
            ready = client.post("/vibedash/readiness", data=upload()).get_json()
            contract = json.dumps(dict(ready["semantic_contract"], confirmed=True))
            for good in (True, False):
                with patch("vibedash.direct_answers.calculate", side_effect=calculate if good else corrupt):
                    page = client.post("/vibedash/preview", data=dict(upload(), semantic_contract=contract))
                self.assertEqual(page.status_code, 200)
                data = save.call_args.args[1]
                report = data["dashboard_data"]["two_level_report"]
                self.assertEqual(bool(report["answer"]), good)
                exported = render_template("vibedash_evidence.html", session_id="test", export_mode=True,
                                           **{k: data[k] for k in ("viz_spec", "dashboard_data", "filename", "prompt")})
                for html in (page.get_data(as_text=True), exported):
                    self.assertEqual("Calculation checked against the source rows." in html, good)
                    self.assertEqual("The result has been withheld." in html, not good)
                    self.assertNotIn("987654321", html)
