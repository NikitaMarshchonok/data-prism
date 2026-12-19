"""Independent examples for population choice, missing observations and units."""

import json
import unittest

import pandas as pd

from src.direct_answers import calculate
from vibedash.direct_answers import add_calculation, wording
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.question_gate import check_upload
from vibedash.spec import VizSpec
from vibedash.two_level_report import report_in


class QuestionMetricTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "Date": pd.to_datetime(["2024-01-31 23:00", "2024-02-01 11:00", "2024-02-01 17:00",
                                    "2024-02-04 09:00", "2024-02-12 09:00", "2024-02-29 20:00"] * 4),
            "Plan": ["Free", "Plus", "Plus", "Pro", "Pro", "Plus"] * 4,
            "Region": ["West", "East", "East", "West", "West", "West"] * 4,
            "CustomerID": ["C1", "C1", "C2", "C3", "C3", "C2"] * 4,
            "Revenue": [1000., 10., 20., 70., 80., 20.] * 4,
            "WaitMinutes": [15., 20., 35., 50., 65., 80.] * 4,
            "RefundRate": [.1, .2, .3, .4, .5, .6] * 4,
        }, index=[12, 11, 10, 9, 8, 7] * 4)

    def result(self, question, frame=None):
        frame = self.frame if frame is None else frame
        gate = check_upload(frame, question)
        self.assertEqual(gate["status"], "answer", (question, gate))
        plan = json.loads(json.dumps(gate["calculation"]))
        result = calculate(frame, plan)
        json.dumps(result, allow_nan=False)
        return result

    def test_date_scope_is_not_part_of_the_numerator(self):
        for question in ("What percentage of rows in February 2024 had WaitMinutes > 35?",
                         "Percentage of rows where WaitMinutes > 35 in February 2024",
                         "Какая доля строк за февраль 2024 где WaitMinutes больше 35?"):
            with self.subTest(question=question):
                result = self.result(question)
                row = result["rows"][0]
                self.assertEqual((row["numerator"], row["denominator"], row["value"]), (12, 20, 60))
                self.assertEqual((result["used"], result["total"]), (20, 24))

    def test_threshold_counts_keep_zero_and_include_boundaries(self):
        for condition, expected in [("WaitMinutes > 35", 12), ("WaitMinutes >= 35", 16),
                                    ("WaitMinutes > 80", 0), ("WaitMinutes > 35 and Plan = Plus", 4),
                                    ("RefundRate >= 50%", 8)]:
            with self.subTest(condition=condition):
                result = self.result(f"How many rows where {condition}?")
                self.assertEqual((result["rows"][0]["value"], result["used"]), (expected, expected))
        grouped = self.result("Count rows with WaitMinutes > 60 by Region")
        self.assertEqual({r["label"]: r["value"] for r in grouped["rows"]}, {"West": 8, "East": 0})

    def test_share_of_amount_and_share_of_rows_use_different_weights(self):
        for question in ("What share of total Revenue came from Pro in February 2024?",
                         "Доля выручки для Pro за февраль 2024"):
            row = self.result(question)["rows"][0]
            self.assertEqual((row["numerator"], row["denominator"], row["value"]), (600, 800, 75))
        row = self.result("Share of rows in 2024-02 where Plan = Pro")["rows"][0]
        self.assertEqual((row["numerator"], row["denominator"], row["value"]), (8, 20, 40))
        self.assertEqual(self.result("Share of total Revenue from Free in 2024-02")["rows"][0]["value"], 0)

    def test_group_share_uses_grand_total_and_row_share_uses_local_denominator(self):
        population = self.result("Share of rows by Plan in February 2024")
        self.assertEqual([(r["label"], r["value"], r["denominator"]) for r in population["rows"]],
                         [("Plus", 60, 20), ("Pro", 40, 20)])
        result = self.result("Share of total Revenue by Plan in February 2024")
        self.assertEqual([(r["label"], r["value"], r["denominator"]) for r in result["rows"]],
                         [("Pro", 75, 800), ("Plus", 25, 800)])
        rows = self.result("Share of rows where WaitMinutes > 30 by Region")["rows"]
        self.assertEqual([(r["label"], r["value"], r["denominator"]) for r in rows],
                         [("West", 75, 16), ("East", 50, 8)])

    def test_percentile_interpolation_endpoints_and_percent_scale(self):
        frame = self.frame.iloc[:6].copy()
        for question, expected in [("P0 WaitMinutes", 15), ("90th percentile of WaitMinutes", 72.5),
                                   ("95-й перцентиль WaitMinutes", 76.25), ("P100 WaitMinutes", 80)]:
            self.assertAlmostEqual(self.result(question, frame)["rows"][0]["value"], expected)
        rows = self.result("P50 WaitMinutes by Region in 2024-02")["rows"]
        self.assertEqual({r["label"]: r["value"] for r in rows}, {"West": 65, "East": 27.5})
        dashboard = generate_dashboard_data(self.frame.reset_index(drop=True), VizSpec(title="Rates"),
                                            prompt="P50 RefundRate")
        self.assertIn("35%", dashboard["two_level_report"]["headline"])
        self.assertIn("linear interpolation", dashboard["two_level_report"]["answer"][0]["plain"]["meaning"])

    def test_distinct_identifiers_and_calendar_days(self):
        result = self.result("How many unique customers in 2024-02?")
        self.assertEqual((result["used"], result["rows"][0]["value"]), (20, 3))
        self.assertEqual(self.result("Сколько уникальных CustomerID где Plan = Pro?")["rows"][0]["value"], 1)
        self.assertEqual(self.result("Count distinct dates in 2024-02")["rows"][0]["value"], 4)
        self.assertEqual(self.result("Count distinct Date in 2024-02")["rows"][0]["value"], 5)
        grouped = self.result("Count distinct CustomerID by Plan")["rows"]
        self.assertEqual({r["label"]: r["value"] for r in grouped}, {"Free": 1, "Plus": 2, "Pro": 1})
        frame = self.frame.assign(CustomerID=[" C1", "C1", " ", None, "C2", "C2"] * 4)
        distinct = self.result("How many distinct CustomerID values are there?", frame)
        self.assertEqual((distinct["used"], distinct["rows"][0]["value"]), (16, 2))

    def test_ratio_of_totals_is_not_a_mean_of_row_percentages(self):
        frame = self.frame.assign(Defects=[1, 0] * 12, Produced=[1., 99.] * 12)
        question = "Percentage of total Defects divided by total Produced"
        row = self.result(question, frame)["rows"][0]
        self.assertEqual((row["value"], row["numerator"], row["denominator"]), (1, 12, 1200))

    def test_ambiguous_or_unsafe_operations_withhold_results(self):
        frame = self.frame.assign(OtherMinutes=self.frame.WaitMinutes, OrderID=self.frame.CustomerID)
        for question in ["How many tickets took longer than 40 minutes?", "Count rows with WaitMinutes over 1 hour",
                         "How many orders with Revenue > 25?", "P110 Revenue", "P95 CustomerID",
                         "Share of total RefundRate from Pro", "Share of total Revenue from Unknown",
                         "How many distinct Unknown values are there?", "Count rows where Revenue > 10 or 1 = 1",
                         "Share of total CustomerID by Plan", "Share of rows where Unknown > 10"]:
            with self.subTest(question=question):
                gate = check_upload(frame, question)
                self.assertIn(gate["status"], {"ask", "stop"}, gate)
                self.assertNotIn("calculation", gate)

    def test_invalid_denominators_and_missing_predicates_are_not_zero(self):
        for question, frame, expected in [
            ("Share of total Revenue from Pro", self.frame.assign(Revenue=0.), "share_invalid"),
            ("Share of total Revenue from Pro", self.frame.assign(Revenue=[-1., 10.] * 12), "share_invalid"),
            ("Share of rows where WaitMinutes > 30",
             self.frame.assign(WaitMinutes=[None, 40.] * 12), "metric_incomplete"),
        ]:
            with self.subTest(question=question):
                gate = check_upload(frame, question)
                add_calculation(gate, frame, {"Revenue": {"unit": "currency"}}, {})
                self.assertEqual(gate["codes"], [expected])
                self.assertNotIn("direct_answer", gate)

    def test_report_shows_parts_and_replays_without_source_rows(self):
        frame = self.frame.reset_index(drop=True)
        data = generate_dashboard_data(frame, VizSpec(title="Amounts"),
                                       prompt="What percentage of total Revenue came from Pro in 2024-02?")
        direct = data["question_check"]["direct_answer"]
        self.assertEqual(direct["unit"], "percent")
        self.assertNotIn("C1", json.dumps(direct))
        for language in ("en", "ru"):
            report = report_in(data, language)
            self.assertIn("75%", report["headline"])
            self.assertIn("600 / 800", report["answer"][0]["plain"]["meaning"])
            self.assertTrue(report["answer"][0]["verified"])
            self.assertIn("Pro", wording(direct, language)[0])

    def test_hidden_groups_still_contribute_to_grand_total(self):
        frame = self.frame.assign(Region=[f"Region {i % 12}" for i in range(24)])
        result = self.result("Share of total Revenue by Region", frame)
        self.assertEqual((result["group_count"], len(result["rows"]), result["used"]), (12, 10, 24))
        self.assertTrue(all(row["denominator"] == 4800 for row in result["rows"]))
        self.assertLess(sum(row["value"] for row in result["rows"]), 100)

    def test_invalid_component_or_missing_value_blocks_the_whole_share(self):
        for parts, expected in [([2, 0], "share_invalid"), ([1, None], "metric_incomplete")]:
            frame = self.frame.assign(Defects=parts * 12, Produced=[1., 99.] * 12)
            gate = check_upload(frame, "Percentage of total Defects divided by total Produced")
            add_calculation(gate, frame, {"Defects": {"unit": "count"}}, {})
            self.assertEqual(gate["codes"], [expected])
            self.assertNotIn("direct_answer", gate)
