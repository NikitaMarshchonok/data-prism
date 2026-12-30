"""Business concepts on independent records with competing measures and explicit units."""

import unittest

import pandas as pd

from evaluate_business_exam_v3 import observe
from src.direct_answers import calculate
from vibedash.data_profile import profile_data
from vibedash.question_gate import check_upload


class BusinessMetricTests(unittest.TestCase):
    def setUp(self):
        self.jobs = pd.DataFrame({
            "Branch": ["Lake", "Lake", "Bay", "Bay"] * 2,
            "Cost": [30, 60, 20, 80] * 2,
            "WordCount": [10, 50, 20, 80] * 2,
            "DistanceKm": [1.5, 3, 2, 8] * 2,
            "DistanceMeters": [1500, 3000, 2000, 8000] * 2,
            "Revenue": [500, 600, 200, 800] * 2,
        })

    def answer(self, frame, text):
        gate = check_upload(frame, text)
        self.assertEqual(gate["status"], "answer", (text, gate["codes"]))
        return calculate(frame, gate["calculation"])

    def blocked(self, frame, text, **kwargs):
        gate = check_upload(frame, text, **kwargs)
        self.assertIn(gate["status"], ("ask", "stop"), (text, gate.get("calculation")))
        self.assertNotIn("calculation", gate)
        self.assertNotIn("direct_answer", gate)
        return gate

    def test_qualified_money_has_no_unqualified_fallback(self):
        frame = self.jobs.assign(GrossRevenueUSD=self.jobs.Revenue, GrossRevenueEUR=self.jobs.Revenue / 2,
                                 NetRevenueUSD=self.jobs.Revenue - self.jobs.Cost,
                                 NetProfitUSD=self.jobs.Cost, COGS=self.jobs.Cost + 1)
        for text, column in [
            ("Total gross sales revenue USD", "GrossRevenueUSD"),
            ("Сумма валовой выручки EUR", "GrossRevenueEUR"),
            ("Сумма чистой выручки USD", "NetRevenueUSD"),
            ("Median net profit USD", "NetProfitUSD"),
            ("Total cost of goods sold", "COGS"),
        ]:
            with self.subTest(text=text):
                plan = check_upload(frame, text)["calculation"]
                self.assertEqual(plan["measure"], column)
        for text in ("Total gross revenue GBP", "Median adjusted net revenue USD",
                     "Total gross revenue", "Total gross profit USD", "Total amount billed"):
            self.blocked(frame, text)
        self.blocked(self.jobs, "Total cost of goods sold")

    def test_acronyms_do_not_change_the_requested_operation(self):
        frame = self.jobs.assign(ARPU=self.jobs.Cost, GMV=self.jobs.Revenue, MRR=self.jobs.Cost * 2)
        for name in ("average revenue per user", "средняя выручка на пользователя"):
            self.assertEqual(self.answer(frame, f"Median {name}")["rows"][0]["value"], 45)
        self.assertEqual(self.answer(frame, "P50 gross merchandise value")["rows"][0]["value"], 550)
        self.assertEqual(self.answer(frame, "Медиана ежемесячной регулярной выручки")["rows"][0]["value"], 90)
        self.blocked(frame, "Median annual recurring revenue")
        self.blocked(self.jobs, "Median average revenue per user")

    def test_ambiguity_preserves_scope_and_exact_header_wins(self):
        frame = self.jobs.assign(GuestCount=self.jobs.WordCount, Guests=self.jobs.WordCount + 3)
        for table in (frame, frame.iloc[:, ::-1]):
            gate = self.blocked(table, "Total number of guests for Lake")
            self.assertEqual(gate["codes"], ["ambiguous_measure"])
            options = gate["items"][0]["options"]
            self.assertEqual({o["label"] for o in options}, {"Guests", "GuestCount"})
            for option in options:
                result = self.answer(table, option["question"])
                self.assertEqual(result["rows"][0]["value"], 120 if option["label"] == "GuestCount" else 132)
            self.assertEqual(self.answer(table, "Total guests for Lake")["rows"][0]["value"], 132)

    def test_components_keep_their_qualifiers_and_both_operands(self):
        frame = self.jobs.assign(WorkshopRevenue=self.jobs.Cost, GuideRevenue=self.jobs.WordCount,
                                 NetGuideRevenue=self.jobs.Revenue)
        for text in ("How much did each branch earn from workshops and guides together?",
                     "What was the combined revenue from workshops and guides at each branch?"):
            result = self.answer(frame, text)
            self.assertEqual({r["label"]: r["value"] for r in result["rows"]}, {"Lake": 300, "Bay": 400})
            self.blocked(frame.drop(columns="GuideRevenue"), text)
            self.blocked(frame, text.replace("guides", "workshop"))
            self.blocked(frame, text + " Exclude cancellations.")
        self.blocked(frame.assign(Guide_Revenue=frame.GuideRevenue),
                     "How much did each branch earn from workshops and guides together?")

    def test_cost_is_pooled_over_the_selected_quantity(self):
        for text in ("Cost per word by Branch", "Total cost / total words by Branch",
                     "Сумма затрат / сумма слов по филиалам",
                     "How much did we spend per word if we spread total costs across all words?"):
            with self.subTest(text=text):
                answer = self.answer(self.jobs, text)
                self.assertEqual(answer["unit"], "currency")
                actual = {r["label"]: (r["value"], r["numerator"], r["denominator"]) for r in answer["rows"]}
                if "spread" in text:
                    self.assertEqual(actual, {"": (380 / 320, 380, 320)})
                else:
                    self.assertEqual(actual, {"Lake": (1.5, 180, 120), "Bay": (1, 200, 200)})
        self.assertEqual(self.answer(self.jobs, "Count rows where words > 20")["rows"][0]["value"], 4)

    def test_cost_requires_compatible_quantities_and_complete_evidence(self):
        text = "Total cost / total words by Branch"
        for word_count in ([0, 0, 20, 80], [1, -1, 4, 2], [5, None, 2, 8], [1.5, 2, 3, 4]):
            self.blocked(self.jobs.assign(WordCount=word_count * 2), text)
        self.blocked(self.jobs.assign(Currency=["USD", "EUR"] * 4), text)
        self.blocked(self.jobs.assign(Spend=self.jobs.Cost), "Cost per word")
        self.blocked(self.jobs, text, profiles={"WordCount": {"unit": "number"}})
        profile = profile_data(self.jobs)
        profile["roles"]["WordCount"] = "identifier"
        self.blocked(self.jobs, text, profile=profile)
        self.blocked(self.jobs, "How much did we spend per word if we spread total costs across all guests?")

    def test_distance_scale_is_part_of_the_denominator(self):
        table = self.jobs.assign(SpeedKm=self.jobs.Cost, BudgetHours=self.jobs.Cost, Score=self.jobs.Cost)
        for text, value in (("Sum Cost / sum DistanceKm for Lake", 20),
                            ("Cost per kilometer for Lake", 20),
                            ("Total Cost / total distance in kilometres for Lake", 20),
                            ("Sum Cost / sum DistanceMeters for Lake", 0.02)):
            self.assertAlmostEqual(self.answer(table, text)["rows"][0]["value"], value)
        for name in ("SpeedKm", "Revenue", "BudgetHours", "Score", "Distance", "DistanceMiles"):
            self.blocked(table, "Total Cost / total " + name)

    def test_quartile_honors_count_and_population(self):
        table = self.jobs.assign(ActiveUnits=self.jobs.WordCount)
        for name, value in (("upper", 50), ("first", 10)):
            text = f"For Lake, what's the {name} quartile of the number of active units per observation?"
            self.assertEqual(self.answer(table, text)["rows"][0]["value"], value)
            self.blocked(table, text.replace("active units", "revenue"))
            self.blocked(table, text.replace("observation", "invoice"))
            self.blocked(table, text, profiles={"ActiveUnits": {"unit": "currency"}})

    def test_weight_must_match_the_counted_population(self):
        table = self.jobs.assign(Rejected=[1, 0, 2, 1] * 2, Batches=[1, 99, 2, 4] * 2)
        text = "What percent of all batches were rejected at each branch? Give every batch equal weight."
        for question in (text, "Overall Rejected / Batches as a percentage by Branch"):
            answer = self.answer(table, question)
            self.assertEqual({r["label"]: r["value"] for r in answer["rows"]}, {"Lake": 1, "Bay": 50})
        self.blocked(table, text.replace("every batch", "every row"))
        self.blocked(table.assign(Rejected=[2, 0, 2, 1] * 2), text)

    def test_web_answer_shows_the_resolved_inputs_and_verification(self):
        table = self.jobs.assign(JobID=[f"job-{i}" for i in range(len(self.jobs))])
        observed = observe(table.to_csv(index=False).encode(), "Total Cost / total words for Lake")
        self.assertEqual((observed["preflight"], observed["status"]), ("answer", "answer"))
        self.assertTrue(observed["notice"] and observed["rechecked"])
        self.assertIn("WordCount", observed["headline"])
        self.assertEqual(observed["direct"]["rows"][0]["value"], 1.5)
