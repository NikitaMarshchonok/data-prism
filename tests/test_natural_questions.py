"""Equivalent business requests on new tables, with independently specified answers."""

import unittest

import pandas as pd

from evaluate_cross_domain import ask
from src.direct_answers import calculate
from src.semantic_contract import infer_semantic_contract, profiles_from_semantic_contract
from vibedash.data_profile import profile_data
from vibedash.question_gate import check_upload
from vibedash.spec import parse_prompt_to_viz_spec


def examples():
    # The two branches reverse order between total and mean. Every customer can return.
    shops = pd.DataFrame({
        "Date": ["2026-03-01", "2026-03-06", "2026-03-14", "2026-03-30", "2026-03-31", "2026-04-01"],
        "Branch": ["Cedar", "Cedar", "Cedar", "Lake", "Lake", "Cedar"],
        "Channel": ["Web", "Desk", "Web", "Desk", "Web", "Desk"],
        "CustomerID": ["a", "a", "b", "c", "c", "d"],
        "Revenue": [40, 40, 30, 50, 50, 90], "NetRevenue": [20, 20, 12, 48, 49, 75],
        "Cost": [10, 15, 20, 25, 25, 40],
    })
    operations = pd.DataFrame({
        "District": ["Vale", "Vale", "Ridge", "Ridge", "Ridge", "Vale"],
        "Calls": [20, 80, 100, 60, 40, 100], "Dropped": [2, 8, 4, 6, 10, 20],
        "LatencyMs": [20, 40, 30, 60, 90, 80], "DelayMinutes": [2, 3, 5, 4, 1, 3],
        "DropRate": [.1, .1, .04, .1, .25, .2],
    })
    yield shops, {"": 210}, "Total Revenue in March 2026", (
        "How much revenue did we bring in during March 2026?",
        "Сколько выручки мы получили за март 2026 года?")
    yield shops, {"Cedar": 110, "Lake": 100}, "Total Revenue by Branch in March 2026", (
        "For each branch, how much sales revenue did we generate in March 2026?",
        "Покажи общую выручку по филиалам за март 2026 года.")
    yield shops, {"Lake": 50}, "Top 1 Branch by average Revenue in March 2026", (
        "Which branch earned the most revenue on average in March 2026?",
        "In March 2026, which branch had the highest mean sales revenue?")
    yield shops, {"Cedar": 15, "Lake": 25}, "Median Cost by Branch in March 2026", (
        "In March 2026, show me median cost broken down by branch.",
        "Какая медиана затрат по филиалам за март 2026 года?")
    yield shops, {"": 2}, "Count distinct CustomerID for Cedar in March 2026", (
        "How many separate customers were there at Cedar in March 2026?",
        "Сколько разных клиентов в Cedar за март 2026 года?")
    yield shops, {"": 40}, "Share of total Revenue from Web", (
        "What fraction of our revenue came from Web, as a percentage?",
        "What percentage of sales revenue did Web bring in?")
    yield shops, {"Cedar": 115, "Lake": 50}, "Total Revenue - Cost by Branch", (
        "For each branch, total revenue minus cost.",
        "Sum revenue less cost for each branch.")
    yield operations, {"": 60}, "P75 LatencyMs for District = Vale", (
        "Give me the 75th percentile of latency in milliseconds for district Vale.",
        "Назови 75-й процентиль задержки в миллисекундах для района Vale.")
    yield operations, {"Ridge": 100, "Vale": 100}, "Maximum Calls by District", (
        "What was the highest call volume for each district?",
        "For each district, show the maximum number of calls.")
    yield operations, {"": 12.5}, "Rate of Dropped / Calls", (
        "What percentage of all calls dropped?",
        "What fraction of calls were dropped, weighted by call volume?")
    yield operations, {"": 2}, "Count rows where Calls >= 80 and LatencyMs < 50", (
        "How many records had at least 80 calls and latency below 50 ms?",
        "On how many rows were calls at least 80 and latency under 50 milliseconds?")
    yield operations, {"": 180}, "Total Calls for District = Vale where LatencyMs >= 40", (
        "For district Vale, how many calls did we handle where LatencyMs >= 40?",
        "How many calls did we receive in district Vale with LatencyMs >= 40?")


class NaturalQuestionTests(unittest.TestCase):
    def setUp(self):
        cases = list(examples())
        self.shops, self.operations = cases[0][0], cases[-1][0]

    def withheld(self, frame, question, **kwargs):
        gate = check_upload(frame, question, **kwargs)
        self.assertIn(gate["status"], {"ask", "stop"}, gate)
        self.assertNotIn("calculation", gate)
        self.assertNotIn("direct_answer", gate)
        return gate

    def test_same_plan_and_answer(self):
        for frame, expected, reference, variants in examples():
            original = check_upload(frame, reference)
            self.assertEqual(original["status"], "answer", original)
            plan = original["calculation"]
            result = calculate(frame, plan)
            self.assertEqual({row["label"]: row["value"] for row in result["rows"]}, expected, reference)
            for question in variants:
                with self.subTest(question=question):
                    actual = check_upload(frame, question)
                    self.assertEqual(actual["status"], "answer", actual)
                    self.assertEqual(actual["calculation"], plan)
                    self.assertEqual(calculate(frame, actual["calculation"]), result)

    def test_exact_names_and_ambiguity_are_independent_of_column_order(self):
        frame = self.shops.assign(SalesRevenue=[100] * len(self.shops))
        for table in (frame, frame.iloc[:, ::-1]):
            question = "How much top line did we generate in March 2026?"
            issue = self.withheld(table, question)
            self.assertEqual(issue["codes"], ["ambiguous_measure"])
            options = issue["items"][0]["options"]
            self.assertEqual({o["label"] for o in options}, {"Revenue", "SalesRevenue"})
            for option in options:
                plan = check_upload(table, option["question"])["calculation"]
                self.assertEqual(plan["measure"], option["label"])
                expected = 500 if option["label"] == "SalesRevenue" else 210
                self.assertEqual(calculate(table, plan)["rows"][0]["value"], expected)
            exact = check_upload(table, "How much sales revenue did we generate?")
            self.assertEqual(exact["calculation"]["measure"], "SalesRevenue")
        self.withheld(frame, "What percentage of top line did Web bring in?")
        self.withheld(self.shops.drop(columns="Revenue"), "How much revenue did we earn?")

    def test_qualifiers_weights_and_conditions_are_never_optional(self):
        for question in (
            "How much gross revenue did we generate in March 2026?",
            "How much sales revenue did we earn in March 2026 excluding Desk?",
            "In March 2026, what is the total sales revenue and median cost?",
            "How many customers did we process in March 2026?",
            "What fraction of our revenue did Web refunds bring in?",
        ):
            with self.subTest(question=question):
                self.withheld(self.shops, question)
        for question in (
            "What fraction of calls were dropped, weighted by latency?",
            "How many calls did we receive where latency below 50 seconds?",
            "How many records had at least 80 calls and latency below 50 ms and bad coverage?",
            "For each district, how many calls did we receive except on weekends?",
        ):
            with self.subTest(question=question):
                self.withheld(self.operations, question)
        self.withheld(self.operations.drop(columns="Dropped"), "What percentage of calls dropped?")
        self.withheld(self.operations.assign(DroppedCalls=1), "What percentage of calls dropped?")
        self.withheld(self.operations.assign(CallVolume=100), "What fraction of calls dropped, weighted by call volume?")
        self.withheld(self.operations.assign(LatencyMilliseconds=100), "P75 latency in milliseconds")
        self.withheld(self.shops.assign(City=self.shops.Branch), "How many separate customers were there at Cedar?")

    def test_reviewed_role_and_unit_can_block_a_synonym(self):
        profile = profile_data(self.shops)
        question = "How much sales revenue did we generate?"
        profile["roles"]["Revenue"] = "identifier"
        self.assertEqual(self.withheld(self.shops, question, profile=profile)["codes"], ["identifier_measure"])
        profile["roles"]["Revenue"] = "measure"
        gate = self.withheld(self.shops, question, profile=profile, profiles={"Revenue": {"unit": "ratio"}})
        self.assertEqual(gate["codes"], ["sum_rate"])

    def test_transfer_to_other_columns_and_entities(self):
        frame = self.shops.assign(ResponseTimeMinutes=[5, 3, 9, 2, 4, 1], BookingID=range(6))
        for question, expected in (
            ("What was the longest response time in minutes for each branch?", {"Cedar": 9, "Lake": 4}),
            ("How much sales revenue did Cedar make during March 2026?", {"": 110}),
            ("In March 2026, what was our total top line?", {"": 210}),
            ("In March 2026, which branch earned the most revenue on average?", {"Lake": 50}),
            ("How many customers did branch Cedar serve during March 2026?", {"": 2}),
            ("What fraction of our revenue did Web bookings bring in, as a percentage?", {"": 40}),
            ("Could you show me total sales revenue less costs grouped by branch?", {"Cedar": 115, "Lake": 50}),
            ("Назови 50-й процентиль затрат на одну запись для филиала Cedar.", {"": 17.5}),
        ):
            with self.subTest(question=question):
                gate = check_upload(frame, question)
                self.assertEqual(gate["status"], "answer", gate)
                actual = calculate(frame, gate["calculation"])
                self.assertEqual({r["label"]: r["value"] for r in actual["rows"]}, expected)
        self.withheld(frame.drop(columns="CustomerID"), "How many customers did branch Cedar serve?")
        self.withheld(frame.assign(CustomerKey=range(6)), "How many customers did branch Cedar serve?")
        self.withheld(frame.assign(RefundID=["R1", None] * 3), "What fraction of revenue did Web refunds bring in?")

    def test_pooled_rate_by_group_retains_its_own_denominators(self):
        question = "For each district, what fraction of calls were dropped, weighted by call volume?"
        plan = check_upload(self.operations, question)["calculation"]
        self.assertEqual(plan, check_upload(self.operations, "Rate of Dropped / Calls by District")["calculation"])
        rows = calculate(self.operations, plan)["rows"]
        self.assertEqual({r["label"]: (r["numerator"], r["denominator"], r["value"]) for r in rows},
                         {"Vale": (30, 200, 15), "Ridge": (20, 200, 10)})

    def test_chart_and_kpi_use_resolved_fields(self):
        frame = self.shops.iloc[:, ::-1]
        profiles = profiles_from_semantic_contract(frame, infer_semantic_contract(frame, confirmed=True))
        spec = parse_prompt_to_viz_spec("Какая медиана затрат по филиалам за март 2026 года?",
                                        list(frame), dataframe=frame, column_profiles=profiles)
        self.assertEqual(spec.metrics[0].expr, "median(Cost)")
        self.assertEqual([(c.group, c.y, c.agg) for c in spec.charts if c.type == "bar"],
                         [("Branch", "Cost", "median")])

    def test_upload_and_preview_show_the_same_answer_for_each_pair(self):
        for frame, _, reference, variants in examples():
            # Two batches with separate record IDs meet the upload size and duplicate checks.
            data = pd.concat([frame, frame], ignore_index=True).assign(RecordID=range(2 * len(frame)))
            plan = check_upload(data, reference)["calculation"]
            expected = calculate(data, plan)["rows"]
            raw = data.to_csv(index=False).encode()
            for question in variants:
                with self.subTest(question=question):
                    reply = ask(raw, question)
                    self.assertEqual((reply["preflight"], reply["status"], reply["answered"]),
                                     ("answer", "answer", True), reply)
                    self.assertEqual(reply["direct"]["rows"], expected)
                    self.assertRegex(reply["headline"], r"\d")
