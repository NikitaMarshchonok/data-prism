"""Regression tests for choosing a column and preserving the requested calculation."""

import unittest

import pandas as pd

from evaluate_business_exam import frozen, score
from evaluate_cross_domain import ask
from src.direct_answers import calculate
from src.semantic_contract import infer_semantic_contract
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.question_gate import check_upload, message
from vibedash.spec import VizSpec, parse_prompt_to_viz_spec
from vibedash.task_router import route_task


class QuestionIntentTests(unittest.TestCase):
    def setUp(self):
        self.capacity = pd.DataFrame({
            "OccupiedBeds": [1, 5, 6, 3] * 6, "Beds": [8, 12, 8, 12] * 6,
            "Ward": ["South", "South", "North", "North"] * 6,
        })
        self.purchases = pd.DataFrame({
            "Date": pd.to_datetime((["2026-05-04"] * 6 + ["2026-06-01"]) * 3),
            "Branch": ["Elm", "Elm", "Elm", "Elm", "Elm", "Oak", "Elm"] * 3,
            "TransactionType": ["Purchase", "Purchase", "Return", "Purchase", "Return", "Purchase", "Purchase"] * 3,
            "ClientID": ["A", "A", "B", "C", "A", "D", "E"] * 3,
            "Amount": [12, 20, 5, 0, 8, 40, 20] * 3,
        })
        self.question = "How many different clients made a purchase at Elm in May 2026?"

    def answer(self, frame, question):
        gate = check_upload(frame, question)
        self.assertEqual(gate["status"], "answer", gate)
        return calculate(frame, gate["calculation"])

    def withheld(self, frame, question, code=None):
        check = check_upload(frame, question)
        self.assertIn(check["status"], {"ask", "stop"}, check)
        self.assertNotIn("calculation", check)
        self.assertNotIn("direct_answer", check)
        if code:
            self.assertEqual(check["codes"], [code])
        for language in ("en", "ru"):
            self.assertNotEqual(message(check["items"][0], language), "Check the question.")
        return check["items"][0]["options"]

    def test_low_cardinality_capacity_survives_column_order_and_cannot_default_to_sum(self):
        for frame in (self.capacity, self.capacity.iloc[::-1, ::-1]):
            columns = {c["name"]: c for c in infer_semantic_contract(frame)["columns"]}
            self.assertEqual((columns["Beds"]["role"], columns["Beds"]["unit"]), ("measure", "count"))
            result = self.answer(frame, "Median Beds for South")
            self.assertEqual((result["measure"], result["rows"][0]["value"], result["used"]), ("Beds", 10, 12))
        self.withheld(self.capacity, "Beds by Ward", "ambiguous_operation")

    def test_reviewed_role_blocks_related_measure_in_final_report(self):
        contract = infer_semantic_contract(self.capacity, confirmed=True)
        contract["columns"][1].update(role="category", unit="none")
        data = generate_dashboard_data(self.capacity, VizSpec(title="Beds"), prompt="Median Beds",
                                       semantic_contract=contract)
        self.assertEqual(data["question_check"]["codes"], ["column_role"])
        self.assertNotIn("direct_answer", data["question_check"])
        self.assertFalse(data["two_level_report"]["answer"])

    def test_incompatible_names_cannot_be_replaced_by_measures_or_groups(self):
        frame = self.capacity.assign(Beds=["small", "large"] * 12, WardBeds=["X", "Y"] * 12)
        self.withheld(frame, "Median Beds", "column_role")
        self.withheld(frame, "P80 Beds", "metric_column")
        self.withheld(frame, "Count rows where Beds > 4")
        self.withheld(self.capacity.assign(WardBeds=frame.WardBeds), "Median OccupiedBeds by Beds", "column_role")
        self.withheld(self.purchases.assign(ClientIDAmount=self.purchases.Amount), "Average ClientID",
                      "identifier_measure")

    def test_literal_spelling_beats_normalized_collision_and_ambiguous_name_is_withheld(self):
        frame = self.capacity.assign(NetRevenue=[5, 9] * 12, Net_Revenue=[16, 24] * 12)
        self.assertEqual(self.answer(frame, "Median Net_Revenue")["rows"][0]["value"], 20)
        self.assertEqual(self.answer(frame, "P50 NetRevenue")["rows"][0]["value"], 7)
        self.withheld(frame, "Median Net Revenue", "ambiguous_measure")
        self.withheld(frame, "Count rows where Net-Revenue > 8")
        self.withheld(frame, "P50 Net Revenue", "metric_column")

    def test_partial_match_requires_confirmation_without_changing_request(self):
        frame = self.capacity.rename(columns={"Ward": "SalesTeam"}).assign(NetSales=[11, 22, 33, 44] * 6)
        options = self.withheld(frame, "Bottom 2 SalesTeam by median Sales where Beds > 9", "confirm_column")
        self.assertEqual(options, [{"label": "NetSales",
                                    "question": "Bottom 2 SalesTeam by median NetSales where Beds > 9"}])
        result = self.answer(frame, options[0]["question"])
        self.assertEqual([(row["label"], row["value"]) for row in result["rows"]], [("South", 22), ("North", 44)])
        self.assertEqual(result["used"], 12)

    def test_qualifiers_currency_and_rates_are_not_interchangeable(self):
        frame = self.capacity.assign(NetRevenue=[100, 200] * 12, ProfitMargin=[.1, .2] * 12,
                                     Sales=[4, 7] * 12, Income=[4, 9] * 12, FeePct=[5, 6] * 12)
        for question in ["Total revenue", "Total GrossRevenue", "Average profit", "Медиана прибыли",
                         "Total Fees", "Median OccupiedBeds%", "Average Beds + Ward", "Медиана доходности",
                         "What drives profit?", "Forecast Revenue for the next 7 days"]:
            with self.subTest(question=question):
                self.withheld(frame, question)

    def test_driver_breakdown_preserves_revenue_definition(self):
        frame = pd.DataFrame({"Month": ["2025-01", "2025-02"] * 3,
                              "Segment": ["A", "A", "B", "B", "C", "C"], "NetRevenue": [12, 3, 8, 4, 2, 4]})
        question = "Why did revenue fall by segment?"
        options = self.withheld(frame, question, "confirm_column")
        self.assertEqual(check_upload(frame, options[0]["question"])["direct_answer"]["measure"], "NetRevenue")
        self.withheld(frame.assign(Revenue=["low", "high"] * 3), question, "revenue_metric")

    def test_per_is_part_of_a_rate_name_when_the_schema_contains_it(self):
        frame = self.capacity.assign(Sales=[400, 600, 800, 200] * 6, sales_per_hour=[10, 20, 30, 40] * 6,
                                     Hour=["AM", "PM"] * 12)
        self.assertEqual(check_upload(frame, "Does Beds affect sales per hour?")["status"], "answer")
        result = self.answer(frame, "Median Sales per Hour")
        self.assertEqual((result["measure"], result["group"], result["rows"][0]["value"]),
                         ("sales_per_hour", None, 25))
        grouped = self.answer(frame, "Median Sales per Hour by Ward")
        self.assertEqual((grouped["measure"], grouped["group"]), ("sales_per_hour", "Ward"))
        self.assertEqual(self.answer(frame, "Total Sales per Ward")["group"], "Ward")

    def test_chart_and_answer_use_the_same_measure_despite_overlapping_names(self):
        frame = self.capacity[["Beds", "OccupiedBeds", "Ward"]]
        question = "Median Occupied Beds by Ward where Beds > 9"
        spec = parse_prompt_to_viz_spec(question, list(frame), dataframe=frame)
        chart = next(c for c in spec.charts if c.group == "Ward")
        self.assertEqual((chart.y, chart.agg), ("OccupiedBeds", "median"))
        self.assertEqual(spec.metrics[0].expr, "median(OccupiedBeds)")

    def test_distinct_buyers_preserve_event_store_and_month(self):
        frame = self.purchases.sample(frac=1, random_state=3)
        for question in (self.question, "Can you tell me how many unique clients bought at Elm in May 2026?",
                         "Сколько разных покупателей совершили покупку в Elm за май 2026?"):
            with self.subTest(question=question):
                result = self.answer(frame, question)
                self.assertEqual((result["measure"], result["used"], result["rows"][0]["value"]), ("ClientID", 9, 2))
        returned = self.answer(frame, "How many distinct clients made a return at Elm in May 2026?")
        self.assertEqual((returned["used"], returned["rows"][0]["value"]), (6, 2))
        share = self.answer(frame, "What percentage of rows in May 2026 were returns?")
        self.assertEqual((share["rows"][0]["numerator"], share["rows"][0]["denominator"]), (6, 18))

    def test_distinct_entities_and_distinct_values_are_different(self):
        frame = self.purchases.assign(Clients=[4, 7, 7] * 7)
        self.assertEqual(self.answer(frame, "Count distinct clients")["rows"][0]["value"], 5)
        self.assertEqual(self.answer(frame, "Count distinct values of Clients")["rows"][0]["value"], 2)
        self.assertEqual(self.answer(self.capacity, "How many different wards were there?")["rows"][0]["value"], 2)
        self.withheld(frame.drop(columns="ClientID"), self.question, "metric_column")

    def test_field_names_do_not_trigger_driver_forecast_or_experiment_workflows(self):
        frame = self.purchases.rename(columns={"ClientID": "DriverID", "Branch": "Variant"})
        frame["ForecastAmount"] = frame.Amount * 1.5
        self.assertEqual(self.answer(frame, "How many different DriverID values are there?")["rows"][0]["value"], 5)
        result = self.answer(frame, "Median ForecastAmount by Variant")
        self.assertEqual((result["measure"], result["group"]), ("ForecastAmount", "Variant"))
        profile = {"roles": {"ForecastAmount": "measure", "DriverID": "identifier"}}
        self.assertTrue(route_task(profile, "Forecast next month's revenue")["task"].startswith("forecast"))
        self.assertNotIn("calculation", route_task(profile, "How many orders will we get next month?"))

    def test_ambiguous_actions_ids_and_locations_do_not_fall_back_to_row_counts(self):
        frame = self.purchases
        for changed in (frame.drop(columns="TransactionType"), frame.assign(Event=frame.TransactionType),
                        frame.assign(ClientKey=frame.ClientID), frame.rename(columns={"Branch": "Brand"}),
                        frame.assign(Store=frame.Branch), frame.replace("Purchase", "Pending")):
            with self.subTest(columns=list(changed)):
                self.withheld(changed, self.question)
        self.withheld(frame, "How many deals did different clients close?", "count_scope")
        self.withheld(frame, "How many different clients bought at Elm excluding discounts?")
        self.withheld(frame, "How many different clients bought something at Elm or returned something?")

    def test_exam_regressions_through_readiness_and_preview(self):
        inputs, manifest = frozen()
        cases = {case["name"]: case for case in manifest["cases"]}
        for key in ("saas_02", "retail_04", "retail_06"):
            with self.subTest(case=key):
                case = cases[key]
                observed = ask(inputs[case["domain"]], case["question"])
                self.assertEqual(score(case, observed)[0], "correct", observed)
