"""The figure a user reads first must answer the question about the selected rows."""

import io
import json
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src.demo_data import DEMO_DATASET_ID, DEMO_PROMPT, create_saas_growth_demo
from src.direct_answers import calculate
from src.semantic_contract import infer_semantic_contract
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.question_gate import check_upload
from vibedash.spec import VizSpec, parse_prompt_to_viz_spec
from vibedash.two_level_report import report_in


class DirectAnswerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = create_saas_growth_demo()

    def test_demo_answers_the_same_question_in_both_languages(self):
        questions = [
            ("Which plan has the highest revenue?", "sum", "3,836,357.17", "3 836 357,17"),
            ("Какой тариф приносит больше всего выручки?", "sum", "3,836,357.17", "3 836 357,17"),
            ("У какого тарифа самая высокая средняя выручка?", "mean", "54,805.10", "54 805,10"),
            (DEMO_PROMPT, "mean", "54,805.10", "54 805,10"),
        ]
        for question, operation, en_value, ru_value in questions:
            with self.subTest(question=question):
                data = generate_dashboard_data(self.demo, VizSpec(title="Plans"), prompt=question)
                direct = data["question_check"]["direct_answer"]
                self.assertEqual(direct["operation"], operation)
                self.assertEqual(direct["rows"][0]["count"], 70)
                for language, number in [("en", en_value), ("ru", ru_value)]:
                    report = report_in(data, language)
                    self.assertIn(number, report["headline"])
                    self.assertIn("Enterprise", report["headline"])
                    self.assertEqual(len(report["answer"]), 1)
                    answer = report["answer"][0]
                    self.assertTrue(answer["verified"], answer["problems"])
                    self.assertEqual(answer["expert"]["subject"], ["MonthlyRevenue", "Plan"])
                    self.assertEqual(answer["verdict"], "observed")

    def test_totals_and_averages_can_have_different_winners(self):
        frame = pd.DataFrame({"region": ["A", "A", "A", "B", "B", "C", "C"],
                              "revenue": [4.0, 5.0, 6.0, 7.0, 7.0, 7.0, 7.0]})
        for question, labels, values in [
            ("Which region has the highest revenue?", ["A"], [15]),
            ("Which region has the highest average revenue?", ["B", "C"], [7, 7]),
            ("Which region has the lowest median revenue?", ["A"], [5]),
            ("Top 2 regions by revenue", ["A", "B", "C"], [15, 14, 14]),
            ("Revenue by region", ["A", "B", "C"], [15, 14, 14]),
            ("Average revenue by region", ["B", "C", "A"], [7, 7, 5]),
        ]:
            with self.subTest(question=question):
                plan = check_upload(frame, question)["calculation"]
                rows = calculate(frame, plan)["rows"]
                self.assertEqual([row["label"] for row in rows], labels)
                self.assertEqual([row["value"] for row in rows], values)

    def test_unequal_group_sizes_reverse_the_winner(self):
        frame = pd.DataFrame({"Depot": ["Port"] * 4 + ["East"] * 2, "Parcels": [4, 5, 5, 6, 8, 10]})
        for question, operation, winner, value in [
            ("Which Depot shipped the most Parcels?", "sum", "Port", 20),
            ("Какой склад отправил больше всего посылок?", "sum", "Port", 20),
            ("Which Depot shipped the fewest Parcels?", "sum", "East", 18),
            ("Which Depot has the highest average Parcels?", "mean", "East", 9),
            ("Which Depot has the lowest median Parcels?", "median", "Port", 5),
            ("Which Depot has the highest maximum Parcels?", "max", "East", 10),
            ("Which Depot has the lowest minimum Parcels?", "min", "Port", 4),
        ]:
            with self.subTest(question=question):
                plan = check_upload(frame, question)["calculation"]
                self.assertEqual(plan["operation"], operation)
                self.assertEqual(plan["operation_source"], "inferred" if operation == "sum" else "explicit")
                rows = calculate(frame, plan)["rows"]
                self.assertEqual([(r["label"], r["value"]) for r in rows], [(winner, value)])

    def test_counts_across_fields_do_not_turn_codes_prices_or_text_into_totals(self):
        frame = pd.DataFrame({"Team": ["Red", "Blue"] * 12})
        for column in ("Calls", "TicketsClosed", "FaultCount", "NumberOfFailures", "Дефекты", "Impressions"):
            frame[column] = [1, 3, 2, 4] * 6
        frame["DefectCode"] = frame["ParcelsID"] = frame["Дефекты"]
        frame["Parcels"] = ["small", "medium", "large"] * 8
        frame["DefectRate"] = frame["RevenueRate"] = [0.1, 0.2] * 12
        frame["UnitPrice"] = [10, 11] * 12
        columns = {c["name"]: c for c in infer_semantic_contract(frame)["columns"]}
        for column in list(frame)[1:7]:
            with self.subTest(column=column):
                self.assertEqual((columns[column]["role"], columns[column]["unit"]), ("measure", "count"))
                plan = check_upload(frame, f"{column} by Team")["calculation"]
                self.assertEqual(plan["operation"], "sum")
        self.assertEqual(columns["ParcelsID"]["role"], "identifier")
        self.assertEqual(columns["DefectCode"]["role"], "category")
        self.assertEqual(columns["Parcels"]["role"], "category")
        self.assertEqual(columns["RevenueRate"]["unit"], "ratio")
        self.assertEqual(check_upload(frame, "UnitPrice by Team")["calculation"]["operation"], "mean")
        self.assertEqual(check_upload(frame, "Total RevenueRate")["codes"], ["sum_rate"])

    def test_ambiguous_operations_ask_and_preserve_direction_and_group(self):
        frame = pd.DataFrame({"Store": ["A", "B"] * 16, "Metric": [5.5, 6.2] * 16,
                              "ReturnRate": [0.05, 0.3] * 16})
        for column, code, choices in [("Metric", "ambiguous_operation", ["sum", "mean", "median"]),
                                      ("ReturnRate", "rate_operation", ["mean", "median"])]:
            question = f"Bottom 2 Stores by {column}"
            gate = check_upload(frame, question)
            self.assertEqual(gate["codes"], [code])
            self.assertNotIn("calculation", gate)
            plans = [check_upload(frame, o["question"])["calculation"] for o in gate["items"][0]["options"]]
            self.assertEqual([p["operation"] for p in plans], choices)
            for plan in plans:
                self.assertEqual((plan["measure"], plan["group"], plan["limit"], plan["ascending"]),
                                 (column, "Store", 2, True))

    def test_reviewed_ratio_overrides_count_name_and_no_related_measure_is_substituted(self):
        frame = pd.DataFrame({"Depot": ["A", "B"] * 15, "Parcels": [0.2, 0.5] * 15})
        contract = infer_semantic_contract(frame, confirmed=True)
        contract["columns"][1]["unit"] = "ratio"
        dashboard = generate_dashboard_data(frame, VizSpec(title="Counts"), prompt="Parcels by Depot",
                                            semantic_contract=contract)
        self.assertEqual(dashboard["question_check"]["codes"], ["rate_operation"])
        self.assertFalse(dashboard["two_level_report"]["answer"])
        for column in ["ParcelPrice", "ParcelsPerShipment", "ParcelsRate", "AverageParcels"]:
            gate = check_upload(frame.rename(columns={"Parcels": column}), "Total Parcels by Depot")
            self.assertEqual(gate["status"], "ask", column)

    @patch("vibedash.spec._improve_with_ollama", return_value=None)
    def test_automatic_grouped_chart_matches_the_calculation(self, _improve):
        frame = pd.DataFrame({"Depot": ["A", "B"] * 15, "Parcels": [3, 4, 6] * 10})
        for operation in ("", "Average ", "Median ", "Minimum ", "Maximum "):
            question = f"{operation}Parcels by Depot"
            spec = parse_prompt_to_viz_spec(question, list(frame), dataframe=frame)
            chart = next(c for c in spec.charts if c.group == "Depot")
            plan = check_upload(frame, question)["calculation"]
            self.assertEqual((chart.agg, chart.y), (plan["operation"], plan["measure"]))
            self.assertEqual(spec.metrics[0].expr, f"{chart.agg}(Parcels)")

    def test_scalar_calculations_exclude_missing_values(self):
        frame = pd.DataFrame({"revenue": [-2.0, 0.0, 7.5, None, 10.0]})
        for operation, expected in [("total", 15.5), ("average", 3.875), ("median", 3.75),
                                    ("maximum", 10), ("minimum", -2)]:
            plan = check_upload(frame, f"What is the {operation} revenue?")["calculation"]
            result = calculate(frame, plan)
            self.assertEqual(result["rows"][0]["value"], expected)
            self.assertEqual((result["used"], result["total"]), (4, 5))

    def test_constant_and_zero_values_can_be_totalled(self):
        frame = self.demo.assign(MonthlyRevenue=5.0)
        data = generate_dashboard_data(frame, VizSpec(title="Total"), prompt="What is the total revenue?")
        self.assertIn("1,800", data["two_level_report"]["headline"])

    def test_russian_columns_and_warehouse_question(self):
        frame = pd.DataFrame({"склад": ["A", "A", "B", "B"], "заказы": [20, 12, 4, 18]})
        plan = check_upload(frame, "Какой склад отгружает больше заказов?")["calculation"]
        first = calculate(frame, plan)["rows"][0]
        self.assertEqual((first["label"], first["value"]), ("A", 32))

    def test_ambiguity_keeps_the_comparison_in_each_choice(self):
        frame = self.demo.assign(AnnualRevenue=self.demo.MonthlyRevenue * 12)
        gate = check_upload(frame, "Which plan has the highest revenue?")
        self.assertEqual(gate["codes"], ["ambiguous_measure"])
        options = gate["items"][0]["options"]
        self.assertEqual({o["label"] for o in options}, {"MonthlyRevenue", "AnnualRevenue"})
        for option in options:
            plan = check_upload(frame, option["question"])["calculation"]
            self.assertEqual((plan["measure"], plan["group"]), (option["label"], "Plan"))

    def test_no_unrequested_substitution_or_ignored_filter(self):
        for question in ["Which plan has the highest profit?", "Which city has the highest revenue?",
                         "What is the total revenue in 2023?", "Which plan has the highest revenue in Atlantis?",
                         "What is the average revenue and churn?", "Top 20 plans by revenue"]:
            with self.subTest(question=question):
                gate = check_upload(self.demo, question)
                self.assertIn(gate["status"], {"ask", "stop"})
                self.assertNotIn("calculation", gate)

    def test_calendar_and_region_filters_on_the_demo(self):
        for question, selected in [
            ("What is the total revenue in 2025?", self.demo),
            ("Which plan has the highest revenue in Europe?", self.demo[self.demo.Region == "Europe"]),
        ]:
            with self.subTest(question=question):
                plan = check_upload(self.demo, question)["calculation"]
                answer = calculate(self.demo, plan)
                self.assertEqual(answer["used"], len(selected))
                if plan["group"]:
                    totals = selected.groupby("Plan").MonthlyRevenue.sum()
                    self.assertEqual(answer["rows"][0]["label"], totals.idxmax())
                    expected = totals.max()
                else:
                    expected = selected.MonthlyRevenue.sum()
                self.assertAlmostEqual(answer["rows"][0]["value"], expected)

    def test_a_related_metric_cannot_replace_the_requested_quantity(self):
        for column, requested in [("sales_units", "revenue"), ("profit_margin", "profit"),
                                  ("RevenueGrowth", "revenue"), ("revenue_per_user", "revenue")]:
            frame = pd.DataFrame({"plan": ["A", "B"] * 30, column: [x * 1.25 for x in range(10, 70)]})
            gate = check_upload(frame, f"Which plan has the highest {requested}?")
            self.assertEqual(gate["status"], "ask", column)

    def test_rates_and_currency(self):
        frame = self.demo.assign(currency=["USD", "EUR"] * 180)
        for question, expected in [("Total MonthlyRevenue", "mixed_currency"), ("Total ChurnRate", "sum_rate")]:
            data = generate_dashboard_data(frame, VizSpec(title="Units"), prompt=question)
            self.assertIn(expected, data["question_check"]["codes"])
            self.assertFalse(data["two_level_report"]["answer"])
        data = generate_dashboard_data(frame, VizSpec(title="Rates"), prompt="Average ChurnRate")
        self.assertIn(f"{frame.ChurnRate.mean():.2%}", data["two_level_report"]["headline"])

    def test_web_preview_rebuild_and_row_limit(self):
        import web_app

        with (
            TemporaryDirectory() as folder,
            patch.dict(web_app.app.config, {"UPLOAD_FOLDER": folder}),
            patch("vibedash.routes.save_session_data") as saved,
            web_app.app.test_client() as client,
        ):
            demo = client.post("/vibedash/preview", data={"demo_dataset": DEMO_DATASET_ID, "prompt": DEMO_PROMPT})
            self.assertEqual(demo.status_code, 200)
            self.assertIn("54,805.10", demo.get_data(as_text=True))
            content = self.demo.to_csv(index=False).encode()
            question = "Which region has the highest revenue?"

            def upload():
                return {"prompt": question, "datafile": (io.BytesIO(content), "sales.csv")}

            proposal = client.post("/vibedash/readiness", data=upload()).get_json()
            contract = json.dumps(dict(proposal["semantic_contract"], confirmed=True))
            for limit in [500, 200]:
                with patch.dict(web_app.app.config, {"MAX_ROWS_PREVIEW": limit}):
                    saved.reset_mock()
                    response = client.post("/vibedash/preview", data=dict(upload(), semantic_contract=contract))
                    self.assertEqual(response.status_code, 200)
                    data = saved.call_args.args[1]["dashboard_data"]
                    report = data["two_level_report"]
                    if limit == 500:
                        self.assertIn("North America", report["headline"])
                        self.assertIn("2,892,913.76", report["headline"])
                    else:
                        self.assertEqual(report["gate"]["codes"], ["partial_table"])
                        self.assertFalse(report["answer"])
                        self.assertNotIn("direct_answer", data["question_check"])
