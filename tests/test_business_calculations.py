"""Independent arithmetic examples and counterexamples, including the web handoff."""

import json
import unittest
from html import escape

import pandas as pd

from evaluate_business_exam import frozen, score
from evaluate_cross_domain import ask
from src.direct_answers import calculate
from src.semantic_contract import infer_semantic_contract
from vibedash.direct_answers import wording
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.i18n import catalog
from vibedash.question_gate import check_upload, message
from vibedash.spec import VizSpec
from vibedash.two_level_report import report_in


class BusinessCalculationTests(unittest.TestCase):
    def setUp(self):
        self.orders = pd.DataFrame({
            "Date": pd.to_datetime(["2026-02-01"] * 6 + ["2026-03-02"]),
            "CustomerID": ["secret-A", "secret-A", "secret-B", "secret-C", "secret-B", "secret-A", "secret-D"],
            "InvoiceID": ["I1", "I1", "I2", "I3", "I2", "I4", "I5"],
            "Region": ["East", "East", "East", "West", "East", "West", "West"],
            "Revenue": [60, 60, 140, 100, -45, 25, 900],
            "Amount": [10, 40, 30, 20, -10, 70, 100],
            "Kind": ["Sale", "Sale", "Sale", "Sale", "Return", "Sale", "Sale"],
        }, index=[2, 2, 1, 3, 0, 8, 2])
        self.ads = pd.DataFrame({
            "Channel": ["Mobile", "Mobile", "Web", "Web"],
            "Spend": [20, 25, 60, 30], "Signups": [1, 9, 6, 9],
            "Clicks": [1, 9, 8, 3], "Impressions": [2, 98, 40, 60],
            "ClickRate": [.5, .09, .20, .05],
        })
        self.runs = pd.DataFrame({
            "Plant": ["North"] * 3 + ["South"] * 3, "SetupMinutes": [1, 10, 20, 8, 6, 1],
            "CycleMinutes": [25, 10, 1, 8, 4, 1], "Inspected": [110, 100, 120, 99, 91, 101],
            "Rejected": [4, 8, 12, 0, 2, 0],
        })

    def answer(self, frame, question):
        check = check_upload(frame, question)
        self.assertEqual(check["status"], "answer", (question, check))
        answer = check["direct_answer"]
        plan = json.loads(json.dumps(check["calculation"], allow_nan=False))
        self.assertEqual(calculate(frame, plan), answer)
        self.assertNotIn("secret-", json.dumps(answer, allow_nan=False))
        return answer

    def withheld(self, frame, question, code=None):
        check = check_upload(frame, question)
        self.assertIn(check["status"], {"ask", "stop"}, (question, check))
        self.assertNotIn("direct_answer", check)
        if code:
            self.assertEqual(check["codes"], [code])
        for language in ("en", "ru"):
            self.assertTrue(message(check["items"][0], language))

    def test_filter_then_sum_then_apply_strict_threshold(self):
        question = "Count CustomerID with total Revenue > 100 in February 2026"
        for frame in (self.orders, self.orders.iloc[::-1]):
            answer = self.answer(frame, question)
            self.assertEqual((answer["used"], answer["total"]), (6, 7))
            self.assertEqual((answer["rows"][0]["entities"], answer["rows"][0]["value"]), (3, 1))
        inclusive = self.answer(self.orders, question.replace(">", ">="))
        self.assertEqual(inclusive["rows"][0]["value"], 2)
        grouped = self.answer(self.orders, question + " by Region")
        self.assertEqual([(r["label"], r["value"]) for r in grouped["rows"]], [("East", 1), ("West", 0)])

    def test_cent_precision_zero_and_distinct_scope(self):
        frame = self.orders.iloc[:2].assign(Revenue=[.1, .2])
        self.assertEqual(self.answer(frame, "How many customers generated more than $0.30?")["rows"][0]["value"], 0)
        self.withheld(frame.assign(Currency="EUR"), "Count CustomerID with total Revenue > $1", "mixed_currency")
        self.withheld(frame.assign(CustomerID=["C", "  "]), "Count CustomerID with total Revenue > 1", "metric_incomplete")
        self.withheld(frame, "How many customers with Revenue above 1?")

    def test_line_items_are_not_duplicates(self):
        result = self.answer(self.orders, "Average net invoice value, including returns")
        self.assertEqual(result["rows"][0]["entities"], 5)
        self.assertEqual(result["rows"][0]["value"], 52)
        groups = self.answer(self.orders, "Average total Amount per InvoiceID by Region")
        self.assertEqual({r["label"]: r["value"] for r in groups["rows"]}, {"East": 35, "West": 190/3})
        self.withheld(self.orders.assign(Amount=self.orders.Amount.abs()), "Average net invoice value", "net_sign")

    def test_deduplication_is_scoped_and_conflicts_block_the_result(self):
        frame = pd.DataFrame({"PaymentID": ["X", "X", "X", "Y", "Z"], "Fee": [2, 2, 4, 5, 1],
                              "Route": ["Bank", "Bank", "Bank", "Card", "Bank"],
                              "Status": ["Settled", "Settled", "Failed", "Settled", "Settled"]})
        question = "Total Fee by Route where Status = Settled after deduplication by PaymentID"
        result = self.answer(frame, question)
        self.assertEqual((result["matched"], result["duplicates"], result["used"]), (4, 1, 3))
        self.assertEqual([(r["label"], r["value"]) for r in result["rows"]], [("Card", 5), ("Bank", 3)])
        for field, value in (("Fee", 7), ("Route", "Card")):
            changed = frame.copy()
            changed.loc[0, field] = value
            self.withheld(changed, question, "duplicate_conflict")
        self.withheld(frame, question.replace("PaymentID", "MerchantID"), "metric_column")
        self.withheld(frame.assign(Currency=["USD", "EUR", "EUR", "USD", "USD"]), question, "mixed_currency")

    def test_cost_is_a_ratio_of_totals_and_can_exceed_one(self):
        result = self.answer(self.ads, "Which channel had the lowest cost per signup?")
        self.assertEqual(result["unit"], "currency")
        self.assertEqual(result["rows"], [{"label": "Mobile", "value": 4.5, "count": 2,
                                           "numerator": 45, "denominator": 10}])
        other = self.ads.rename(columns={"Spend": "Cost", "Signups": "Tickets"})
        result = self.answer(other, "Unit cost Cost / Tickets by Channel")
        self.assertEqual([r["value"] for r in result["rows"]], [6, 4.5])
        self.withheld(self.ads.assign(Signups=[0, 0, 4, 1]), "Cost per signup by Channel", "business_denominator")
        self.withheld(self.ads.assign(Cost=40), "Cost per signup", "metric_column")
        self.withheld(self.orders.assign(RefundAmount=7), "Average net receipt value", "metric_column")

    def test_weighted_rates_keep_parts_and_validate_denominators(self):
        answer = self.answer(self.ads, "What is the overall click-through rate?")
        self.assertEqual(answer["rows"][0]["value"], 10.5)
        grouped = self.answer(self.ads, "Rate of Clicks / Impressions by Channel")
        self.assertEqual([(r["numerator"], r["denominator"]) for r in grouped["rows"]], [(11, 100), (10, 100)])
        self.withheld(self.ads.assign(Clicks=[4, 9, 8, 3]), "Overall CTR", "share_invalid")
        self.withheld(self.ads, "Overall CTR? Divide all signups by all impressions.")
        self.withheld(self.ads, "Rate of Spend / Signups", "business_units")
        self.withheld(self.ads, "Rate of ClickRate / Impressions", "business_units")

    def test_row_expression_precedes_median_and_missing_policy_is_explicit(self):
        question = "Median SetupMinutes + CycleMinutes by Plant"
        answer = self.answer(self.runs, question)
        self.assertEqual([r["value"] for r in answer["rows"]], [21, 10])
        missing = self.runs.copy()
        missing.loc[2, "CycleMinutes"] = None
        self.withheld(missing, question, "metric_incomplete")
        result = self.answer(missing, question + ", skipping incomplete rows")
        self.assertEqual((result["used"], result["skipped"], result["rows"][0]["value"]), (5, 1, 23))
        self.assertEqual(self.answer(self.runs, "Total Inspected - Rejected for North")["rows"][0]["value"], 306)
        renamed = self.runs.rename(columns={"CycleMinutes": "CycleHours"})
        self.withheld(renamed, "Median SetupMinutes + CycleHours", "business_units")

    def test_comparison_population_zero_and_conditional_difference(self):
        question = "Share of rows where CycleMinutes > SetupMinutes by Plant"
        result = self.answer(self.runs, question)
        self.assertEqual([(r["numerator"], r["denominator"]) for r in result["rows"]], [(1, 3), (0, 3)])
        count = self.answer(self.runs, "Count rows where SetupMinutes > CycleMinutes")
        self.assertEqual((count["used"], count["rows"][0]["value"]), (2, 2))
        diff = self.answer(self.runs, "Average CycleMinutes - SetupMinutes where CycleMinutes > SetupMinutes")
        self.assertEqual((diff["used"], diff["rows"][0]["value"]), (1, 24))
        self.withheld(self.runs, "Average CycleMinutes - MissingMinutes")

    def test_month_and_time_axis_cannot_be_guessed(self):
        frame = self.ads.assign(Date=pd.to_datetime(["2024-01-01", "2025-01-01", "2025-01-02", "2025-02-03"]))
        self.withheld(frame, "Cost per signup in January", "filter_date")
        self.withheld(frame.assign(OtherDate=frame.Date), "Cost per signup in January 2025", "filter_date")
        self.assertEqual(self.answer(frame, "Cost per signup in January 2025")["used"], 2)
        self.withheld(frame, "Cost per signup in January 2020", "period_outside")

    def test_different_time_axes_ties_and_repeated_shipments(self):
        frame = pd.DataFrame({
            "Carrier": ["Red", "Blue", "Gold", "Red", "Gold"],
            "ShipmentID": ["S1", "S2", "S3", "S4", "S5"],
            "ShipDate": pd.to_datetime(["2026-02-28"] * 4 + ["2026-03-30"]),
            "ArrivalDate": pd.to_datetime(["2026-03-02"] * 4 + ["2026-04-01"]),
            "ActualHours": [13, 12, 10, 9, 18], "GoalHours": [10, 10, 10, 10, 10],
        })
        q = "Top 1 carriers by late arrivals in March by ArrivalDate. Late means ActualHours > GoalHours."
        answer = self.answer(frame, q)
        self.assertEqual((answer["matched"], answer["used"]), (4, 2))
        self.assertEqual({row["label"] for row in answer["rows"]}, {"Red", "Blue"})
        self.withheld(frame, q.replace(" by ArrivalDate", ""), "filter_date")
        self.withheld(frame.assign(ShipmentID="S1"), q, "metric_grain")

    def test_conflicting_instructions_and_unsupported_conditions(self):
        for q in ("Total Amount after deduplication", "Count CustomerID with total Revenue > $10 in Atlantis",
                  "Total Amount after deduplication by InvoiceID except sales",
                  "How many customers generated more than $100? Count each InvoiceID once."):
            with self.subTest(question=q):
                self.withheld(self.orders, q)
        frame = self.orders.rename(columns={"CustomerID": "AccountID", "Date": "WeekDate"})
        self.withheld(frame, "For East accounts, what weekly Revenue was exceeded by 10% of rows? Use P95.")
        self.withheld(frame, "For East accounts, what weekly Revenue was exceeded by only 10% of rows? Use P95.")

    def test_explicit_paid_capacity_takes_precedence_over_all_seats(self):
        frame = self.orders.assign(Seats=12, PaidSeats=8, ActiveSeats=4)
        q = "What percentage of paid seats were active overall?"
        self.assertEqual(self.answer(frame, q)["rows"][0]["value"], 50)
        self.withheld(frame.assign(ActiveSeats=10), q, "share_invalid")
        self.withheld(frame.rename(columns={"PaidSeats": "FreeSeats"}), q, "metric_column")

    def test_web_examples_cover_the_same_operations_as_the_form(self):
        import web_app

        with web_app.app.test_client() as client:
            html = client.get("/vibedash/").get_data(as_text=True)
            russian = client.get("/vibedash/?lang=ru").get_data(as_text=True)
        self.assertIn("Multi-step calculations", html)
        self.assertIn("Расчёты в несколько шагов", russian)
        for frame, question in [
            (self.orders, "Count CustomerID with total Revenue > 500 by Region"),
            (self.orders.assign(Status="Posted").rename(columns={"CustomerID": "TransferID"}).drop_duplicates("TransferID"),
             "Total Amount where Status = Posted after deduplication by TransferID"),
            (self.ads, "Rate of Clicks / Impressions by Channel"),
            (self.runs, "Median SetupMinutes + CycleMinutes by Plant"),
            (self.runs.rename(columns={"CycleMinutes": "TransitHours", "SetupMinutes": "PromisedHours"}),
             "Share of rows where TransitHours > PromisedHours"),
        ]:
            with self.subTest(question=question):
                translated = catalog("ru")[question]
                for page, prompt in ((html, question), (russian, translated)):
                    text = escape(prompt)
                    self.assertIn(f'data-prompt="{text}">{text}</button>', page)
                answer = self.answer(frame, question)
                self.assertEqual(self.answer(frame, translated), answer)
                self.assertTrue(wording(answer)[1])

    def test_business_exam_replay_of_previously_withheld_cases(self):
        inputs, manifest = frozen()
        cases = [c for c in manifest["cases"] if c["skill"] in {"derived", "multi_step"}
                 or c["name"] in {"logistics_06", "saas_05"}]
        self.assertEqual(len(cases), 14)
        for case in cases:
            with self.subTest(case=case["name"]):
                observation = ask(inputs[case["domain"]], case["question"])
                self.assertEqual(score(case, observation), ("correct", ""), observation)
                self.assertEqual(observation["direct"]["operation"], "business")

    def test_report_uses_confirmed_units_and_replays_without_identifiers(self):
        question = "Count CustomerID with total Revenue above $100 in February 2026"
        frame = self.orders.reset_index(drop=True)
        contract = infer_semantic_contract(frame, confirmed=True)
        data = generate_dashboard_data(frame, VizSpec(title="Totals"), prompt=question, semantic_contract=contract)
        for language in ("en", "ru"):
            view = report_in(data, language)["answer"][0]
            self.assertTrue(view["verified"], view["problems"])
            self.assertNotIn("secret-", json.dumps(view))
            self.assertIn("100", view["plain"]["headline"])
        next(x for x in contract["columns"] if x["name"] == "Revenue")["unit"] = "ratio"
        blocked = generate_dashboard_data(frame, VizSpec(title="Totals"), prompt=question, semantic_contract=contract)
        self.assertFalse(blocked["two_level_report"]["answer"])

    def test_web_preflight_and_preview_agree_on_good_and_conflicting_records(self):
        question = "Total Amount after deduplication by InvoiceID"
        for frame, status in [(self.orders, "stop"), (self.orders.drop_duplicates("InvoiceID"), "answer")]:
            frame = pd.concat([frame, frame.assign(InvoiceID=frame.InvoiceID + "-B")], ignore_index=True)
            result = ask(frame.to_csv(index=False).encode(), question)
            self.assertEqual((result["preflight"], result["status"]), (status, status))
            self.assertEqual(result["answered"], status == "answer")
            if status == "answer":
                self.assertIn("460", result["headline"])
            else:
                self.assertEqual(result["codes"], ["duplicate_conflict"])
                self.assertIsNone(result["direct"])
