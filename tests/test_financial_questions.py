"""Financial answers must keep the event, period, denomination and grain together."""

from contextlib import closing
from copy import deepcopy
import sqlite3
import unittest

import pandas as pd

from evaluate_business_exam_v3 import observe
from src.calculation_verification import verify_calculation
from src.direct_answers import calculate
from vibedash.clarification import InvalidReply, review
from vibedash.question_gate import check_upload


def accounts():
    return pd.DataFrame(dict(
        Region=["North", "South"] * 4,
        Revenue=[5, 9, 12, 15] * 2,
        InvoiceAmount=[50, 100, 200, 100] * 2,
        AmountPaid=[5, 8, 20, 11] * 2,
        InvoiceDate=["2025-02-01", "2025-01-01"] * 4,
        PaymentDate=["2025-01-15", "2025-02-03"] * 4,
        RecognitionDate=["2025-01-15", "2025-01-16", "2025-02-18", "2025-02-03"] * 2,
    ))


class FinancialQuestionsTests(unittest.TestCase):
    def answer(self, frame, query):
        gate = check_upload(frame, query)
        self.assertEqual(gate["status"], "answer", (query, gate["codes"]))
        plan = gate["calculation"]
        result = gate.get("direct_answer") or calculate(frame, deepcopy(plan))
        verify_calculation(frame, plan, result)
        return result

    def total(self, frame, query):
        return self.answer(frame, query)["rows"][0]["value"]

    def blocked(self, frame, query, code):
        gate = check_upload(frame, query)
        self.assertIn(code, gate["codes"], (query, gate))
        self.assertNotIn("calculation", gate)
        self.assertNotIn("direct_answer", gate)

    def test_independent_calendar_axes_against_sql(self):
        frame = accounts().sample(frac=1, random_state=42)
        with closing(sqlite3.connect(":memory:")) as db:
            frame.to_sql("events", db, index=False)
            expected = db.execute("""
                SELECT SUM(CASE WHEN RecognitionDate LIKE '2025-01-%' THEN Revenue END),
                       SUM(CASE WHEN InvoiceDate LIKE '2025-01-%' THEN InvoiceAmount END),
                       SUM(CASE WHEN PaymentDate LIKE '2025-01-%' THEN AmountPaid END)
                FROM events
            """).fetchone()
        self.assertEqual(expected, (28, 400, 50))
        for i, (question, measure, axis) in enumerate([
            ("How much revenue did we earn", "Revenue", "RecognitionDate"),
            ("How much did we bill", "InvoiceAmount", "InvoiceDate"),
            ("How much did customers actually pay", "AmountPaid", "PaymentDate"),
        ]):
            result = self.answer(frame, question + " in January 2025?")
            self.assertEqual(result["measure"], measure)
            self.assertEqual(result["filters"][0]["column"], axis)
            self.assertEqual(result["rows"][0]["value"], expected[i])

    def test_wording_and_groups(self):
        f = accounts()
        for question, amount in [
            ("Сколько поступило в январе 2025 года?", 50),
            ("Сколько клиенты фактически заплатили?", 88),
            ("Какая выручка за январь 2025?", 28),
            ("What was our revenue?", 82),
            ("What were our total billings?", 900),
            ("На какую сумму мы выставили счета в январе 2025 года?", 400),
            ("How much did we receive from customers?", 88),
            ("Total payments", 88), ("Total billed", 900),
            ("Total billings minus payments received", 812),
        ]:
            self.assertEqual(self.total(f, question), amount, question)
        result = self.answer(f, "Total actual payments by Region")
        self.assertEqual({r["label"]: r["value"] for r in result["rows"]}, {"North": 50, "South": 38})

    def test_recognition_needs_evidence(self):
        f = accounts()
        self.blocked(f, "How much revenue did we recognize?", "metric_column")
        self.blocked(f[["InvoiceAmount", "AmountPaid"]], "Total revenue", "metric_column")
        self.blocked(f[["Revenue", "AmountPaid"]], "Total billings", "metric_column")
        self.blocked(f[["Revenue", "InvoiceAmount"]], "Total payments received", "metric_column")
        f["RecognizedRevenue"] = f.Revenue * 2
        self.assertEqual(self.total(f, "How much revenue did we recognize?"), 164)
        self.assertEqual(self.total(f, "Total revenue"), 82)

    def test_missing_and_competing_payment_dates(self):
        f = accounts()
        question = "Total payments received in January 2025"
        self.blocked(f.drop(columns="PaymentDate"), question, "filter_date")
        self.blocked(f.assign(SettlementDate=f.InvoiceDate), question, "filter_date")
        self.assertEqual(self.total(f, "Total payments received where InvoiceDate = 2025-01"), 38)

    def test_ledger_filters_on_event_before_status(self):
        f = pd.DataFrame(dict(EventType=["Invoice", "Payment", "Payment", "Revenue"] * 3,
                              Status=["Open", "Failed", "Settled", "Recognized"] * 3,
                              Amount=[100, 40, 25, 60] * 3))
        for q, expected in [("Total billings", 300), ("Total payments received", 75), ("Total revenue", 180)]:
            self.assertEqual(self.total(f, q), expected)
        self.blocked(f.assign(EventType="Invoice"), "Total payments received", "event_column")
        self.blocked(f, "Total billings using Amount as billings", "event_column")

    def test_drafts_attempts_and_explicit_partial_receipts(self):
        f = accounts().assign(InvoiceStatus=["Draft", "Issued", "Paid", "Void"] * 2,
                              PaymentStatus=["Pending", "Paid", "Failed", "Partially paid"] * 2)
        self.assertEqual(self.total(f, "Total billings"), 600)
        self.assertEqual(self.total(f, "Total payments received"), 38)
        self.blocked(f, "Total billings minus payments received", "finance_scope")
        self.blocked(f, "Payment share: total billings divided by total payments received", "finance_scope")
        self.blocked(f.rename(columns={"AmountPaid": "PaymentAmount"}), "Total payments", "payment_status")
        self.blocked(f.assign(PaymentStatus="Reversed"), "Total payments", "payment_status")
        self.blocked(f.assign(InvoiceStatus="Unknown"), "Total billings", "invoice_status")
        self.blocked(f.assign(PaymentStatus="Pending"), "Total payments", "filter_empty")

    def test_installments_do_not_multiply_the_invoice(self):
        f = accounts().assign(InvoiceID=list("AABBCCDD"), PaymentID=[f"P-{n}" for n in range(8)])
        self.blocked(f, "Total billings", "metric_grain")
        self.assertEqual(self.total(f, "Total payments received"), 88)
        self.blocked(f.assign(PaymentID=f.InvoiceID), "Total payments", "metric_grain")
        f.loc[1, "AmountPaid"] = float("nan")
        self.blocked(f, "Total payments", "metric_incomplete")

    def test_currencies_are_separate(self):
        f = accounts()
        self.blocked(f.assign(Currency=["USD", "EUR"] * 4), "Total billings", "mixed_currency")
        usd = f.rename(columns={"InvoiceAmount": "InvoiceAmountUSD"})
        self.assertEqual(self.total(usd, "Total billings USD"), 900)
        self.assertEqual(self.total(usd, "Total billings"), 900)
        self.blocked(usd.assign(InvoiceAmountEUR=f.InvoiceAmount), "Total billings", "metric_column")
        self.blocked(usd, "Total billings EUR", "metric_column")

    def test_confirmation_is_local_and_preserves_scope(self):
        f = accounts()[["InvoiceAmount", "InvoiceDate"]].rename(columns={"InvoiceAmount": "Amount"})
        question = "How much did we bill in January 2025?"
        first = review(f, question, "en", row_limit=100)
        self.assertEqual(first["follow_up"]["code"], "finance_source")
        self.assertNotIn("preview", first)
        reply = dict(code="finance_source", answer="Amount")
        approved = review(f, question, "en", row_limit=100, reply=reply)
        self.assertTrue(approved["question_check"]["rechecked"])
        self.assertIn("400", approved["preview"]["headline"])
        self.assertIn("confirmed", approved["preview"]["detail"])
        self.blocked(f, question, "finance_source")
        with self.assertRaises(InvalidReply):
            review(f, question, "en", row_limit=100, reply=dict(reply, answer="InvoiceDate"))
        with self.assertRaises(InvalidReply):
            review(accounts(), question, "en", row_limit=100, reply=reply)

    def test_conflicting_payment_columns_need_a_choice(self):
        f = accounts().assign(PaymentAmount=[120, 150] * 4)
        self.blocked(f, "Total payments received", "finance_source")
        self.assertEqual(self.total(f, "Total payments received using AmountPaid as payments received"), 88)
        self.blocked(f, "Total payments received using InvoiceAmount as payments received", "metric_column")

    def test_per_job_threshold_is_not_a_customer_total(self):
        f = pd.DataFrame(dict(CustomerID=list("AABBCCDD"), Amount=[60, 60, 150, 150, 100, 100, 50, 200]))
        for question, expected in [
            ("How many customers completed at least two jobs billed above $100 each?", 1),
            ("For how many customers did the sum of billed amounts exceed $200 per person?", 2),
        ]:
            self.blocked(f, question, "finance_source")
            result = review(f, question, "en", row_limit=100, reply=dict(code="finance_source", answer="Amount"))
            self.assertTrue(result["question_check"]["rechecked"])
            self.assertTrue(result["preview"]["headline"].endswith(f"— {expected}."), result)

    def test_web_preview_rechecks_filtered_receipts(self):
        f = pd.concat([accounts()] * 2, ignore_index=True)
        f["PaymentID"] = [f"P-{i}" for i in range(len(f))]
        f["PaymentStatus"] = ["Paid", "Pending", "Failed", "Settled"] * 4
        report = observe(f.to_csv(index=False).encode(), "How much did we collect?")
        self.assertEqual(report["status"], "answer", report)
        self.assertTrue(report["rechecked"] and report["notice"])
        self.assertIn("AmountPaid", report["headline"])
        self.assertIn("64", report["headline"])
        self.assertEqual(report["direct"]["used"], 8)
