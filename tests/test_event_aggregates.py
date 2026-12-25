"""Separate per-event tests from per-entity thresholds on the same population."""

from contextlib import closing
from copy import deepcopy
import json
import random
import sqlite3
import unittest

import pandas as pd

from evaluate_business_exam_v3 import observe
from src.calculation_verification import Disagreement, verify_calculation
from src.direct_answers import calculate
from vibedash.direct_answers import wording
from vibedash.question_gate import check_upload


class EventAggregateTests(unittest.TestCase):
    def setUp(self):
        # A passes the average, B only the single order and total, C only
        # the total. D is exactly on the sum boundary. E is below it.
        self.frame = pd.DataFrame({
            "CustomerID": ["private-" + c for c in "AAABBBCCCDDDEEE"],
            "OrderID": [f"private-order-{i}" for i in range(15)],
            "Amount": [800, 400, 400, 550, 200, 150, 350, 300, 200, 200, 200, 100, 200, 100, 100],
            "Status": ["Paid"] * 13 + ["Cancelled"] * 2,
        }, index=[i // 2 for i in range(15)])
        self.single = "How many customers placed an order worth over $500?"
        self.total = "How many customers spent more than $500 in total?"
        self.mean = "How many customers placed at least three orders with an average value over $500?"

    def answer(self, q, data=None):
        frame = self.frame if data is None else data
        gate = check_upload(frame, q)
        self.assertEqual(gate["status"], "answer", (q, gate.get("codes")))
        self.assertTrue(gate.get("rechecked"), gate.get("codes"))
        direct = gate["direct_answer"]
        self.assertNotIn("private-", json.dumps(direct, allow_nan=False))
        plan = json.loads(json.dumps(gate["calculation"]))
        self.assertEqual(calculate(frame, plan), direct)
        return direct

    def blocked(self, q, frame):
        gate = check_upload(frame, q)
        self.assertIn(gate["status"], {"ask", "stop"}, (q, gate.get("direct_answer")))
        self.assertNotIn("direct_answer", gate)

    def test_same_data_three_different_questions(self):
        for questions in [
            [self.single, self.total, self.mean],
            ["Сколько клиентов совершили заказ дороже 500 долларов?",
             "Сколько клиентов суммарно потратили более 500 долларов?",
             "Сколько клиентов совершили минимум три заказа со средним чеком выше 500 долларов?"],
            ["How many customers had at least one order over $500?",
             "How many customers had a total order value above $500?",
             "How many customers placed three or more orders with an average order value over $500?"],
            ["How many customers placed an order over $500?",
             "How many customers spent over $500 across orders?",
             "How many customers placed at least 3 orders and an average order value above $500?"],
        ]:
            self.assertEqual([self.answer(q)["rows"][0]["value"] for q in questions], [2, 3, 1])
        self.assertEqual(self.answer(self.total.replace("more than", "at least"))["rows"][0]["value"], 4)

    def test_frequency_uses_the_same_events_as_the_amount(self):
        template = "How many customers placed at least three paid orders {}?"
        for tail, expected in [("worth over $500 each", 0), ("worth over $500 in total", 3),
                               ("totaling over $500", 3), ("averaging over $500", 1),
                               ("worth over $500 on average", 1)]:
            q = template.format(tail)
            self.assertEqual(self.answer(q)["rows"][0]["qualified"], expected, q)
        data = self.frame.copy()
        data.iloc[0, 3] = "Cancelled"
        row = self.answer(template.format("averaging over $500"), data)["rows"][0]
        self.assertEqual((row["qualified"], row["frequency_qualified"], row["entities"]), (0, 3, 5))

    def test_purchases_use_sale_labels_and_keep_nonbuyers(self):
        data = self.frame.rename(columns={"OrderID": "TransactionID"})
        data["TransactionType"] = ["Sale"] * 10 + ["Return"] * 5
        q = "What share of customers made at least three purchases with an average value above $500?"
        row = self.answer(q, data)["rows"][0]
        self.assertEqual((row["value"], row["numerator"], row["denominator"]), (20, 1, 5))
        self.assertEqual((row["matching_rows"], row["frequency_qualified"], row["matching_total"]), (10, 3, 3550))
        self.blocked(q, data.drop(columns="TransactionType"))
        self.blocked(self.total, data)
        self.blocked(self.total, data.assign(TransactionType="Return"))
        repeated = data.rename(columns={"TransactionID": "OrderID"})
        self.blocked(q, pd.concat([repeated, repeated.iloc[:1]]))
        self.assertEqual(self.answer("How many customers made a purchase over $500?", data)["rows"][0]["value"], 2)

    def test_decimal_boundaries_and_no_matching_events(self):
        data = self.frame.assign(Amount=[.1, .2, .3] * 5)
        q = self.mean.replace("$500", "$0.20")
        self.assertEqual(self.answer(q, data)["rows"][0]["value"], 0)
        self.assertEqual(self.answer(q.replace("over", "at least"), data)["rows"][0]["value"], 5)
        data = data.assign(Status=["Paid"] * 3 + ["Pending"] * 12)
        q = "What percentage of customers had at most three paid orders averaging under $1?"
        row = self.answer(q, data)["rows"][0]
        self.assertEqual((row["value"], row["entities"], row["matching_rows"]), (20, 5, 3))

    def test_sql_comparison_across_periods_and_channels(self):
        for seed in range(17200, 17210):
            rng = random.Random(seed)
            data = pd.DataFrame([
                (f"private-{rng.randrange(12)}", f"private-order-{i}", rng.choice(["Web", "Store"]),
                 rng.choice(["Paid", "Pending"]), rng.choice(["2026-05-01", "2026-06-03"]),
                 rng.choice([0, 100, 400, 500, 600, 750, 1200])) for i in range(240)
            ], columns=["CustomerID", "OrderID", "Channel", "Status", "Date", "Amount"])
            with closing(sqlite3.connect(":memory:")) as db:
                data.to_sql("orders", db, index=False)
                for tail, fn in [("averaging", "AVG"), ("totaling", "SUM")]:
                    sql = f"""
                        WITH per_customer AS (
                          SELECT Channel, CustomerID, SUM(Status='Paid') AS n,
                                 {fn}(CASE WHEN Status='Paid' THEN Amount END) AS amount
                          FROM orders WHERE Date LIKE '2026-05-%' GROUP BY Channel, CustomerID
                        )
                        SELECT Channel, SUM(n>=2 AND amount>500), COUNT(*), SUM(n), SUM(n>=2)
                        FROM per_customer GROUP BY Channel
                    """
                    expected = {k: (n, d, hits, freq) for k, n, d, hits, freq in db.execute(sql)}
                    q = f"What percentage of customers placed at least two paid orders {tail} over $500 in May 2026 by Channel?"
                    with self.subTest(seed=seed, tail=tail):
                        rows = self.answer(q, data.iloc[::-1, ::-1])["rows"]
                        self.assertEqual({r["label"]: (r["numerator"], r["denominator"], r["matching_rows"],
                                                       r["frequency_qualified"]) for r in rows}, expected)
                        for row in rows:
                            self.assertAlmostEqual(row["value"], row["numerator"] / row["denominator"] * 100)

    def test_guardrails_and_unconsumed_conditions(self):
        data = self.frame
        for frame in (data.assign(Currency=["EUR", "USD", "USD"] * 5),
                      data.assign(OrderValue=data.Amount), data.assign(OrderCount=2),
                      data.assign(OrderID=["order"] * 15), data.assign(Amount=[None] + [1000] * 14),
                      data.assign(Amount=[float("inf")] + [1000] * 14)):
            with self.subTest(columns=list(frame)):
                self.blocked(self.mean, frame)
        self.blocked(self.mean.replace("orders", "orders excluding refunds"), data)
        self.blocked(self.mean.replace("average value", "average payment value"), data)
        self.blocked(self.mean.replace("$500", "$500 after taxes"), data)

    def test_two_units_and_ambiguous_duration(self):
        data = self.frame.rename(columns={"CustomerID": "MemberID", "Amount": "DurationMinutes"})
        data["DurationMinutes"] = [60, 30, 90, 60, 60, 61, 100, 20, 30, 95, 85, 5, 20, 30, 40]
        q = "How many members spent over three hours training in total?"
        result = self.answer(q, data)
        self.assertEqual(result["rows"][0]["value"], 2)
        self.assertIn("180", wording(result)[0])
        self.blocked(q, data.assign(DurationHours=2))

    def test_time_and_weight_each_total_or_average(self):
        for event, field, verb, unit in (("Call", "CallMinutes", "lasting", "minutes"),
                                         ("Load", "LoadKg", "weighing", "kg")):
            frame = self.frame.rename(columns={"OrderID": event + "ID", "Amount": field,
                                               "CustomerID": "OperatorID"})
            base = f"How many operators had at least three {event.lower()}s {verb} over 500 {unit}"
            with self.subTest(event=event):
                self.assertEqual(self.answer(base, frame)["rows"][0]["value"], 0)
                self.assertEqual(self.answer(base + " in total", frame)["rows"][0]["value"], 3)
                self.assertEqual(self.answer(base + " on average", frame)["rows"][0]["value"], 1)
                self.blocked(base + " in total", frame.assign(**{field: None}))
                self.blocked(base.replace(unit, "miles") + " on average", frame)

    def test_only_selected_events_need_an_amount(self):
        q = "How many customers had at least three paid orders totaling over $500?"
        data = self.frame.copy()
        data.iloc[-1, 2] = None
        self.assertEqual(self.answer(q, data)["rows"][0]["value"], 3)
        data.iloc[0, 2] = None
        self.blocked(q, data)
        self.blocked(self.total, pd.concat([self.frame, self.frame.iloc[:1]]))

    def test_recheck_intermediate_values(self):
        gate = check_upload(self.frame, self.mean)
        for key in ("matching_total", "matching_rows", "frequency_qualified", "qualified"):
            altered = deepcopy(gate["direct_answer"])
            altered["rows"][0][key] += 1
            with self.assertRaises(Disagreement):
                verify_calculation(self.frame, gate["calculation"], altered)

    def test_web_preview_preserves_which_condition_was_asked(self):
        raw = self.frame.to_csv(index=False).encode()
        for question, expected, phrase in [(self.single, 2, "Amount > 500"), (self.total, 3, "total"),
                                            (self.mean, 1, "average")]:
            with self.subTest(q=question):
                report = observe(raw, question)
                self.assertTrue(report["answered"] and report["notice"] and report["rechecked"])
                self.assertEqual(report["direct"]["rows"][0]["value"], expected)
                self.assertIn(phrase, report["headline"])
