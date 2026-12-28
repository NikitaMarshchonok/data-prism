"""Check populations and qualifying events against independent customer histories."""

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
from vibedash.question_gate import check_upload, message


ALL = "What percentage of all customers made a repeat purchase?"
BUYERS = "What share of buyers made a repeat purchase?"
REGISTERED = "What percentage of customers who registered in January 2026 made a purchase in February 2026?"
FOLLOWUP = "What percentage of customers who purchased in January purchased again in February?"
SAME_ITEM = "How many customers bought a product and then returned it?"
ANY_RETURN = "How many customers purchased and then made a return?"
SPEND = "What percentage of active buyers spent over $1,000 in the last three months?"


def example():
    rows = [
        ("A", "Signup", "01-01", "", "East", 0), ("A", "Purchase", "01-03", "X", "East", 650),
        ("A", "Purchase", "02-10", "X", "West", 600), ("A", "Return", "02-11", "X", "West", 600),
        ("B", "Signup", "01-12", "", "East", 0), ("B", "Purchase", "01-20", "Y", "East", 900),
        ("B", "Return", "02-01", "Z", "East", 300), ("C", "Signup", "01-01", "", "West", 0),
        ("C", "Purchase", "02-11", "Z", "West", 1200), ("D", "Signup", "01-10", "", "West", 0),
        ("E", "Signup", "02-02", "", "West", 0), ("E", "Purchase", "02-13", "Y", "West", 750),
        ("E", "Purchase", "03-15", "Z", "West", 500), ("F", "Signup", "03-31", "", "West", 0),
    ]
    frame = pd.DataFrame(rows, columns=["CustomerID", "EventType", "EventDate", "ProductID", "Region", "Amount"])
    frame["EventDate"] = "2026-" + frame.EventDate
    frame["EventID"] = [f"private-event-{i}" for i in range(len(frame))]
    frame["CustomerStatus"] = frame.CustomerID.map(lambda x: "Inactive" if x == "E" else "Active")
    frame["CustomerID"] = "private-" + frame.CustomerID
    return frame


class AudienceTests(unittest.TestCase):
    def setUp(self):
        self.frame = example()

    def answer(self, q, frame=None):
        frame = self.frame if frame is None else frame
        gate = check_upload(frame, q)
        self.assertEqual(gate["status"], "answer", (q, gate.get("codes")))
        self.assertTrue(gate.get("rechecked"))
        direct = gate["direct_answer"]
        self.assertNotIn("private-", json.dumps(direct, allow_nan=False))
        self.assertEqual(calculate(frame, json.loads(json.dumps(gate["calculation"]))), direct)
        return direct

    def blocked(self, q, frame=None):
        gate = check_upload(self.frame if frame is None else frame, q)
        self.assertIn(gate["status"], {"ask", "stop"}, (q, gate.get("direct_answer")))
        self.assertNotIn("direct_answer", gate)
        for language in ("en", "ru"):
            self.assertTrue(message(gate["items"][0], language))
        return gate["codes"]

    def test_all_customers_and_buyers_have_different_denominators(self):
        for q, n, d in [(ALL, 2, 6), (BUYERS, 2, 4), (REGISTERED, 2, 4), (FOLLOWUP, 1, 2),
                        ("Какой процент всех клиентов совершил повторную покупку?", 2, 6),
                        ("Какой процент клиентов, зарегистрированных в январе, совершил покупку в феврале?", 2, 4),
                        ("Какая доля активных покупателей потратила больше $1000 за последние три месяца?", 2, 3)]:
            with self.subTest(q=q):
                direct = self.answer(q)
                row = direct["rows"][0]
                self.assertEqual((row["numerator"], row["denominator"]), (n, d))
                self.assertAlmostEqual(row["value"], 100 * n / d)
                self.assertIn(f"{n} / {d}", wording(direct)[1])

    def test_segment_is_fixed_at_entry(self):
        q = REGISTERED[:-1] + " by Region?"
        # A moves from East to West but converted as an East signup.
        result = self.answer(q)
        self.assertEqual([(r["label"], r["qualified"], r["entities"]) for r in result["rows"]],
                         [("East", 1, 2), ("West", 1, 2)])
        conflict = self.frame.iloc[[0]].assign(EventID="extra", Region="West")
        self.blocked(q, pd.concat([self.frame, conflict]))
        no_west = self.frame.drop(index=8)
        rows = self.answer(q, no_west)["rows"]
        self.assertEqual((rows[1]["numerator"], rows[1]["denominator"]), (0, 2))

    def test_named_events_can_define_an_unrelated_business_cohort(self):
        data = self.frame.rename(columns={"CustomerID": "AccountID"}).replace(
            {"EventType": {"Signup": "Trial", "Purchase": "Upgrade"}})
        for q in ("What percentage of AccountID with a Trial event in January had an Upgrade event in February?",
                  "Among AccountID with a Trial event in January 2026, what share had an Upgrade event in February 2026?"):
            answer = self.answer(q, data)
            self.assertEqual(answer["rows"][0]["value"], 50)
            for term in ("Trial", "2026-01", "Upgrade", "2026-02"):
                self.assertIn(term, wording(answer)[0])
            self.blocked(q.replace("Upgrade", "Renewal"), data)
        q = "Among customers who registered in January, what percentage made a purchase in February?"
        self.assertEqual(self.answer(q)["rows"][0]["value"], 50)

    def test_purchase_lines_cannot_manufacture_a_repeat(self):
        orders = self.frame.assign(OrderID=self.frame.EventID)
        orders.loc[2, "OrderID"] = orders.loc[1, "OrderID"]
        self.assertEqual(self.blocked(ALL, orders), ["metric_grain"])
        self.assertEqual(self.blocked(SPEND, orders), ["metric_grain"])

    def test_months_order_and_missing_coverage(self):
        self.blocked(REGISTERED.replace("February", "January"))
        self.blocked(REGISTERED.replace("February", "April"))
        self.blocked(REGISTERED, self.frame.assign(Date=self.frame.EventDate))
        self.blocked(REGISTERED, self.frame.drop(columns="EventDate"))
        self.blocked(FOLLOWUP, self.frame.replace("2026-03-31", "2025-03-31"))
        self.blocked(REGISTERED.replace("January", "February").replace("February 2026?", "March 2026?"),
                     self.frame.drop(index=10))

    def test_strict_order_and_matching_product(self):
        data = self.frame.iloc[::-1].copy()
        data.index = [0] * len(data)
        self.assertEqual(self.answer(SAME_ITEM, data)["rows"][0]["value"], 1)
        self.assertEqual(self.answer("Сколько клиентов сначала купили товар, а затем вернули его?",
                                     data)["rows"][0]["value"], 1)
        self.assertEqual(self.answer(ANY_RETURN, data)["rows"][0]["value"], 2)
        for day in ("2026-01-02", "2026-01-03"):
            tied = self.frame.replace("2026-02-11", day)
            self.assertEqual(self.answer(SAME_ITEM, tied)["rows"][0]["value"], 0)
        self.blocked(SAME_ITEM, self.frame.drop(columns="ProductID"))
        self.blocked(SAME_ITEM, self.frame.assign(ItemID=self.frame.ProductID))

    def test_same_day_uses_timestamps_and_never_input_order(self):
        data = self.frame.copy()
        data["EventDate"] += " 12:00:00"
        data.loc[3, "EventDate"] = "2026-01-03 12:00:01"
        self.assertEqual(self.answer(SAME_ITEM, data.iloc[::-1])["rows"][0]["value"], 1)
        data.loc[3, "EventDate"] = "2026-01-03 11:59:59"
        self.assertEqual(self.answer(SAME_ITEM, data)["rows"][0]["value"], 0)

    def test_active_buyers_and_window_boundaries(self):
        result = self.answer(SPEND)
        self.assertEqual((result["start"], result["end"]), ("2026-01-01", "2026-03-31"))
        row = result["rows"][0]
        self.assertEqual((row["qualified"], row["entities"]), (2, 3))
        earlier = self.frame.replace("2026-01-03", "2025-12-31")
        self.assertEqual(self.answer(SPEND, earlier)["rows"][0]["qualified"], 1)
        self.assertEqual(self.answer(SPEND.replace("buyers", "customers"))["rows"][0]["entities"], 5)
        self.blocked(SPEND, self.frame.drop(columns="CustomerStatus"))
        self.blocked(SPEND, self.frame.assign(Currency="EUR"))
        data = self.frame.copy()
        data.loc[0, "CustomerStatus"] = "Inactive"
        self.blocked(SPEND, data)

    def test_keys_and_explicit_events(self):
        self.blocked(ALL, self.frame.assign(CustomerKey=self.frame.CustomerID))
        self.blocked(ALL, pd.concat([self.frame, self.frame.iloc[[1]]]))
        self.blocked(ALL, self.frame.assign(Kind=self.frame.EventType))
        self.blocked(ALL, self.frame.drop(columns="EventType"))
        self.blocked(ALL, self.frame.assign(CustomerID=None))
        self.assertIn("one event per row", wording(self.answer(ALL, self.frame.drop(columns="EventID")))[1])

    def test_independent_sql_across_ten_logs(self):
        for seed in range(18200, 18210):
            rng = random.Random(seed)
            data = pd.DataFrame([
                (f"private-{rng.randrange(30)}", rng.choice(["Signup", "Purchase", "Return", "View"]),
                 f"2026-0{rng.randint(1, 3)}-{rng.randint(1, 5):02}", rng.choice(["A", "B", "C"]), f"id-{i}")
                for i in range(180)
            ], columns=["CustomerID", "EventType", "EventDate", "ProductID", "EventID"])
            with closing(sqlite3.connect(":memory:")) as db:
                data.to_sql("events", db, index=False)
                cohort = db.execute("""
                    WITH signups AS (SELECT DISTINCT CustomerID FROM events
                      WHERE EventType='Signup' AND EventDate LIKE '2026-01-%'),
                    buyers AS (SELECT DISTINCT CustomerID FROM events
                      WHERE EventType='Purchase' AND EventDate LIKE '2026-02-%')
                    SELECT COUNT(b.CustomerID), COUNT(*) FROM signups s LEFT JOIN buyers b USING(CustomerID)
                """).fetchone()
                returned = db.execute("""
                    SELECT COUNT(DISTINCT p.CustomerID) FROM events p INNER JOIN events r
                      ON p.CustomerID=r.CustomerID AND p.ProductID=r.ProductID
                    WHERE p.EventType='Purchase' AND r.EventType='Return' AND p.EventDate<r.EventDate
                """).fetchone()[0]
                with self.subTest(seed=seed):
                    row = self.answer(REGISTERED, data)["rows"][0]
                    self.assertEqual((row["numerator"], row["denominator"]), cohort)
                    self.assertEqual(self.answer(SAME_ITEM, data)["rows"][0]["value"], returned)

    def test_verification_catches_changed_evidence(self):
        gate = check_upload(self.frame, REGISTERED)
        for field in ("qualified", "entities", "matching_rows", "denominator", "numerator", "count"):
            direct = deepcopy(gate["direct_answer"])
            direct["rows"][0][field] += 1
            with self.assertRaises(Disagreement):
                verify_calculation(self.frame, gate["calculation"], direct)

    def test_web_preview(self):
        for question, number in [(ALL, 100 / 3), (REGISTERED, 50), (SPEND, 200 / 3), (SAME_ITEM, 1)]:
            with self.subTest(q=question):
                report = observe(self.frame.to_csv(index=False).encode(), question)
                self.assertTrue(report["answered"] and report["rechecked"] and report["notice"], report["codes"])
                self.assertAlmostEqual(report["direct"]["rows"][0]["value"], number)
                self.assertIn("CustomerID", report["headline"])
