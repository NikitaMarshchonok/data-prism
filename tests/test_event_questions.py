"""Independent event-count checks, including groups with zero matching IDs."""

from contextlib import closing
from copy import deepcopy
import json
import random
import sqlite3
import unittest

import pandas as pd

from src.business_calculations import _event_hits
from src.calculation_verification import Disagreement, verify_calculation
from vibedash.direct_answers import wording
from vibedash.question_gate import check_upload


class EventQuestionTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "Date": ["2026-05-03"] * 10 + ["2026-06-01"] * 2,
            "DriverID": ["private-" + c for c in "AAABBCADDEEE"],
            "TripID": [f"private-trip-{i}" for i in range(12)],
            "Route": ["Express"] * 6 + ["Local"] * 6,
            "DelayMinutes": [15, 16, 19, 15, 15, 14, 12, 21, 15, 8, 25, 45],
        }, index=[i // 2 for i in range(12)])
        self.question = "How many drivers had at least two trips delayed by more than 15 minutes?"

    def answer(self, question, frame=None):
        frame = self.frame if frame is None else frame
        gate = check_upload(frame, question)
        self.assertEqual(gate["status"], "answer", (question, gate))
        self.assertTrue(gate.get("rechecked"), gate)
        direct = gate["direct_answer"]
        self.assertNotIn("private-", json.dumps(direct, allow_nan=False))
        verify_calculation(frame, gate["calculation"], direct)
        return direct

    def blocked(self, question, frame=None):
        gate = check_upload(self.frame if frame is None else frame, question)
        self.assertIn(gate["status"], {"ask", "stop"}, gate)
        self.assertNotIn("direct_answer", gate)
        self.assertNotIn("rechecked", gate)
        return gate["codes"]

    def test_row_test_precedes_count_in_both_languages(self):
        for q in (self.question, "Сколько водителей совершили не менее двух поездок с задержкой более 15 минут?",
                  "How many drivers made at least 2 trips with a delay of over 15 minutes?",
                  "How many drivers had two or more trips delayed by over 15 minutes?",
                  "Count DriverID with at least two trips where DelayMinutes > 15"):
            with self.subTest(q=q):
                direct = self.answer(q)
                row = direct["rows"][0]
                self.assertEqual((row["value"], row["matching_rows"], row["entities"]), (2, 5, 5))
                self.assertEqual(direct["event_id"], "TripID")
                headline, detail = wording(direct)
                self.assertIn("at least 2 trips", headline)
                self.assertIn("DelayMinutes > 15", headline)
                self.assertIn("TripID", detail)
                self.assertIn("2 из 5", wording(direct, "ru")[1])
        self.assertEqual(self.answer(self.question.replace("more than", "at least"))["rows"][0]["value"], 4)

    def test_independent_sql_by_segment_with_repeated_people_and_zero_hits(self):
        with closing(sqlite3.connect(":memory:")) as db:
            self.frame.to_sql("trips", db, index=False)
            counts = db.execute("SELECT Route, DriverID, SUM(DelayMinutes > 15) FROM trips GROUP BY Route, DriverID")
            plan = check_upload(self.frame, self.question)["calculation"]
            frame = self.frame.reset_index(drop=True)
            observed = _event_hits(frame, plan, [frame.Route, frame.DriverID])
            self.assertEqual(observed.to_dict(), {(route, driver): n for route, driver, n in counts})
            for phrase, op, n in [("at least two", ">=", 2), ("more than 1", ">", 1), ("exactly zero", "=", 0),
                                  ("at most 1", "<=", 1), ("fewer than three", "<", 3)]:
                query = f"""
                    WITH drivers AS (
                        SELECT Route, DriverID, SUM(DelayMinutes > 15) AS hits
                        FROM trips WHERE Date LIKE '2026-05-%' GROUP BY Route, DriverID
                    )
                    SELECT Route, SUM(hits {op} {n}), COUNT(*), SUM(hits) FROM drivers GROUP BY Route
                """
                expected = {label: (num, den, hits) for label, num, den, hits in db.execute(query)}
                question = f"What percentage of drivers had {phrase} trips delayed by over 15 minutes in May 2026 by Route?"
                for data in (self.frame, self.frame.iloc[::-1, ::-1]):
                    answer = self.answer(question, data)
                    self.assertEqual(answer["used"], 10)
                    self.assertEqual({r["label"]: (r["numerator"], r["denominator"], r["matching_rows"])
                                      for r in answer["rows"]}, expected)
                    for row in answer["rows"]:
                        self.assertAlmostEqual(row["value"], 100 * row["numerator"] / row["denominator"])

    def test_paid_orders_against_sql_on_ten_tables(self):
        question = "What share of customers placed two or more paid orders worth over $15 by Channel?"
        for seed in range(16200, 16210):
            rng = random.Random(seed)
            orders = pd.DataFrame([
                (f"private-{rng.randrange(15)}", f"private-order-{n}", rng.choice(["Web", "Store", "App"]),
                 rng.choice(["Paid", "Pending"]), rng.choice([10, 15, 16, 25]))
                for n in range(180)
            ], columns=["CustomerID", "OrderID", "Channel", "OrderStatus", "Amount"])
            with self.subTest(seed=seed), closing(sqlite3.connect(":memory:")) as db:
                orders.to_sql("orders", db, index=False)
                expected = db.execute("""
                    WITH per_customer AS (
                        SELECT Channel, CustomerID, SUM(OrderStatus = 'Paid' AND Amount > 15) AS hits
                        FROM orders GROUP BY Channel, CustomerID
                    )
                    SELECT Channel, SUM(hits >= 2), COUNT(*), SUM(hits) FROM per_customer GROUP BY Channel
                """)
                actual = self.answer(question, orders)
                self.assertEqual({row["label"]: (row["qualified"], row["entities"], row["matching_rows"])
                                  for row in actual["rows"]}, {label: (n, d, h) for label, n, d, h in expected})

    def test_scope_and_event_filters_do_not_change_each_others_denominators(self):
        question = "What percentage of drivers ran an Express trip in May 2026?"
        row = self.answer(question)["rows"][0]
        self.assertEqual((row["value"], row["numerator"], row["denominator"]), (60, 3, 5))
        count = self.answer("How many different drivers ran an Express trip in May 2026?")
        self.assertEqual((count["used"], count["matched"], count["total"]), (6, 10, 12))
        self.assertEqual(count["rows"][0]["value"], 3)
        row = self.answer("How many drivers had at least two trips where Route = Express and DelayMinutes > 15?")["rows"][0]
        self.assertEqual((row["value"], row["matching_rows"]), (1, 2))

    def test_multiple_event_types_and_status(self):
        payments = self.frame.rename(columns={"DriverID": "AccountID", "TripID": "PaymentID"})
        payments["Status"] = ["Failed", "Failed", "Paid"] * 4
        payments["EventType"] = ["Payment", "Payment", "Refund", "Refund", "Payment", "Payment"] * 2
        q = "How many accounts had at least two failed payments?"
        result = self.answer(q, payments)
        self.assertEqual((result["rows"][0]["value"], result["rows"][0]["matching_rows"]), (1, 6))
        self.blocked(q, payments.assign(PaymentStatus="Failed"))
        self.blocked(q, payments.assign(EventType="Refund"))
        self.blocked(q, payments.assign(Event="Payment"))
        log = payments.rename(columns={"PaymentID": "EventID"})
        self.assertEqual(self.answer(q, log)["event_id"], "EventID")
        self.blocked(q, pd.concat([log, log.iloc[[0]]]))
        self.blocked(q, log.drop(columns="EventType"))

    def test_frequency_alone_and_empty_match_set(self):
        row = self.answer("How many drivers had two or more trips?")["rows"][0]
        self.assertEqual((row["value"], row["matching_rows"]), (4, 12))
        row = self.answer("Какой процент водителей совершили не менее двух поездок?")["rows"][0]
        self.assertEqual((row["value"], row["denominator"]), (80, 5))
        row = self.answer(self.question.replace("15 minutes", "90 minutes"))["rows"][0]
        self.assertEqual((row["value"], row["entities"], row["matching_rows"]), (0, 5, 0))

    def test_status_and_threshold_apply_to_the_same_event(self):
        trips = self.frame.assign(TripStatus=["Completed"] * 11 + ["Cancelled"])
        q = self.question.replace("had", "completed")
        self.blocked(q)
        row = self.answer(q, trips)["rows"][0]
        self.assertEqual((row["value"], row["matching_rows"]), (1, 4))
        orders = trips.rename(columns={"DriverID": "CustomerID", "TripID": "OrderID",
                                       "TripStatus": "OrderStatus", "DelayMinutes": "Amount"})
        orders["OrderStatus"] = orders.OrderStatus.replace("Completed", "Paid")
        result = self.answer("How many customers placed two or more paid orders worth over $15?", orders)
        row = result["rows"][0]
        self.assertEqual((row["value"], row["matching_rows"]), (1, 4))
        self.assertIn("Paid", wording(result)[0])

    def test_repeated_purchases_require_event_labels_and_keep_nonbuyers(self):
        frame = self.frame.rename(columns={"DriverID": "CustomerID", "TripID": "TransactionID"})
        frame["TransactionType"] = ["Sale", "Sale", "Return", "Return"] * 3
        q = "What share of customers made at least two purchases?"
        row = self.answer(q, frame)["rows"][0]
        # A has two sales. B, C, D and E have one apiece.
        self.assertEqual((row["numerator"], row["denominator"], row["matching_rows"]), (1, 5, 6))
        self.blocked(q, frame.drop(columns="TransactionType"))
        self.blocked(q, frame.assign(Event=frame.TransactionType))

    def test_amount_currency_and_magnitude(self):
        orders = self.frame.rename(columns={"DriverID": "CustomerID", "TripID": "OrderID"})
        orders["Amount"] = orders.DelayMinutes * 100
        q = "How many customers placed at least two orders worth over $1,500?"
        self.assertEqual(self.answer(q, orders)["rows"][0]["value"], 2)
        self.blocked(q, orders.assign(Currency=["USD", "EUR"] * 6))
        self.blocked(q, orders.assign(OrderAmount=orders.Amount))
        self.blocked(q.replace("1,500", "1,50"), orders)

    def test_time_units_grain_and_ambiguity(self):
        q = self.question
        self.blocked(q.replace("minutes", "hours"))
        self.blocked(q.replace("minutes", "minutes excluding weekends"))
        self.blocked(q, self.frame.assign(TripDelayMinutes=self.frame.DelayMinutes))
        self.blocked(q, self.frame.assign(DriverKey=self.frame.DriverID))
        self.blocked(q, self.frame.assign(TripCount=2))
        self.blocked(q, self.frame.assign(TripKey=self.frame.TripID))
        for column in ("DriverID", "TripID", "DelayMinutes"):
            data = self.frame.copy()
            data.iloc[0, data.columns.get_loc(column)] = None
            self.blocked(q, data)
        duplicate = pd.concat([self.frame, self.frame.iloc[[1]].assign(Route="Local")])
        self.assertEqual(self.blocked(q, duplicate), ["metric_grain"])
        without_key = self.answer(q, self.frame.drop(columns="TripID"))
        self.assertIn("one trip per row", wording(without_key)[1])

    def test_corrupted_intermediates_even_with_correct_final_count(self):
        gate = check_upload(self.frame, self.question)
        for field in ("entities", "matching_rows", "qualified"):
            corrupted = deepcopy(gate["direct_answer"])
            corrupted["rows"][0][field] += 1
            with self.assertRaises(Disagreement):
                verify_calculation(self.frame, gate["calculation"], corrupted)
