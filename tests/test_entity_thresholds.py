"""Multiple stages of a question must refer to the same IDs and selected records."""

from contextlib import closing
from copy import deepcopy
import random
import sqlite3
import unittest

import pandas as pd

from evaluate_business_exam_v3 import observe
from src.calculation_verification import Disagreement, verify_calculation
from vibedash.data_profile import profile_data
from vibedash.direct_answers import wording
from vibedash.question_gate import check_upload


def records():
    return pd.DataFrame({
        "TruckID": list("AAABBCCDD"),
        "Depot": ["East"] * 5 + ["West"] * 4,
        "Amount": [100, 310, 1000, 300, 300, 200, 400, 310, 10],
        "Status": ["Paid", "Paid", "Void", "Paid", "Paid", "Paid", "Paid", "Paid", "Void"],
        "OrderID": [f"invoice-{i}" for i in range(9)],
    }, index=[i // 2 for i in range(9)])


def history():
    # A moves from East to West. D joins too late. E has no purchases.
    rows = [
        ("A", "Signup", "07-01", "East", ""), ("A", "Purchase", "08-03", "West", "X"),
        ("A", "Purchase", "08-06", "West", "Y"), ("A", "Return", "08-07", "West", "X"),
        ("B", "Signup", "07-10", "East", ""), ("B", "Purchase", "07-14", "East", "X"),
        ("B", "Purchase", "08-14", "East", "Y"), ("B", "Return", "08-14", "East", "Y"),
        ("C", "Signup", "07-04", "West", ""), ("C", "Purchase", "08-02", "West", "X"),
        ("D", "Signup", "08-01", "East", ""), ("D", "Purchase", "08-03", "East", "Z"),
        ("D", "Purchase", "08-04", "East", "Z"), ("E", "Signup", "07-08", "West", ""),
    ]
    table = pd.DataFrame(rows, columns=["CustomerID", "EventType", "EventDate", "Region", "ProductID"])
    table["EventDate"] = "2026-" + table.EventDate
    table["EventID"] = [f"event-{i}" for i in range(len(rows))]
    return table


COHORT = "Among customers who registered in July, what percentage made at least two purchases in August by Region?"
FREQUENCY = "Percentage of all CustomerID with at least two Purchase events"
SUMMARY = "Count TruckID with at least two records and average Amount > $200 where Status = Paid by Depot"


class EntityThresholdTests(unittest.TestCase):
    def answer(self, table, question):
        gate = check_upload(table, question)
        self.assertEqual(gate["status"], "answer", (question, gate["codes"]))
        self.assertTrue(gate.get("rechecked"))
        return gate["direct_answer"]

    def block(self, table, question, **kwargs):
        gate = check_upload(table, question, **kwargs)
        self.assertIn(gate["status"], {"ask", "stop"}, (question, gate))
        self.assertNotIn("direct_answer", gate)
        self.assertNotIn("calculation", gate)

    def test_threshold_after_sum_mean_and_minimum_frequency(self):
        table = records().assign(Revenue=lambda df: df.Amount)
        for q, expected in (
            ("Count TruckID with average Amount > 300", 1),
            ("Число TruckID с суммой Amount больше 600", 1),
            ("How many trucks generated more than $600 in total?", 1),
            ("Сколько грузовиков суммарно принесли больше 600 долларов?", 1),
            ("Count TruckID where sum Amount >= 600", 3),
            ("Count TruckID with mean Amount >= 300", 3),
        ):
            with self.subTest(q=q):
                self.assertEqual(self.answer(table, q)["rows"][0]["value"], expected)
        answer = self.answer(table, SUMMARY)
        self.assertEqual(answer["used"], 7)
        self.assertEqual({r["label"]: (r["qualified"], r["entities"], r["matching_rows"])
                          for r in answer["rows"]}, {"East": (2, 2, 4), "West": (1, 2, 3)})
        headline = wording(answer)[0]
        self.assertIn("at least 2 records", headline)
        self.assertIn("average", headline)

    def test_random_groups_match_independent_sql(self):
        for seed in range(5):
            rng = random.Random(seed)
            table = pd.DataFrame([(rng.choice("ABCDE"), rng.choice("XY"), rng.randint(1, 8),
                                   rng.choice(["Paid", "Void"])) for _ in range(75)],
                                 columns=["TruckID", "Depot", "Amount", "Status"])
            with closing(sqlite3.connect(":memory:")) as db:
                table.to_sql("jobs", db, index=False)
                for op, sql in [("mean", "AVG(Amount)>4"), ("sum", "SUM(Amount)>12")]:
                    with self.subTest(seed=seed, op=op):
                        expression = ("SELECT Depot, SUM(n>=2 AND passed), COUNT(*) FROM "
                                      f"(SELECT Depot, TruckID, COUNT(*) n, {sql} passed FROM jobs "
                                      "WHERE Status='Paid' GROUP BY Depot, TruckID) GROUP BY Depot")
                        expected = {k: (n, d) for k, n, d in db.execute(expression)}
                        question = (f"Share of trucks with at least 2 records and {op} Amount > "
                                    f"{4 if op == 'mean' else 12} where Status = Paid by Depot")
                        answer = self.answer(table, question)
                        self.assertEqual({r["label"]: (r["numerator"], r["denominator"])
                                          for r in answer["rows"]}, expected)

    def test_ambiguous_and_incomplete_amounts(self):
        table = records()
        self.block(table, SUMMARY + " except weekends")
        self.block(table, SUMMARY.replace("at least two", "at least 0"))
        self.block(table.assign(Currency="EUR"), SUMMARY)
        self.block(table.assign(Amount=None), SUMMARY)
        self.block(pd.concat([table, table.iloc[:1]]), SUMMARY)
        self.block(table, SUMMARY, profiles={"Amount": {"unit": "ratio"}})
        self.block(table.assign(EventType=["Sale", "Return", "Sale"] * 3), SUMMARY)
        self.block(table, "Count TruckID with average Amount > 300 or sum Amount > 10")
        self.block(table, "Count TruckID with average TruckID > 2")

    def test_decimals_and_inclusive_boundaries(self):
        table = pd.DataFrame({"TruckID": list("AABB"), "Amount": [.1, .2, .1, .21]})
        for op, expected in ((">", 1), (">=", 2)):
            question = f"Count TruckID with mean Amount {op} 0.15"
            self.assertEqual(self.answer(table, question)["rows"][0]["value"], expected)

    def test_pooled_occupancy_never_averages_row_percentages(self):
        frame = pd.DataFrame({"BranchID": list("AABBCC"), "Rooms": [1, 99, 1, 99, 2, 2],
                              "OccupiedRooms": [0, 90, 1, 65, 1, 2]})
        for text in ("How many branches had overall occupancy above 75%?",
                     "У скольких филиалов загрузка за весь период превысила 75%?",
                     "Число BranchID с отношением суммы OccupiedRooms к сумме Rooms больше 75%",
                     "Count BranchID where sum OccupiedRooms divided by sum Rooms > 75%",
                     "Count BranchID with overall OccupiedRooms / Rooms above 75%"):
            row = self.answer(frame, text)["rows"][0]
            self.assertEqual((row["qualified"], row["entities"]), (1, 3))
            self.assertEqual(self.answer(frame.iloc[::-1], text)["rows"][0], row)
        q = "Share of branches with overall occupancy at least 75%"
        self.assertEqual(self.answer(frame, q)["rows"][0]["numerator"], 2)
        self.block(frame.assign(Beds=frame.Rooms, OccupiedBeds=frame.OccupiedRooms), q)
        self.block(frame.assign(TotalRooms=frame.Rooms), q)
        self.block(frame.assign(Rooms=0, OccupiedRooms=0), q)
        self.block(frame.assign(OccupiedRooms=frame.Rooms + 1), q)
        self.block(frame.assign(OccupiedRooms=frame.OccupiedRooms + .5), q)
        self.block(frame, q.replace("75", "120"))

    def test_frequency_includes_ids_with_no_matching_events(self):
        table = history()
        for question, expected in (
            (FREQUENCY, (3, 5)),
            (FREQUENCY.replace("all CustomerID", "buyers"), (3, 4)),
            (FREQUENCY + " in August", (2, 4)),
            ("What share of CustomerID had at least 2 events where EventType = Purchase?", (3, 5)),
        ):
            row = self.answer(table, question)["rows"][0]
            self.assertEqual((row["numerator"], row["denominator"]), expected)
        self.block(table, FREQUENCY.replace("two", "0"))
        self.block(table, FREQUENCY.replace("Purchase", "Renewal"))
        self.block(table.assign(Action=table.EventType), FREQUENCY)
        self.block(table.rename(columns={"EventType": "Action"}),
                   "Count CustomerID with at least 2 events where EventType = Purchase")
        self.block(pd.concat([table, table.iloc[:1]]), FREQUENCY)
        profile = profile_data(table)
        profile["roles"]["CustomerID"] = "measure"
        self.block(table, FREQUENCY, profile=profile)

    def test_conversion_uses_entry_segment_and_distinct_people(self):
        table = history()
        for q in (COHORT, "Какой процент зарегистрировавшихся в июле клиентов совершил минимум две покупки "
                          "в августе по Region?"):
            result = self.answer(table.iloc[::-1], q)
            self.assertEqual({r["label"]: (r["numerator"], r["denominator"]) for r in result["rows"]},
                             {"East": (1, 2), "West": (0, 2)})
        self.assertEqual(self.answer(table, "Какой процент зарегистрировавшихся в июле клиентов "
                                            "совершил покупку в августе?")["rows"][0]["value"], 75)
        self.block(table, COHORT.replace("August", "July"))
        self.block(table, COHORT.replace("two", "0"))
        self.block(table.assign(Date=table.EventDate), COHORT)
        self.block(table, COHORT.replace("two purchases", "two paid purchases"))
        conflict = table.iloc[:1].assign(EventID="new", Region="West")
        self.block(pd.concat([table, conflict]), COHORT)

    def test_minimum_and_average_use_purchase_rows_only(self):
        table = history().assign(Amount=[0, 200, 300, 9999, 0, 400, 500, 9999, 0, 750, 0, 200, 100, 0])
        question = "Сколько клиентов совершили минимум три покупки со средним чеком выше 200 долларов?"
        self.assertEqual(self.answer(table, question)["rows"][0]["value"], 0)
        more = table.iloc[1:2].assign(EventID="extra", Amount=100)
        extended = pd.concat([table, more])
        self.assertEqual(self.answer(extended, question)["rows"][0]["value"], 0)
        self.assertEqual(self.answer(extended, question.replace("выше", "не менее"))["rows"][0]["value"], 1)

    def test_trial_and_subscription_are_distinct_from_purchase(self):
        table = history().rename(columns={"CustomerID": "ListenerID"}).replace(
            {"EventType": {"Signup": "Trial", "Purchase": "Subscribe"}})
        q = "Of the listeners who started a trial in July, what percentage subscribed in August?"
        self.assertEqual(self.answer(table, q)["rows"][0]["value"], 75)
        self.assertEqual(self.answer(table, "Сколько слушателей оформили подписку минимум два раза "
                                           "за весь период?")["rows"][0]["value"], 3)
        self.block(table.replace("Trial", "Signup"), q)
        self.block(table.replace("Subscribe", "Purchase"), q)

    def test_return_requires_the_requested_item_and_later_time(self):
        q = "Count distinct CustomerID with a Purchase followed by a Return for the same ProductID"
        self.assertEqual(self.answer(history(), q)["rows"][0]["value"], 1)
        self.block(history().rename(columns={"ProductID": "ItemID"}), q)

    def test_source_recheck_detects_changed_results(self):
        for table, question in [(history(), COHORT), (history(), FREQUENCY), (records(), SUMMARY)]:
            gate = check_upload(table, question)
            changed = deepcopy(gate["direct_answer"])
            changed["rows"][0]["qualified"] += 1
            with self.assertRaises(Disagreement):
                verify_calculation(table, gate["calculation"], changed)

    def test_upload_preview_and_visible_check(self):
        result = observe(history().to_csv(index=False).encode(), COHORT)
        self.assertTrue(result["notice"] and result["rechecked"])
        self.assertEqual(result["direct"]["rows"][0]["value"], 50)
        for word in ("2026-07", "2026-08", "at least 2", "Purchase"):
            self.assertIn(word, result["headline"])
