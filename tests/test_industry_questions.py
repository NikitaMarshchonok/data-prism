"""Vary schema, wording, thresholds and row order independently of the exam fixtures."""

from copy import deepcopy
import random
import sqlite3
from contextlib import closing
import unittest

import pandas as pd

from evaluate_business_exam_v3 import observe
from src.calculation_verification import Disagreement, verify_calculation
from src.direct_answers import calculate
from vibedash.direct_answers import wording
from vibedash.question_gate import check_upload


def capacity():
    return pd.DataFrame({
        "HotelID": list("AABBCC"), "Area": ["Lake"] * 4 + ["Hill"] * 2,
        "OccupiedRooms": [1, 2, 0, 7, 1, 3], "Rooms": [1, 9, 1, 9, 2, 6],
    })


class IndustryQuestionsTests(unittest.TestCase):
    def answer(self, frame, query):
        gate = check_upload(frame, query)
        self.assertEqual(gate["status"], "answer", (query, gate["codes"]))
        plan = gate["calculation"]
        result = gate.get("direct_answer") or calculate(frame, deepcopy(plan))
        verify_calculation(frame, plan, result)
        return result

    def values(self, frame, query):
        return {row["label"]: row["value"] for row in self.answer(frame, query)["rows"]}

    def blocked(self, frame, query):
        gate = check_upload(frame, query)
        self.assertIn(gate["status"], {"ask", "stop"}, (query, gate))
        self.assertNotIn("direct_answer", gate)
        self.assertNotIn("calculation", gate)

    def test_row_comparison_and_pooled_rate_give_different_results(self):
        frame = capacity()
        for query, expected in [
            ("How many records had over half of their rooms occupied?", 2),
            ("How many records had at least half of their rooms occupied?", 4),
            ("How many hotels had over half of their rooms occupied overall?", 1),
            ("How many hotels had at least 50% of their rooms occupied in total?", 2),
            ("How many rows for Lake had under 40% of their rooms occupied?", 2),
            ("Count rows where Area = Hill and OccupiedRooms > Rooms / 2", 0),
            ("Count rows where OccupiedRooms >= 0.50 * Rooms", 4),
        ]:
            with self.subTest(query=query):
                self.assertEqual(self.values(frame, query), {"": expected})
        share = "Percentage of rows where OccupiedRooms >= 50% of Rooms by Area"
        self.assertEqual(self.values(frame, share), {"Lake": 50, "Hill": 100})
        answer = self.answer(frame, "Count rows where OccupiedRooms > Rooms / 2")
        self.assertIn("1/2", wording(answer)[0])
        self.assertEqual((answer["matched"], answer["used"]), (6, 2))

    def test_comparison_matches_sql_for_unseen_labels_and_thresholds(self):
        for seed in range(4):
            rng = random.Random(seed)
            data = []
            for _ in range(45):
                available = rng.randint(1, 120)
                data.append((rng.choice("XYZ"), rng.randint(0, available), available))
            frame = pd.DataFrame(data, columns=["Wing", "SoldSeats", "Seats"])
            with closing(sqlite3.connect(":memory:")) as connection:
                frame.to_sql("shows", connection, index=False)
                for n in (27, 63, 90):
                    expected = dict(connection.execute(
                        "SELECT Wing, SUM(SoldSeats * 100 >= Seats * ?) FROM shows GROUP BY Wing", (n,)))
                    query = f"Count rows where SoldSeats >= {n}% of Seats by Wing"
                    self.assertEqual(self.values(frame, query), expected)

    def test_input_failures_and_tampered_result(self):
        frame = capacity()
        question = "How many rows had over half of their rooms occupied?"
        for bad in (frame.assign(TotalRooms=frame.Rooms), frame.assign(Rooms=0),
                    frame.assign(OccupiedRooms=frame.Rooms + 1), frame.assign(OccupiedRooms=0.25),
                    frame.assign(OccupiedRooms=-1), frame.assign(Rooms=frame.Rooms.mask(frame.index == 2)),
                    frame.assign(Occupied_Rooms=frame.OccupiedRooms)):
            self.blocked(bad, question)
        for query in ("Count rows where OccupiedRooms > Rooms / 0",
                      "Count rows where OccupiedRooms >= 101% of Rooms",
                      "How many records had over half of their rooms sold?",
                      "How many hotels had over half of their rooms occupied?",
                      "How many rows had over half of their rooms occupied excluding Hill?"):
            self.blocked(frame, query)
        gate = check_upload(frame, question)
        result = deepcopy(gate["direct_answer"])
        result["rows"][0]["value"] += 1
        with self.assertRaises(Disagreement):
            verify_calculation(frame, gate["calculation"], result)

    def test_class_day_requires_one_observation(self):
        frame = capacity().rename(columns={"Rooms": "Places", "OccupiedRooms": "Attendance",
                                            "HotelID": "ClassID", "Area": "Center"})
        frame["Date"] = pd.date_range("2025-01-10", periods=len(frame)).astype(str)
        query = "How many class days at Lake did attendance reach 50% of the available places?"
        self.assertEqual(self.values(frame, query), {"": 2})
        self.blocked(pd.concat([frame, frame.iloc[:1]], ignore_index=True), query)

    def test_total_volume_per_supplier_and_distinct_category(self):
        frame = pd.DataFrame({
            "SupplierKey": list("AABBCCDD"), "Units": [14, 14, 22, 7, 12, 16, 44, 6],
            "Region": ["Bay"] * 4 + ["Hill"] * 4, "Material": ["Tin", "Tin", "Lead", "Tin"] * 2,
            "Date": ["2025-04-05"] * 7 + ["2025-05-10"],
        })
        query = "How many suppliers produced more than 28 units in total in April 2025 by Region?"
        self.assertEqual(self.values(frame, query), {"Bay": 1, "Hill": 1})
        self.assertEqual(self.values(frame, "How many different suppliers produced lead?"), {"": 2})
        self.blocked(frame.assign(SupplierID=frame.SupplierKey), query)
        self.blocked(frame.assign(UnitsProduced=frame.Units), query)
        self.blocked(frame.assign(Product=frame.Material), "How many different suppliers produced tin?")
        self.blocked(frame, "How many suppliers produced over 28 units in total per truck?")

    def test_financial_components_and_currency(self):
        frame = capacity().assign(GuideRevenue=[1, 2, 3, 4, 5, 6], TourRevenue=[3, 4, 5, 6, 7, 8],
                                  Amount=[10, 20, 30, 40, 50, 60], Cost=[3, 4, 5, 6, 7, 8])
        question = "What are the combined receipts from guides and tours in each area?"
        self.assertEqual(self.values(frame, question),
                         {"Lake": 28, "Hill": 26})
        self.blocked(frame.assign(GuideReceipts=frame.Amount), question)
        query = "For Hill, how much remained of the amount billed after costs?"
        self.blocked(frame, query)
        billed = frame.assign(BilledAmount=frame.Amount)
        self.assertEqual(self.values(billed, query), {"": 95})
        query = "How many hotels had average billed amount above $35?"
        self.assertEqual(self.values(billed, query), {"": 1})
        self.blocked(billed.assign(Currency="EUR"), query)
        self.blocked(billed.assign(Billings=frame.Amount), query)

    def test_statistics_respect_units_and_grain(self):
        frame = capacity().assign(DistanceKm=[4, 5, 7, 12, 4, 6], PatrolMinutes=[11, 3, 7, 6, 9, 4],
                                  Cost=[1, 2, 3, 4, 5, 5], Branch=capacity().Area)
        self.assertEqual(self.values(frame, "Какая доля поездок в каждом филиале была короче 6 км?"),
                         {"Lake": 50, "Hill": 50})
        self.assertEqual(self.values(frame, "What was the shortest ride in km for each area?"), {"Lake": 4, "Hill": 4})
        query = "Сколько стоила минута патрулирования, если поделить все расходы на все минуты?"
        self.assertEqual(self.values(frame, query), {"": 0.5})
        self.blocked(frame.rename(columns={"PatrolMinutes": "PatrolSeconds"}), query)
        query = "What is the 25th percentile of DistanceKm per job at Lake?"
        self.blocked(frame, query)  # Lake is a value in both Area and Branch.
        frame = frame.drop(columns="Branch")
        self.assertEqual(self.values(frame, query), {"": 4.75})
        self.blocked(frame.assign(JobID=frame.HotelID), query)
        self.blocked(frame.assign(LineItemID=frame.HotelID), query)

    def test_conversion_uses_entry_group(self):
        frame = pd.DataFrame({
            "CustomerID": list("AABCCDD"), "Channel": ["Bay", "Hill", "Bay", "Hill", "Bay", "Hill", "Bay"],
            "EventType": ["Visit", "Purchase", "Visit", "Visit", "Purchase", "Visit", "Purchase"],
            "EventDate": ["2025-01-01", "2025-02-01", "2025-01-02", "2025-01-05", "2025-02-05",
                          "2025-01-07", "2025-02-06"],
        })
        query = "By the channel of their January visit, what share of these customers made a purchase in February?"
        self.assertEqual(self.values(frame, query), {"Bay": 50, "Hill": 100})
        self.blocked(frame, query.replace("January", "March"))

    def test_web_answer_preserves_fraction_and_group(self):
        frame = pd.concat([capacity()] * 3, ignore_index=True)
        frame["Date"] = pd.date_range("2025-02-01", periods=len(frame)).astype(str)
        result = observe(frame.to_csv(index=False).encode(), "Count rows where OccupiedRooms > Rooms / 2 by Area")
        self.assertEqual((result["preflight"], result["status"]), ("answer", "answer"))
        self.assertTrue(result["rechecked"])
        self.assertIn("1/2", result["headline"])
        self.assertEqual(result["direct"]["used"], 6)
