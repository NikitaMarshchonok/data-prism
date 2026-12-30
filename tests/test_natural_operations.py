"""Natural requests must preserve the same data scope as explicit calculations."""

from copy import deepcopy
import unittest

import pandas as pd

from evaluate_business_exam_v3 import observe
from src.direct_answers import calculate
from vibedash.data_profile import profile_data
from vibedash.question_gate import check_upload


def records():
    return pd.DataFrame({
        "Date": ["2026-04-01", "2026-04-02", "2026-04-03", "2026-04-04", "2026-04-05", "2026-05-02"],
        "Branch": ["Bay", "Bay", "Hill", "Bay", "Hill", "Bay"],
        "Service": ["Express", "Express", "Express", "Basic", "Basic", "Express"],
        "Revenue": [50, 90, 75, 200, 160, 850],
        "Cost": [15, 24, 12, 55, 68, 322],
        "Words": [110, 180, 60, 20, 140, 100],
        "ContractID": ["c1", "c2", "c1", "c3", "c4", "c1"],
    })


def events():
    return pd.DataFrame({
        "EventDate": ["2026-04-01", "2026-04-02", "2026-04-03", "2026-04-04", "2026-04-05",
                      "2026-05-02", "2026-05-03", "2026-05-04", "2026-05-05", "2026-05-06"],
        "EventID": [f"E-{i}" for i in range(10)],
        "CustomerID": list("aabbcaddac"),
        "EventType": ["Signup", "Signup", "Signup", "Purchase", "Signup",
                      "Purchase", "Signup", "Subscribe", "Purchase", "Subscribe"],
        "Channel": ["Phone", "Phone", "Desk", "Desk", "Desk", "Phone", "Phone", "Phone", "Desk", "Desk"],
    })


class NaturalOperationsTests(unittest.TestCase):
    def answer(self, table, text):
        gate = check_upload(table, text)
        self.assertEqual(gate["status"], "answer", (text, gate.get("codes")))
        plan = gate["calculation"]
        return calculate(table, deepcopy(plan))

    def values(self, table, text):
        return {r["label"]: r["value"] for r in self.answer(table, text)["rows"]}

    def blocked(self, table, text, **kwargs):
        result = check_upload(table, text, **kwargs)
        self.assertIn(result["status"], {"ask", "stop"}, (text, result.get("calculation")))
        self.assertNotIn("direct_answer", result)
        self.assertNotIn("calculation", result)

    def test_each_filter_and_month_matters(self):
        table = records()
        for text in ("How much revenue did Bay generate from Express in April 2026?",
                     "In April 2026, how much revenue did Bay earn from Express?",
                     "Сколько выручки принесла Bay для Express в апреле 2026 года?"):
            with self.subTest(text=text):
                result = self.answer(table, text)
                self.assertEqual((result["used"], result["rows"][0]["value"]), (2, 140))
        self.assertEqual(self.values(table, "What was the median cost at Bay in April 2026?"), {"": 24})
        self.assertEqual(self.values(table, "Чему равна выручка в Bay в апреле 2026?"), {"": 340})

    def test_grouped_operations_do_not_count_records(self):
        table = records()
        for text, expected in [
            ("How many words were in the largest assignment for each branch?", {"Bay": 180, "Hill": 140}),
            ("How many words were in the smallest job for each branch?", {"Bay": 20, "Hill": 60}),
            ("How much revenue did the average record generate at each branch?", {"Bay": 297.5, "Hill": 117.5}),
            ("How much revenue did each branch earn on average in April 2026?", {"Bay": 340 / 3, "Hill": 117.5}),
            ("Сколько выручки принёс каждый филиал в сумме в апреле 2026?", {"Bay": 340, "Hill": 235}),
            ("How many words were recorded in each branch in total?", {"Bay": 410, "Hill": 200}),
            ("How much revenue was left after deducting cost for each branch?", {"Bay": 774, "Hill": 155}),
            ("По каждому филиалу, сколько осталось от выручки после вычета затрат?", {"Bay": 774, "Hill": 155}),
            ("How many distinct contracts appear at each branch?", {"Bay": 3, "Hill": 2}),
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.values(table, text), expected)

    def test_denominators_and_event_counts_are_separate(self):
        table = events()
        observed = self.answer(table, "What percentage of all customers bought at least twice?")
        buyers = self.answer(table, "Among buyers, what percentage purchased again?")
        for result, expected in [(observed, (1, 4)), (buyers, (1, 2))]:
            row = result["rows"][0]
            self.assertEqual((row["numerator"], row["denominator"]), expected)
        self.assertEqual(self.values(table, "How many people signed up through each channel?"),
                         {"Phone": 2, "Desk": 2})
        self.assertEqual(self.values(table, "How many customers registered in April 2026?"), {"": 3})
        self.assertEqual(self.values(table, "Сколько разных клиентов оформили подписку (Subscribe) в мае 2026?"),
                         {"": 2})
        self.assertEqual(self.values(table, "Число уникальных CustomerID для EventType = Signup в мае 2026?"),
                         {"": 1})

    def test_computed_measures_and_weighted_denominators(self):
        table = records().assign(Visits=[10, 20, 10, 20, 20, 10], Orders=[5, 3, 1, 1, 2, 1],
                                 RentRevenue=[20] * 6, ServiceRevenue=[30] * 6)
        self.assertEqual(self.values(table, "How much did each branch earn from rent and service together?"),
                         {"Bay": 200, "Hill": 100})
        self.assertEqual(self.values(table, "What is the combined total of RentRevenue and ServiceRevenue?"),
                         {"": 300})
        rates = self.values(table, "What percentage of total Visits was the total Orders for each branch?")
        self.assertAlmostEqual(rates["Bay"], 100 / 6)
        self.assertEqual(rates["Hill"], 10)
        self.blocked(table, "What percentage of total Orders was the total Revenue for each branch?")
        self.blocked(table, "How much did each branch earn from rent and service together excluding fees?")

    def test_entity_and_event_keys(self):
        table = events().rename(columns={"CustomerID": "CompanyID"}).replace({"Signup": "Screening"})
        self.assertEqual(self.values(table, "How many distinct companies appear at each channel?"),
                         {"Phone": 2, "Desk": 3})
        self.assertEqual(self.values(table, "How many screenings did each channel handle?"), {"Phone": 3, "Desk": 2})
        self.blocked(table.drop(columns="EventID"), "How many screenings did each channel handle?")
        self.blocked(table.assign(CompanyKey=table.CompanyID), "How many distinct companies appear at each channel?")

    def test_no_guessing_a_key_a_label_or_a_population(self):
        table = events()
        question = "How many people registered in April 2026?"
        self.blocked(table.assign(UserID=table.CustomerID), question)
        self.blocked(table.assign(Action=table.EventType), question)
        self.blocked(table.drop(columns="CustomerID"), question)
        self.blocked(table.drop(columns="EventType"), question)
        missing = table.copy()
        missing.loc[0, "CustomerID"] = None
        self.blocked(missing, question)
        profile = profile_data(table)
        profile["roles"]["CustomerID"] = "category"
        self.blocked(table, question, profile=profile)
        for text in ("How many people registered in April 2026 excluding Phone?",
                     "How many customers subscribed (Signup) in May 2026?",
                     "How many people registered at each channel by EventType?",
                     "What percentage of active customers bought at least twice?",
                     "How many customers registered then stopped paying?"):
            with self.subTest(text=text):
                self.blocked(table, text)

    def test_unsupported_qualifiers_never_fall_back_to_a_total(self):
        table = records()
        amount = "How much revenue did Bay generate from Express in April 2026?"
        self.blocked(table.assign(Plan=table.Service), amount)
        self.blocked(table.assign(ExpressRevenue=table.Revenue), amount)
        self.blocked(table.assign(OtherDate=table.Date), amount)
        self.blocked(table.assign(JobID=table.ContractID), "How many words were in the largest job for each branch?")
        for text in ("How much gross revenue did Bay generate from Express in April 2026?",
                     "How much revenue did Bay generate from Express excluding refunds?",
                     "How much revenue did Bay generate from Express and forecast next month?",
                     "How many words were in the largest paid assignment for each branch?"):
            with self.subTest(text=text):
                self.blocked(table, text)

    def test_web_preview_keeps_the_selected_scope_and_verification(self):
        table = pd.concat([records(), records().assign(Date="2026-06-01")], ignore_index=True)
        observed = observe(table.to_csv(index=False).encode(),
                           "How much revenue did Bay generate from Express in April 2026?")
        self.assertEqual((observed["preflight"], observed["status"]), ("answer", "answer"))
        self.assertTrue(observed["notice"] and observed["rechecked"])
        self.assertEqual(observed["direct"]["used"], 2)
        self.assertIn("140", observed["headline"])
