"""Protect the original answer set while allowing individual misses to improve."""

import hashlib
import json
import unittest
from collections import Counter
from dataclasses import asdict

from evaluate_cross_domain import ask, score
from vibedash.cross_domain_cases import cases, csv_bytes, tables


class CrossDomainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = tables()
        cls.inputs = {name: csv_bytes(rows) for name, rows in data.items()}
        cls.questions = {case.name: case for case in cases(data)}

    def test_open_v1_is_frozen(self):
        self.assertEqual(Counter(case.domain for case in self.questions.values()),
                         {"support": 10, "logistics": 10, "factory": 10, "subscriptions": 10})
        self.assertEqual(Counter(case.expected for case in self.questions.values()),
                         {"answer": 32, "ask": 4, "stop": 4})
        records = json.dumps([asdict(c) for c in self.questions.values()], sort_keys=True, ensure_ascii=False)
        self.assertEqual(hashlib.sha256(records.encode()).hexdigest(),
                         "9f6f9634c70c20c1ca0793cd7d65340233bc7f3b98535e2a060d71f5fc298183")
        self.assertEqual({k: hashlib.sha256(raw).hexdigest() for k, raw in self.inputs.items()}, {
            "support": "76057b8a670d7e6033905ea2327070dd2e3cc3169ddee27b0787ccc7e810d07d",
            "logistics": "a3e76f7ebf6395f18f2c93879b6f332ca35f2a9cb68c65bfbe4be0a9a315ee73",
            "factory": "40250a7b4af1437638ff9542b4f87e5122e89d2a9e6f6201d6fad6696f1a9e46",
            "subscriptions": "eed278786c66abfc44369664bcccc911096addcf46643f7d4b22f803460ae20f",
        })

    def test_references_discriminate_between_plausible_answers(self):
        q = self.questions
        self.assertEqual(q["support_subset"].values, {"": 19})
        self.assertEqual(q["support_subset"].used, 56)
        self.assertEqual(q["support_median"].values, {"": 31})
        self.assertEqual(q["logistics_largest"].values, {"Port": 602})
        self.assertAlmostEqual(q["factory_rate"].values[""], 100 * 998 / 24675)
        self.assertEqual(q["factory_days"].values, {"": 57})
        self.assertEqual(q["factory_days"].used, 66)
        self.assertEqual(q["subscriptions_accounts"].values, {"": 60})
        self.assertEqual(q["subscriptions_accounts"].used, 155)

    def test_same_winner_with_an_average_instead_of_a_total_is_wrong(self):
        case = self.questions["logistics_largest"]
        result = dict(status="answer", answered=True, preflight="answer", headline="“Port” at 602.",
                      direct={"used": 177, "rows": [{"label": "Port", "value": 602}]})
        self.assertEqual(score(case, result)[0], "correct")
        for headline in ("“Port” at 10.20.", "“East” at 602.", "“Port” at 1,602.", "“Port” at -602."):
            self.assertEqual(score(case, dict(result, headline=headline))[0], "wrong")
        result["direct"]["rows"][0]["value"] = 602 / 59
        self.assertEqual(score(case, result)[0], "wrong")

    def test_scope_and_displayed_group_pairs_are_checked(self):
        case = self.questions["support_urgent"]
        rows = [dict(label=k, value=v) for k, v in case.values.items()]
        result = dict(status="answer", answered=True, preflight="answer", direct={"rows": rows, "used": 56},
                      headline="“Billing” (29.43), “Support” (9.54).")
        self.assertEqual(score(case, result)[0], "correct")
        swapped = "“Billing” (9.54), “Support” (29.43)."
        self.assertEqual(score(case, dict(result, headline=swapped))[0], "wrong")
        result["direct"]["used"] = 236
        self.assertEqual(score(case, result)[0], "wrong")

    def test_percentage_needs_the_correct_scale_and_denominator(self):
        case = self.questions["factory_rate"]
        direct = {"unit": "ratio", "rows": [{"label": "", "value": 998 / 24675}], "used": 118}
        result = dict(status="answer", preflight="answer", answered=True, direct=direct, headline="Defects — 4.04%.")
        self.assertEqual(score(case, result)[0], "correct")
        self.assertEqual(score(case, dict(result, headline="Defects — 4.04."))[0], "wrong")
        direct["unit"] = "percent"
        self.assertEqual(score(case, result)[0], "wrong")
        direct["rows"][0]["value"] = 100 * 998 / 24675
        self.assertEqual(score(case, result)[0], "correct")
        direct["used"] = 100
        self.assertEqual(score(case, result)[0], "wrong")

    def test_errors_and_generic_clarifications_do_not_earn_credit(self):
        case = self.questions["logistics_cost"]
        result = dict(status="ask", codes=["unknown_measure"], answered=False,
                      preflight="ask", preflight_codes=["unknown_measure"])
        self.assertEqual(score(case, result)[0], "correct")
        self.assertEqual(score(case, dict(result, codes=["unclear_task"]))[0], "safe")
        self.assertEqual(score(case, dict(result, answered=True))[0], "wrong")
        self.assertEqual(score(case, {"error": "HTTP 500"})[0], "error")
        self.assertEqual(score(self.questions["support_mean"], result)[0], "miss")

    def test_web_baseline(self):
        solved = {
            "support_urgent", "support_subset", "logistics_air", "factory_night",
            "subscriptions_march", "subscriptions_seats",
            "support_mean", "support_median", "support_fastest", "support_max",
            "logistics_median", "logistics_parcels", "logistics_depots", "logistics_largest",
            "factory_total", "factory_shift", "factory_lines", "factory_min",
            "subscriptions_total", "subscriptions_plan", "subscriptions_winner", "subscriptions_median",
        }
        for case in self.questions.values():
            with self.subTest(case=case.name):
                result = ask(self.inputs[case.domain], case.question)
                outcome, reason = score(case, result)
                allowed = {"correct"} if case.name in solved or case.reason else {"correct", "miss"}
                self.assertIn(outcome, allowed, (reason, result["headline"]))
