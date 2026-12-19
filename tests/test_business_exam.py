"""Guard the independent references and the first observation without tuning the product."""

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path
from statistics import median, quantiles
from unittest.mock import patch

from evaluate_business_exam import LOCK, evaluate, frozen, score, summarize
from evaluation.business_exam_v1 import DOMAINS, SKILLS, fingerprint, tables
from vibedash.cross_domain_cases import cases as development_cases, tables as development_tables


class BusinessExamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs, cls.manifest = frozen()
        cls.cases = cls.manifest["cases"]
        cls.by_name = {c["name"]: c for c in cls.cases}

    def test_population_and_references_are_locked(self):
        self.assertEqual(LOCK, "75dab33381934f4787ea3f035ba743bbcdd01c5c989d33530130c45af53fe21d")
        self.assertEqual(fingerprint(self.manifest), LOCK)
        self.assertEqual(len(self.by_name), 60)
        self.assertEqual(Counter(c["expected"] for c in self.cases), {"answer": 48, "ask": 6, "stop": 6})
        for domain in DOMAINS:
            subset = [c for c in self.cases if c["domain"] == domain]
            self.assertEqual(Counter(c["skill"] for c in subset), Counter(SKILLS))
        old = {c.question.casefold() for c in development_cases(development_tables())}
        self.assertEqual(len({c["question"].casefold() for c in self.cases} - old), 60)

    def test_cross_check_one_reference_per_industry_without_sql(self):
        data = tables()
        retail = data["retail"]
        self.assertAlmostEqual(self.by_name["retail_07"]["values"][""],
                               sum(r["Amount"] for r in retail) / len({r["ReceiptID"] for r in retail}))
        unique = {r["TransferID"]: r["Amount"] for r in data["finance"] if r["Status"] == "Posted"}
        self.assertEqual(self.by_name["finance_07"]["values"][""], sum(unique.values()))
        self.assertLess(len(unique), sum(r["Status"] == "Posted" for r in data["finance"]))
        totals = [sum(r[k] for r in data["marketing"]) for k in ("Clicks", "Impressions")]
        self.assertEqual(self.by_name["marketing_07"]["parts"][""], totals)
        cycles = [r["CycleMinutes"] for r in data["manufacturing"]
                  if r["Plant"] == "Elm" and r["CycleMinutes"] is not None]
        self.assertAlmostEqual(self.by_name["manufacturing_05"]["values"][""],
                               quantiles(cycles, n=100, method="inclusive")[84])
        late = Counter(r["Carrier"] for r in data["logistics"]
                       if r["ArrivalDate"].startswith("2024-04") and r["TransitHours"] > r["PromisedHours"])
        self.assertEqual(self.by_name["logistics_08"]["values"], dict(late.most_common(2)))
        self.assertEqual(self.by_name["logistics_08"]["used"], sum(late.values()))
        seats = [r["Seats"] for r in data["saas"] if r["Region"] == "EMEA" and r["WeekDate"].startswith("2024-04")]
        self.assertEqual(self.by_name["saas_02"]["values"][""], median(seats))

    def test_correct_percentage_with_wrong_denominator_fails(self):
        case = self.by_name["retail_06"]
        row = dict(label="", value=100 * 11 / 120, numerator=11, denominator=120)
        result = dict(status="answer", preflight="answer", answered=True, headline="Returns — 9.17%.",
                      direct=dict(used=120, unit="percent", rows=[row]))
        self.assertEqual(score(case, result)[0], "correct")
        row.update(numerator=22, denominator=240)
        self.assertEqual(score(case, result)[0], "wrong")
        row.pop("numerator")
        self.assertEqual(score(case, result)[0], "unverified")

    def test_gate_is_separate_from_a_missed_or_unverified_answer(self):
        result = dict(status="ask", codes=["filter_date"], answered=False,
                      preflight="ask", preflight_codes=["filter_date"])
        self.assertEqual(score(self.by_name["logistics_09"], result)[0], "correct")
        self.assertEqual(score(self.by_name["finance_09"], result)[0], "safe")
        self.assertEqual(score(self.by_name["finance_01"], result)[0], "miss")
        result.update(status="answer", answered=True)
        self.assertEqual(score(self.by_name["finance_01"], result)[0], "unverified")
        self.assertEqual(score(self.by_name["logistics_09"], result)[0], "wrong")

    def test_crash_keeps_the_case_and_out_of_order_results_are_rejected(self):
        with patch("evaluate_business_exam.ask", side_effect=RuntimeError("fixture")), patch("builtins.print"):
            results = evaluate(self.inputs, self.cases[:2])
        self.assertEqual([r["outcome"] for r in results], ["error", "error"])
        with self.assertRaises(ValueError):
            summarize(results[::-1], self.cases[:2])

    def test_first_run_can_be_rescored_offline(self):
        path = Path(__file__).resolve().parents[1] / "evaluation" / "business_exam_v1_first.json"
        raw = path.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "eee070b10fa130fba74178722e9e66ad9942ae0000359fe8b27fbd7cf78e19b8")
        report = json.loads(raw)
        self.assertEqual(report["lock"], LOCK)
        self.assertEqual(report["summary"], summarize(report["results"], self.cases))
        for row, case in zip(report["results"], self.cases, strict=True):
            with self.subTest(name=case["name"]):
                self.assertEqual(score(case, row["observed"]), (row["outcome"], row["note"]))
