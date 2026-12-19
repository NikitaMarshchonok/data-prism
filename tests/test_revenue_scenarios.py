"""A hypothetical scenario is separate from the measured monthly change."""

import io
import json
import random
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src.revenue_scenarios import simulate
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.question_gate import check_upload
from vibedash.spec import VizSpec
from vibedash.two_level_report import report_in


QUESTION = "What if traffic increases by 15% and conversion reaches 10%?"


def sample():
    return pd.DataFrame({
        "Month": ["2025-01", "2025-02"] * 3,
        "Segment": ["Stores", "Stores", "Online", "Online", "Partners", "Partners"],
        "Revenue": [15000, 9000, 12000, 10000, 3000, 5000],
        "Orders": [1000, 750, 800, 800, 300, 500],
        "Visits": [10000, 8000, 9000, 10000, 3000, 4500],
        "UnitsSold": [1500, 1000, 1000, 1000, 300, 500],
    })


class ScenarioTests(unittest.TestCase):
    def test_latest_month_uses_pooled_counts_and_joint_change(self):
        frame = sample()
        answer = check_upload(frame, QUESTION)["direct_answer"]
        self.assertEqual(answer["current"], "2025-02")
        self.assertEqual(answer["scenario_bases"]["total"],
                         {"cents": 2400000, "orders": 2050, "visits": 22500, "units": 2500})
        result = answer["scenario"]
        self.assertEqual(result["cents"], 3029268)
        self.assertEqual(result["delta"], 629268)
        self.assertEqual(result["impacts"]["visits"]["delta"], 360000)
        self.assertEqual(result["impacts"]["conversion"]["delta"], 234146)
        stores = next(b for b in answer["scenario_bases"]["segments"] if b["label"] == "Stores")
        self.assertEqual(simulate(stores, answer["plan"])["cents"], 1104000)
        pd.testing.assert_frame_equal(frame, sample())
        json.dumps(answer, allow_nan=False)

    def test_absolute_relative_and_decrease(self):
        for question, cents in [
            ("Что будет с выручкой, если восстановить конверсию до 10%?", 2634146),
            ("What happens to revenue if conversion increases by 10%?", 2640000),
            ("Сколько мы заработаем при увеличении трафика на 15%?", 2760000),
            ("What if orders drop by 20%?", 1920000),
            ("What if average order value reaches 12.50?", 2562500),
            ("What if basket size increases by 5% and unit price drops by 10%?", 2268000),
            ("What if units sold increase by 5%?", 2520000),
            ("Что если средний чек вырастет на 12,5%?", 2700000),
            ("What if orders fall by 100%?", 0),
        ]:
            with self.subTest(question=question):
                answer = check_upload(sample(), question)["direct_answer"]
                self.assertEqual(answer["scenario"]["cents"], cents)

    def test_target_is_rounded_up_to_an_achievable_cent(self):
        for question in ("What average order value do we need to reach 50,000 in revenue?",
                         "Какой средний чек необходим для достижения выручки 50 000?"):
            result = check_upload(sample(), question)["direct_answer"]["scenario"]
            self.assertEqual(result["impacts"]["order_value"]["value"], 24.40)
            self.assertEqual(result["cents"], 5002000)
            self.assertLess(result["cents"] - 2050, 5000000)

    def test_partial_tail_is_skipped_and_incomplete_baseline_is_rejected(self):
        dates = pd.date_range("2025-01-01", "2025-02-15")
        frame = pd.DataFrame({"date": dates, "revenue": 150, "orders": 10})
        question = "What if orders increase by 10%?"
        answer = check_upload(frame, question)["direct_answer"]
        self.assertEqual((answer["current"], answer["scenario"]["cents"]), ("2025-01", 511500))
        self.assertEqual(check_upload(frame.drop(6), question)["codes"], ["revenue_coverage"])
        all_rows = check_upload(frame.drop(columns="date"), question)["direct_answer"]
        self.assertEqual((all_rows["current"], all_rows["used"]), ("", len(frame)))

    def test_unsupported_plans_cannot_return_an_unrelated_result(self):
        for question, code in [
            ("What if traffic increases by 15% and orders increase by 10%?", "scenario_overlap"),
            ("What if AOV increases by 10% and basket size increases by 15%?", "scenario_overlap"),
            ("What if conversion reaches 101%?", "scenario_range"),
            ("What if orders drop by 101%?", "scenario_range"),
            ("What if traffic increases by 15% in Europe?", "scenario_scope"),
            ("What if orders increase by 5% and orders drop by 2%?", "scenario_scope"),
            ("What if conversion increases by 10 percentage points?", "scenario_scope"),
            ("What if traffic rises?", "scenario_scope"),
        ]:
            with self.subTest(question=question):
                result = check_upload(sample(), question)
                self.assertEqual(result["codes"], [code])
                self.assertNotIn("direct_answer", result)

    def test_missing_or_ambiguous_counts_and_currency(self):
        frame = sample()
        self.assertEqual(check_upload(frame.assign(Currency=["USD", "EUR"] * 3), QUESTION)["codes"],
                         ["mixed_currency"])
        for bad in (frame.drop(columns="Orders"), frame.assign(Sessions=9000),
                    frame.assign(Visits=[500, 0, 9000, 9000, 9000, 9000]),
                    frame.assign(Orders=[1, 50000, 1, 1, 1, 1])):
            self.assertEqual(check_upload(bad, QUESTION)["codes"], ["scenario_missing"])

    def test_stored_report_keeps_assumptions_in_both_languages(self):
        data = generate_dashboard_data(sample(), VizSpec(title="Sales"), prompt=QUESTION)
        for language, amount in (("en", "30,292.68"), ("ru", "30 292,68")):
            report = report_in(data, language)
            self.assertIn(amount, report["headline"])
            card = report["answer"][0]
            self.assertTrue(card["verified"], card["problems"])
            self.assertIn("10%", card["plain"]["meaning"])
            self.assertEqual(report["scenario"]["plan"]["visits"], ["by", "15"])
            self.assertIsNone(report["revenue_change"])
        history = generate_dashboard_data(sample(), VizSpec(title="Sales"), prompt="Why did revenue drop by segment?")
        report = history["two_level_report"]
        self.assertEqual(report["scenario"]["plan"], {})
        self.assertEqual(report["revenue_change"]["total"]["delta"], "-6,000")

    def test_preview_handles_untrusted_labels_and_truncation(self):
        import web_app
        frame = pd.concat([sample().assign(Batch=i) for i in range(10)], ignore_index=True)
        frame.loc[frame.Segment.eq("Stores"), "Segment"] = "Store'><script>bad()</script>"
        csv = frame.to_csv(index=False).encode()

        def upload():
            return {"prompt": QUESTION, "datafile": (io.BytesIO(csv), "sales.csv")}

        with (TemporaryDirectory() as root, patch.dict(web_app.app.config, {"UPLOAD_FOLDER": root}),
              patch("vibedash.routes.save_session_data"), web_app.app.test_client() as client):
            ready = client.post("/vibedash/readiness", data=upload()).get_json()
            contract = json.dumps(dict(ready["semantic_contract"], confirmed=True))
            for limit in (100, 40):
                with patch.dict(web_app.app.config, {"MAX_ROWS_PREVIEW": limit}):
                    page = client.post("/vibedash/preview", data=dict(upload(), semantic_contract=contract))
                    self.assertEqual(page.status_code, 200)
                    self.assertEqual(b"data-scenario=" in page.data, limit == 100)
                    self.assertNotIn(b"<script>bad()</script>", page.data)

    @unittest.skipUnless(shutil.which("node"), "Node is required to check offline arithmetic")
    def test_browser_and_server_agree_to_the_cent(self):
        rng = random.Random(8)
        cases = []
        for _ in range(80):
            base = {"cents": rng.randint(1, 99999999), "orders": rng.randint(1, 10000),
                    "visits": 10001, "units": rng.randint(1, 100000)}
            for plan in ({"visits": ["by", "-12.25"], "conversion": ["to", "11.04"],
                          "basket_size": ["by", "5"], "unit_revenue": ["to", "15.33"]},
                         {"order_value": ["goal", "50000"]}, {"orders": ["by", "-50"]},
                         {"units": ["to", "10"], "unit_revenue": ["by", "25"]}):
                cases.append([base, plan])
        command = """const {simulate} = require('./static/vibedash_scenarios.js');
            const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
            console.log(JSON.stringify(cases.map(([base, plan]) => {
                const {cents, impacts} = simulate(base, plan);
                return [cents, ...Object.values(impacts).map(item => item.delta)];
            })));"""
        result = subprocess.run(["node", "-e", command], cwd=Path(__file__).resolve().parents[1],
                                input=json.dumps(cases), text=True, check=True, capture_output=True)
        expected = []
        for base, plan in cases:
            scenario = simulate(base, plan)
            expected.append([scenario["cents"], *[item["delta"] for item in scenario["impacts"].values()]])
        self.assertEqual(json.loads(result.stdout), expected)
