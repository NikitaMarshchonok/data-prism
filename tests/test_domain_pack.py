import copy
import json
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
from flask import Flask, render_template
from vibedash.i18n import install as install_i18n

from src.core.contract import Effect, Finding
from src.core.domain_pack import (
    PACK_DIR, PACKS, PackError, apply_domain, derivable, detect_domain, parse_pack, suggest_questions,
)
from vibedash.audit_report import build_audit_report_context
from vibedash.data_profile import profile_data
from vibedash.data_profile_cases import CASES
from vibedash.domain_pack_cases import PACK_CASES
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.spec import VizSpec
from vibedash.task_router import route_task
from vibedash.two_level_report import plain_problems, plain_view

ROOT = Path(__file__).resolve().parents[1]
COMMERCE_CASES = {"retail_store_weeks", "saas_daily_metrics", "ab_test_users", "russian_shop_sales", "promotion_question"}


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _read(case, seed=0):
    frame = case.build(np.random.default_rng(seed))
    profile = _quiet(profile_data, frame, prompt=case.prompt)
    return frame, profile, _quiet(apply_domain, frame, profile, case.prompt)


class PackFileTest(unittest.TestCase):
    def test_the_commerce_pack_is_valid(self):
        self.assertIn("commerce", PACKS)
        pack = PACKS["commerce"]
        self.assertEqual(pack.metric("conversion").numerator, "orders")
        self.assertEqual(pack.metric("churn").direction, "down")

    def test_broken_packs_are_refused(self):
        data = json.loads((PACK_DIR / "commerce.json").read_text(encoding="utf-8"))
        broken = {
            "kind": lambda d: d["metrics"][0].update(kind="euros"),
            "ratio part": lambda d: d["metrics"][3].update(numerator="nothing"),
            "need": lambda d: d["questions"][0].update(needs=["metric:nothing"]),
            "task": lambda d: d["questions"][0].update(task="guess"),
            "check": lambda d: d["checks"].append("vibes"),
            "field": lambda d: d["metrics"][0].update(colour="red"),
        }
        for name, change in broken.items():
            with self.subTest(problem=name):
                copy_ = copy.deepcopy(data)
                change(copy_)
                with self.assertRaises(PackError):
                    parse_pack(copy_)


class RecognitionTest(unittest.TestCase):
    def test_shop_and_subscription_tables_are_read_column_by_column(self):
        for case in PACK_CASES:
            with self.subTest(case=case.name):
                _, _, domain = _read(case)
                self.assertEqual(domain["pack"], "commerce")
                self.assertEqual({item["column"]: item["metric"] for item in domain["metrics"]}, case.metrics)

    def test_other_fields_are_left_alone(self):
        for case in CASES:
            with self.subTest(case=case.name):
                _, _, domain = _read(case)
                self.assertEqual(domain["pack"] == "commerce", case.name in COMMERCE_CASES)

    def test_names_that_only_contain_a_word_are_not_roles(self):
        frame = np.random.default_rng(0)
        import pandas as pd
        table = pd.DataFrame({"DeviceProtection": ["Yes", "No"] * 50, "InvoiceDate": ["2025-01-01"] * 100,
                              "revenue": frame.normal(100, 10, 100), "Unit Price Discount Pct": frame.random(100)})
        domain = detect_domain(table)
        self.assertEqual(domain["roles"], {})
        self.assertEqual([item["column"] for item in domain["metrics"]], ["revenue"])

    def test_a_missing_metric_that_two_columns_give(self):
        import pandas as pd
        table = pd.DataFrame({"InvoiceNo": range(100), "Quantity": [1, 2] * 50, "UnitPrice": [2.5, 3.0] * 50})
        self.assertEqual(derivable(detect_domain(table)),
                         ["There is no revenue column; it is 'Quantity' × 'UnitPrice' for each row."])


class CheckTest(unittest.TestCase):
    def test_planted_faults_are_found_and_clean_tables_pass(self):
        for case in PACK_CASES:
            _, _, domain = _read(case)
            status = {}
            for check in domain["checks"]:
                status.setdefault(check["id"], set()).add(check["status"])
            for check in case.flagged:
                with self.subTest(case=case.name, check=check):
                    self.assertTrue(status.get(check, set()) & {"warning", "failed"})
            for check in case.clean:
                with self.subTest(case=case.name, check=check):
                    self.assertEqual(status.get(check), {"passed"})

    def test_averaged_rate_is_compared_with_total_over_total(self):
        funnel = next(case for case in PACK_CASES if case.name == "funnel_daily")
        frame, _, domain = _read(funnel)
        check = next(item for item in domain["checks"] if item["id"] == "ratio_of_sums")
        total = frame["orders"].sum() / frame["sessions"].sum()
        self.assertIn(f"{total:.2%}", check["detail"])
        self.assertIn(f"{(frame['conversion_rate'] / 100).mean():.2%}", check["detail"])


class QuestionTest(unittest.TestCase):
    def test_every_suggested_question_is_routed_to_its_task(self):
        cases = list(PACK_CASES) + [case for case in CASES if case.name in COMMERCE_CASES]
        for case in cases:
            frame, profile, domain = _read(case)
            for language in ("en", "ru"):
                for question in suggest_questions(domain, profile, frame, language):
                    with self.subTest(case=case.name, question=question["text"]):
                        route = route_task(profile, question["text"], domain=domain)
                        wanted = {"forecast": {"forecast_series", "forecast_panel"}}.get(question["task"], {question["task"]})
                        self.assertIn(route["task"], wanted)
                        self.assertEqual(route["status"], "routed")

    def test_churn_question_finds_the_outcome_in_both_languages(self):
        for case in PACK_CASES:
            if case.expect.get("task") != "predict":
                continue
            _, profile, domain = _read(case)
            route = route_task(profile, case.prompt, domain=domain)
            self.assertEqual((route["task"], route["status"], route["target"]), ("predict", "routed", "churned"))
            # Without the pack only the English verb finds the column, by its stem (churn -> churned);
            # the Russian word for leaving is known only to the pack.
            expected = "churned" if "churn" in case.prompt.lower() else None
            self.assertEqual(route_task(profile, case.prompt)["target"], expected)

    def test_ahead_on_a_measure_is_not_a_forecast_horizon(self):
        shop = next(case for case in PACK_CASES if case.name == "ru_shop_days")
        _, profile, domain = _read(shop)
        for question in ("Is one магазин always ahead on выручка?", "Всегда ли один магазин впереди по выручка?"):
            self.assertEqual(route_task(profile, question, domain=domain)["task"], "group_gaps")
        self.assertEqual(route_task(profile, "Какой будет выручка на месяц вперёд?")["task"], "forecast_panel")


class LanguageTest(unittest.TestCase):
    def test_good_and_bad_directions(self):
        rise = Finding(engine="temporal", task="trends", status="answered", verdict="increase", evidence="moderate",
                       headline="churn rose", kind="level_shift", subject=("churn_rate",),
                       effect=Effect(0.2, "relative", "level after the shift against before"))
        worrying = plain_view(rise, "down")
        self.assertIn("That needs attention.", worrying["meaning"])
        self.assertIn("That is good for the business.", plain_view(rise, "up")["meaning"])
        self.assertEqual(plain_problems(rise, worrying), [])


class DashboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def run(case, prompt=None):
            frame = case.build(np.random.default_rng(0))
            with mock.patch("vibedash.generator_bridge.AnomalySegmentationEngine") as patterns:
                patterns.return_value.analyze.return_value = {"status": "insufficient_data"}
                return _quiet(generate_dashboard_data, frame, VizSpec(title="Shop"), prompt=case.prompt if prompt is None else prompt)
        cases = {case.name: case for case in PACK_CASES}
        cls.churn = run(cases["saas_subscriptions_ru"])
        cls.currency = run(cases["orders_mixed_currency"], "Why did revenue change in the latest period?")

    def test_churn_is_predicted_from_a_russian_question(self):
        self.assertEqual(self.churn["task_route"]["target"], "churned")
        self.assertEqual(self.churn["prediction"]["status"], "ok")
        self.assertEqual(self.churn["domain"]["language"], "ru")
        self.assertIn("Кто из клиентов уйдёт?", [item["text"] for item in self.churn["domain"]["suggestions"]])

    def test_a_failed_check_of_the_field_is_shown_in_plain_words(self):
        finding = next(item for item in self.currency["findings"]["findings"] if item["engine"] == "domain_checks")
        self.assertEqual(finding["verdict"], "failed")
        report = self.currency["two_level_report"]
        cards = report["data_checks"]
        self.assertEqual(cards[0]["plain"]["headline"], "Amounts in 3 currencies are added together.")
        self.assertTrue(cards[0]["verified"])
        # The answer stands on the summed amounts, so the problem is named above it and shown first.
        self.assertEqual(report["caution"], "Check the data first: Amounts in 3 currencies are added together.")
        self.assertEqual(report["appendix"][0]["ref"], cards[0]["ref"])

    def test_pages_show_the_reading(self):
        app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
        install_i18n(app)
        for endpoint in ["analysis_history", "decision_cases", "export", "audit_report", "index"]:
            app.add_url_rule("/" + endpoint, endpoint="vibedash." + endpoint, view_func=lambda: "")
        report = build_audit_report_context({"dashboard_data": self.currency, "prompt": ""})
        with app.test_request_context("/"):
            audit = render_template("vibedash_audit_report.html", report=report, report_css="")
            page = render_template("vibedash_evidence.html", dashboard_data=self.currency, viz_spec=VizSpec(title="S"),
                                   filename="s.csv", prompt="", session_id="s", export_mode=False)
        for html in (audit, page):
            self.assertIn("Read as E-commerce and SaaS data", html)
            self.assertIn("Check the data first: Amounts in 3 currencies are added together.", html)
            self.assertLess(html.index("Amounts in 3 currencies are added together.</h3>"),
                            html.index(self.currency["two_level_report"]["answer"][0]["plain"]["headline"] + "</h3>"))


if __name__ == "__main__":
    unittest.main()
