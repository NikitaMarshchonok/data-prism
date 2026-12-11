import io
import os
import random
import re
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from src.core.contract import Finding
from src.product_analytics import (
    FUNNEL,
    ProductAnalytics,
    funnel_report,
    visitor_token,
    wilson,
)
from src.product_experiments import EXPERIMENTS, Experiment, active_experiments, analyze, assign

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
EXPERIMENT = EXPERIMENTS["landing_demo_first"]


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.store = ProductAnalytics(Path(self.directory.name) / "analytics" / "product.sqlite3")

    def tearDown(self):
        self.directory.cleanup()

    def test_visitor_is_a_keyed_pseudonym(self):
        token = visitor_token("abc", "secret")
        self.assertEqual(token, visitor_token("abc", "secret"))
        self.assertNotEqual(token, visitor_token("abc", "other secret"))
        self.assertNotIn("abc", token)
        self.assertEqual(len(token), 32)
        with self.assertRaises(ValueError):
            visitor_token("abc", "")

    def test_one_row_per_visitor_step_and_day_from_closed_lists(self):
        self.assertTrue(self.store.record("v", "landing_viewed", now=NOW))
        self.assertFalse(self.store.record("v", "landing_viewed", now=NOW + timedelta(hours=2)))
        self.assertTrue(self.store.record("v", "landing_viewed", now=NOW + timedelta(days=1)))
        self.store.record("v", "analysis_started", label="my_secret_file.csv", now=NOW)
        with self.assertRaises(ValueError):
            self.store.record("v", "column_revenue_viewed", now=NOW)
        rows = self.store.events(now=NOW)
        self.assertEqual(len(rows), 3)
        self.assertIsNone([row for row in rows if row[1] == "analysis_started"][0][3])  # unknown label dropped

    def test_forget_retention_and_cap(self):
        self.store.record("old", "landing_viewed", now=NOW - timedelta(days=91))
        self.store.record("v", "landing_viewed", now=NOW)
        self.store.expose("v", "landing_demo_first", "demo_first", now=NOW)
        self.assertEqual([row[0] for row in self.store.events(now=NOW)], ["v"])  # 90-day retention
        self.assertEqual(self.store.forget("v"), 2)
        self.assertEqual(self.store.row_count(), 0)
        capped = ProductAnalytics(Path(self.directory.name) / "capped.sqlite3", max_rows=3)
        added = [capped.record(f"v{index}", "landing_viewed", now=NOW) for index in range(6)]
        self.assertEqual(added, [True, True, True, False, False, False])


def visit(rows, visitor, start, steps, *, label="upload", gap=timedelta(minutes=10)):
    moment = start
    for step in steps:
        rows.append((visitor, step, moment, label if step == "analysis_started" else None))
        moment += gap


class FunnelTest(unittest.TestCase):
    def test_wilson_interval(self):
        low, high = wilson(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.2775, places=3)
        low, high = wilson(50, 100)
        self.assertAlmostEqual(low, 0.4038, places=3)
        self.assertAlmostEqual(high, 0.5962, places=3)
        self.assertIsNone(wilson(0, 0))

    def test_counts_rates_order_and_maturity(self):
        rows = []
        start = NOW - timedelta(days=20)
        for index in range(40):
            visit(rows, f"landing-only-{index}", start, FUNNEL[:1])
        for index in range(30):
            visit(rows, f"started-{index}", start, FUNNEL[:2], label="demo" if index < 10 else "upload")
        for index in range(20):
            visit(rows, f"result-{index}", start, FUNNEL[:3], label="demo")
        for index in range(10):
            visit(rows, f"used-{index}", start, FUNNEL, label="upload")
        # A result before the analysis started and an analysis after the 7 days do not count.
        rows += [("wrong-order", "landing_viewed", start, None), ("wrong-order", "result_ready", start, None),
                 ("wrong-order", "analysis_started", start + timedelta(hours=1), "upload")]
        rows += [("late", "landing_viewed", start, None),
                 ("late", "analysis_started", start + timedelta(days=8), "upload")]
        # Too recent to have had 7 days: reported separately, not as a drop.
        visit(rows, "young", NOW - timedelta(days=2), FUNNEL[:1])
        # Came in by a shared link (no first screen): enters the funnel at its first step.
        visit(rows, "direct", start, FUNNEL[1:3])

        report = funnel_report(rows, now=NOW)
        steps = {item["step"]: item for item in report["steps"]}
        self.assertEqual(report["visitors"], 103)
        self.assertEqual(report["too_recent_to_count"], 1)
        self.assertEqual(steps["analysis_started"]["from_start"]["reached"], 30 + 20 + 10 + 1 + 1)
        self.assertEqual(steps["result_ready"]["from_start"]["reached"], 20 + 10 + 1)
        self.assertEqual(steps["result_used"]["from_start"]["reached"], 10)
        self.assertAlmostEqual(steps["result_used"]["from_previous"]["rate"], 10 / 31)
        self.assertAlmostEqual(steps["result_ready"]["median_hours_from_previous"], 10 / 60, places=2)
        self.assertEqual(report["biggest_drop"], "result_used")
        sources = report["by_first_analysis_source"]
        self.assertEqual(sources["demo"]["started"], 30)
        self.assertEqual(sources["demo"]["result_ready"]["reached"], 20)
        self.assertEqual(sources["upload"]["result_used"]["reached"], 10)
        self.assertEqual(report["contract"], "product-analytics-v1")

    def test_cohorts_count_only_mature_visitors(self):
        rows = []
        for index in range(10):
            first = NOW - timedelta(days=30)
            visit(rows, f"a{index}", first, FUNNEL[:3])
            if index < 4:
                rows.append((f"a{index}", "analysis_started", first + timedelta(days=3), "upload"))
        for index in range(5):
            visit(rows, f"b{index}", NOW - timedelta(days=3), FUNNEL[:3])
        cohorts = funnel_report(rows, now=NOW)["cohorts"]
        mature = [item for item in cohorts if item["activation"]["of"]]
        self.assertEqual(len(mature), 1)
        self.assertEqual(mature[0]["activation"]["reached"], 10)
        self.assertEqual(mature[0]["return_after_first_result"]["reached"], 4)
        recent = [item for item in cohorts if item["visitors"] == 5][0]
        self.assertEqual(recent["activation"]["of"], 0)

    def test_paid_funnel_in_order(self):
        rows = []
        for index in range(10):
            visit(rows, f"p{index}", NOW - timedelta(days=5), ("pricing_viewed",))
        for index in range(4):
            visit(rows, f"p{index}", NOW - timedelta(days=4), ("checkout_started",))
        visit(rows, "p0", NOW - timedelta(days=3), ("plan_started",))
        paid = funnel_report(rows, now=NOW)["paid"]
        self.assertEqual(paid["pricing_viewed"], 10)
        self.assertEqual(paid["checkout_started"]["reached"], 4)
        self.assertEqual(paid["plan_started"]["reached"], 1)


def simulate(lift, *, per_day=200, days=30, seed=0, guard_drop=0.0, skew=0.0, experiment=EXPERIMENT):
    rng = random.Random(seed)
    exposures, rows = [], []
    for day in range(days):
        for index in range(per_day):
            visitor = f"{seed}-{day}-{index}"
            arm = assign(experiment, visitor)
            if skew and arm == experiment.variants[1] and rng.random() < skew:
                continue  # a broken split: some treated visitors never get logged
            moment = NOW - timedelta(days=days + 8 - day, minutes=-index)
            exposures.append((visitor, arm, moment))
            treated = arm == experiment.variants[1]
            if rng.random() < 0.30 + (lift if treated else 0):
                rows.append((visitor, "result_ready", moment + timedelta(hours=1), None))
            if rng.random() < 0.40 - (guard_drop if treated else 0):
                rows.append((visitor, "data_checked", moment + timedelta(minutes=5), None))
            if rng.random() < 0.10:
                rows.append((visitor, "result_used", moment + timedelta(hours=2), None))
    return analyze(experiment, exposures, rows, now=NOW)


class ExperimentTest(unittest.TestCase):
    def test_assignment_is_stable_balanced_and_independent(self):
        visitors = [f"visitor-{index}" for index in range(20000)]
        arms = [assign(EXPERIMENT, visitor) for visitor in visitors]
        self.assertEqual(arms, [assign(EXPERIMENT, visitor) for visitor in visitors])
        share = arms.count("demo_first") / len(arms)
        self.assertAlmostEqual(share, 0.5, delta=0.015)
        other = Experiment(name="other", hypothesis="h", variants=("a", "b"), metric="result_ready",
                           baseline_rate=0.3, minimum_effect=0.05)
        same = sum((a == "demo_first") == (assign(other, v) == "b") for a, v in zip(arms, visitors)) / len(arms)
        self.assertAlmostEqual(same, 0.5, delta=0.015)

    def test_plan_and_registry(self):
        # Two proportions 30% -> 35%, alpha 0.05 two-sided, power 0.8: about 1,377 per variant.
        self.assertTrue(1370 <= EXPERIMENT.planned_per_variant() <= 1385)
        self.assertEqual(active_experiments("landing_demo_first, unknown"), ("landing_demo_first",))
        self.assertEqual(active_experiments(""), ())
        with self.assertRaises(ValueError):
            Experiment(name="x", hypothesis="h", variants=("a", "a"), metric="result_ready",
                       baseline_rate=0.3, minimum_effect=0.05)
        with self.assertRaises(ValueError):
            Experiment(name="x", hypothesis="h", variants=("a", "b"), metric="clicked_anything",
                       baseline_rate=0.3, minimum_effect=0.05)

    def finding(self, report):
        return Finding.from_dict(report["finding"])  # validated against the result contract again

    def test_verdicts(self):
        win = simulate(0.08)
        self.assertEqual(self.finding(win).verdict, "better")
        self.assertEqual(self.finding(win).evidence, "strong")
        self.assertEqual([guard["status"] for guard in win["guardrails"]], ["safe", "safe"])

        trade_off = simulate(0.08, guard_drop=0.08)
        self.assertEqual(self.finding(trade_off).verdict, "mixed")
        self.assertIn("data_checked", self.finding(trade_off).headline)

        broken = simulate(0.08, skew=0.2)
        self.assertTrue(broken["split"]["flagged"])
        self.assertEqual(self.finding(broken).verdict, "invalid_design")

        early = simulate(0.0, per_day=10, days=5)
        self.assertEqual(self.finding(early).verdict, "keep_collecting")
        self.assertEqual(self.finding(early).evidence, "weak")

        null = simulate(0.0, per_day=200, days=30, seed=3)
        self.assertEqual(self.finding(null).verdict, "no_reliable_difference")
        self.assertGreaterEqual(null["progress"], 1)

        nothing = analyze(EXPERIMENT, [("v", "demo_first", NOW - timedelta(days=1))], [], now=NOW)
        self.assertEqual(self.finding(nothing).status, "insufficient_data")

    def test_looking_every_day_keeps_false_wins_rare(self):
        # A/A tests read every day: the always-valid test must not turn peeking into false wins.
        wins = sum(self.finding(simulate(0.0, per_day=40, days=30, seed=100 + seed)).verdict in {"better", "worse", "mixed"}
                   for seed in range(40))
        self.assertLessEqual(wins, 5)


class WebTest(unittest.TestCase):
    KEY = "k" * 40
    PASSWORD = "a sufficiently long password"

    def setUp(self):
        import web_app

        self.web_app = web_app
        self.directory = TemporaryDirectory()
        root = Path(self.directory.name)
        for name in ("uploads", "reports", "baselines"):
            (root / name).mkdir()
        self.path = root / "analytics" / "product.sqlite3"
        self.config = mock.patch.dict(web_app.app.config, {
            "TESTING": True, "SESSION_COOKIE_SECURE": False, "DATA_PRISM_API_KEY": self.KEY,
            "DATA_PRISM_PRODUCT_ANALYTICS": {"enabled": True, "experiments": ()},
            "DATA_PRISM_PRODUCT_ANALYTICS_PATH": str(self.path),
            "VIBEDASH_ACCOUNT_STORE_PATH": str(root / "accounts" / "accounts.sqlite3"),
            "VIBEDASH_JOB_STORE_PATH": str(root / "jobs" / "analysis_jobs.sqlite3"),
            "UPLOAD_FOLDER": str(root / "uploads"), "REPORT_FOLDER": str(root / "reports"),
            "BASELINE_FOLDER": str(root / "baselines"),
        })
        self.config.start()
        self._reset_extensions()
        self.client = web_app.app.test_client()

    def _reset_extensions(self):
        for key in ("vibedash_billing_store", "vibedash_account_store", "data_prism_product_analytics"):
            old = self.web_app.app.extensions.pop(key, None)
            if hasattr(old, "close"):
                old.close()

    def tearDown(self):
        self._reset_extensions()
        self.config.stop()
        self.directory.cleanup()

    def events(self):
        return [event for _, event, _, _ in ProductAnalytics(self.path).events()]

    def token(self, path):
        html = self.client.get(path).get_data(as_text=True)
        return re.search(r'name="csrf_token" value="([0-9a-f]{64})"', html).group(1)

    def test_steps_are_counted_once_under_a_cookie(self):
        first = self.client.get("/vibedash/")
        self.assertEqual(first.status_code, 200)
        self.assertTrue(any(cookie.startswith("dp_visitor=") for cookie in first.headers.getlist("Set-Cookie")))
        self.client.get("/vibedash/")
        csv = "region,revenue\n" + "\n".join(f"{'north' if i % 2 else 'south'},{100 + i}" for i in range(60))
        checked = self.client.post("/vibedash/readiness", data={"datafile": (io.BytesIO(csv.encode()), "sales.csv")},
                                   content_type="multipart/form-data")
        self.assertEqual(checked.status_code, 200)
        self.client.post("/vibedash/readiness", data={"datafile": (io.BytesIO(b"x"), "notes.txt")},
                         content_type="multipart/form-data")
        self.client.get("/vibedash/pricing")
        self.assertEqual(sorted(self.events()), sorted(["landing_viewed", "data_checked", "upload_rejected",
                                                        "pricing_viewed"]))
        stored = Path(self.path).read_bytes()
        for secret in (b"sales.csv", b"revenue", b"north"):
            self.assertNotIn(secret, stored)

    def test_not_counted_when_asked_not_to(self):
        for headers in ({"Sec-GPC": "1"}, {"DNT": "1"}, {"User-Agent": "Googlebot/2.1"}, {"User-Agent": ""}):
            response = self.client.get("/vibedash/", headers=headers)
            self.assertFalse(any(cookie.startswith("dp_visitor=") for cookie in response.headers.getlist("Set-Cookie")))
        with mock.patch.dict(self.web_app.app.config, {"DATA_PRISM_PRODUCT_ANALYTICS": {"enabled": False}}):
            self.client.get("/vibedash/")
            page = self.client.get("/vibedash/privacy-policy").get_data(as_text=True)
            self.assertIn("This server does not record product analytics.", page)
            self.assertNotIn("dp_visitor", page)
        self.assertEqual(self.events(), [])

    def test_opt_out_deletes_and_stops(self):
        self.client.get("/vibedash/")
        page = self.client.get("/vibedash/privacy-policy").get_data(as_text=True)
        self.assertIn("Turn off product analytics", page)
        self.assertIn("dp_visitor", page)
        token = re.search(r'name="csrf_token" value="([0-9a-f]{64})"', page).group(1)
        self.assertEqual(self.client.post("/vibedash/analytics/opt-out", data={"csrf_token": "bad"}).status_code, 302)
        self.assertEqual(self.events(), ["landing_viewed"])  # the privacy page itself is not a step
        self.client.post("/vibedash/analytics/opt-out", data={"csrf_token": token})
        self.assertEqual(self.events(), [])
        self.client.get("/vibedash/")
        self.assertEqual(self.events(), [])
        self.assertIn("Turn it back on", self.client.get("/vibedash/privacy-policy").get_data(as_text=True))
        self.client.post("/vibedash/analytics/opt-in", data={"csrf_token": token})
        self.client.get("/vibedash/")
        self.assertEqual(self.events(), ["landing_viewed"])

    def test_rules_for_jobs_and_results(self):
        from flask import Response

        from vibedash.product_tracking import RULES

        app = self.web_app.app
        cases = [
            (("vibedash.create_analysis_job", "POST"), {"demo_dataset": "saas_growth"}, Response(status=202),
             [("analysis_started", "demo")]),
            (("vibedash.create_analysis_job", "POST"), {}, Response(status=202), [("analysis_started", "upload")]),
            (("vibedash.create_analysis_job", "POST"), {}, Response(status=402), [("limit_reached", None)]),
            (("vibedash.create_analysis_job", "POST"), {}, Response(status=400), []),
            (("vibedash.preview", "POST"), {"demo_dataset": "saas_growth"}, Response(status=200),
             [("analysis_started", "demo"), ("result_ready", None)]),
            (("vibedash.analysis_job_status", "GET"), {}, app.response_class('{"status": "failed"}',
                                                                              mimetype="application/json"),
             [("analysis_failed", None)]),
            (("vibedash.analysis_job_status", "GET"), {}, app.response_class('{"status": "running"}',
                                                                              mimetype="application/json"), []),
            (("vibedash.audit_report", "GET"), {}, Response(status=200), [("result_used", "report")]),
            (("vibedash.create_decision_case", "POST"), {}, Response(status=303), [("result_used", "decision")]),
            (("vibedash.create_decision_case", "POST"), {}, Response(status=409), []),
        ]
        for key, form, response, expected in cases:
            with app.test_request_context("/vibedash/x", method=key[1], data=form):
                self.assertEqual(RULES[key](response), expected, key)
        for endpoint, method in RULES:
            self.assertIn(endpoint, app.view_functions, endpoint)

    def test_report_needs_the_key(self):
        self.client.get("/vibedash/")
        with mock.patch.dict(self.web_app.app.config, {"DATA_PRISM_API_KEY": None}):
            self.assertEqual(self.client.get("/vibedash/product-report").status_code, 503)
        self.assertEqual(self.client.get("/vibedash/product-report",
                                         headers={"Authorization": "Bearer wrong"}).status_code, 401)
        report = self.client.get("/vibedash/product-report", headers={"Authorization": f"Bearer {self.KEY}"})
        self.assertEqual(report.status_code, 200)
        body = report.get_json()
        self.assertEqual(body["funnel"]["too_recent_to_count"], 1)
        self.assertEqual(body["experiments"], {})

    def test_landing_experiment_variants(self):
        with mock.patch.dict(self.web_app.app.config, {
                "DATA_PRISM_PRODUCT_ANALYTICS": {"enabled": True, "experiments": ("landing_demo_first",)}}):
            seen = set()
            for _ in range(16):
                client = self.web_app.app.test_client()
                html = client.get("/vibedash/").get_data(as_text=True)
                seen.add("hero-actions demo-first" in html)
            self.assertEqual(seen, {True, False})
            exposures = ProductAnalytics(self.path).exposures("landing_demo_first")
            self.assertEqual(len(exposures), 16)
            gpc = self.web_app.app.test_client().get("/vibedash/", headers={"Sec-GPC": "1"}).get_data(as_text=True)
            self.assertNotIn("hero-actions demo-first", gpc)
            self.assertEqual(len(ProductAnalytics(self.path).exposures("landing_demo_first")), 16)
            report = self.client.get("/vibedash/product-report", headers={"X-API-Key": self.KEY}).get_json()
            self.assertEqual(report["experiments"]["landing_demo_first"]["finding"]["verdict"], "not_answered")
        html = self.web_app.app.test_client().get("/vibedash/").get_data(as_text=True)
        self.assertNotIn("demo-first", html)  # not running: everyone sees the current page

    def test_paid_funnel_and_account_deletion(self):
        from tests.test_billing import SETTINGS, event
        from vibedash.billing import scope_from_reference

        with mock.patch.dict(self.web_app.app.config, {
                "DATA_PRISM_BILLING": SETTINGS,
                "DATA_PRISM_BILLING_STORE_PATH": str(Path(self.directory.name) / "billing" / "billing.sqlite3")}):
            self.client.get("/vibedash/")
            registered = self.client.post("/vibedash/register", data={
                "csrf_token": self.token("/vibedash/register"), "email": "owner@example.com",
                "password": self.PASSWORD})
            self.assertEqual(registered.status_code, 302)
            checkout = self.client.post("/vibedash/billing/checkout/pro",
                                        data={"csrf_token": self.token("/vibedash/pricing")})
            self.assertEqual(checkout.status_code, 303)
            reference = parse_qs(urlsplit(checkout.headers["Location"]).query)["checkout[custom][account]"][0]
            scope = scope_from_reference(reference, self.web_app.app.secret_key)
            store = self.web_app.app.extensions["vibedash_billing_store"]
            store.apply_webhook(event(scope=scope, reference=reference), SETTINGS, self.web_app.app.secret_key)
            self.client.get("/vibedash/account")
            self.client.get("/vibedash/account")
            events = self.events()
            for step in ("landing_viewed", "account_created", "pricing_viewed", "checkout_started", "plan_started"):
                self.assertIn(step, events)
            self.assertEqual(events.count("plan_started"), 1)
            store.apply_webhook(event("subscription_cancelled", status="cancelled", scope=scope, reference=reference,
                                      ends_at="2099-01-01T00:00:00Z", updated="2026-12-09T11:00:00Z"),
                                SETTINGS, self.web_app.app.secret_key)
            deleted = self.client.post("/vibedash/account/delete", data={
                "csrf_token": self.token("/vibedash/account"), "delete_confirmation": "DELETE",
                "current_password": self.PASSWORD})
            self.assertEqual(deleted.status_code, 302)
            self.assertEqual(self.events(), [])


class OperatorTest(unittest.TestCase):
    def test_report_from_state_directory_and_backup_contract(self):
        import contextlib

        import product_report
        from src import runtime_backup

        with TemporaryDirectory() as directory:
            store = ProductAnalytics(Path(directory) / "analytics" / "product.sqlite3")
            now = datetime.now(timezone.utc)
            for index in range(30):
                visit_at = now - timedelta(days=10)
                store.record(f"v{index}", "landing_viewed", now=visit_at)
                if index % 3 == 0:
                    store.record(f"v{index}", "analysis_started", label="demo", now=visit_at + timedelta(minutes=5))
                    store.record(f"v{index}", "result_ready", now=visit_at + timedelta(minutes=7))
            store.expose("v1", "landing_demo_first", "demo_first", now=now - timedelta(days=9))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(product_report.main(["--state-dir", directory]), 0)
            text = output.getvalue()
            self.assertIn("landing_viewed", text)
            self.assertIn("result_ready", text)
            self.assertIn("Experiment landing_demo_first", text)
            # The backup knows the analytics database and its tables.
            self.assertIn("analytics", runtime_backup.STATE_ROOTS)
            import sqlite3
            with sqlite3.connect(store.path) as connection:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertTrue(runtime_backup.DATABASES["analytics/product.sqlite3"].issubset(tables))


if __name__ == "__main__":
    unittest.main()
