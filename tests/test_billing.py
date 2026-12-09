import hashlib
import hmac
import io
import json
import os
import re
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from vibedash.billing import (
    PLANS,
    BillingError,
    BillingSettings,
    BillingStore,
    account_reference,
    checkout_url,
    plan_of,
    scope_from_reference,
    verify_signature,
)

SECRET = "app-secret-for-tests"
SIGNING = "whsec-0123456789abcdef"
SCOPE = "a" * 32
NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
SETTINGS = BillingSettings(
    signing_secret=SIGNING,
    checkout_urls={"pro": "https://shop.lemonsqueezy.com/buy/pro-id", "team": "https://shop.lemonsqueezy.com/buy/t"},
    variants={"111": "pro", "222": "team"},
    portal_url="https://shop.lemonsqueezy.com/billing",
)


def event(name="subscription_created", status="active", variant=111, updated="2026-12-09T10:00:00Z",
          scope=SCOPE, ends_at=None, test_mode=False, reference=None):
    return json.dumps({
        "meta": {"event_name": name, "test_mode": test_mode,
                 "custom_data": {"account": reference or account_reference(scope, SECRET)}},
        "data": {"type": "subscriptions", "id": "9001", "attributes": {
            "status": status, "variant_id": variant, "customer_id": 77, "updated_at": updated,
            "renews_at": "2027-01-09T10:00:00Z", "ends_at": ends_at, "test_mode": test_mode}},
    }).encode()


def sign(body, secret=SIGNING):
    return hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


class SettingsTest(unittest.TestCase):
    def test_off_without_settings_and_strict_when_half_set(self):
        self.assertFalse(BillingSettings.from_environment({}).enabled)
        environment = {"DATA_PRISM_CHECKOUT_URL_PRO": "https://shop.lemonsqueezy.com/buy/x",
                       "DATA_PRISM_VARIANT_PRO": "111", "LEMONSQUEEZY_SIGNING_SECRET": SIGNING}
        settings = BillingSettings.from_environment(environment)
        self.assertTrue(settings.enabled)
        self.assertEqual(dict(settings.variants), {"111": "pro"})
        for broken in ({"LEMONSQUEEZY_SIGNING_SECRET": "short"},
                       {"DATA_PRISM_CHECKOUT_URL_PRO": "http://shop.lemonsqueezy.com/buy/x"},
                       {"DATA_PRISM_CHECKOUT_URL_PRO": "https://evil.example/buy/x"},
                       {"DATA_PRISM_VARIANT_PRO": "pro"}):
            with self.assertRaises(BillingError):
                BillingSettings.from_environment({**environment, **broken})


class ReferenceAndSignatureTest(unittest.TestCase):
    def test_reference_is_signed_by_this_server(self):
        reference = account_reference(SCOPE, SECRET)
        self.assertEqual(scope_from_reference(reference, SECRET), SCOPE)
        for forged in (f"{'b' * 32}.{reference.split('.')[1]}", reference + "0", SCOPE, None):
            with self.assertRaises(BillingError):
                scope_from_reference(forged, SECRET)
        with self.assertRaises(BillingError):
            scope_from_reference(reference, "another-secret")

    def test_checkout_link_carries_the_reference(self):
        url = checkout_url(SETTINGS, "pro", SCOPE, SECRET, "me@example.com")
        self.assertTrue(url.startswith("https://shop.lemonsqueezy.com/buy/pro-id?"))
        self.assertIn("checkout%5Bcustom%5D%5Baccount%5D=" + account_reference(SCOPE, SECRET), url)
        self.assertIn("checkout%5Bemail%5D=me%40example.com", url)
        with self.assertRaises(BillingError):
            checkout_url(SETTINGS, "free", SCOPE, SECRET)

    def test_signature(self):
        body = event()
        self.assertTrue(verify_signature(body, sign(body), SIGNING))
        self.assertTrue(verify_signature(body, sign(body).upper(), SIGNING))
        self.assertFalse(verify_signature(body + b" ", sign(body), SIGNING))
        self.assertFalse(verify_signature(body, sign(body, "other-secret-123456"), SIGNING))
        self.assertFalse(verify_signature(body, None, SIGNING))
        self.assertFalse(verify_signature(body, sign(body), ""))


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.store = BillingStore(Path(self.directory.name) / "billing" / "billing.sqlite3")

    def tearDown(self):
        self.directory.cleanup()

    def apply(self, body, now=NOW, settings=SETTINGS):
        return self.store.apply_webhook(body, settings, SECRET, now=now)

    def test_new_subscription_gives_the_plan(self):
        self.assertEqual(self.store.plan(SCOPE, NOW), "free")
        result = self.apply(event())
        self.assertEqual((result["applied"], result["plan"]), (True, "pro"))
        self.assertEqual(self.store.allowance(SCOPE, NOW)["limit"], PLANS["pro"].analyses_per_month)

    def test_the_same_webhook_twice_is_applied_once(self):
        self.assertTrue(self.apply(event())["applied"])
        again = self.apply(event())
        self.assertEqual((again["applied"], again["reason"]), (False, "already applied"))

    def test_an_older_update_never_overwrites_a_newer_one(self):
        self.apply(event("subscription_updated", variant=222, updated="2026-12-09T11:00:00Z"))
        late = self.apply(event("subscription_created", variant=111, updated="2026-12-09T10:00:00Z"))
        self.assertFalse(late["applied"])
        self.assertEqual(self.store.plan(SCOPE, NOW), "team")

    def test_cancelled_keeps_the_plan_until_the_period_ends(self):
        self.apply(event())
        ends = "2026-12-20T00:00:00Z"
        self.apply(event("subscription_cancelled", status="cancelled", ends_at=ends, updated="2026-12-09T11:00:00Z"))
        self.assertEqual(self.store.plan(SCOPE, NOW), "pro")
        self.assertEqual(self.store.plan(SCOPE, datetime(2026, 12, 21, tzinfo=timezone.utc)), "free")
        self.apply(event("subscription_expired", status="expired", updated="2026-12-20T00:00:01Z"))
        self.assertEqual(self.store.plan(SCOPE, NOW), "free")

    def test_statuses(self):
        for status, expected in (("on_trial", "pro"), ("active", "pro"), ("past_due", "pro"),
                                 ("unpaid", "free"), ("expired", "free"), ("paused", "free")):
            self.assertEqual(plan_of({"plan": "pro", "status": status}, NOW), expected, status)
        self.assertEqual(plan_of(None, NOW), "free")
        self.assertEqual(plan_of({"plan": "gold", "status": "active"}, NOW), "free")

    def test_refusals(self):
        with self.assertRaises(BillingError):  # someone else's or a forged account
            self.apply(event(reference=f"{SCOPE}.{'0' * 24}"))
        with self.assertRaises(BillingError):  # a product this server does not sell
            self.apply(event(variant=999))
        with self.assertRaises(BillingError):  # test purchases do not unlock plans in production
            self.apply(event(test_mode=True))
        allowed = BillingSettings(**{**SETTINGS.__dict__, "test_mode_allowed": True})
        self.assertTrue(self.apply(event(test_mode=True), settings=allowed)["applied"])
        with self.assertRaises(BillingError):
            self.apply(b"not json")
        self.assertFalse(self.apply(json.dumps({"meta": {"event_name": "order_created"},
                                                "data": {"attributes": {}}}).encode())["applied"])

    def test_monthly_usage(self):
        for _ in range(PLANS["free"].analyses_per_month):
            self.assertTrue(self.store.allowance(SCOPE, NOW)["allowed"])
            self.store.count_analysis(SCOPE, NOW)
        allowance = self.store.allowance(SCOPE, NOW)
        self.assertEqual((allowance["used"], allowance["left"], allowance["allowed"]), (5, 0, False))
        next_month = NOW + timedelta(days=30)
        self.assertTrue(self.store.allowance(SCOPE, next_month)["allowed"])
        self.assertTrue(self.store.allowance("b" * 32, NOW)["allowed"])
        self.store.forget(SCOPE)
        self.assertEqual(self.store.usage(SCOPE, NOW), 0)

    def test_schema_is_checked(self):
        import sqlite3

        path = Path(self.directory.name) / "billing" / "billing.sqlite3"
        with sqlite3.connect(path) as connection:
            connection.execute("PRAGMA user_version = 7")
        with self.assertRaises(RuntimeError):
            BillingStore(path)


class ApplicationTest(unittest.TestCase):
    """Through the application: pages, limits, the webhook and account deletion."""

    def setUp(self):
        import web_app

        self.web_app = web_app
        self.directory = TemporaryDirectory()
        state = Path(self.directory.name)
        (state / "uploads").mkdir()
        self.config = mock.patch.dict(web_app.app.config, {
            "DATA_PRISM_BILLING": SETTINGS,
            "DATA_PRISM_BILLING_STORE_PATH": str(state / "billing" / "billing.sqlite3"),
            "UPLOAD_FOLDER": str(state / "uploads"),
        })
        self.config.start()
        web_app.app.extensions.pop("vibedash_billing_store", None)
        self.client = web_app.app.test_client()

    def tearDown(self):
        self.config.stop()
        self.web_app.app.extensions.pop("vibedash_billing_store", None)
        self.directory.cleanup()

    def store(self):
        return self.web_app.app.extensions.get("vibedash_billing_store") or BillingStore(
            self.web_app.app.config["DATA_PRISM_BILLING_STORE_PATH"])

    def guest_scope(self):
        self.client.get("/vibedash/pricing")
        with self.client.session_transaction() as session:
            return session["vibedash_analysis_scope_id"]

    def test_pages_render(self):
        page = self.client.get("/vibedash/pricing")
        html = page.get_data(as_text=True)
        self.assertEqual(page.status_code, 200)
        for text in ("Free", "Pro", "Team", "$29 / month", "0 of 5"):
            self.assertIn(text, html)
        for path, heading in (("/vibedash/terms", "Terms of service"), ("/vibedash/privacy-policy", "Privacy policy")):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertIn(heading, response.get_data(as_text=True))
        self.assertIn("/vibedash/pricing", self.client.get("/vibedash/").get_data(as_text=True))

    def test_a_used_allowance_stops_new_analyses_but_not_the_demo(self):
        scope = self.guest_scope()
        store = self.store()
        for _ in range(PLANS["free"].analyses_per_month):
            store.count_analysis(scope)
        csv = b"day,revenue\n2025-01-01,10\n2025-01-02,12\n"
        jobs = self.client.post("/vibedash/jobs", content_type="multipart/form-data",
                                data={"prompt": "trend", "datafile": (io.BytesIO(csv), "x.csv")})
        self.assertEqual(jobs.status_code, 402)
        self.assertEqual(jobs.get_json()["pricing_url"], "/vibedash/pricing")
        preview = self.client.post("/vibedash/preview", content_type="multipart/form-data",
                                   data={"prompt": "trend", "datafile": (io.BytesIO(csv), "x.csv")})
        self.assertEqual((preview.status_code, preview.headers["Location"]), (302, "/vibedash/pricing"))
        self.client.get("/vibedash/")  # mints the form token of the comparison form
        with self.client.session_transaction() as session:
            token = session["vibedash_decision_csrf_token"]
        comparison = self.client.post("/vibedash/comparisons/jobs", content_type="multipart/form-data",
                                      data={"csrf_token": token})
        self.assertEqual(comparison.status_code, 402)
        demo = self.client.post("/vibedash/preview", data={"prompt": "demo", "demo_dataset": "saas_growth"})
        self.assertNotEqual(demo.headers.get("Location"), "/vibedash/pricing")

    def test_an_analysis_is_counted(self):
        scope = self.guest_scope()
        csv = b"day,revenue\n" + b"".join(f"2025-01-{d:02d},{10 + d}\n".encode() for d in range(1, 29))
        with mock.patch("vibedash.routes.save_session_data"):
            ready = self.client.post("/vibedash/readiness", content_type="multipart/form-data",
                                     data={"datafile": (io.BytesIO(csv), "x.csv")}).get_json()
            page = self.client.post("/vibedash/preview", content_type="multipart/form-data", data={
                "prompt": "How does revenue change over time?",
                "semantic_contract": json.dumps(dict(ready["semantic_contract"], confirmed=True)),
                "datafile": (io.BytesIO(csv), "x.csv")})
        self.assertEqual(page.status_code, 200)
        self.assertEqual(self.store().usage(scope), 1)

    def test_nothing_is_limited_without_billing(self):
        with mock.patch.dict(self.web_app.app.config, {"DATA_PRISM_BILLING": BillingSettings()}):
            self.web_app.app.extensions.pop("vibedash_billing_store", None)
            page = self.client.get("/vibedash/pricing").get_data(as_text=True)
            self.assertNotIn("analyses used this month", page)
            webhook = self.client.post("/vibedash/billing/webhook", data=event())
            self.assertEqual(webhook.status_code, 404)
            self.assertIsNone(self.web_app.app.extensions.get("vibedash_billing_store"))

    def test_webhook(self):
        secret = self.web_app.app.secret_key
        body = event(reference=account_reference(SCOPE, secret))
        post = lambda data, signature=None: self.client.post(  # noqa: E731
            "/vibedash/billing/webhook", data=data, content_type="application/json",
            headers={"X-Signature": signature} if signature else {})
        self.assertEqual(post(body).status_code, 401)
        self.assertEqual(post(body, sign(body, "another-signing-secret")).status_code, 401)
        first, second = post(body, sign(body)), post(body, sign(body))
        self.assertEqual((first.status_code, first.get_json()["applied"]), (200, True))
        self.assertEqual((second.status_code, second.get_json()["applied"]), (200, False))
        forged = event(reference=f"{SCOPE}.{'1' * 24}")
        self.assertEqual(post(forged, sign(forged)).status_code, 400)
        self.assertEqual(self.store().plan(SCOPE), "pro")

    def test_checkout_needs_an_account(self):
        response = self.client.post("/vibedash/billing/checkout/pro", data={})
        self.assertEqual((response.status_code, response.headers["Location"]), (302, "/vibedash/register"))

    def test_free_reports_carry_a_note_and_paid_ones_do_not(self):
        with mock.patch.dict(os.environ, {"DATA_PRISM_STATE_DIR": self.directory.name}):
            demo = self.client.post("/vibedash/preview",
                                    data={"demo_dataset": "saas_growth", "prompt": "Show SaaS performance."})
            self.assertEqual(demo.status_code, 200)
            session_id, = [path.stem for path in (Path(self.directory.name) / "sessions" / "vibedash").glob("*.json")]
            free = self.client.get(f"/vibedash/report/{session_id}.pdf?format=html").get_data(as_text=True)
            with self.client.session_transaction() as session:
                scope = session["vibedash_analysis_scope_id"]
            body = event(scope=scope, reference=account_reference(scope, self.web_app.app.secret_key))
            self.store().apply_webhook(body, SETTINGS, self.web_app.app.secret_key)
            paid = self.client.get(f"/vibedash/report/{session_id}.pdf?format=html").get_data(as_text=True)
        self.assertIn("Prepared with Data Prism Free", free)
        self.assertNotIn("Prepared with Data Prism Free", paid)
        self.assertEqual(self.store().usage(scope), 0)  # the demo is never counted


class AccountTest(unittest.TestCase):
    """A plan belongs to an account: checkout, the account page and deletion."""

    PASSWORD = "a sufficiently long password"

    def setUp(self):
        import web_app

        self.web_app = web_app
        self.directory = TemporaryDirectory()
        root = Path(self.directory.name)
        for name in ("uploads", "reports", "baselines"):
            (root / name).mkdir()
        self.config = mock.patch.dict(web_app.app.config, {
            "TESTING": True, "SESSION_COOKIE_SECURE": False,
            "DATA_PRISM_BILLING": SETTINGS,
            "DATA_PRISM_BILLING_STORE_PATH": str(root / "billing" / "billing.sqlite3"),
            "VIBEDASH_ACCOUNT_STORE_PATH": str(root / "accounts" / "accounts.sqlite3"),
            "VIBEDASH_JOB_STORE_PATH": str(root / "jobs" / "analysis_jobs.sqlite3"),
            "UPLOAD_FOLDER": str(root / "uploads"), "REPORT_FOLDER": str(root / "reports"),
            "BASELINE_FOLDER": str(root / "baselines"),
        })
        self.config.start()
        for key in ("vibedash_billing_store", "vibedash_account_store"):
            old = web_app.app.extensions.pop(key, None)
            if hasattr(old, "close"):
                old.close()
        self.client = web_app.app.test_client()

    def tearDown(self):
        for key in ("vibedash_billing_store", "vibedash_account_store"):
            old = self.web_app.app.extensions.pop(key, None)
            if hasattr(old, "close"):
                old.close()
        self.config.stop()
        self.directory.cleanup()

    def token(self, path):
        html = self.client.get(path).get_data(as_text=True)
        return re.search(r'name="csrf_token" value="([0-9a-f]{64})"', html).group(1)

    def test_buy_show_and_delete(self):
        registered = self.client.post("/vibedash/register", data={
            "csrf_token": self.token("/vibedash/register"), "email": "owner@example.com", "password": self.PASSWORD})
        self.assertEqual(registered.status_code, 302)
        refused = self.client.post("/vibedash/billing/checkout/pro", data={"csrf_token": "bad"})
        self.assertEqual(refused.headers["Location"], "/vibedash/pricing")
        checkout = self.client.post("/vibedash/billing/checkout/pro",
                                    data={"csrf_token": self.token("/vibedash/pricing")})
        self.assertEqual(checkout.status_code, 303)
        target = urlsplit(checkout.headers["Location"])
        self.assertEqual(target.netloc, "shop.lemonsqueezy.com")
        query = parse_qs(target.query)
        self.assertEqual(query["checkout[email]"], ["owner@example.com"])
        reference = query["checkout[custom][account]"][0]
        scope = scope_from_reference(reference, self.web_app.app.secret_key)

        store = self.web_app.app.extensions["vibedash_billing_store"]
        store.apply_webhook(event(scope=scope, reference=reference), SETTINGS, self.web_app.app.secret_key)
        page = self.client.get("/vibedash/account").get_data(as_text=True)
        self.assertIn("Pro: 0 of 100 analyses used this month", page)
        self.assertIn(SETTINGS.portal_url, page)

        def delete():
            return self.client.post("/vibedash/account/delete", data={
                "csrf_token": self.token("/vibedash/account"), "delete_confirmation": "DELETE",
                "current_password": self.PASSWORD})

        blocked = delete()
        self.assertEqual(blocked.status_code, 409)
        self.assertIn("Cancel the paid subscription first", blocked.get_data(as_text=True))
        store.apply_webhook(event("subscription_cancelled", status="cancelled", scope=scope, reference=reference,
                                  ends_at="2099-01-01T00:00:00Z", updated="2026-12-09T11:00:00Z"),
                            SETTINGS, self.web_app.app.secret_key)
        deleted = delete()
        self.assertEqual((deleted.status_code, deleted.headers["Location"]), (302, "/vibedash/"))
        self.assertIsNone(store.subscription(scope))


class BackupTest(unittest.TestCase):
    def test_billing_state_is_backed_up(self):
        from src import runtime_backup

        self.assertIn("billing", runtime_backup.STATE_ROOTS)
        self.assertEqual(runtime_backup.DATABASES["billing/billing.sqlite3"], {"subscriptions", "webhook_events", "usage"})


if __name__ == "__main__":
    unittest.main()
