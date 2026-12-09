"""Plans, monthly limits and subscriptions paid through Lemon Squeezy.

Lemon Squeezy is the *merchant of record*: it takes the card, charges VAT
or sales tax in the buyer's country, sends the invoice and handles refunds,
so the product never sees a card number and its owner does not register
for tax in every country. Data Prism only learns, through a signed webhook,
which plan an account has.

How the pieces fit:

1. The pricing page sends a signed-in person to the hosted checkout with a
   signed reference to their account (``checkout[custom][account]``).
2. Lemon Squeezy calls ``/vibedash/billing/webhook`` with the
   subscription. The body is signed with HMAC-SHA256 and the shared signing
   secret; an unsigned or wrongly signed call is refused.
3. The subscription is stored by account. Webhooks can arrive twice or out
   of order, so the same body is applied once and an older update never
   overwrites a newer one (``updated_at``).
4. Each completed analysis is counted per account and calendar month (UTC);
   a new analysis is refused once the plan's monthly allowance is used.

Without billing settings (development, on-prem, the free demo) nothing is
limited and nothing is shown: ``BillingSettings.enabled`` is false.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple
from urllib.parse import urlencode, urlsplit

BILLING_CONTRACT = "billing-v1"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Plan:
    id: str
    title: str
    price: str  # shown only; the amount charged is set in Lemon Squeezy
    analyses_per_month: int
    branded_reports: bool  # reports carry "Prepared with Data Prism Free"
    summary: Tuple[str, ...]


PLANS: Dict[str, Plan] = {
    "free": Plan("free", "Free", "$0", 5, True,
                 ("5 analyses a month", "Every engine and check", "PDF report with a Data Prism note")),
    "pro": Plan("pro", "Pro", "$29 / month", 100, False,
                ("100 analyses a month", "Clean PDF reports for your clients", "Saved forecast models")),
    "team": Plan("team", "Team", "$79 / month", 500, False,
                 ("500 analyses a month", "Clean PDF reports for your clients", "Priority answers by e-mail")),
}
PAID = ("pro", "team")

# Lemon Squeezy subscription statuses. "cancelled" keeps the plan until the paid period ends;
# "past_due" keeps it while the card is retried. "unpaid", "expired" and "paused" do not.
_ACTIVE = {"on_trial", "active", "past_due"}
SUBSCRIPTION_EVENTS = {
    "subscription_created", "subscription_updated", "subscription_cancelled", "subscription_resumed",
    "subscription_expired", "subscription_paused", "subscription_unpaused", "subscription_payment_success",
    "subscription_payment_failed", "subscription_payment_recovered",
}


class BillingError(ValueError):
    """A webhook or checkout request that must be refused."""


# ------------------------------------------------------------------ settings

@dataclass(frozen=True)
class BillingSettings:
    signing_secret: str = ""
    checkout_urls: Mapping[str, str] = field(default_factory=dict)  # plan -> hosted checkout URL
    variants: Mapping[str, str] = field(default_factory=dict)  # Lemon Squeezy variant id -> plan
    portal_url: str = ""
    test_mode_allowed: bool = False

    @property
    def enabled(self) -> bool:
        return bool(self.signing_secret and self.checkout_urls and self.variants)

    @classmethod
    def from_environment(cls, environ: Optional[Mapping[str, str]] = None) -> "BillingSettings":
        environ = os.environ if environ is None else environ
        checkout_urls, variants = {}, {}
        for plan in PAID:
            url = (environ.get(f"DATA_PRISM_CHECKOUT_URL_{plan.upper()}") or "").strip()
            variant = (environ.get(f"DATA_PRISM_VARIANT_{plan.upper()}") or "").strip()
            if url or variant:
                parts = urlsplit(url)
                if parts.scheme != "https" or not parts.netloc.endswith(".lemonsqueezy.com"):
                    raise BillingError(f"DATA_PRISM_CHECKOUT_URL_{plan.upper()} must be an https "
                                       "lemonsqueezy.com checkout link.")
                if not variant.isdigit():
                    raise BillingError(f"DATA_PRISM_VARIANT_{plan.upper()} must be the numeric variant id.")
                checkout_urls[plan], variants[variant] = url, plan
        secret = (environ.get("LEMONSQUEEZY_SIGNING_SECRET") or "").strip()
        if checkout_urls and len(secret) < 16:
            raise BillingError("LEMONSQUEEZY_SIGNING_SECRET must be set (at least 16 characters) with checkout links.")
        portal = (environ.get("DATA_PRISM_BILLING_PORTAL_URL") or "").strip()
        return cls(signing_secret=secret, checkout_urls=checkout_urls, variants=variants, portal_url=portal,
                   test_mode_allowed=(environ.get("DATA_PRISM_BILLING_TEST_MODE") or "").lower() in {"1", "true", "on"})


# ------------------------------------------------------- account references

def account_reference(scope: str, secret: str) -> str:
    """``scope.signature``: the webhook trusts only references this server signed."""
    signature = hmac.new(secret.encode(), f"billing-account\x00{scope}".encode(), hashlib.sha256).hexdigest()[:24]
    return f"{scope}.{signature}"


def scope_from_reference(reference: Any, secret: str) -> str:
    if not isinstance(reference, str) or reference.count(".") != 1:
        raise BillingError("The subscription carries no account reference.")
    scope = reference.split(".")[0]
    if not hmac.compare_digest(account_reference(scope, secret), reference):
        raise BillingError("The account reference is not signed by this server.")
    return scope


def checkout_url(settings: BillingSettings, plan: str, scope: str, secret: str, email: str = "") -> str:
    if plan not in settings.checkout_urls:
        raise BillingError("This plan cannot be bought here.")
    query = {"checkout[custom][account]": account_reference(scope, secret)}
    if email:
        query["checkout[email]"] = email
    base = settings.checkout_urls[plan]
    return base + ("&" if "?" in base else "?") + urlencode(query)


def verify_signature(body: bytes, signature: Optional[str], secret: str) -> bool:
    """Lemon Squeezy signs the raw body: hex HMAC-SHA256 in ``X-Signature``; compared in constant time."""
    if not signature or not secret:
        return False
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature.strip().lower())


# ---------------------------------------------------------------- the store

def plan_of(subscription: Optional[Mapping[str, Any]], now: Optional[datetime] = None) -> str:
    """The plan a stored subscription gives today."""
    if not subscription or subscription.get("plan") not in PAID:
        return "free"
    status = subscription.get("status")
    if status in _ACTIVE:
        return subscription["plan"]
    if status == "cancelled":  # paid until the end of the period
        ends = _time(subscription.get("ends_at"))
        if ends is not None and ends > (now or datetime.now(timezone.utc)):
            return subscription["plan"]
    return "free"


def _time(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def month_key(now: Optional[datetime] = None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m")


class BillingStore:
    """Subscriptions, applied webhooks and monthly usage, in one SQLite file of the state directory."""

    def __init__(self, path: os.PathLike):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                connection.executescript("""
                    CREATE TABLE IF NOT EXISTS subscriptions (
                        scope TEXT PRIMARY KEY, plan TEXT NOT NULL, status TEXT NOT NULL,
                        subscription_id TEXT, customer_id TEXT, renews_at TEXT, ends_at TEXT,
                        updated_at TEXT NOT NULL, test_mode INTEGER NOT NULL DEFAULT 0);
                    CREATE TABLE IF NOT EXISTS webhook_events (
                        body_sha256 TEXT PRIMARY KEY, event TEXT NOT NULL, received_at TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS usage (
                        scope TEXT NOT NULL, month TEXT NOT NULL, analyses INTEGER NOT NULL,
                        PRIMARY KEY (scope, month));
                    PRAGMA user_version = 1;
                """)
            elif version != SCHEMA_VERSION:
                raise RuntimeError(f"Billing store schema {version} is unsupported; expected {SCHEMA_VERSION}.")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=30, isolation_level=None)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode = WAL")
            yield connection

    def subscription(self, scope: str) -> Optional[Dict[str, Any]]:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM subscriptions WHERE scope = ?", (scope,)).fetchone()
        return dict(row) if row else None

    def plan(self, scope: str, now: Optional[datetime] = None) -> str:
        return plan_of(self.subscription(scope), now)

    def usage(self, scope: str, now: Optional[datetime] = None) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT analyses FROM usage WHERE scope = ? AND month = ?",
                                     (scope, month_key(now))).fetchone()
        return int(row[0]) if row else 0

    def count_analysis(self, scope: str, now: Optional[datetime] = None) -> int:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO usage (scope, month, analyses) VALUES (?, ?, 1) "
                "ON CONFLICT (scope, month) DO UPDATE SET analyses = analyses + 1", (scope, month_key(now)))
            return int(connection.execute("SELECT analyses FROM usage WHERE scope = ? AND month = ?",
                                          (scope, month_key(now))).fetchone()[0])

    def allowance(self, scope: str, now: Optional[datetime] = None) -> Dict[str, Any]:
        plan = PLANS[self.plan(scope, now)]
        used = self.usage(scope, now)
        return {"plan": plan.id, "title": plan.title, "used": used, "limit": plan.analyses_per_month,
                "left": max(0, plan.analyses_per_month - used), "allowed": used < plan.analyses_per_month,
                "branded_reports": plan.branded_reports}

    def forget(self, scope: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM subscriptions WHERE scope = ?", (scope,))
            connection.execute("DELETE FROM usage WHERE scope = ?", (scope,))

    def apply_webhook(self, body: bytes, settings: BillingSettings, secret: str,
                      now: Optional[datetime] = None) -> Dict[str, Any]:
        """Apply one verified webhook body. Returns what happened; raises ``BillingError`` to refuse it."""
        try:
            payload = json.loads(body)
            meta, data = payload["meta"], payload["data"]
            event, attributes = meta["event_name"], data["attributes"]
        except (ValueError, KeyError, TypeError) as error:
            raise BillingError("The webhook body is not a Lemon Squeezy event.") from error
        if event not in SUBSCRIPTION_EVENTS:
            return {"applied": False, "reason": f"{event} is not about a subscription"}
        if data.get("type") == "subscription-invoices":
            # payment events carry an invoice; its subscription arrives in subscription_updated
            return {"applied": False, "reason": "payment events are followed by subscription_updated"}
        test_mode = bool(meta.get("test_mode") or attributes.get("test_mode"))
        if test_mode and not settings.test_mode_allowed:
            raise BillingError("Test-mode events are not accepted on this server.")
        scope = scope_from_reference((meta.get("custom_data") or {}).get("account"), secret)
        plan = settings.variants.get(str(attributes.get("variant_id")))
        if plan is None:
            raise BillingError("The subscription is for a product this server does not sell.")
        updated_at = str(attributes.get("updated_at") or "")
        digest = hashlib.sha256(body).hexdigest()
        received = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if connection.execute("SELECT 1 FROM webhook_events WHERE body_sha256 = ?", (digest,)).fetchone():
                    connection.execute("ROLLBACK")
                    return {"applied": False, "reason": "already applied", "scope": scope}
                connection.execute("INSERT INTO webhook_events VALUES (?, ?, ?)", (digest, event, received))
                current = connection.execute("SELECT updated_at FROM subscriptions WHERE scope = ?",
                                             (scope,)).fetchone()
                newer = current is None or (_time(updated_at) or datetime.min.replace(tzinfo=timezone.utc)) >= (
                    _time(current[0]) or datetime.min.replace(tzinfo=timezone.utc))
                if newer:
                    connection.execute(
                        "INSERT INTO subscriptions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (scope) DO UPDATE "
                        "SET plan = excluded.plan, status = excluded.status, subscription_id = excluded.subscription_id,"
                        " customer_id = excluded.customer_id, renews_at = excluded.renews_at, ends_at = excluded.ends_at,"
                        " updated_at = excluded.updated_at, test_mode = excluded.test_mode",
                        (scope, plan, str(attributes.get("status") or ""), str(data.get("id") or ""),
                         str(attributes.get("customer_id") or ""), attributes.get("renews_at"),
                         attributes.get("ends_at"), updated_at or received, int(test_mode)))
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        stored = self.subscription(scope)
        return {"applied": newer, "reason": "" if newer else "a newer update is already stored", "scope": scope,
                "event": event, "plan": plan_of(stored, now), "status": stored["status"] if stored else None}
