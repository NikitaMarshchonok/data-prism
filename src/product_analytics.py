"""How people move through the product: the funnel, activation and return, without their data.

A product that does data science for others should measure itself the same way.  This module keeps
the smallest record that answers "where do people stop?":

* **What is stored.** One row per pseudonymous visitor, step and day: the step's name from a closed
  list (``EVENTS``), the time, and a label from a closed list (``demo``/``upload``, a task name, a
  plan).  Never file names, column names, questions, values, IP addresses or e-mails.  The visitor
  is an HMAC of a random id kept in the browser's session, with a key derived for this purpose
  only: the token cannot be joined with accounts, the audit log or the pilot measurement, and it
  survives signing up, so the funnel does not break at registration.
* **How long.** Rows older than ``RETENTION_DAYS`` are removed; a cap of ``MAX_ROWS`` stops
  recording (never the product) when the table is full.  A visitor can be forgotten at once.
* **What it answers.** ``funnel_report``: of the visitors who started in a window, how many reached
  each step within ``WITHIN_DAYS`` (each step only after the previous one), with Wilson 95%
  intervals, the median time between steps and the step that loses the most people; weekly cohorts
  with activation (a result within 7 days) and return (another analysis on a later day within 14
  days of the first result); the paid funnel (pricing, checkout, paid plan).  Only cohorts old
  enough to have had the full time to convert are counted, so recent visitors do not drag the rates
  down.

Experiments on the product (``src.product_experiments``) read the same store.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import sqlite3
import statistics
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

CONTRACT = "product-analytics-v1"
RETENTION_DAYS = 90
MAX_ROWS = 2_000_000
WITHIN_DAYS = 7
RETURN_DAYS = 14
MIN_RATE_N = 20  # fewer visitors than this: the rate is shown but not ranked as the biggest drop

#: Steps of the main funnel, in order.
FUNNEL = ("landing_viewed", "analysis_started", "result_ready", "result_used")
#: Steps of the paid funnel, in order.
PAID_FUNNEL = ("pricing_viewed", "checkout_started", "plan_started")
#: Every event that may be stored, with what it means.
EVENTS = {
    "landing_viewed": "opened the first screen (the funnel's entry; a visitor who came in elsewhere enters there)",
    "data_checked": "uploaded a table that passed the data check",
    "upload_rejected": "uploaded a table that could not be read or failed the data check",
    "analysis_started": "started an analysis (demo or own data)",
    "result_ready": "got a dashboard with a result",
    "analysis_failed": "an analysis failed",
    "result_used": "downloaded the report, exported the result or recorded a decision",
    "limit_reached": "hit the monthly limit of the plan",
    "account_created": "created an account",
    "pricing_viewed": "opened the pricing page",
    "checkout_started": "went to the payment page",
    "plan_started": "a paid plan became active",
}
#: Labels that may accompany an event.
LABELS = frozenset({
    "demo", "upload", "pro", "team", "report", "export", "decision",
    "describe", "data_readiness", "associations", "trends", "change_drivers", "group_gaps", "change_effect",
    "experiment", "anomalies", "forecast_series", "forecast_panel", "predict",
})

_LOCK = threading.Lock()
_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    visitor TEXT NOT NULL, event TEXT NOT NULL, day TEXT NOT NULL, at TEXT NOT NULL, label TEXT,
    PRIMARY KEY (visitor, event, day)
);
CREATE INDEX IF NOT EXISTS events_by_time ON events (at);
CREATE TABLE IF NOT EXISTS exposures (
    visitor TEXT NOT NULL, experiment TEXT NOT NULL, variant TEXT NOT NULL, at TEXT NOT NULL,
    PRIMARY KEY (visitor, experiment)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def visitor_token(visitor_id: str, secret: Any) -> str:
    """A pseudonym of the browser's analytics id, used only by product analytics."""
    key = hmac.new(_bytes(secret), b"data-prism product analytics v1", hashlib.sha256).digest()
    return hmac.new(key, str(visitor_id).encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def _bytes(secret: Any) -> bytes:
    if isinstance(secret, bytes):
        return secret
    if not secret:
        raise ValueError("a secret key is required")
    return str(secret).encode("utf-8")


def _now(now: Optional[datetime] = None) -> datetime:
    value = now or datetime.now(timezone.utc)
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _stamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


class ProductAnalytics:
    """The event store (SQLite, one file); every method is safe to call from request threads."""

    #: The row cap is checked every this many new rows (a COUNT over a full table is not free).
    CAP_CHECK_EVERY = 500

    def __init__(self, path: Any, *, max_rows: int = MAX_ROWS):
        self.path = Path(path)
        self.max_rows = int(max_rows)
        self._ready = False
        self._counted: Optional[int] = None
        self._since_check = 0

    def _connect(self) -> sqlite3.Connection:
        if not self._ready:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.path), timeout=5)
        if not self._ready:
            connection.executescript(_SCHEMA)
            self._ready = True
        return connection

    def _over_cap(self, connection: sqlite3.Connection) -> bool:
        """Count the table only now and then: the last count plus the rows added since is an upper bound."""
        if (self._counted is None or self._since_check >= self.CAP_CHECK_EVERY
                or self._counted + self._since_check >= self.max_rows):
            self._counted = int(connection.execute("SELECT COUNT(*) FROM events").fetchone()[0])
            self._since_check = 0
        return self._counted >= self.max_rows

    def record(self, visitor: str, event: str, *, label: Optional[str] = None,
               now: Optional[datetime] = None) -> bool:
        """Store the first ``event`` of this visitor on this day; True when a row was added."""
        if event not in EVENTS:
            raise ValueError(f"unknown product event {event!r}")
        label = label if label in LABELS else None
        moment = _now(now)
        with _LOCK, closing(self._connect()) as connection, connection:
            self._purge_daily(connection, moment)
            if self._over_cap(connection):
                return False
            cursor = connection.execute(
                "INSERT OR IGNORE INTO events (visitor, event, day, at, label) VALUES (?, ?, ?, ?, ?)",
                (visitor, event, moment.strftime("%Y-%m-%d"), _stamp(moment), label))
            added = cursor.rowcount == 1
            self._since_check += added
            return added

    def expose(self, visitor: str, experiment: str, variant: str, *, now: Optional[datetime] = None) -> bool:
        """Remember the first time this visitor saw a variant of an experiment."""
        moment = _now(now)
        with _LOCK, closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "INSERT OR IGNORE INTO exposures (visitor, experiment, variant, at) VALUES (?, ?, ?, ?)",
                (visitor, experiment, variant, _stamp(moment)))
            return cursor.rowcount == 1

    def forget(self, visitor: str) -> int:
        """Remove everything recorded for one visitor (opt-out, account deletion)."""
        with _LOCK, closing(self._connect()) as connection, connection:
            removed = connection.execute("DELETE FROM events WHERE visitor = ?", (visitor,)).rowcount
            removed += connection.execute("DELETE FROM exposures WHERE visitor = ?", (visitor,)).rowcount
            return removed

    def purge(self, now: Optional[datetime] = None) -> int:
        with _LOCK, closing(self._connect()) as connection, connection:
            return self._purge(connection, _now(now))

    def _purge_daily(self, connection: sqlite3.Connection, now: datetime) -> None:
        today = now.strftime("%Y-%m-%d")
        row = connection.execute("SELECT value FROM meta WHERE key = 'purged'").fetchone()
        if row is None or row[0] != today:
            self._purge(connection, now)
            self._counted = None
            connection.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('purged', ?)", (today,))

    @staticmethod
    def _purge(connection: sqlite3.Connection, now: datetime) -> int:
        cutoff = _stamp(now - timedelta(days=RETENTION_DAYS))
        removed = connection.execute("DELETE FROM events WHERE at < ?", (cutoff,)).rowcount
        return removed + connection.execute("DELETE FROM exposures WHERE at < ?", (cutoff,)).rowcount

    def events(self, now: Optional[datetime] = None) -> List[Tuple[str, str, datetime, Optional[str]]]:
        """(visitor, event, time, label) for every stored row, oldest first."""
        if not self.path.exists():
            return []
        with _LOCK, closing(self._connect()) as connection:
            self._purge(connection, _now(now))
            connection.commit()
            rows = connection.execute("SELECT visitor, event, at, label FROM events ORDER BY at").fetchall()
        return [(visitor, event, _parse(at), label) for visitor, event, at, label in rows]

    def exposures(self, experiment: str) -> List[Tuple[str, str, datetime]]:
        """(visitor, variant, first exposure) for one experiment."""
        if not self.path.exists():
            return []
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT visitor, variant, at FROM exposures WHERE experiment = ? ORDER BY at",
                                      (experiment,)).fetchall()
        return [(visitor, variant, _parse(at)) for visitor, variant, at in rows]

    def row_count(self) -> int:
        if not self.path.exists():
            return 0
        with closing(self._connect()) as connection:
            return int(connection.execute("SELECT COUNT(*) FROM events").fetchone()[0])


# ---------------------------------------------------------------------- statistics

def wilson(successes: int, total: int, z: float = 1.959964) -> Optional[Tuple[float, float]]:
    """Wilson score interval of a proportion (good with small counts and rates near 0 or 1)."""
    if total <= 0:
        return None
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(successes: int, total: int) -> Dict[str, Any]:
    interval = wilson(successes, total)
    return {"reached": int(successes), "of": int(total),
            "rate": successes / total if total else None,
            "interval": list(interval) if interval else None,
            "small": total < MIN_RATE_N}


def _timelines(rows: Iterable[Tuple[str, str, datetime, Optional[str]]]) -> Dict[str, Dict[str, List[Tuple[datetime, Optional[str]]]]]:
    visitors: Dict[str, Dict[str, List[Tuple[datetime, Optional[str]]]]] = {}
    for visitor, event, moment, label in rows:
        visitors.setdefault(visitor, {}).setdefault(event, []).append((moment, label))
    return visitors


def _first_after(times: Sequence[Tuple[datetime, Optional[str]]], start: datetime, end: datetime) -> Optional[datetime]:
    return next((moment for moment, _ in sorted(times) if start <= moment <= end), None)


def _walk(timeline: Mapping[str, Sequence[Tuple[datetime, Optional[str]]]], steps: Sequence[str], start: datetime,
          within: timedelta) -> List[Optional[datetime]]:
    """When the visitor reached each step, each one only after the one before, within ``within`` of the start."""
    reached: List[Optional[datetime]] = []
    previous = start
    for step in steps:
        moment = _first_after(timeline.get(step, ()), previous, start + within) if previous else None
        reached.append(moment)
        previous = moment
    return reached


def _hours(values: Sequence[float]) -> Optional[float]:
    return round(statistics.median(values), 2) if values else None


def funnel_report(rows: Iterable[Tuple[str, str, datetime, Optional[str]]], *, now: Optional[datetime] = None,
                  window_days: int = 28, within_days: int = WITHIN_DAYS) -> Dict[str, Any]:
    """The main and the paid funnel, weekly cohorts and the step that loses the most people."""
    now = _now(now)
    within = timedelta(days=within_days)
    timelines = _timelines(rows)
    window_start, last_start = now - timedelta(days=window_days), now - within
    entries: Dict[str, datetime] = {}
    young = 0
    for visitor, timeline in timelines.items():
        first = min(moment for times in timeline.values() for moment, _ in times)
        landing = timeline.get(FUNNEL[0])
        start = min(moment for moment, _ in landing) if landing else None
        if start is None or first < start:
            # Came in without the first screen (a shared link, a bookmark): the visitor enters the funnel at
            # the first thing they did.
            start = first
        if window_start <= start <= last_start:
            entries[visitor] = start
        elif start > last_start:
            young += 1

    reached = {visitor: _walk(timelines[visitor], FUNNEL[1:], start, within) for visitor, start in entries.items()}
    total = len(entries)
    steps = [{"step": FUNNEL[0], "meaning": EVENTS[FUNNEL[0]], "from_start": _rate(total, total), "from_previous": None,
              "median_hours_from_previous": None}]
    previous_count = total
    for index, step in enumerate(FUNNEL[1:]):
        count = sum(1 for times in reached.values() if times[index] is not None)
        gaps = [(times[index] - (times[index - 1] if index else entries[visitor])).total_seconds() / 3600
                for visitor, times in reached.items() if times[index] is not None]
        steps.append({"step": step, "meaning": EVENTS[step], "from_start": _rate(count, total),
                      "from_previous": _rate(count, previous_count), "median_hours_from_previous": _hours(gaps)})
        previous_count = count
    ranked = [item for item in steps[1:] if item["from_previous"] and not item["from_previous"]["small"]]
    biggest = min(ranked, key=lambda item: item["from_previous"]["rate"], default=None)

    by_source: Dict[str, Dict[str, Any]] = {}
    for visitor, start in entries.items():
        started = sorted(timelines[visitor].get("analysis_started", ()))
        first = next(((moment, label) for moment, label in started if start <= moment <= start + within), None)
        if first is None:
            continue
        source = first[1] if first[1] in {"demo", "upload"} else "unknown"
        item = by_source.setdefault(source, {"started": 0, "result_ready": 0, "result_used": 0})
        item["started"] += 1
        after = _walk(timelines[visitor], ("result_ready", "result_used"), first[0], within)
        item["result_ready"] += after[0] is not None
        item["result_used"] += after[1] is not None
    sources = {source: {"started": item["started"], "result_ready": _rate(item["result_ready"], item["started"]),
                        "result_used": _rate(item["result_used"], item["started"])}
               for source, item in sorted(by_source.items())}

    return {
        "contract": CONTRACT,
        "generated_at": _stamp(now),
        "window": {"from": _stamp(window_start), "to": _stamp(last_start), "days": window_days,
                   "within_days": within_days},
        "visitors": total,
        "too_recent_to_count": young,
        "steps": steps,
        "biggest_drop": biggest["step"] if biggest else None,
        "by_first_analysis_source": sources,
        "cohorts": _cohorts(timelines, now),
        "paid": _paid(timelines, now, window_days),
        "notes": _notes(total, young),
    }


def _cohorts(timelines: Mapping[str, Mapping[str, Sequence[Tuple[datetime, Optional[str]]]]], now: datetime,
             weeks: int = 8) -> List[Dict[str, Any]]:
    """Per week of the first visit: activation (a result within 7 days) and return after the first result."""
    cohorts: Dict[str, Dict[str, int]] = {}
    for timeline in timelines.values():
        first = min(moment for times in timeline.values() for moment, _ in times)
        if first < now - timedelta(weeks=weeks):
            continue
        monday = (first - timedelta(days=first.weekday())).strftime("%Y-%m-%d")
        item = cohorts.setdefault(monday, {"visitors": 0, "activation_mature": 0, "activated": 0,
                                           "return_mature": 0, "returned": 0})
        item["visitors"] += 1
        if first <= now - timedelta(days=WITHIN_DAYS):
            item["activation_mature"] += 1
            result = _first_after(timeline.get("result_ready", ()), first, first + timedelta(days=WITHIN_DAYS))
            if result is not None:
                item["activated"] += 1
                if result <= now - timedelta(days=RETURN_DAYS):
                    item["return_mature"] += 1
                    next_day = (result + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
                    again = _first_after(timeline.get("analysis_started", ()), next_day, result + timedelta(days=RETURN_DAYS))
                    item["returned"] += again is not None
    return [{"week": week, "visitors": item["visitors"],
             "activation": _rate(item["activated"], item["activation_mature"]),
             "return_after_first_result": _rate(item["returned"], item["return_mature"])}
            for week, item in sorted(cohorts.items())]


def _paid(timelines: Mapping[str, Mapping[str, Sequence[Tuple[datetime, Optional[str]]]]], now: datetime,
          window_days: int) -> Dict[str, Any]:
    start = now - timedelta(days=window_days)
    counts = {step: 0 for step in PAID_FUNNEL}
    for timeline in timelines.values():
        previous = start
        for step in PAID_FUNNEL:
            moment = _first_after(timeline.get(step, ()), previous, now)
            if moment is None:
                break
            counts[step] += 1
            previous = moment
    out = {PAID_FUNNEL[0]: counts[PAID_FUNNEL[0]]}
    for before, step in zip(PAID_FUNNEL, PAID_FUNNEL[1:]):
        out[step] = _rate(counts[step], counts[before])
    return out


def _notes(total: int, young: int) -> List[str]:
    notes = ["Visitors are pseudonymous browsers: one person on two browsers counts twice; signing up keeps "
             "the same visitor."]
    if total < MIN_RATE_N:
        notes.append(f"Only {total} visitors had the full {WITHIN_DAYS} days to convert: the rates are rough "
                     "(see the intervals).")
    if young:
        notes.append(f"{young} visitors arrived too recently to count; they enter the report once "
                     f"{WITHIN_DAYS} days have passed.")
    return notes
