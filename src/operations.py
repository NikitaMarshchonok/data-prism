"""Running the service: metrics, service level objectives and alerts.

Everything is read from the structured log records the app already writes
(``extra={"event": ...}``): one log handler counts them, so a new event needs
no new code here. Three parts:

* ``Telemetry`` counts requests (by route template, method and status
  class), their duration (histogram) and every named event, and renders
  them in the Prometheus text format for ``/metrics``.
* ``SloMonitor`` keeps per-minute good/bad request counts and computes the
  *burn rate* of the error budget: how many times faster than allowed the
  budget is being spent. Following the Google SRE workbook, it pages when
  both a long and a short window burn fast (1 h and 5 min above 14.4, which
  spends 2% of a 30-day budget in one hour) and warns on a slower burn
  (6 h and 30 min above 6). Both windows must agree, so a single failed
  request does not page and an alert clears soon after the problem ends.
  Windows with too few requests are not judged.
* ``Alerter`` sends a short text to Telegram and/or a Slack-compatible
  webhook, from a background thread, at most once per alert key per
  cool-down. Alerts carry the alert name, route template, counts, request id
  and version, never data values or exception messages (they can contain
  user data).

The counters live in the process. With several gunicorn workers each worker
counts its own share (the hosted service runs one); the objective and the
alerts judge ratios, which hold per worker.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterable, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

import requests

OPERATIONS_CONTRACT = "operations-v1"
# Request durations, seconds: a page view is well under a second; an analysis preview can take a minute.
BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)
# Probes and scrapes are not user traffic and do not count against the objective.
UNMEASURED_ROUTES = {"/healthz", "/readyz", "/metrics", "/static/<path:filename>", "unmatched"}
MAX_ROUTES = 200  # route templates are bounded by the app; this guards against a bug that labels by raw path


# --------------------------------------------------------------------- metrics

def _labels(**values: Any) -> str:
    def escape(value: Any) -> str:
        return str(value).replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")
    return "{" + ",".join(f'{key}="{escape(value)}"' for key, value in values.items()) + "}"


class Telemetry:
    """Thread-safe counters and duration histograms for one process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: Dict[Tuple[str, str, str], int] = {}
        self.durations: Dict[str, List[float]] = {}  # route -> [bucket counts..., +Inf count, sum]
        self.events: Dict[str, int] = {}
        self.started = time.time()

    def observe_request(self, route: str, method: str, status: int, seconds: float) -> None:
        status_class = f"{int(status) // 100}xx"
        with self._lock:
            if route not in self.durations and len(self.durations) >= MAX_ROUTES:
                route = "other"
            key = (route, method, status_class)
            self.requests[key] = self.requests.get(key, 0) + 1
            buckets = self.durations.setdefault(route, [0.0] * (len(BUCKETS) + 2))
            for index, bound in enumerate(BUCKETS):
                if seconds <= bound:
                    buckets[index] += 1
            buckets[len(BUCKETS)] += 1
            buckets[-1] += seconds

    def count_event(self, event: str) -> None:
        with self._lock:
            self.events[event] = self.events.get(event, 0) + 1

    def quantile(self, route: str, q: float) -> Optional[float]:
        """The bucket bound below which ``q`` of the route's requests finished (an upper estimate)."""
        with self._lock:
            buckets = list(self.durations.get(route) or [])
        if not buckets or not buckets[len(BUCKETS)]:
            return None
        target = q * buckets[len(BUCKETS)]
        for index, bound in enumerate(BUCKETS):
            if buckets[index] >= target:
                return bound
        return math.inf

    def render(self, gauges: Mapping[str, Tuple[str, Iterable[Tuple[Mapping[str, Any], float]]]] = ()) -> str:
        """The Prometheus text exposition format (version 0.0.4)."""
        with self._lock:
            requests_ = dict(self.requests)
            durations = {route: list(values) for route, values in self.durations.items()}
            events = dict(self.events)
        lines = ["# HELP data_prism_http_requests_total Requests served, by route template, method and status class.",
                 "# TYPE data_prism_http_requests_total counter"]
        for (route, method, status_class), count in sorted(requests_.items()):
            lines.append(f"data_prism_http_requests_total{_labels(route=route, method=method, status=status_class)} {count}")
        lines += ["# HELP data_prism_http_request_duration_seconds Time to serve a request.",
                  "# TYPE data_prism_http_request_duration_seconds histogram"]
        for route, values in sorted(durations.items()):
            for index, bound in enumerate(BUCKETS):
                lines.append(f"data_prism_http_request_duration_seconds_bucket{_labels(route=route, le=bound)} "
                             f"{int(values[index])}")
            lines.append(f"data_prism_http_request_duration_seconds_bucket{_labels(route=route, le='+Inf')} "
                         f"{int(values[len(BUCKETS)])}")
            lines.append(f"data_prism_http_request_duration_seconds_sum{_labels(route=route)} {values[-1]:.6f}")
            lines.append(f"data_prism_http_request_duration_seconds_count{_labels(route=route)} {int(values[len(BUCKETS)])}")
        lines += ["# HELP data_prism_events_total Named application events (analyses, jobs, payments, errors).",
                  "# TYPE data_prism_events_total counter"]
        for event, count in sorted(events.items()):
            lines.append(f"data_prism_events_total{_labels(event=event)} {count}")
        lines += ["# HELP data_prism_process_start_time_seconds When this process started.",
                  "# TYPE data_prism_process_start_time_seconds gauge",
                  f"data_prism_process_start_time_seconds {self.started:.0f}"]
        for name, (help_text, samples) in dict(gauges).items():
            lines += [f"# HELP {name} {help_text}", f"# TYPE {name} gauge"]
            for labels, value in samples:
                lines.append(f"{name}{_labels(**labels) if labels else ''} {value}")
        return "\n".join(lines) + "\n"


# ------------------------------------------------------------ the objectives

@dataclass(frozen=True)
class BurnRule:
    name: str
    severity: str  # page: act now; ticket: look today
    long_minutes: int
    short_minutes: int
    threshold: float


# Google SRE workbook, multiwindow multi-burn-rate alerts for a 30-day budget.
BURN_RULES = (
    BurnRule("fast_burn", "page", 60, 5, 14.4),
    BurnRule("slow_burn", "ticket", 360, 30, 6.0),
)


@dataclass
class SloMonitor:
    """Availability objective over user requests: the share answered without a server error (status < 500)."""

    objective: float = 0.995
    min_requests: int = 20  # a window with fewer requests is not judged: 1 error in 3 requests is not an outage
    rules: Tuple[BurnRule, ...] = BURN_RULES
    clock: Callable[[], float] = time.time
    _minutes: Deque[List[int]] = field(default_factory=deque)  # [minute, good, bad]
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if not 0.5 < self.objective < 1:
            raise ValueError("The objective must be between 0.5 and 1, such as 0.995.")

    def record(self, good: bool) -> None:
        minute = int(self.clock() // 60)
        with self._lock:
            if not self._minutes or self._minutes[-1][0] != minute:
                self._minutes.append([minute, 0, 0])
            self._minutes[-1][1 if good else 2] += 1
            horizon = minute - max(rule.long_minutes for rule in self.rules)
            while self._minutes and self._minutes[0][0] <= horizon:
                self._minutes.popleft()

    def window(self, minutes: int) -> Tuple[int, int]:
        """(good, bad) requests in the last ``minutes`` minutes, the current minute included."""
        start = int(self.clock() // 60) - minutes
        with self._lock:
            good = sum(entry[1] for entry in self._minutes if entry[0] > start)
            bad = sum(entry[2] for entry in self._minutes if entry[0] > start)
        return good, bad

    def burn_rate(self, minutes: int) -> Optional[float]:
        """Error ratio over the window divided by the error budget (1 - objective); None with too few requests."""
        good, bad = self.window(minutes)
        total = good + bad
        if total < self.min_requests:
            return None
        return (bad / total) / (1 - self.objective)

    def firing(self) -> List[Dict[str, Any]]:
        alerts = []
        for rule in self.rules:
            long_rate, short_rate = self.burn_rate(rule.long_minutes), self.burn_rate(rule.short_minutes)
            if long_rate is not None and short_rate is not None and long_rate > rule.threshold \
                    and short_rate > rule.threshold:
                good, bad = self.window(rule.long_minutes)
                alerts.append({"alert": rule.name, "severity": rule.severity, "burn_rate": round(long_rate, 1),
                               "window_minutes": rule.long_minutes, "errors": bad, "requests": good + bad})
        return alerts

    def status(self) -> Dict[str, Any]:
        good, bad = self.window(60 * 6)
        return {"objective": self.objective, "requests_6h": good + bad, "server_errors_6h": bad,
                "burn_rate_1h": self.burn_rate(60), "burn_rate_5m": self.burn_rate(5),
                "firing": [alert["alert"] for alert in self.firing()]}


# ------------------------------------------------------------------- alerts

class AlertError(ValueError):
    """Alert settings that would not work."""


@dataclass(frozen=True)
class AlertSettings:
    telegram_token: str = ""
    telegram_chat: str = ""
    webhook_url: str = ""
    cooldown_minutes: int = 60
    service: str = "data-prism"

    @property
    def channels(self) -> List[str]:
        return ([("telegram")] if self.telegram_token and self.telegram_chat else []) + \
            (["webhook"] if self.webhook_url else [])

    @classmethod
    def from_environment(cls, environ: Optional[Mapping[str, str]] = None) -> "AlertSettings":
        environ = os.environ if environ is None else environ
        token = (environ.get("DATA_PRISM_ALERT_TELEGRAM_TOKEN") or "").strip()
        chat = (environ.get("DATA_PRISM_ALERT_TELEGRAM_CHAT") or "").strip()
        if bool(token) != bool(chat):
            raise AlertError("Set both DATA_PRISM_ALERT_TELEGRAM_TOKEN and DATA_PRISM_ALERT_TELEGRAM_CHAT, or neither.")
        webhook = (environ.get("DATA_PRISM_ALERT_WEBHOOK_URL") or "").strip()
        if webhook:
            parts = urlsplit(webhook)
            if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
                raise AlertError("DATA_PRISM_ALERT_WEBHOOK_URL must be an https URL without credentials in it.")
        raw = (environ.get("DATA_PRISM_ALERT_COOLDOWN_MINUTES") or "60").strip()
        if not raw.isdigit() or not 1 <= int(raw) <= 1440:
            raise AlertError("DATA_PRISM_ALERT_COOLDOWN_MINUTES must be a whole number from 1 to 1440.")
        return cls(token, chat, webhook, int(raw), (environ.get("DATA_PRISM_SERVICE_NAME") or "data-prism").strip())


def _send_telegram(settings: AlertSettings, text: str) -> None:
    response = requests.post(f"https://api.telegram.org/bot{settings.telegram_token}/sendMessage",
                             json={"chat_id": settings.telegram_chat, "text": text,
                                   "disable_web_page_preview": True}, timeout=5)
    response.raise_for_status()


def _send_webhook(settings: AlertSettings, text: str) -> None:
    # {"text": ...} is the incoming-webhook body of Slack, Mattermost, Rocket.Chat and Google Chat.
    response = requests.post(settings.webhook_url, json={"text": text}, timeout=5)
    response.raise_for_status()


SENDERS: Dict[str, Callable[[AlertSettings, str], None]] = {"telegram": _send_telegram, "webhook": _send_webhook}


class Alerter:
    """Send each alert key at most once per cool-down, without blocking the request that raised it."""

    def __init__(self, settings: AlertSettings, *, clock: Callable[[], float] = time.time,
                 background: bool = True, logger: Optional[logging.Logger] = None) -> None:
        self.settings = settings
        self.clock = clock
        self.background = background
        self.logger = logger or logging.getLogger(__name__)
        self._last: Dict[str, float] = {}
        self._lock = threading.Lock()
        self.sent: List[Dict[str, Any]] = []  # the last alerts, for the status endpoint and tests

    def notify(self, key: str, title: str, details: Mapping[str, Any], severity: str = "page") -> bool:
        if not self.settings.channels:
            return False
        now = self.clock()
        with self._lock:
            last = self._last.get(key)
            if last is not None and now - last < self.settings.cooldown_minutes * 60:
                return False
            self._last[key] = now
            self.sent = (self.sent + [{"key": key, "title": title, "severity": severity, "at": round(now)}])[-20:]
        mark = "🔴" if severity == "page" else "🟡"
        lines = [f"{mark} {self.settings.service}: {title}"] + [f"{name}: {value}" for name, value in details.items()]
        text = "\n".join(lines)[:3500]
        if self.background:
            threading.Thread(target=self._deliver, args=(text,), name="alert", daemon=True).start()
        else:
            self._deliver(text)
        return True

    def _deliver(self, text: str) -> None:
        for channel in self.settings.channels:
            try:
                SENDERS[channel](self.settings, text)
            except Exception as error:  # noqa: BLE001 - an alert channel must never break the app
                # The URL can hold a token: log the channel and the error type only.
                self.logger.warning("Alert delivery failed", extra={"event": "alert_delivery_failed",
                                                                   "errors": f"{channel}: {type(error).__name__}"})


# ------------------------------------------------------- wiring it together

# Events that page on their own, with what they mean.
EVENT_ALERTS = {
    "unhandled_error": ("A request failed with an unhandled error", "page"),
    "billing_webhook_refused": ("A payment webhook had a wrong signature", "ticket"),
    "billing_webhook_rejected": ("A signed payment webhook could not be applied", "page"),
    "alert_delivery_failed": None,  # never alert about alerts
}
JOB_FAILURE_WINDOW = 60 * 60
JOB_FAILURE_MIN = 3
JOB_FAILURE_SHARE = 0.5


class Operations:
    """Telemetry, the objective and the alerter, fed by one log handler."""

    def __init__(self, alerter: Alerter, monitor: Optional[SloMonitor] = None, *,
                 clock: Callable[[], float] = time.time) -> None:
        self.telemetry = Telemetry()
        self.monitor = monitor or SloMonitor(clock=clock)
        self.alerter = alerter
        self.clock = clock
        self._jobs: Deque[Tuple[float, bool]] = deque()
        self._lock = threading.Lock()

    def handle(self, record: logging.LogRecord) -> None:
        event = getattr(record, "event", None)
        if not event:
            return
        event = str(event)
        self.telemetry.count_event(event)
        if event == "http_request":
            route = str(getattr(record, "http_route", "unmatched"))
            status = int(getattr(record, "http_status", 0) or 0)
            self.telemetry.observe_request(route, str(getattr(record, "http_method", "")), status,
                                           float(getattr(record, "duration_ms", 0) or 0) / 1000)
            if route not in UNMEASURED_ROUTES:
                self.monitor.record(status < 500)
                for alert in self.monitor.firing():
                    self.alerter.notify(alert["alert"], "Error budget is burning "
                                        f"{alert['burn_rate']}x faster than the objective allows",
                                        {"server errors": f"{alert['errors']} of {alert['requests']} requests "
                                                          f"in {alert['window_minutes']} min",
                                         "version": getattr(record, "service_version", "")},
                                        alert["severity"])
            return
        if event in {"vibedash_job_completed", "vibedash_job_failed"}:
            self._job(event == "vibedash_job_completed", record)
        known = EVENT_ALERTS.get(event)
        if known:
            title, severity = known
            details = {"route": getattr(record, "http_route", "") or "-",
                       "request id": getattr(record, "request_id", "") or "-",
                       "version": getattr(record, "service_version", "") or "-"}
            if getattr(record, "errors", None):
                details["error"] = record.errors
            self.alerter.notify(f"{event}:{details['route']}:{details.get('error', '')}", title, details, severity)

    def _job(self, ok: bool, record: logging.LogRecord) -> None:
        now = self.clock()
        with self._lock:
            self._jobs.append((now, ok))
            while self._jobs and self._jobs[0][0] < now - JOB_FAILURE_WINDOW:
                self._jobs.popleft()
            failed = sum(1 for _, success in self._jobs if not success)
            total = len(self._jobs)
        if failed >= JOB_FAILURE_MIN and failed / total >= JOB_FAILURE_SHARE:
            self.alerter.notify("job_failures", "Analysis jobs are failing",
                                {"failed in the last hour": f"{failed} of {total}",
                                 "version": getattr(record, "service_version", "") or "-"}, "page")

    def status(self) -> Dict[str, Any]:
        return {"contract": OPERATIONS_CONTRACT, "alerts": self.alerter.settings.channels or "off",
                "objective": self.monitor.status(), "recent_alerts": list(self.alerter.sent)}


class OperationsLogHandler(logging.Handler):
    def __init__(self, operations: Operations) -> None:
        super().__init__(level=logging.INFO)
        self.operations = operations

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.operations.handle(record)
        except Exception:  # noqa: BLE001 - counting must never break logging
            pass
