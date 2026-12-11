import logging
import os
import unittest
from unittest import mock

from flask import Flask

import release_check
from src.operations import (
    AlertError,
    Alerter,
    AlertSettings,
    Operations,
    OperationsLogHandler,
    SloMonitor,
    Telemetry,
)

KEY = "k" * 40


class Clock:
    def __init__(self, now=1_800_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def _request_record(route="/vibedash/preview", status=200, ms=120.0, method="POST"):
    record = logging.LogRecord("data-prism", logging.INFO, __file__, 1, "HTTP", (), None)
    record.event, record.http_route, record.http_status = "http_request", route, status
    record.duration_ms, record.http_method, record.service_version = ms, method, "abc1234"
    return record


def _event_record(event, **fields):
    record = logging.LogRecord("data-prism", logging.ERROR, __file__, 1, event, (), None)
    record.event = event
    for name, value in fields.items():
        setattr(record, name, value)
    return record


class TelemetryTest(unittest.TestCase):
    def test_counts_and_prometheus_text(self):
        telemetry = Telemetry()
        for seconds in (0.04, 0.2, 0.2, 3.0):
            telemetry.observe_request("/vibedash/preview", "POST", 200, seconds)
        telemetry.observe_request("/vibedash/preview", "POST", 502, 0.01)
        telemetry.count_event("vibedash_job_failed")
        text = telemetry.render({"data_prism_analysis_jobs": ("Jobs.", [({"status": "queued"}, 2)])})
        self.assertIn('data_prism_http_requests_total{route="/vibedash/preview",method="POST",status="2xx"} 4', text)
        self.assertIn('status="5xx"} 1', text)
        self.assertIn('data_prism_http_request_duration_seconds_bucket{route="/vibedash/preview",le="0.25"} 4', text)
        self.assertIn('le="+Inf"} 5', text)
        self.assertIn('data_prism_events_total{event="vibedash_job_failed"} 1', text)
        self.assertIn('data_prism_analysis_jobs{status="queued"} 2', text)
        self.assertEqual(telemetry.quantile("/vibedash/preview", 0.5), 0.25)
        self.assertEqual(telemetry.quantile("/vibedash/preview", 0.95), 5.0)
        self.assertIsNone(telemetry.quantile("/missing", 0.5))

    def test_labels_are_escaped_and_routes_bounded(self):
        telemetry = Telemetry()
        telemetry.observe_request('/a"b', "GET", 200, 0.1)
        self.assertIn('route="/a\\"b"', telemetry.render())
        for index in range(250):
            telemetry.observe_request(f"/r{index}", "GET", 200, 0.1)
        self.assertLessEqual(len(telemetry.durations), 201)
        self.assertIn('route="other"', telemetry.render())


class SloMonitorTest(unittest.TestCase):
    def test_burn_rate_and_two_windows(self):
        clock = Clock()
        monitor = SloMonitor(objective=0.995, clock=clock)
        for minute in range(60):  # an hour of healthy traffic, 10 requests a minute
            clock.now += 60
            for _ in range(10):
                monitor.record(True)
        self.assertEqual(monitor.burn_rate(60), 0.0)
        self.assertEqual(monitor.firing(), [])
        for _ in range(3):  # three errors among 600: 0.5% errors = exactly the budget, burn rate 1
            monitor.record(False)
        self.assertAlmostEqual(monitor.burn_rate(60), (3 / 603) / 0.005, places=6)
        self.assertEqual(monitor.firing(), [])
        for minute in range(5):  # an outage: everything fails for five minutes
            clock.now += 60
            for _ in range(10):
                monitor.record(False)
        firing = monitor.firing()
        self.assertEqual([(alert["alert"], alert["severity"]) for alert in firing],
                         [("fast_burn", "page"), ("slow_burn", "ticket")])
        for minute in range(6):  # recovered: the short window clears the page within minutes
            clock.now += 60
            for _ in range(10):
                monitor.record(True)
        self.assertEqual([alert["alert"] for alert in monitor.firing()], ["slow_burn"])  # still worth a look
        for minute in range(30):
            clock.now += 60
            for _ in range(10):
                monitor.record(True)
        self.assertEqual(monitor.firing(), [])

    def test_little_traffic_is_not_judged(self):
        clock = Clock()
        monitor = SloMonitor(clock=clock)
        for _ in range(5):
            monitor.record(False)
        self.assertIsNone(monitor.burn_rate(60))
        self.assertEqual(monitor.firing(), [])
        with self.assertRaises(ValueError):
            SloMonitor(objective=99.5)


class AlertTest(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(AlertSettings.from_environment({}).channels, [])
        both = AlertSettings.from_environment({"DATA_PRISM_ALERT_TELEGRAM_TOKEN": "1:abc",
                                               "DATA_PRISM_ALERT_TELEGRAM_CHAT": "42",
                                               "DATA_PRISM_ALERT_WEBHOOK_URL": "https://hooks.example/x"})
        self.assertEqual(both.channels, ["telegram", "webhook"])
        for broken in ({"DATA_PRISM_ALERT_TELEGRAM_TOKEN": "1:abc"},
                       {"DATA_PRISM_ALERT_WEBHOOK_URL": "http://hooks.example/x"},
                       {"DATA_PRISM_ALERT_WEBHOOK_URL": "https://user:pw@hooks.example/x"},
                       {"DATA_PRISM_ALERT_COOLDOWN_MINUTES": "0"}):
            with self.assertRaises(AlertError):
                AlertSettings.from_environment(broken)

    def test_cooldown_and_delivery(self):
        clock = Clock()
        settings = AlertSettings("1:abc", "42", "https://hooks.example/x", cooldown_minutes=60)
        sent = []
        with mock.patch.dict("src.operations.SENDERS", {"telegram": lambda s, text: sent.append(("telegram", text)),
                                                         "webhook": lambda s, text: sent.append(("webhook", text))}):
            alerter = Alerter(settings, clock=clock, background=False)
            self.assertTrue(alerter.notify("k", "Something broke", {"route": "/x"}))
            self.assertFalse(alerter.notify("k", "Something broke", {"route": "/x"}))
            clock.now += 61 * 60
            self.assertTrue(alerter.notify("k", "Something broke", {"route": "/x"}))
        self.assertEqual([channel for channel, _ in sent], ["telegram", "webhook", "telegram", "webhook"])
        self.assertIn("🔴 data-prism: Something broke\nroute: /x", sent[0][1])
        self.assertFalse(Alerter(AlertSettings(), background=False).notify("k", "t", {}))

    def test_a_failing_channel_is_logged_without_its_url(self):
        settings = AlertSettings(webhook_url="https://hooks.example/secret-token")
        logger = logging.getLogger("test-alerts")

        def broken(_settings, _text):
            raise ConnectionError("https://hooks.example/secret-token refused")

        with mock.patch.dict("src.operations.SENDERS", {"webhook": broken}), \
                self.assertLogs(logger, level="WARNING") as logs:
            Alerter(settings, background=False, logger=logger).notify("k", "t", {})
        self.assertNotIn("secret-token", " ".join(logs.output) + str(logs.records[0].__dict__))

    def test_payloads(self):
        posted = []

        class Response:
            def raise_for_status(self):
                return None

        def post(url, json, timeout):
            posted.append((url, json))
            return Response()

        settings = AlertSettings("1:abc", "42", "https://hooks.example/x")
        with mock.patch("src.operations.requests.post", post):
            Alerter(settings, background=False).notify("k", "Down", {"a": 1})
        self.assertEqual(posted[0][0], "https://api.telegram.org/bot1:abc/sendMessage")
        self.assertEqual(posted[0][1]["chat_id"], "42")
        self.assertEqual(posted[1], ("https://hooks.example/x", {"text": "🔴 data-prism: Down\na: 1"}))


class OperationsTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.alerts = []
        alerter = Alerter(AlertSettings(webhook_url="https://hooks.example/x"), clock=self.clock, background=False)
        alerter._deliver = self.alerts.append
        self.operations = Operations(alerter, SloMonitor(clock=self.clock), clock=self.clock)

    def test_requests_feed_metrics_and_the_objective_but_probes_do_not(self):
        handle = self.operations.handle
        for _ in range(30):
            handle(_request_record("/healthz", 503))
        self.assertEqual(self.operations.monitor.window(60), (0, 0))
        for _ in range(30):
            handle(_request_record(status=500))
        self.assertEqual(self.operations.monitor.window(60), (0, 30))
        self.assertEqual(len(self.alerts), 2)  # fast and slow burn, once each
        self.assertIn("Error budget is burning", self.alerts[0])
        self.assertIn("20 of 20 requests in 60 min", self.alerts[0])  # judged from the 20th request on
        self.assertEqual(self.operations.status()["objective"]["firing"], ["fast_burn", "slow_burn"])

    def test_an_unhandled_error_pages_once_per_route(self):
        record = _event_record("unhandled_error", http_route="/vibedash/jobs", request_id="r1", errors="KeyError")
        self.operations.handle(record)
        self.operations.handle(record)
        self.assertEqual(len(self.alerts), 1)
        self.assertIn("route: /vibedash/jobs", self.alerts[0])
        self.assertIn("error: KeyError", self.alerts[0])

    def test_failing_jobs_page(self):
        for ok in (True, False, False):
            self.operations.handle(_event_record("vibedash_job_completed" if ok else "vibedash_job_failed"))
        self.assertEqual(self.alerts, [])
        self.operations.handle(_event_record("vibedash_job_failed"))
        self.assertEqual(len(self.alerts), 1)
        self.assertIn("3 of 4", self.alerts[0])

    def test_handler_never_raises(self):
        handler = OperationsLogHandler(self.operations)
        handler.emit(_request_record(status="not a number"))  # swallowed
        handler.emit(logging.LogRecord("x", logging.INFO, __file__, 1, "no event", (), None))


class ApplicationTest(unittest.TestCase):
    def test_metrics_need_the_monitoring_key(self):
        import web_app

        client = web_app.app.test_client()
        client.get("/vibedash/")
        with mock.patch.dict(web_app.app.config, {"DATA_PRISM_API_KEY": KEY}):
            self.assertEqual(client.get("/metrics").status_code, 401)
            self.assertEqual(client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code, 401)
            response = client.get("/metrics", headers={"Authorization": f"Bearer {KEY}"})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["Content-Type"].startswith("text/plain; version=0.0.4"))
            text = response.get_data(as_text=True)
            self.assertIn('route="/vibedash/"', text)
            self.assertIn("data_prism_analysis_jobs{status=", text)
            self.assertIn("data_prism_build_info{version=", text)
            self.assertEqual(client.get("/metrics", headers={"X-API-Key": KEY}).status_code, 200)
        with mock.patch.dict(web_app.app.config, {"DATA_PRISM_API_KEY": "short"}):
            self.assertEqual(client.get("/metrics").status_code, 503)
        self.assertEqual(client.get("/readyz").get_json()["operations"], {"alerts": "off"})

    def test_an_unhandled_error_is_one_structured_event_without_its_message(self):
        from flask import got_request_exception

        import web_app

        app = Flask(__name__)
        app.config["SERVICE_VERSION"] = "test"

        @app.get("/boom")
        def boom():
            raise KeyError("customer@example.com")

        got_request_exception.connect(web_app._record_unhandled_error, app)
        with self.assertLogs(app.logger, level="ERROR") as logs:
            response = app.test_client().get("/boom")
        self.assertEqual(response.status_code, 500)
        event, = [record for record in logs.records if getattr(record, "event", None) == "unhandled_error"]
        self.assertEqual((event.http_route, event.errors), ("/boom", "KeyError"))
        self.assertNotIn("customer@example.com", str(event.__dict__))

    def test_metrics_do_not_depend_on_the_log_level(self):
        from src.observability import configure_observability

        app = Flask(__name__)
        with mock.patch.dict(os.environ, {"LOG_LEVEL": "WARNING", "LOG_FORMAT": "json"}):
            configure_observability(app)
        operations = Operations(Alerter(AlertSettings()))
        app.logger.addHandler(OperationsLogHandler(operations))

        @app.get("/ping")
        def ping():
            return "pong"

        app.test_client().get("/ping")
        self.assertIn('route="/ping"', operations.telemetry.render())


class ReleaseWaitTest(unittest.TestCase):
    class Response:
        def __init__(self, version):
            self.status_code = 200 if version else 502
            self.version = version

        def json(self):
            return {"status": "ok", "version": self.version}

    def test_waits_for_the_new_revision(self):
        versions = iter(["0ld0ld0", None, "abc1234def"])
        session = mock.Mock()
        session.get.side_effect = lambda *args, **kwargs: self.Response(next(versions))
        clock = Clock(0)
        matched, observed = release_check.wait_for_revision(
            "https://data-prism.example", "abc1234def5678", wait_seconds=60, interval=15,
            session=session, sleep=lambda seconds: setattr(clock, "now", clock.now + seconds), clock=clock)
        self.assertEqual((matched, observed), (True, "abc1234def"))
        self.assertEqual(session.get.call_count, 3)

    def test_gives_up_after_the_wait(self):
        session = mock.Mock()
        session.get.side_effect = lambda *args, **kwargs: self.Response("0ld0ld0")
        clock = Clock(0)
        matched, observed = release_check.wait_for_revision(
            "https://data-prism.example", "abc1234", wait_seconds=30, interval=15,
            session=session, sleep=lambda seconds: setattr(clock, "now", clock.now + seconds), clock=clock)
        self.assertEqual((matched, observed), (False, "0ld0ld0"))
        with self.assertRaises(release_check.ReleaseCheckInputError):
            release_check.wait_for_revision("https://data-prism.example", "abc1234", wait_seconds=7200)


if __name__ == "__main__":
    unittest.main()
