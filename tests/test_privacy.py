import io
import json
import os
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
import pandas as pd

from src.core.privacy import (
    PrivacyError, describe_risk, policy, protect, pseudonym, pseudonym_key, reidentification,
)
from vibedash.data_profile_cases import CASES
from vibedash.domain_pack_cases import PACK_CASES
from vibedash.findings import privacy_findings
from vibedash.privacy_cases import PRIVACY_CASES
from vibedash.two_level_report import plain_problems, plain_view

KEY = b"k" * 32


def _protect(frame, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return protect(frame, key=KEY, **kwargs)


class DetectionTest(unittest.TestCase):
    def test_personal_columns_are_found_and_nothing_else(self):
        for case in PRIVACY_CASES:
            for seed in range(3):
                frame = case.build(np.random.default_rng(seed), 300)
                _, report = _protect(frame)
                with self.subTest(case=case.name, seed=seed):
                    self.assertEqual({item["column"]: item["kind"] for item in report["columns"]}, case.expected)
                    redacted = {item["column"]: item["kinds"] for item in report["redacted"]}
                    for column, kind in (case.redacted or {}).items():
                        self.assertIn(kind, redacted.get(column, []))

    def test_tables_of_other_fields_are_left_alone(self):
        for case in list(CASES) + list(PACK_CASES):
            frame = case.build(np.random.default_rng(0))
            masked, report = _protect(frame)
            with self.subTest(case=case.name):
                self.assertEqual((report["columns"], report["redacted"]), ([], []))
                pd.testing.assert_frame_equal(masked, frame)

    def test_numbers_are_checked_not_only_their_length(self):
        rng = np.random.default_rng(0)
        ids = ["".join(map(str, rng.integers(0, 10, 16))) for _ in range(500)]  # ~10% pass Luhn by chance
        _, report = _protect(pd.DataFrame({"order_ref": ids, "amount": rng.random(500)}))
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["redacted"], [])  # a bare number is never cut as a card

    def test_a_name_column_of_products_is_not_people(self):
        catalogue = next(case for case in PRIVACY_CASES if case.name == "product_catalogue")
        frame = catalogue.build(np.random.default_rng(0), 300)
        frame["name"] = [f"{first} {last}" for first, last in zip(frame["sku"].str[-3:].map(lambda x: "Blue"),
                                                                   frame["category"].str.title())]
        self.assertEqual(_protect(frame)[1]["columns"], [])


class MaskingTest(unittest.TestCase):
    def setUp(self):
        case = next(case for case in PRIVACY_CASES if case.name == "shop_customers")
        self.frame = case.build(np.random.default_rng(1), 400)
        self.masked, self.report = _protect(self.frame)

    def test_no_raw_value_survives(self):
        for column in ("first_name", "last_name", "contact", "Mobile"):
            self.assertFalse(set(self.frame[column]) & set(self.masked[column]), column)
        self.assertFalse(self.masked.to_csv().count("@"))

    def test_equal_values_get_equal_codes_so_analysis_still_works(self):
        pairs = pd.DataFrame({"raw": self.frame["contact"], "code": self.masked["contact"]}).drop_duplicates()
        self.assertEqual(pairs["raw"].nunique(), pairs["code"].nunique())
        self.assertEqual(pairs["raw"].nunique(), len(pairs))
        self.assertEqual(pseudonym("A@B.com ", "email", KEY), pseudonym("a@b.com", "email", KEY))
        self.assertEqual(pseudonym("+7 (916) 123-45-67", "phone", KEY), pseudonym("79161234567", "phone", KEY))
        self.assertNotEqual(pseudonym("a@b.com", "email", KEY), pseudonym("a@b.com", "email", b"x" * 32))

    def test_masking_twice_changes_nothing(self):
        again, report = _protect(self.masked)
        pd.testing.assert_frame_equal(again, self.masked)
        self.assertNotIn("contact", [item["column"] for item in report["columns"]])

    def test_dates_of_birth_keep_the_year_and_the_rest_is_untouched(self):
        self.assertTrue(self.masked["date_of_birth"].dropna().between(1900, 2100).all())
        for column in ("order_id", "amount", "order_date", "gender", "zip", "customer_id"):
            pd.testing.assert_series_equal(self.masked[column], self.frame[column])

    def test_report_policy_finds_without_changing(self):
        unchanged, report = _protect(self.frame, mode="report")
        pd.testing.assert_frame_equal(unchanged, self.frame)
        self.assertFalse(report["masked"])
        self.assertIn("was found and left as it is", report["summary"])

    def test_rows_that_can_point_to_one_person_are_counted(self):
        risk = self.report["reidentification"]
        self.assertEqual(risk["labels"], ["birth year", "sex", "postcode"])
        combos = self.masked.groupby(["date_of_birth", "gender", "zip"], dropna=False).size()
        self.assertEqual(risk["rows_below_k"], int(combos[combos < 5].sum()))
        self.assertIn("can point to one person", describe_risk(risk))
        self.assertIsNone(reidentification(self.masked, ["gender"]))


class SettingsTest(unittest.TestCase):
    def test_policy_values(self):
        self.assertEqual(policy({}), "mask")
        self.assertEqual(policy({"DATA_PRISM_PII_POLICY": "report"}), "report")
        with self.assertRaises(PrivacyError):
            policy({"DATA_PRISM_PII_POLICY": "off"})

    def test_key_is_made_once_and_kept_private(self):
        with TemporaryDirectory() as directory:
            first = pseudonym_key(directory, environ={})
            self.assertEqual(pseudonym_key(directory, environ={}), first)
            self.assertEqual(os.stat(Path(directory) / "pseudonym.key").st_mode & 0o777, 0o600)
            self.assertEqual(pseudonym_key(directory, environ={"DATA_PRISM_PSEUDONYM_KEY": "s" * 40}), b"s" * 40)
            with self.assertRaises(PrivacyError):
                pseudonym_key(directory, environ={"DATA_PRISM_PSEUDONYM_KEY": "short"})


class ReportTest(unittest.TestCase):
    def test_the_finding_reads_in_plain_words(self):
        case = next(case for case in PRIVACY_CASES if case.name == "clinic_patients")
        _, report = _protect(case.build(np.random.default_rng(0), 300))
        finding, = privacy_findings(report)
        self.assertEqual((finding.engine, finding.task, finding.verdict), ("privacy", "data_readiness",
                                                                           "passed_with_warnings"))
        view = plain_view(finding)
        self.assertEqual(plain_problems(finding, view), [])
        self.assertIn("was replaced with codes before the analysis", view["headline"])
        self.assertIn("can point to one person", view["meaning"])
        self.assertEqual(privacy_findings({"columns": [], "redacted": [], "reidentification": None}), [])


class UploadTest(unittest.TestCase):
    """Through the application: nothing raw is kept, the page says what was done, the log records it."""

    def test_an_upload_with_personal_data(self):
        import web_app
        from src.core import audit_log

        rng = np.random.default_rng(2)
        rows = 200
        frame = pd.DataFrame({
            "order_date": pd.date_range("2025-01-01", periods=rows, freq="D").strftime("%Y-%m-%d"),
            "customer_email": [f"client{i}@shop.example" for i in rng.integers(0, 60, rows)],
            "channel": rng.choice(["web", "app"], rows),
            "revenue": np.round(rng.lognormal(3.5, 0.5, rows), 2),
        })
        raw = frame.to_csv(index=False).encode()
        with TemporaryDirectory() as state:
            upload_dir = Path(state) / "uploads"
            upload_dir.mkdir()
            previous = audit_log.configured()
            audit_log.configure(Path(state) / "audit" / "audit-log.jsonl")
            try:
                with mock.patch.dict(web_app.app.config, {"UPLOAD_FOLDER": str(upload_dir)}), \
                        mock.patch("vibedash.routes.save_session_data") as save, \
                        warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    client = web_app.app.test_client()
                    ready = client.post("/vibedash/readiness", data={"datafile": (io.BytesIO(raw), "orders.csv")},
                                        content_type="multipart/form-data").get_json()
                    contract = dict(ready["semantic_contract"], confirmed=True)
                    page = client.post("/vibedash/preview", content_type="multipart/form-data", data={
                        "prompt": "Why did revenue change in the latest period?",
                        "semantic_contract": json.dumps(contract), "datafile": (io.BytesIO(raw), "orders.csv"),
                    })
                html = page.get_data(as_text=True)
                self.assertEqual(page.status_code, 200)
                self.assertNotIn("@shop.example", json.dumps(ready))
                self.assertNotIn("@shop.example", html)
                self.assertIn("was replaced with codes before the analysis", html)
                stored = save.call_args.args[1]
                self.assertNotIn("@shop.example", json.dumps(stored, default=str))
                self.assertEqual(stored["audit_manifest"]["privacy"]["personal_data_kinds"], {"email": 1})
                for path in upload_dir.iterdir():  # the kept upload holds codes only
                    self.assertNotIn("@shop.example", path.read_text(encoding="utf-8"))
                verified = audit_log.configured().verify()
                self.assertEqual((verified["status"], verified["records"]), ("intact", 1))
                record, = audit_log.configured().records()
                self.assertEqual(record["event"], "analysis_completed")
                self.assertNotIn("@shop.example", json.dumps(record))
                self.assertTrue(record["actor"].startswith("actor_"))
                ready_state = client.get("/readyz").get_json()["privacy"]
                self.assertEqual(ready_state["personal_data_policy"], "mask")
                self.assertEqual(ready_state["external_ai"], "off")
                self.assertEqual(ready_state["audit_log"]["records"], 1)
            finally:
                audit_log._CONFIGURED["log"] = previous

    def test_charts_can_be_served_without_internet(self):
        import web_app

        with mock.patch.dict(web_app.app.config, {"DATA_PRISM_OFFLINE_ASSETS": True}):
            response = web_app.app.test_client().get("/vibedash/assets/plotly.min.js")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"plotly", response.data[:2000].lower())


if __name__ == "__main__":
    unittest.main()
