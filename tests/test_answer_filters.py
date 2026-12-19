"""Check population identity, boundary conditions and user-visible scope."""

import io
import json
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src.answer_filters import filter_rows
from src.direct_answers import calculate, parse_calculation
from vibedash.cross_domain_cases import csv_bytes, tables
from vibedash.question_gate import check_upload
from vibedash.spec import parse_prompt_to_viz_spec
from vibedash.two_level_report import report_in


class AnswerFilterTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "Date": pd.to_datetime(["2024-01-31 23:59", "2024-02-01 00:00", "2024-02-15 12:00",
                                    "2024-02-29 23:59", "2024-03-01 00:00", None] * 4),
            "Region": ["South", "North East", "North East", "North East", "North East", None] * 4,
            "Plan": ["Basic", "Pro", "Plus", "Pro", "Pro", "Plus"] * 4,
            "Revenue": [4.0, 8.0, 16.0, 32.0, 64.0, 128.0] * 4,
            "CustomerCount": [2, 12, 10, 13, 14, 15] * 4,
            "RefundRate": [0.01, 0.05, 0.08, 0.03, 0.07, 0.02] * 4,
        }, index=range(90, 114))

    def selected(self, question, expected, frame=None):
        frame = self.frame if frame is None else frame
        check = check_upload(frame, question)
        self.assertEqual(check["status"], "answer", check)
        plan = json.loads(json.dumps(check["calculation"]))
        subset = filter_rows(frame, plan["filters"])
        self.assertEqual(list(subset.index), [90 + i + j * 6 for j in range(4) for i in expected])
        result = calculate(frame, plan)
        self.assertEqual((result["matched"], result["total"]), (4 * len(expected), 24))
        return result

    def test_one_population_for_dates_categories_thresholds_and_groups(self):
        original = self.frame.copy()
        question = "Total Revenue in North East by Plan in February 2024 with CustomerCount >= 10"
        result = self.selected(question, [1, 2, 3])
        self.assertEqual([(r["label"], r["value"]) for r in result["rows"]], [("Pro", 160), ("Plus", 64)])
        self.selected("Сумма выручки за февраль 2024 где Plan = Pro и CustomerCount больше 12", [3])
        self.selected("Top 1 Plans by Revenue for North East in 2024-02", [1, 2, 3])
        self.assertIsNone(calculate(self.frame, parse_calculation(question)))
        pd.testing.assert_frame_equal(original, self.frame)

    def test_calendar_edges_and_named_date_column(self):
        for scope, expected in [
            ("between 2024-02-01 and 2024-02-29", [1, 2, 3]),
            ("from 2024-02 to 2024-03", [1, 2, 3, 4]),
            ("с 2024-02-15 по 2024-02-29", [2, 3]),
            ("on 2024-02-29", [3]), ("in 2024", [0, 1, 2, 3, 4]),
        ]:
            with self.subTest(scope=scope):
                self.selected("Total Revenue " + scope, expected)
        frame = self.frame.assign(PostedDate=self.frame.Date + pd.Timedelta(days=1))
        self.assertEqual(check_upload(frame, "Total Revenue in 2024-02")["codes"], ["filter_date"])
        self.selected("Total Revenue where PostedDate = 2024-02", [0, 1, 2], frame)

    def test_year_and_month_labels_cannot_answer_daily_questions(self):
        for fmt in ("%Y", "%Y-%m"):
            frame = self.frame.assign(Date=self.frame.Date.dt.strftime(fmt))
            profile = {"roles": {"Date": "temporal", "Revenue": "measure"}}
            question = "Total Revenue on 2024-01-01"
            gate = check_upload(frame, question, profile=profile, route={"calculation": parse_calculation(question)})
            self.assertEqual(gate["codes"], ["filter_date"])

    def test_thresholds_units_and_year_like_amounts(self):
        for scope, expected in [
            ("with at least 12 CustomerCount", [1, 3, 4, 5]),
            ("where CustomerCount > 12 and CustomerCount <= 14", [3, 4]),
            ("where CustomerCount between 12 and 14 in 2024", [1, 3, 4]),
            ("where CustomerCount < 12", [0, 2]),
            ("where CustomerCount = 12", [1]),
            ("where Revenue < 2021", [0, 1, 2, 3, 4, 5]),
            ("where RefundRate >= 5%", [1, 2, 4]),
            ("where Plan = Plus or Basic", [0, 2, 5]),
            ("where (Plan = Plus or Plan = Pro) and CustomerCount >= 12", [1, 3, 4, 5]),
            ("where Region != South", [1, 2, 3, 4]),
        ]:
            with self.subTest(scope=scope):
                self.selected("Total Revenue " + scope, expected)
        self.selected("Total Revenue where RefundRate >= 5%", [1, 2, 4],
                      self.frame.assign(RefundRate=self.frame.RefundRate * 100))

    def test_missing_values_are_separate_from_filter_exclusions(self):
        frame = self.frame.astype({"CustomerCount": float})
        frame.loc[91, "Revenue"] = None
        frame.loc[frame.CustomerCount == 15, "CustomerCount"] = float("inf")
        result = self.selected("Average Revenue where Plan = Pro", [1, 3, 4], frame)
        self.assertEqual(result["used"], 11)
        self.assertEqual(check_upload(frame, "Total Revenue where CustomerCount > 14")["codes"], ["filter_empty"])

    def test_never_silently_remove_a_condition(self):
        frame = self.frame.assign(Other=self.frame.Plan, CustomerID=range(24))
        ambiguous = check_upload(frame, "Total Revenue for Pro")
        self.assertEqual(ambiguous["codes"], ["filter_ambiguous"])
        self.assertEqual(ambiguous["items"][0]["values"]["columns"], ["Plan", "Other"])
        for suffix in ["for Pro", "where Region = Pro", "in North", "for North East and Unknown",
                       "for North East or South in 2024", "where Plan = Pro or Region = South",
                       "where Region != Unknown", "where Plan != Pro or Plus", "where Plan = Plus and (Region = South",
                       "where CustomerID >= 5", "where CustomerCount > 11 and", "where CustomerCount > 5%",
                       "where RefundRate > 0.05", "in February", "on 2024-02-30",
                       "from 2024-02 to 2024-01", "in 2024-02 except weekends", "where Revenue > 0 or 1=1"]:
            with self.subTest(suffix=suffix):
                gate = check_upload(frame, "Total Revenue " + suffix)
                self.assertEqual(gate["status"], "ask", gate)
                self.assertNotIn("calculation", gate)
        self.selected("Total Revenue where Other = Pro", [1, 3, 4], frame)
        for suffix, code in [("in 2024-04", "period_outside"), ("for South in 2024-02", "filter_empty"),
                             ("where CustomerCount > 100", "filter_empty")]:
            check = check_upload(self.frame, "Total Revenue " + suffix)
            self.assertEqual((check["status"], check["codes"]), ("stop", [code]))

    def test_clarification_preserves_conditions(self):
        question = "Top 2 Plans by Revenue where Revenue > 10 in February 2024"
        # Opening an ambiguous operation must preserve the same numeric column in the predicate.
        frame = self.frame.rename(columns={"Revenue": "Metric"})
        gate = check_upload(frame, question.replace("Revenue", "Metric"))
        self.assertEqual(gate["codes"], ["ambiguous_operation"])
        for choice in gate["items"][0]["options"]:
            self.assertIn("where Metric > 10 in February 2024", choice["question"])
            self.assertEqual(len(check_upload(frame, choice["question"])["calculation"]["filters"]), 2)

    def test_chart_generation_cannot_preselect_the_population(self):
        spec = parse_prompt_to_viz_spec("Total Revenue for Pro in 2024", list(self.frame), dataframe=self.frame)
        self.assertFalse(any(f.values or f.where for f in spec.filters))

    def test_web_report_shows_population_in_both_languages_and_holds_partial_tables(self):
        import web_app
        raw = csv_bytes(tables()["support"])
        question = "Median ResponseMinutes for Urgent tickets in February 2025"

        def upload():
            return {"prompt": question, "datafile": (io.BytesIO(raw), "tickets.csv")}

        with (TemporaryDirectory() as folder, patch.dict(web_app.app.config, {"UPLOAD_FOLDER": folder}),
              patch("vibedash.routes.save_session_data") as save, web_app.app.test_client() as client):
            ready = client.post("/vibedash/readiness", data=upload()).get_json()
            self.assertEqual(ready["question_check"]["status"], "answer")
            contract = json.dumps(dict(ready["semantic_contract"], confirmed=True))
            for limit in (300, 200, 100):
                with patch.dict(web_app.app.config, {"MAX_ROWS_PREVIEW": limit}):
                    response = client.post("/vibedash/preview", data=dict(upload(), semantic_contract=contract))
                    self.assertEqual(response.status_code, 200)
                    dashboard = save.call_args.args[1]["dashboard_data"]
                    report = dashboard["two_level_report"]
                    if limit < 236:
                        self.assertEqual(report["gate"]["codes"], ["partial_table"])
                        self.assertFalse(report["filter_note"])
                        self.assertFalse(report["answer"])
                        continue
                    section = response.get_data(as_text=True).split('id="answer-heading"')[1].split("</section>")[0]
                    for phrase in ("Priority = “Urgent”", "2025-02-01 through 2025-02-28",
                                   "56 of 236 rows matched", "— 19."):
                        self.assertIn(phrase, section)
                    self.assertIn("56 из 236", report_in(dashboard, "ru")["filter_note"])
                    self.assertNotIn("were excluded", report["answer"][0]["plain"]["meaning"])
