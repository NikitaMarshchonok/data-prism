"""The change reported to the user reconciles to both monthly totals."""

import io
import json
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from vibedash.generator_bridge import generate_dashboard_data
from vibedash.question_gate import check_upload
from vibedash.spec import VizSpec
from vibedash.two_level_report import report_in


QUESTION = "Why did revenue fall last month? Show the change by segment."


def sales():
    return pd.DataFrame({
        "Month": ["2025-01", "2025-02"] * 3,
        "Segment": ["Stores", "Stores", "Online", "Online", "Partners", "Partners"],
        "Revenue": [1500, 900, 1200, 1000, 300, 500],
    })


class MonthlyBreakdownTests(unittest.TestCase):
    def test_both_languages_request_the_same_numbers(self):
        for question in [
            QUESTION, "Why did revenue drop?", "Which segments contributed most to the revenue decline?",
            "Why did monthly revenue fall? Show each segment's contribution.",
            "Какой вклад внес каждый сегмент в падение выручки?",
            "Why did revenue fall by segment in February 2025 vs January 2025?",
            "Почему упала выручка в прошлом месяце? Покажи вклад каждого сегмента.",
            "Объясни почему упала выручка с конкретными цифрами по каждому сегменту",
            "Почему снизилась выручка по сегментам в 2025-02 по сравнению с 2025-01?",
            "Почему упала выручка с января по февраль 2025 по сегментам?",
        ]:
            with self.subTest(question=question):
                result = check_upload(sales(), question)
                self.assertIn("direct_answer", result, result)
                answer = result["direct_answer"]
                self.assertEqual((answer["prior"], answer["current"]), ("2025-01", "2025-02"))
                self.assertEqual((answer["before"], answer["after"], answer["change"]), (3000, 2400, -600))
                self.assertEqual((answer["losses"], answer["gains"], answer["relative_change"]), (800, 200, -0.2))
                self.assertEqual([row["contribution"] for row in answer["rows"]], [-600, -200, 200])
                self.assertEqual([row["loss_share"] for row in answer["rows"]], [0.75, 0.25, None])
                json.dumps(answer, allow_nan=False)

    def test_new_lost_missing_and_flat_segments_are_preserved(self):
        frame = sales()
        frame["Segment"] = ["Lost", "New", None, None, "Other", "Other"]
        frame["Revenue"] = [100.11, 100.11, 0.10, 0.10, 0.20, 0.20]
        answer = check_upload(frame, QUESTION)["direct_answer"]
        rows = {row["segment"]: row for row in answer["rows"]}
        self.assertEqual(answer["change"], 0)
        self.assertEqual(rows["(missing)"]["before"], 0.10)
        self.assertTrue(rows["Lost"]["absent_after"])
        self.assertTrue(rows["New"]["absent_before"])
        self.assertIsNone(rows["New"]["relative_change"])
        self.assertEqual(rows["Other"]["contribution"], 0)

    def test_russian_columns_and_a_missing_group_name_collision(self):
        frame = sales().rename(columns={"Segment": "Канал", "Revenue": "Выручка", "Month": "Дата"})
        frame["Канал"] = ["(missing)", "(missing)", None, None, "Магазины", "Магазины"]
        answer = check_upload(frame, "Почему упала выручка по каналам?")["direct_answer"]
        self.assertEqual(answer["group"], "Канал")
        self.assertEqual(len(answer["rows"]), 3)

    def test_growth_and_zero_baseline_do_not_invent_a_drop_or_percentage(self):
        frame = sales().assign(Revenue=[0, 100, 0, 150, 0, 0])
        answer = check_upload(frame, QUESTION)["direct_answer"]
        self.assertIsNone(answer["relative_change"])
        self.assertEqual(answer["change"], 250)
        self.assertEqual(answer["losses"], 0)

    def test_every_group_is_retained_and_only_the_named_group_is_used(self):
        frame = pd.concat([sales().assign(Segment=lambda f: f.Segment + str(i)) for i in range(6)],
                          ignore_index=True)
        frame["Region"] = ["West", "West", "East", "East", "East", "East"] * 6
        result = check_upload(frame, QUESTION)["direct_answer"]
        self.assertEqual(len(result["rows"]), 18)
        self.assertEqual(sum(r["contribution"] for r in result["rows"]), result["change"])
        by_region = check_upload(frame, "Почему упала выручка по регионам?")["direct_answer"]
        self.assertEqual(by_region["group"], "Region")
        self.assertEqual(len(by_region["rows"]), 2)
        self.assertEqual(by_region["change"], result["change"])

    def test_explicit_months_and_year_over_year_override_the_default(self):
        frame = pd.concat([sales(), sales().assign(Month=["2026-01", "2026-02"] * 3,
                                                   Revenue=[90, 30, 45, 10, 10, 55])], ignore_index=True)
        for question, delta in [("Why did revenue fall by segment in 2025-02?", -600),
                                ("Why did revenue fall by segment year over year?", 95 - 2400)]:
            self.assertEqual(check_upload(frame, question)["direct_answer"]["change"], delta)
        self.assertEqual(check_upload(frame, "Why did revenue fall in February by segment?")["status"], "ask")

    def test_daily_data_excludes_partial_tail_and_blocks_holes(self):
        dates = pd.date_range("2024-12-01", "2025-02-10")
        frame = pd.DataFrame({"Date": dates, "Region": ["East", "West"] * 36, "Revenue": dates.month * 10})
        question = "What drove the revenue decline by region last month?"
        answer = check_upload(frame, question)["direct_answer"]
        self.assertEqual((answer["prior"], answer["current"], answer["used"]), ("2024-12", "2025-01", 62))
        self.assertEqual(check_upload(frame.drop(40), question)["codes"], ["revenue_coverage"])
        self.assertEqual(check_upload(frame, "Why did revenue fall in 2025-02 by region?")["codes"],
                         ["revenue_coverage"])

    def test_shorter_month_and_flat_daily_revenue(self):
        dates = pd.date_range("2025-01-01", "2025-02-28")
        frame = pd.DataFrame({"Date": dates, "CustomerSegment": ["A", "B"] * 29 + ["A"], "Revenue": 100})
        result = check_upload(frame, "Why did revenue drop by customer segment?")
        self.assertEqual(result["direct_answer"]["daily"], [100, 100])
        self.assertEqual(result["direct_answer"]["change"], -300)

    def test_unclear_column_prompts_preserve_the_comparison(self):
        frame = sales().rename(columns={"Segment": "Plan"}).assign(Region=["West", "East"] * 3)
        check = check_upload(frame, QUESTION)
        self.assertEqual(check["codes"], ["group_column"])
        for option in check["items"][0]["options"]:
            answer = check_upload(frame, option["question"])["direct_answer"]
            self.assertEqual(answer["group"], option["label"])
        measures = sales().rename(columns={"Revenue": "GrossRevenue"}).assign(NetRevenue=[80, 10, 30, 50, 20, 60])
        check = check_upload(measures, QUESTION)
        self.assertEqual(check["codes"], ["ambiguous_measure"])
        for option in check["items"][0]["options"]:
            answer = check_upload(measures, option["question"])["direct_answer"]
            self.assertEqual(answer["measure"], option["label"])

    def test_unusable_data_and_unsupported_filters_do_not_give_a_total(self):
        for frame, question, code in [
            (sales().assign(Currency=["USD", "EUR"] * 3), QUESTION, "mixed_currency"),
            (sales().assign(Revenue=[1, 2, 3, 4, None, 6]), QUESTION, "revenue_amounts"),
            (sales().rename(columns={"Revenue": "RevenuePerUser"}), QUESTION, "revenue_metric"),
            (sales(), "Why did revenue drop in Europe by segment?", "revenue_scope"),
            (sales(), "Why did revenue fall last week by segment?", "revenue_scope"),
            (sales(), "Why did revenue drop by region?", "group_column"),
            (sales(), "Why did revenue drop by segment in 2023-11?", "revenue_coverage"),
        ]:
            with self.subTest(question=question, code=code):
                result = check_upload(frame, question)
                self.assertEqual(result["codes"], [code])
                self.assertNotIn("direct_answer", result)


class ReportTests(unittest.TestCase):
    def test_report_survives_storage_and_translation(self):
        dashboard = generate_dashboard_data(sales(), VizSpec(title="Revenue"), prompt=QUESTION)
        for language, total in [("en", "3,000"), ("ru", "3 000")]:
            report = report_in(dashboard, language)
            self.assertIn(total, report["headline"])
            self.assertIn("-20%", report["headline"])
            self.assertEqual(report["question_task"], "change_drivers")
            self.assertEqual(len(report["answer"]), 1)
            card = report["answer"][0]
            self.assertTrue(card["verified"], card["problems"])
            self.assertIn("Stores", card["plain"]["meaning"])
            self.assertIn("800", card["plain"]["meaning"])
            self.assertIn("75%", card["plain"]["meaning"])
            self.assertTrue(card["plain"]["caveat"])
            self.assertEqual(report["revenue_change"]["rows"][0]["loss_share"], "75%")

    def test_web_preview_displays_the_breakdown_only_for_full_tables(self):
        import web_app

        frame = pd.concat([sales()] * 10, ignore_index=True).assign(order_id=range(60))
        frame.loc[frame.Segment.eq("Online"), "Segment"] = "<Online>"
        content = frame.to_csv(index=False).encode()

        def upload():
            return {"prompt": QUESTION, "datafile": (io.BytesIO(content), "revenue.csv")}

        with (TemporaryDirectory() as folder, patch.dict(web_app.app.config, {"UPLOAD_FOLDER": folder}),
              patch("vibedash.routes.save_session_data") as saved, web_app.app.test_client() as client):
            ready = client.post("/vibedash/readiness", data=upload()).get_json()
            contract = json.dumps(dict(ready["semantic_contract"], confirmed=True))
            for limit in (100, 40):
                with patch.dict(web_app.app.config, {"MAX_ROWS_PREVIEW": limit}):
                    page = client.post("/vibedash/preview", data=dict(upload(), semantic_contract=contract))
                    self.assertEqual(page.status_code, 200)
                    report = saved.call_args.args[1]["dashboard_data"]["two_level_report"]
                    html = page.get_data(as_text=True)
                    if limit == 100:
                        self.assertIn('id="revenue-change-heading"', html)
                        self.assertIn("&lt;Online&gt;", html)
                        self.assertIn("-6,000", html)
                        self.assertIn("75%", html)
                    else:
                        self.assertFalse(report["answer"])
                        self.assertNotIn('id="revenue-change-heading"', html)


if __name__ == "__main__":
    unittest.main()
