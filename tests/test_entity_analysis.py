"""Check which side of grouping each condition belongs on, including the web handoff."""

from contextlib import closing
from html import escape
import json
import random
import sqlite3
import unittest

import pandas as pd

from evaluate_business_exam import score
from evaluate_business_exam_v2 import frozen
from evaluate_cross_domain import ask
from src.direct_answers import calculate
from vibedash.direct_answers import direct_finding, wording
from vibedash.i18n import catalog
from vibedash.question_gate import check_upload, message
from vibedash.two_level_report import two_levels


class EntityAnalysisTests(unittest.TestCase):
    def setUp(self):
        # March totals per project: +10, -20, 0, +5, -30. April reverses A.
        self.projects = pd.DataFrame({
            "ProjectID": ["private-" + c for c in "AABBCCDDEA"],
            "Date": ["2026-03-16"] * 9 + ["2026-04-01"],
            "Region": ["East"] * 4 + ["West"] * 5 + ["East"],
            "Cost": [90, 20, 65, 15, 70, 30, 45, 60, 70, 10],
            "Budget": [60, 40, 50, 50, 40, 60, 50, 50, 100, 50],
        }, index=[2, 1, 1, 4, 5, 6, 5, 0, 1, 9])
        self.exams = pd.DataFrame({
            "StudentID": ["private-" + c for c in "AAABBBCCDD"],
            "Campus": ["East", "West", "West", "West", "East", "East", "West", "West", "East", "East"],
            "Score": [60, 80, 40, 45, 80, 75, 50, 49, 70, 35],
            "PassMark": [60, 70, 50, 60, 75, 75, 65, 60, 70, 65],
        })
        # Averages of daily percentages would incorrectly qualify the first campaign.
        self.ads = pd.DataFrame({
            "CampaignID": ["private-" + c for c in "AABBCCDD"],
            "Region": ["East"] * 4 + ["West"] * 4,
            "Clicks": [1, 0, 10, 0, 0, 0, 6, 6],
            "Impressions": [1, 99, 50, 50, 75, 25, 50, 50],
        })

    def answer(self, frame, question):
        gate = check_upload(frame, question)
        self.assertEqual(gate["status"], "answer", (question, gate))
        answer = gate["direct_answer"]
        plan = json.loads(json.dumps(gate["calculation"], allow_nan=False))
        self.assertEqual(calculate(frame, plan), answer)
        self.assertNotIn("private-", json.dumps(answer, allow_nan=False))
        for language in ("en", "ru"):
            view = two_levels(direct_finding(answer), direct=answer, language=language)
            self.assertTrue(view["verified"], (question, language, view["problems"]))
            self.assertEqual(len(view["plain"]["meaning"].splitlines()), 3)
        return answer

    def withheld(self, frame, question, code=None, **kwargs):
        gate = check_upload(frame, question, **kwargs)
        self.assertIn(gate["status"], {"ask", "stop"}, gate)
        self.assertNotIn("direct_answer", gate)
        if code:
            self.assertEqual(gate["codes"], [code])
        for language in ("en", "ru"):
            self.assertTrue(message(gate["items"][0], language))
        return gate

    def test_filter_net_within_project_then_count(self):
        for question in ("How many projects went over budget in March 2026?",
                         "Count ProjectID where total Cost > total Budget in March 2026",
                         "Сколько проектов превысили бюджет за март 2026 года?"):
            for table in (self.projects, self.projects.iloc[::-1, ::-1]):
                with self.subTest(question=question):
                    answer = self.answer(table, question)
                    self.assertEqual((answer["used"], answer["total"], answer["unit"]), (9, 10, "count"))
                    self.assertEqual(answer["rows"], [dict(label="", count=9, value=2, entities=5,
                                                          qualified=2, left_total=465, right_total=500,
                                                          qualified_difference=15)])
        all_rows = self.answer(self.projects, "How many projects exceeded their budget after accounting for savings across all departments?")
        self.assertEqual(all_rows["rows"][0]["value"], 1)
        excess = self.answer(self.projects.iloc[:9], "Total budget overrun across projects")
        self.assertEqual((excess["unit"], excess["rows"][0]["value"]), ("currency", 15))

    def test_segment_denominators_and_ties(self):
        question = "What percentage of projects were over budget in March 2026 by Region?"
        answer = self.answer(self.projects, question)
        self.assertEqual(answer["unit"], "percent")
        east, west = answer["rows"]
        self.assertEqual((east["label"], east["numerator"], east["denominator"], east["value"]), ("East", 1, 2, 50))
        self.assertEqual((west["label"], west["numerator"], west["denominator"]), ("West", 1, 3))
        self.assertAlmostEqual(west["value"], 100/3)
        best = self.answer(self.projects, "Which region had the highest share of projects over budget in March 2026?")
        self.assertEqual(best["rows"], [east])
        tied = self.answer(self.projects, "Which region had the most projects over budget in March 2026?")
        self.assertEqual({row["label"] for row in tied["rows"]}, {"East", "West"})
        zero = self.answer(self.projects, "Count ProjectID with total Cost minus total Budget above 5 by Region")
        self.assertEqual([row["value"] for row in zero["rows"]], [0, 0])

    def test_strict_threshold_on_margin_uses_decimal_totals(self):
        frame = self.projects.rename(columns={"Budget": "Revenue", "ProjectID": "CustomerID"})
        frame = frame.assign(Revenue=[.1, .2] * 5, Cost=[.05] * 10)
        for op, expected in ((">", 0), (">=", 4)):
            answer = self.answer(frame, f"Count CustomerID with total Revenue - Cost {op} 0.20 in March 2026")
            self.assertEqual(answer["rows"][0]["value"], expected)

    def test_compare_each_attempt_before_counting_students(self):
        answer = self.answer(self.exams, "How many students passed at least two exams?")
        row = answer["rows"][0]
        self.assertEqual((row["matching_rows"], row["entities"], row["value"]), (5, 4, 2))
        strict = self.answer(self.exams, "Count StudentID with at least 2 rows where Score > PassMark")
        self.assertEqual(strict["rows"][0]["value"], 0)
        # A has one pass on each campus. B has two on the same campus.
        split = self.answer(self.exams, "How many students passed at least two exams by Campus?")
        self.assertEqual({r["label"]: r["value"] for r in split["rows"]}, {"East": 1, "West": 0})

    def test_numeric_row_threshold_and_population_are_separate(self):
        question = "Share of StudentID with at least 2 rows where Score >= 60 for East"
        row = self.answer(self.exams, question)["rows"][0]
        self.assertEqual((row["count"], row["matching_rows"], row["numerator"], row["denominator"]), (5, 4, 1, 3))
        self.withheld(self.exams, question.replace("60", "60%"))

    def test_repeated_attempts_are_not_distinct_exams(self):
        question = "How many students passed at least two exams?"
        exams = self.exams.assign(ExamID=list("1231231212"))
        self.assertEqual(self.answer(exams, question)["rows"][0]["value"], 2)
        exams.loc[1, "ExamID"] = "1"
        self.withheld(exams, question, "metric_grain")
        attempts = self.answer(exams, "Count StudentID with at least 2 rows where Score >= PassMark")
        self.assertEqual(attempts["rows"][0]["value"], 2)

    def test_only_explicit_missing_score_policy_excludes_rows(self):
        frame = self.exams.copy()
        frame.loc[1, "Score"] = None
        question = "Across both campuses how many students passed at least two exams?"
        self.withheld(frame, question, "metric_incomplete")
        question += " Ignore attempts without a grade."
        answer = self.answer(frame, question)
        self.assertEqual((answer["matched"], answer["used"], answer["skipped"]), (10, 9, 1))
        self.assertEqual(answer["rows"][0]["value"], 1)
        self.assertIn("Excluded 1", wording(answer)[1])
        self.withheld(frame.assign(Campus="East"), question)
        frame.loc[3, "PassMark"] = None
        self.withheld(frame, question, "metric_incomplete")

    def test_pooled_rates_then_share_of_campaigns(self):
        question = "What percentage of campaigns had a click-through rate above 10%?"
        row = self.answer(self.ads, question)["rows"][0]
        self.assertEqual((row["left_total"], row["right_total"]), (23, 400))
        self.assertEqual((row["numerator"], row["denominator"], row["value"]), (1, 4, 25))
        count = self.answer(self.ads, "Count CampaignID with rate of Clicks / Impressions >= 10% by Region")
        self.assertEqual({row["label"]: row["value"] for row in count["rows"]}, {"East": 1, "West": 1})
        self.withheld(self.ads.assign(Impressions=[1, 99, 50, 50, 0, 0, 50, 50]), question, "business_denominator")
        self.withheld(self.ads.assign(Clicks=5), question, "share_invalid")
        self.withheld(self.ads, question.replace("10%", "10"))

    def test_ambiguous_grain_inputs_and_unsupported_steps(self):
        question = "How many projects exceeded their budget?"
        repeated = self.projects.assign(Budget=50)
        gate = self.withheld(repeated, question, "budget_grain")
        self.assertEqual(gate["status"], "ask")
        self.answer(repeated, "Count ProjectID with total Cost > total Budget")
        self.withheld(self.projects.assign(Spend=self.projects.Cost), question, "metric_column")
        self.withheld(self.projects.assign(ProjectKey=self.projects.ProjectID), question, "metric_column")
        self.withheld(self.projects.assign(Currency=["USD", "EUR"] * 5), question, "mixed_currency")
        self.withheld(self.projects, question, "business_units", profiles={"Cost": {"unit": "ratio"}})
        self.withheld(self.projects, "How many projects exceeded their budget excluding taxes?")
        self.withheld(self.projects, "Count ProjectID where total Cost > total Budget where Team = Nowhere")
        self.withheld(self.projects, "Count ProjectID where total Cost > total Budget and delete missing rows")
        missing = self.projects.copy()
        missing.iloc[-1, 0] = None
        self.withheld(missing, question, "metric_incomplete")
        self.answer(missing, "How many projects exceeded their budget in March 2026?")

    def test_prompts_and_web_results(self):
        import web_app
        with web_app.app.test_client() as client:
            en = client.get("/vibedash/").get_data(as_text=True)
            ru = client.get("/vibedash/?lang=ru").get_data(as_text=True)
        for frame, question in ((self.projects, "How many projects exceeded their budget?"),
                                (self.exams, "How many students passed at least two exams?")):
            translated = catalog("ru")[question]
            for page, prompt in ((en, question), (ru, translated)):
                self.assertIn(f'data-prompt="{escape(prompt)}"', page)
            answer = self.answer(frame, question)
            self.assertEqual(self.answer(frame, translated), answer)
            self.assertIn("Учтено строк", wording(answer, "ru")[1])
            reply = ask(frame.to_csv(index=False).encode(), question)
            self.assertEqual((reply["preflight"], reply["status"]), ("answer", "answer"))
            self.assertEqual(reply["direct"]["rows"], answer["rows"])
            self.assertEqual(reply["headline"], wording(answer)[0])

    def test_plans_against_sql_on_independent_tables(self):
        cases = [
            ("How many projects went over budget in March 2026 by Region?",
             """SELECT Region, SUM(c > b) FROM (
                    SELECT Region, ProjectID, SUM(Cost) c, SUM(Budget) b FROM t
                    WHERE Date LIKE '2026-03-%' GROUP BY Region, ProjectID
                ) GROUP BY Region"""),
            ("Share of ProjectID with total Cost - Budget above 40 by Region",
             """SELECT Region, AVG(gap > 40) * 100 FROM (
                    SELECT Region, ProjectID, SUM(Cost - Budget) gap FROM t GROUP BY Region, ProjectID
                ) GROUP BY Region"""),
            ("Count ProjectID with at least 2 rows where Cost > Budget by Region",
             """SELECT Region, SUM(n >= 2) FROM (
                    SELECT Region, ProjectID, SUM(Cost > Budget) n FROM t GROUP BY Region, ProjectID
                ) GROUP BY Region"""),
            ("What percentage of campaigns had a CTR above 10% by Region?",
             """SELECT Region, AVG(c * 10 > i) * 100 FROM (
                    SELECT Region, CampaignID, SUM(Clicks) c, SUM(Impressions) i FROM t GROUP BY Region, CampaignID
                ) GROUP BY Region"""),
            ("Total budget overrun across projects",
             """SELECT '', SUM(MAX(0, gap)) FROM (
                    SELECT ProjectID, SUM(Cost - Budget) gap FROM t GROUP BY ProjectID
                )"""),
        ]
        columns = ["Date", "Region", "ProjectID", "Cost", "Budget", "CampaignID", "Clicks", "Impressions"]
        for seed in range(77123, 77143):
            rng = random.Random(seed)
            rows = []
            for _ in range(120):
                impressions = rng.randrange(10, 400)
                rows.append([f"2026-{rng.choice(['03', '04'])}-{rng.randint(1, 28):02}",
                             rng.choice(["East", "West", "North"]), f"P{rng.randrange(14):02}",
                             rng.randint(30, 130), rng.randint(30, 130), f"C{rng.randrange(20):02}",
                             rng.randint(0, impressions // 5), impressions])
            frame = pd.DataFrame(rows, columns=columns)
            with closing(sqlite3.connect(":memory:")) as conn:
                frame.to_sql("t", conn, index=False)
                for question, query in cases:
                    with self.subTest(seed=seed, question=question):
                        expected = dict(conn.execute(query))
                        gate = check_upload(frame, question)
                        self.assertEqual(gate["status"], "answer", gate)
                        actual = {r["label"]: r["value"] for r in gate["direct_answer"]["rows"]}
                        self.assertEqual(actual.keys(), expected.keys())
                        for label, value in expected.items():
                            self.assertAlmostEqual(actual[label], value)

    def test_known_exam_replays(self):
        inputs, manifest = frozen()
        for case in manifest["cases"]:
            if case["name"] in {"construction_08", "education_08"}:
                with self.subTest(case=case["name"]):
                    reply = ask(inputs[case["domain"]], case["question"])
                    self.assertEqual(score(case, reply), ("correct", ""), reply)
