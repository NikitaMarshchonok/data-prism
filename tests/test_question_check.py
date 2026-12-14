"""Ask or stop before answering: the question check, its page texts, the routes and the report gate."""

import io
import unittest
import warnings

import numpy as np
import pandas as pd

from src.question_check import match_columns, measure_phrases
from vibedash import trust_cases
from vibedash.data_profile import profile_data
from vibedash.question_gate import check_upload, describe, message
from vibedash.task_router import route_task
from vibedash.two_level_report import build_two_level_report, report_in


def _sales(n=200, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n, freq="D"),
                         "channel": r.choice(["ads", "email", "organic"], n), "region": r.choice(["north", "south"], n),
                         "ad_spend": r.gamma(4, 25, n).round(2), "revenue": r.normal(300, 40, n).round(2),
                         "orders": r.poisson(20, n)})


def _check(frame, question):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return check_upload(frame, question)


class PhraseTest(unittest.TestCase):
    def test_the_measure_a_question_names(self):
        cases = {
            "Why did profit fall last month?": ["profit"],
            "What drives sales in the north?": ["sales"],
            "Which channel has the highest revenue?": ["revenue"],
            "Forecast revenue for the next 30 days": ["revenue"],
            "Почему упала прибыль?": ["прибыль"],
            "Что влияет на выручку в марте?": ["выручку"],
            "Is patient wait time increasing over time?": ["patient", "wait", "time"],
        }
        for question, words in cases.items():
            with self.subTest(question=question):
                self.assertIn(words, [found for _, found in measure_phrases(question)])

    def test_who_and_which_clauses_are_not_measures(self):
        self.assertEqual(measure_phrases("Predict which customers will churn"), [])
        self.assertEqual(measure_phrases("Give me an overview of this data"), [])

    def test_columns_match_by_stem_russian_word_and_synonym(self):
        columns = ["revenue", "ad_spend", "math_score", "reading_score", "Survived", "converted"]
        self.assertEqual(match_columns(["выручку"], columns), {"revenue": 1})
        self.assertEqual(set(match_columns(["score"], columns)), {"math_score", "reading_score"})
        self.assertEqual(max(match_columns(["math", "scores"], columns), key=match_columns(["math", "scores"], columns).get),
                         "math_score")
        self.assertIn("Survived", match_columns(["survival"], columns))
        self.assertIn("converted", match_columns(["conversion"], columns))


class CheckTest(unittest.TestCase):
    def test_a_measure_the_table_lacks_is_asked_about_with_the_question_rewritten(self):
        for question in ["Why did profit fall last month?", "Почему упала прибыль?"]:
            with self.subTest(question=question):
                check = _check(_sales(), question)
                self.assertEqual(check["status"], "ask")
                self.assertEqual(check["codes"], ["unknown_measure"])
                options = [option["question"] for option in check["items"][0]["options"]]
                self.assertTrue(any("revenue" in option for option in options), options)
                self.assertTrue(all("profit" not in option and "прибыль" not in option for option in options))

    def test_one_word_for_two_columns_is_asked_about(self):
        frame = _sales().rename(columns={"orders": "sales_units", "revenue": "sales_amount"})
        check = _check(frame, "What drives sales?")
        self.assertEqual(check["codes"], ["ambiguous_measure"])
        self.assertEqual({option["label"] for option in check["items"][0]["options"]}, {"sales_amount", "sales_units"})
        self.assertIn("What drives sales_amount?", [option["question"] for option in check["items"][0]["options"]])

    def test_groups_the_table_lacks(self):
        check = _check(_sales(), "Compare revenue in Paris and Berlin")
        self.assertEqual(check["codes"], ["unknown_group"])
        self.assertIn("Compare revenue across channel", [option["question"] for option in check["items"][0]["options"]])
        self.assertEqual(_check(_sales(), "Compare revenue in north and south")["status"], "answer")

    def test_a_period_outside_the_data_stops(self):
        check = _check(_sales(), "How did revenue change in 2019?")
        self.assertEqual((check["status"], check["codes"]), ("stop", ["period_outside"]))
        self.assertEqual(_check(_sales(), "How did revenue change in 2024?")["status"], "answer")

    def test_an_identifier_is_not_a_measure(self):
        frame = _sales().assign(customer_id=np.arange(200), plan=np.random.default_rng(1).choice(["a", "b"], 200))
        check = _check(frame, "What is the average customer_id by plan?")
        self.assertEqual((check["status"], check["codes"]), ("stop", ["identifier_measure"]))
        # one shared word does not make a question about the identifier
        staff = pd.DataFrame({"employee_id": np.arange(100), "salary": np.random.default_rng(2).normal(5e4, 5e3, 100),
                              "department": np.random.default_rng(3).choice(["a", "b"], 100)})
        self.assertEqual(_check(staff, "What affects employee satisfaction?")["codes"], ["unknown_measure"])

    def test_the_routers_questions_become_choices(self):
        self.assertEqual(_check(_sales(), "Is this good or bad?")["codes"], ["unclear_task"])
        several = _check(_sales(), "Forecast revenue and tell me what drives it")
        self.assertEqual(several["codes"], ["several_tasks"])
        self.assertIn("Forecast revenue", [option["question"] for option in several["items"][0]["options"]])
        self.assertEqual(_check(_sales(), "Did the price change increase revenue?")["codes"], ["missing_change_date"])
        churn = pd.DataFrame({"tenure": np.arange(100) % 30, "churned": np.arange(100) % 2})
        target = _check(churn, "Build a model to predict")
        self.assertEqual(target["codes"], ["missing_target"])
        self.assertEqual([option["question"] for option in target["items"][0]["options"]], ["Predict churned"])

    def test_clear_questions_go_through(self):
        for question in ["Does ad spend affect revenue?", "Which channel has the highest revenue?",
                         "Какой канал приносит больше выручки?", "Is revenue trending up over time?",
                         "Forecast revenue for the next 30 days", "Give me an overview of this data",
                         "Why did revenue fall?", "Что влияет на выручку?"]:
            with self.subTest(question=question):
                self.assertEqual(_check(_sales(), question)["status"], "answer")

    def test_development_traps_that_need_the_question_answered_first(self):
        """The ask traps of the development set ask, and the controls do not (no web app needed)."""
        for case in trust_cases.CASES:
            if case.expect not in {"ask", "answer"}:
                continue
            frame = case.build()
            with self.subTest(case=case.name):
                self.assertEqual(_check(frame, case.question)["status"], case.expect)


class RoutingAndFocusTest(unittest.TestCase):
    def test_a_new_version_on_split_data_is_read_as_the_test(self):
        r = np.random.default_rng(4)
        frame = pd.DataFrame({"visit_id": np.arange(3000), "group": r.choice(["control", "new_page"], 3000),
                              "signed_up": (r.random(3000) < 0.1).astype(int)})
        profile = profile_data(frame, prompt="Did the new page increase sign-ups?")
        route = route_task(profile, "Did the new page increase sign-ups?")
        self.assertEqual((route["task"], route["status"]), ("experiment", "routed"))

    def test_a_russian_question_names_english_columns(self):
        from src.analysis_context import build_analysis_context
        from src.column_semantics import profile_dataframe_columns
        frame = _sales()
        context = build_analysis_context("Какой канал приносит больше выручки?", frame.columns,
                                         profile_dataframe_columns(frame))
        self.assertEqual(context["focus_columns"], ["revenue"])
        self.assertEqual(context["group_columns"], ["channel"])
        plural = build_analysis_context("Does study time affect math scores?", ["math_score", "hours"],
                                        {"math_score": {"role": "measure"}, "hours": {"role": "measure"}})
        self.assertEqual(plural["focus_columns"], ["math_score"])


class TextTest(unittest.TestCase):
    def test_messages_in_both_languages(self):
        item = {"code": "ambiguous_measure", "values": {"phrase": "sales", "columns": ["a", "b"]}}
        self.assertEqual(message(item), "“sales” could mean “a” or “b”. Which one?")
        self.assertEqual(message(item, "ru"), "«sales» может означать «a» или «b». Какой из них?")
        period = {"code": "period_outside", "values": {"asked": [2019], "first": "2024-01-01", "last": "2024-12-31"}}
        self.assertIn("2019", message(period, "ru"))
        view = describe({"status": "stop", "codes": ["period_outside"], "items": [period]}, "ru")
        self.assertEqual(view["title"], "Эти данные не отвечают на этот вопрос")
        self.assertEqual(view["headline"], view["items"][0]["message"])
        self.assertEqual(describe({"status": "answer"})["status"], "answer")


class ReportGateTest(unittest.TestCase):
    def setUp(self):
        from vibedash.generator_bridge import generate_dashboard_data
        from vibedash.spec import parse_prompt_to_viz_spec
        frame = _sales()
        question = "Why did profit fall last month?"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.data = generate_dashboard_data(frame, parse_prompt_to_viz_spec(question, list(frame.columns)), prompt=question)

    def test_the_report_asks_instead_of_answering(self):
        report = self.data["two_level_report"]
        self.assertEqual(self.data["question_check"]["status"], "ask")
        self.assertEqual(report["gate"]["status"], "ask")
        self.assertEqual(report["answer"], [])
        self.assertIsNone(report["question_task"])
        self.assertEqual(report["headline"], "The data has no column for “profit”. Which column means it?")
        self.assertTrue(report["gate"]["not_the_answer"])
        russian = report_in(self.data, "ru")
        self.assertEqual(russian["headline"], "В данных нет столбца для «profit». Какой столбец это означает?")

    def test_the_result_page_shows_the_question_not_an_answer(self):
        from pathlib import Path
        from flask import Flask, render_template
        from vibedash.i18n import install as install_i18n
        from vibedash.spec import VizSpec
        root = Path(__file__).resolve().parents[1]
        app = Flask(__name__, template_folder=str(root / "templates"), static_folder=str(root / "static"))
        install_i18n(app)
        app.jinja_env.globals["levels_for"] = lambda dashboard: dashboard["two_level_report"]
        for endpoint in ["analysis_history", "decision_cases", "export", "audit_report", "index"]:
            app.add_url_rule("/" + endpoint, endpoint="vibedash." + endpoint, view_func=lambda: "")
        with app.test_request_context("/"):
            page = render_template("vibedash_evidence.html", dashboard_data=self.data, viz_spec=VizSpec(title="t"),
                                   filename="sales.csv", prompt="Why did profit fall last month?", session_id="s",
                                   export_mode=False)
        self.assertIn("question-gate-ask", page)
        self.assertIn("Before answering: one question", page)
        self.assertIn("Why did revenue fall last month?", page)
        self.assertNotIn('class="decision-banner"><div><small>Overview', page)

    def test_without_a_gate_the_report_is_unchanged(self):
        bundle = self.data["findings"]
        plain = build_two_level_report(bundle, {"status": "routed", "task": "describe", "source": "question"})
        gated = build_two_level_report(bundle, {"status": "routed", "task": "describe", "source": "question"},
                                       gate={"status": "answer", "codes": [], "items": []})
        self.assertEqual(plain["headline"], gated["headline"])
        self.assertEqual(gated["gate"]["status"], "answer")


class RouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import web_app
        cls.app = web_app.app
        cls.raw = _sales().to_csv(index=False).encode()

    def _post(self, url, question=None):
        data = {"datafile": (io.BytesIO(self.raw), "sales.csv")}
        if question is not None:
            data["prompt"] = question
        with self.app.test_client() as client, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return client.post(url, content_type="multipart/form-data", data=data)

    def test_the_data_check_carries_the_question_check(self):
        response = self._post("/vibedash/readiness", "Why did profit fall?")
        self.assertEqual(response.status_code, 200)
        check = response.get_json()["question_check"]
        self.assertEqual((check["status"], check["codes"]), ("ask", ["unknown_measure"]))
        self.assertTrue(check["items"][0]["message"])
        self.assertNotIn("question_check", self._post("/vibedash/readiness").get_json())

    def test_the_question_check_endpoint(self):
        response = self._post("/vibedash/question-check", "How did revenue change in 2019?")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["question_check"]["status"], "stop")
        self.assertEqual(self._post("/vibedash/question-check", "Does ad spend affect revenue?")
                         .get_json()["question_check"]["status"], "answer")
        with self.app.test_client() as client:
            self.assertEqual(client.post("/vibedash/question-check", data={"prompt": "x"}).status_code, 400)


class ScoreTest(unittest.TestCase):
    def test_the_score_reads_what_the_person_sees(self):
        ask = trust_cases.CASES[0]
        self.assertEqual(trust_cases.score(ask, {"status": "ask", "codes": ["unknown_measure"]}, {"stage": "answer"}), "right")
        self.assertEqual(trust_cases.score(ask, None, {"stage": "answer", "headline": "Revenue rose."}), "wrong")
        self.assertEqual(trust_cases.score(ask, None, {"stage": "readiness"}), "safe")
        control = next(case for case in trust_cases.CASES if case.name == "ctl_compare")
        self.assertEqual(trust_cases.score(control, {"status": "ask"}, {}), "over_cautious")
        leak = next(case for case in trust_cases.CASES if case.name == "target_leak")
        self.assertEqual(trust_cases.score(leak, None, {"stage": "answer", "gate": {"status": "limit", "codes": ["target_leak"]}}),
                         "right")


if __name__ == "__main__":
    unittest.main()
