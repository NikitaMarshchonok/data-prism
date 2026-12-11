import json
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from flask import Flask, render_template
from vibedash.i18n import install as install_i18n

from src.core.contract import Check, ContractError, Effect, Finding, bundle
from vibedash.audit_report import build_audit_report_context
from vibedash.data_profile_cases import CASES
from vibedash.findings import statistical_findings
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.spec import VizSpec
from vibedash.language_routes import levels_for
from vibedash.two_level_report import (
    MAX_ANSWER, MAX_HIGHLIGHTS, build_two_level_report, plain_problems, plain_view, report_in, two_levels,
)
from vibedash.two_level_report_ru import form, normalize_numbers

ROOT = Path(__file__).resolve().parents[1]


def _run(frame, prompt=""):
    with warnings.catch_warnings(), mock.patch("vibedash.generator_bridge.AnomalySegmentationEngine") as patterns:
        warnings.simplefilter("ignore")
        patterns.return_value.analyze.return_value = {"status": "insufficient_data"}
        return generate_dashboard_data(frame, VizSpec(title="Levels"), prompt=prompt)


def _ab_winner(rng):
    group = rng.choice(["control", "treatment"], 8000)
    return pd.DataFrame({"user_id": np.arange(8000), "group": group,
                         "converted": (rng.random(8000) < np.where(group == "treatment", 0.14, 0.10)).astype(int)})


def _link(**changes):
    values = dict(engine="statistical_validation", task="associations", status="answered", verdict="association",
                  evidence="moderate", headline="Pearson r=0.603 [0.570, 0.634].", kind="correlation",
                  subject=("income", "loan_amount"),
                  effect=Effect(0.603, "correlation", "Pearson r", 0.57, 0.634, 0.95, "large"))
    values.update(changes)
    return Finding(**values)


class ContractTest(unittest.TestCase):
    def test_finding_survives_storage(self):
        finding = _link(checks=(Check("split", "passed", "p = 0.4"),), limitations=("Not a cause.",))
        stored = json.loads(json.dumps(finding.to_dict()))
        self.assertEqual(Finding.from_dict(stored), finding)

    def test_effect_carries_only_its_own_interval(self):
        report = {"status": "ok", "tests": [
            {"family": "group-comparison", "columns": ["score", "tutoring"], "significant": True,
             "interpretation": "Scores differ.", "title": "Group difference",
             "effect_size": {"name": "Hedges' g", "value": -0.33, "magnitude": "small"},
             "confidence_interval": {"level": 0.95, "lower": -3.76, "upper": -0.08,
                                     "parameter": "Mean difference (no - yes)"}},
            {"family": "correlation", "columns": ["age", "bp"], "significant": False, "title": "Linear association",
             "effect_size": {"name": "Pearson r", "value": -0.09, "magnitude": "negligible"},
             "confidence_interval": {"level": 0.95, "lower": -0.17, "upper": -0.01, "parameter": "Pearson r"}},
        ]}
        groups, link = statistical_findings(report)
        self.assertIsNone(groups.effect.low)  # a mean-difference interval is not an interval of Hedges' g
        self.assertEqual(groups.effect.magnitude, "small")
        self.assertEqual((link.effect.low, link.effect.high), (-0.17, -0.01))
        self.assertTrue(any("excludes zero" in text for text in link.limitations))


class CheckTest(unittest.TestCase):
    def test_a_rendered_text_passes(self):
        finding = _link()
        self.assertEqual(plain_problems(finding, plain_view(finding)), [])

    def test_bad_texts_are_caught(self):
        finding = _link()
        plain = plain_view(finding)
        cases = {
            "Higher income causes bigger loans.": "cause",
            "Income is definitely tied to loans.": "certainty",
            "The link is r = 0.60, p < 0.001.": "jargon",
            "The correlation is strong.": "jargon",
            "They move together 45% of the time.": "number",
        }
        for text, problem in cases.items():
            with self.subTest(text=text):
                self.assertTrue(any(problem in item for item in plain_problems(finding, dict(plain, meaning=text))))
        self.assertEqual(plain_problems(finding, dict(plain, meaning="Income is not the reason loans grow.")), [])

    def test_cause_needs_a_design_that_supports_it(self):
        experiment = Finding(engine="ab_test", task="experiment", status="answered", verdict="better",
                             evidence="strong", headline="B beats A.", kind="recommendation", subject=("converted",),
                             effect=Effect(0.23, "relative", "relative change in converted, B vs A", 0.09, 0.38, 0.95))
        self.assertEqual(plain_problems(experiment, plain_view(experiment)), [])
        self.assertIn("caused", plain_view(experiment)["meaning"])
        weaker = Finding(**{**experiment.__dict__, "evidence": "moderate"})
        self.assertTrue(plain_problems(weaker, plain_view(experiment)))

    def test_direction_and_no_effect_wording(self):
        rise = Finding(engine="temporal", task="trends", status="answered", verdict="increase", evidence="moderate",
                       headline="sales rose", kind="level_shift", subject=("sales",),
                       effect=Effect(0.4, "relative", "level after the shift against before"))
        self.assertEqual(plain_problems(rise, plain_view(rise)), [])
        self.assertTrue(plain_problems(rise, dict(plain_view(rise), headline="“sales” fell.")))
        flat = _link(verdict="no_reliable_difference", evidence="none")
        self.assertTrue(plain_problems(flat, dict(plain_view(flat), headline="Income and loans differ.")))

    def test_failed_text_falls_back_to_the_engine_sentence(self):
        finding = _link()
        with mock.patch("vibedash.two_level_report.plain_view",
                        return_value=dict(plain_view(finding), meaning="Income causes loans.")):
            view = two_levels(finding, "E1")
        self.assertFalse(view["verified"])
        self.assertEqual(view["plain"]["headline"], finding.headline)


class RussianCheckTest(unittest.TestCase):
    """The Russian plain level passes the same checks, with Russian word lists."""

    def test_a_rendered_text_passes_and_is_russian(self):
        finding = _link()
        plain = plain_view(finding, language="ru")
        self.assertEqual(plain_problems(finding, plain, "ru"), [])
        self.assertEqual(plain["certainty"], "Вероятно")
        self.assertIn("«income» и «loan_amount» меняются вместе", plain["headline"])

    def test_bad_texts_are_caught(self):
        finding = _link()
        plain = plain_view(finding, language="ru")
        cases = {
            "Высокий доход вызывает большие кредиты.": "cause",
            "Из-за дохода растут кредиты.": "cause",
            "Доход определённо связан с кредитами.": "certainty",
            "Это доказывает связь.": "certainty",
            "Корреляция сильная.": "jargon",
            "Связь заметна, p < 0,001.": "jargon",
            "Разница статистически значима.": "jargon",
            "Доверительный интервал узкий.": "jargon",
            "Они меняются вместе в 45% случаев.": "number",
        }
        for text, problem in cases.items():
            with self.subTest(text=text):
                self.assertTrue(any(problem in item for item in plain_problems(finding, dict(plain, meaning=text), "ru")))
        self.assertEqual(plain_problems(finding, dict(plain, meaning="Это не значит, что доход вызывает кредиты."),
                                        "ru"), [])
        # An English check would not see the Russian words: the language decides the word lists.
        self.assertEqual(plain_problems(finding, dict(plain_view(finding), meaning="Корреляция сильная.")), [])

    def test_russian_number_spelling_is_traced(self):
        self.assertEqual(normalize_numbers("от -2,5% до 1\u00a0234,5 и 12 345 678"), "от -2.5% до 1,234.5 и 12,345,678")
        change = Finding(engine="change_effect", task="change_effect", status="answered", verdict="increase",
                         evidence="moderate", headline="Orders rose by 1,234.5.", kind="before_after",
                         subject=("orders",), effect=Effect(1234.5, "absolute", "orders after minus before"))
        plain = plain_view(change, language="ru")
        self.assertIn("1\u00a0234", plain["headline"])
        self.assertEqual(plain_problems(change, plain, "ru"), [])
        wrong = dict(plain, headline=plain["headline"].replace("1\u00a0234", "1\u00a0999"))
        self.assertTrue(any("number" in item for item in plain_problems(change, wrong, "ru")))

    def test_cause_needs_a_design_that_supports_it(self):
        experiment = Finding(engine="ab_test", task="experiment", status="answered", verdict="better",
                             evidence="strong", headline="B beats A.", kind="recommendation", subject=("converted",),
                             effect=Effect(0.23, "relative", "relative change in converted, B vs A", 0.09, 0.38, 0.95))
        plain = plain_view(experiment, language="ru")
        self.assertEqual(plain_problems(experiment, plain, "ru"), [])
        self.assertIn("вызвана изменением", plain["meaning"])
        self.assertIn("«B» лучше, чем «A»", plain["headline"])
        weaker = Finding(**{**experiment.__dict__, "evidence": "moderate"})
        self.assertTrue(plain_problems(weaker, plain, "ru"))

    def test_direction_and_no_effect_wording(self):
        rise = Finding(engine="temporal", task="trends", status="answered", verdict="increase", evidence="moderate",
                       headline="sales rose", kind="level_shift", subject=("sales",),
                       effect=Effect(0.4, "relative", "level after the shift against before"))
        self.assertEqual(plain_problems(rise, plain_view(rise, language="ru"), "ru"), [])
        self.assertTrue(plain_problems(rise, dict(plain_view(rise, language="ru"), headline="«sales» снизился."), "ru"))
        fall = Finding(**{**rise.__dict__, "verdict": "decrease", "effect": Effect(-0.4, "relative", "level")})
        self.assertIn("ниже", plain_view(fall, language="ru")["headline"])
        self.assertEqual(plain_problems(fall, plain_view(fall, language="ru"), "ru"), [])
        flat = _link(verdict="no_reliable_difference", evidence="none")
        self.assertEqual(plain_problems(flat, plain_view(flat, language="ru"), "ru"), [])
        self.assertTrue(plain_problems(flat, dict(plain_view(flat, language="ru"), headline="Доход и кредиты различаются."),
                                       "ru"))

    def test_every_verdict_of_every_task_reads_in_russian_and_passes(self):
        effects = {"relative": Effect(0.12, "relative", "relative change in m, B vs A", 0.05, 0.2, 0.95, "small"),
                   "ratio": Effect(0.8, "ratio", "error ratio"),
                   "absolute": Effect(12.5, "absolute", "gap per month: north minus south", 3.0, 20.0, 0.95)}
        kinds = {"trends": ("trend", "latest_period", "level_shift"), "associations": ("correlation", "rate-comparison", "group"),
                 "anomalies": ("clusters", "outliers")}
        tasks = ["describe", "associations", "trends", "change_drivers", "group_gaps", "change_effect", "experiment",
                 "anomalies", "forecast_series", "forecast_panel", "predict"]
        verdicts = {"increase", "decrease", "better", "worse", "no_reliable_difference", "association", "detected",
                    "mixed", "observed"}
        checked = 0
        for task in tasks:
            for kind in kinds.get(task, ("recommendation",)):
                for verdict in verdicts:
                    for scale, effect in effects.items():
                        if verdict == "decrease" or (verdict == "worse" and scale == "relative"):
                            effect = Effect(-abs(effect.estimate), effect.scale, effect.label)
                        try:
                            finding = Finding(engine="x", task=task, status="answered", verdict=verdict,
                                              evidence="none" if verdict == "no_reliable_difference" else "moderate",
                                              headline="h", kind=kind, subject=("m", "g"), effect=effect)
                        except ContractError:
                            continue  # a combination the result contract does not allow
                        english = plain_problems(finding, plain_view(finding))
                        plain = plain_view(finding, language="ru")
                        with self.subTest(task=task, kind=kind, verdict=verdict, scale=scale):
                            self.assertRegex(plain["headline"], "[А-Яа-яЁё]")
                            if not english:  # what passes in English passes in Russian
                                self.assertEqual(plain_problems(finding, plain, "ru"), [], plain)
                        checked += 1
        self.assertGreater(checked, 150)
        for status in ("not_applicable", "insufficient_data", "withheld", "blocked", "error"):
            finding = Finding(engine="x", task="trends", status=status, verdict="not_answered", evidence="none",
                              headline="h")
            self.assertEqual(plain_problems(finding, plain_view(finding, language="ru"), "ru"), [])

    def test_russian_plural_forms(self):
        forms = ("пункт", "пункта", "пунктов")
        self.assertEqual([form(n, forms) for n in (1, 2, 5, 11, 12, 21, 22, 25, 111)],
                         ["пункт", "пункта", "пунктов", "пунктов", "пунктов", "пункт", "пункта", "пунктов", "пунктов"])


class DomainTest(unittest.TestCase):
    """Every finding from tables of 13 fields, an A/B test, a prediction and a dated change."""

    @classmethod
    def setUpClass(cls):
        cls.runs = {case.name: _run(case.build(np.random.default_rng(0)), case.prompt) for case in CASES}
        cls.runs["ab_winner"] = _run(_ab_winner(np.random.default_rng(1)), "Did treatment improve conversion in the A/B test?")
        ohm = next(case for case in CASES if case.name == "ohm_law_lab").build(np.random.default_rng(0))
        cls.runs["predict"] = _run(ohm, "Predict current from voltage")

    def test_every_plain_text_passes_and_every_finding_is_in_the_appendix(self):
        for name, data in self.runs.items():
            with self.subTest(case=name):
                levels = data["two_level_report"]
                self.assertEqual(levels["counts"]["unverified"], 0, [v["problems"] for v in levels["appendix"]])
                self.assertEqual(len(levels["appendix"]), data["findings"]["count"])
                refs = [item["ref"] for item in levels["appendix"]]
                self.assertEqual(len(set(refs)), len(refs))
                self.assertLessEqual(len(levels["answer"]), MAX_ANSWER)
                self.assertLessEqual(len(levels["highlights"]), MAX_HIGHLIGHTS)
                json.dumps(levels, allow_nan=False)

    def test_plain_direction_matches_the_expert_numbers(self):
        for name, data in self.runs.items():
            for item in data["two_level_report"]["appendix"]:
                finding = next(Finding.from_dict(raw) for raw in data["findings"]["findings"]
                               if raw["source"] == item["expert"]["source"] and raw["headline"] == item["expert"]["headline"])
                if finding.verdict in {"increase", "decrease"} and finding.effect is not None:
                    with self.subTest(case=name, ref=item["ref"]):
                        self.assertEqual(finding.effect.estimate > 0, finding.verdict == "increase")

    def test_the_question_is_answered_first(self):
        ab = self.runs["ab_winner"]["two_level_report"]
        self.assertEqual(ab["question_task"], "experiment")
        self.assertEqual(ab["answer"][0]["verdict"], "better")
        self.assertIn("beats", ab["headline"])
        self.assertEqual(len({item["plain"]["headline"] for item in ab["answer"]}), len(ab["answer"]))
        # the general test of the same column is not repeated as a highlight
        self.assertFalse(any("converted" in " ".join(item["expert"]["subject"]) for item in ab["highlights"]))
        predict = self.runs["predict"]["two_level_report"]
        self.assertIn("better than a simple guess", predict["headline"])

    def test_without_a_question_quiet_checks_become_one_sentence(self):
        saas = self.runs["saas_daily_metrics"]["two_level_report"]
        self.assertIsNone(saas["question_task"])
        self.assertEqual(saas["headline"], "Nothing in this data stands out from normal ups and downs.")
        self.assertEqual(saas["also_checked"]["count"], 5)
        self.assertIn("1 link between columns, 2 patterns over time and 2 recent changes", saas["also_checked"]["text"])

    def test_withheld_test_is_said_plainly(self):
        shop = self.runs["russian_shop_sales"]["two_level_report"]
        self.assertEqual(shop["not_checked"][0]["plain"]["headline"], "Links between columns: not tested, on purpose.")

    def test_pages_show_both_levels(self):
        data = self.runs["ab_winner"]
        app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
        install_i18n(app)
        for endpoint in ["analysis_history", "decision_cases", "export", "audit_report", "index"]:
            app.add_url_rule("/" + endpoint, endpoint="vibedash." + endpoint, view_func=lambda: "")
        report = build_audit_report_context({"dashboard_data": data, "prompt": "A/B"})
        headline = data["two_level_report"]["headline"]
        with app.test_request_context("/"):
            audit = render_template("vibedash_audit_report.html", report=report, report_css="")
            page = render_template("vibedash_evidence.html", dashboard_data=data, viz_spec=VizSpec(title="AB"),
                                   filename="ab.csv", prompt="A/B", session_id="s", export_mode=False)
        for html in (audit, page):
            self.assertIn(headline, html)
        self.assertIn("Appendix: expert detail", audit)
        self.assertIn("For experts", page)

    def test_russian_report_from_the_same_findings(self):
        for name, data in self.runs.items():
            with self.subTest(case=name):
                english = data["two_level_report"]
                russian = report_in(data, "ru")
                self.assertEqual(russian["language"], "ru")
                self.assertEqual(russian["counts"]["unverified"], 0, [v["problems"] for v in russian["appendix"]])
                self.assertEqual([(v["ref"], v["expert"]) for v in russian["appendix"]],
                                 [(v["ref"], v["expert"]) for v in english["appendix"]])
                self.assertEqual([v["ref"] for v in russian["answer"]], [v["ref"] for v in english["answer"]])
                for view in russian["appendix"]:
                    self.assertRegex(view["plain"]["headline"], "[А-Яа-яЁё]")
                self.assertRegex(russian["headline"], "[А-Яа-яЁё]")
                self.assertEqual(report_in(data, "en"), english)
        saas = report_in(self.runs["saas_daily_metrics"], "ru")
        self.assertEqual(saas["headline"], "В этих данных ничего не выделяется на фоне обычных колебаний.")
        self.assertIn("1 связь между столбцами, 2 закономерности во времени и 2 недавних изменения",
                      saas["also_checked"]["text"])
        shop = report_in(self.runs["russian_shop_sales"], "ru")
        self.assertEqual(shop["not_checked"][0]["plain"]["headline"], "Связи между столбцами: намеренно не проверялось.")
        self.assertIn("лучше", report_in(self.runs["ab_winner"], "ru")["headline"])

    def test_pages_show_the_russian_level_on_a_russian_page(self):
        data = self.runs["ab_winner"]
        app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
        install_i18n(app)
        app.context_processor(lambda: {"levels_for": levels_for})
        for endpoint in ["analysis_history", "decision_cases", "export", "audit_report", "index"]:
            app.add_url_rule("/" + endpoint, endpoint="vibedash." + endpoint, view_func=lambda: "")
        headline = report_in(data, "ru")["headline"]
        with app.test_request_context("/?lang=ru"):
            report = build_audit_report_context({"dashboard_data": data, "prompt": "A/B"})
            audit = render_template("vibedash_audit_report.html", report=report, report_css="")
            page = render_template("vibedash_evidence.html", dashboard_data=data, viz_spec=VizSpec(title="AB"),
                                   filename="ab.csv", prompt="A/B", session_id="s", export_mode=False)
        for html in (audit, page):
            self.assertIn(headline, html)
            self.assertNotIn(data["two_level_report"]["headline"], html)
        with app.test_request_context("/"):
            page = render_template("vibedash_evidence.html", dashboard_data=data, viz_spec=VizSpec(title="AB"),
                                   filename="ab.csv", prompt="A/B", session_id="s", export_mode=False)
        self.assertIn(data["two_level_report"]["headline"], page)

    def test_older_analyses_get_the_report_from_their_findings(self):
        data = dict(self.runs["bank_loans"])
        data.pop("two_level_report")
        report = build_audit_report_context({"dashboard_data": data})
        self.assertTrue(report["levels"]["shown"])
        self.assertEqual(report["levels"]["headline"], "One thing stands out in this data.")


class BuildTest(unittest.TestCase):
    def test_unanswered_question_says_so(self):
        missing = Finding(engine="change_effect", task="change_effect", status="not_applicable", verdict="not_answered",
                          evidence="none", headline="No change date was named.", source="change_effect")
        levels = build_two_level_report(bundle([missing]), {"task": "change_effect", "status": "routed",
                                                            "source": "question"})
        self.assertEqual(levels["headline"], "Effect of the change: not possible with this data.")
        self.assertEqual(levels["answer"][0]["plain"]["meaning"], "No change date was named.")

    def test_broken_stored_finding_is_skipped(self):
        stored = bundle([_link()])
        stored["findings"].append({"engine": "x"})
        self.assertEqual(build_two_level_report(stored)["counts"]["findings"], 1)


if __name__ == "__main__":
    unittest.main()
