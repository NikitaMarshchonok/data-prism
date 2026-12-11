import json
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from flask import Flask, render_template
from vibedash.i18n import install as install_i18n

from src.core.contract import Check, Effect, Finding, bundle
from vibedash.audit_report import build_audit_report_context
from vibedash.data_profile_cases import CASES
from vibedash.findings import statistical_findings
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.spec import VizSpec
from vibedash.two_level_report import (
    MAX_ANSWER, MAX_HIGHLIGHTS, build_two_level_report, plain_problems, plain_view, two_levels,
)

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
