import json
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

from src.core import catalog
from src.core.adapters import panel_forecast_findings, prediction_findings, series_forecast_findings
from src.core.contract import (
    CLAIMS, ContractError, Check, Effect, Finding, bundle, data_fingerprint, unanswered,
)
from src.panel_forecast import backtest_panel
from src.panel_forecast_quality import _random_walks, _shared_week
from vibedash import findings as dashboard_findings
from vibedash.ab_test_engine import ABTestEngine
from vibedash.ab_test_quality import _users
from vibedash.change_effect_engine import ChangeEffectEngine
from vibedash.change_effect_quality import _stores
from vibedash.decision_brief import build_decision_brief
from vibedash.findings import (
    ADAPTERS, ab_test_findings, change_effect_findings, collect_findings, refresh_findings,
)
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.spec import parse_prompt_to_viz_spec
from src.demo_data import create_saas_growth_demo


def _finding(**overrides):
    values = dict(engine="e", task="describe", status="answered", verdict="observed", evidence="exact", headline="h")
    values.update(overrides)
    return Finding(**values)


def _dashboard(frame, prompt="Analyze the data"):
    spec = parse_prompt_to_viz_spec(prompt, list(frame.columns), dataframe=frame)
    return generate_dashboard_data(frame, spec, prompt=prompt)


class ContractTests(unittest.TestCase):
    def test_valid_finding_round_trips_to_json(self):
        finding = _finding(verdict="better", evidence="strong",
                           effect=Effect.build(0.1, "relative", "lift", [0.05, 0.15]),
                           checks=(Check("split", "passed"),))
        data = json.loads(json.dumps(finding.to_dict(), allow_nan=False))
        self.assertEqual(data["effect"], {"estimate": 0.1, "scale": "relative", "label": "lift", "magnitude": None,
                                          "low": 0.05, "high": 0.15, "level": 0.95})
        self.assertEqual(data["contract"], "finding-v1")

    def test_rules_are_enforced(self):
        bad = [
            dict(verdict="won"),
            dict(status="maybe"),
            dict(evidence="certain"),
            dict(verdict="better", evidence="none"),  # a claim without evidence
            dict(verdict="no_reliable_difference", evidence="moderate"),
            dict(verdict="not_answered", evidence="none"),  # answered but not answered
            dict(status="not_applicable", verdict="observed"),
            dict(status="not_applicable", verdict="not_answered", evidence="weak"),
            dict(verdict="passed", evidence="moderate"),
            dict(headline="  "),
            dict(effect=Effect(0.1, "relative", "x", 0.2, 0.1, 0.95)),
            dict(effect=Effect(0.1, "relative", "x", 0.0, None, 0.95)),
            dict(checks=(Check("x", "ok"),)),
        ]
        for overrides in bad:
            with self.subTest(overrides=overrides), self.assertRaises(ContractError):
                _finding(**overrides)

    def test_effect_build_drops_missing_values(self):
        self.assertIsNone(Effect.build(float("nan"), "relative", "x"))
        self.assertIsNone(Effect.build(None, "relative", "x"))
        partial = Effect.build(0.2, "relative", "x", [0.1, float("inf")])
        self.assertEqual((partial.low, partial.high, partial.level), (None, None, None))
        mapping = Effect.build(0.5, "correlation", "r", {"lower": 0.4, "upper": 0.6, "level": 0.9}, 0.9)
        self.assertEqual((mapping.low, mapping.high, mapping.level), (0.4, 0.6, 0.9))

    def test_unanswered_and_bundle(self):
        items = [unanswered("ab_test", "experiment", "not_applicable", "No split."),
                 _finding(verdict="increase", evidence="moderate")]
        result = bundle(items, provenance={"rows": 3})
        self.assertEqual((result["count"], result["answered"], result["claims"]), (2, 1, 1))
        self.assertEqual(result["provenance"], {"rows": 3})

    def test_fingerprint_follows_values_not_the_index(self):
        frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        same = frame.set_index(pd.Index([10, 11, 12]))
        changed = frame.assign(a=[1, 2, 4])
        self.assertEqual(data_fingerprint(frame), data_fingerprint(same))
        self.assertNotEqual(data_fingerprint(frame), data_fingerprint(changed))
        self.assertNotEqual(data_fingerprint(frame), data_fingerprint(frame.rename(columns={"a": "c"})))
        self.assertIsNone(data_fingerprint(None))
        self.assertEqual(len(data_fingerprint(frame.iloc[:0])), 64)


class CatalogTests(unittest.TestCase):
    def test_every_passport_resolves(self):
        for passport in catalog.PASSPORTS:
            with self.subTest(passport=passport.name):
                self.assertTrue(callable(catalog.resolve(passport.adapter)))
                self.assertTrue(callable(catalog.resolve(passport.entry_point)))
                self.assertIn(passport.task, catalog.TASKS)

    def test_every_dashboard_report_has_a_passport_and_an_adapter(self):
        keyed = {passport.report_key: passport for passport in catalog.PASSPORTS if passport.report_key}
        self.assertEqual(set(ADAPTERS), set(keyed))
        for key, adapter in ADAPTERS.items():
            self.assertIs(catalog.resolve(keyed[key].adapter), adapter)
        engine_keys = {"readiness", "insights", "statistical_validation", "temporal_analysis", "driver_analysis",
                       "segment_analysis", "change_effect", "ab_test", "pattern_analysis"}
        data = _dashboard(create_saas_growth_demo(row_count=120))
        self.assertTrue(engine_keys <= set(data))
        self.assertTrue(engine_keys <= set(ADAPTERS))

    def test_lookup(self):
        self.assertEqual([item.name for item in catalog.passports_for(task="experiment")], ["ab_test"])
        self.assertIn("panel_forecast", [item.name for item in catalog.passports_for(shape="panel")])
        self.assertEqual(catalog.passport("predict").availability, "dashboard")
        self.assertEqual(len(catalog.catalog()["engines"]), len(catalog.PASSPORTS))
        with self.assertRaises(KeyError):
            catalog.passport("missing")


class DashboardFindingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore")
        cls.frame = create_saas_growth_demo()
        cls.data = _dashboard(cls.frame)

    def test_every_engine_reports_and_the_bundle_is_json(self):
        result = self.data["findings"]
        json.dumps(result, allow_nan=False)
        engines = {item["engine"] for item in result["findings"]}
        self.assertEqual(engines, {"readiness", "insights", "statistical_validation", "temporal", "drivers",
                                   "segments_over_time", "change_effect", "ab_test", "patterns"})
        self.assertEqual(result["provenance"]["rows"], len(self.frame))
        self.assertEqual(result["provenance"]["data_fingerprint"], data_fingerprint(self.frame))
        for item in result["findings"]:
            if item["verdict"] in CLAIMS:
                self.assertNotEqual(item["evidence"], "none")

    def test_findings_copy_the_engine_conclusions(self):
        findings = self.data["findings"]["findings"]
        for index, series in enumerate(self.data["temporal_analysis"]["series"]):
            trend = next(item for item in findings
                         if item["source"] == f"temporal_analysis.series[{index}]" and item["kind"] == "trend")
            expected = (("increase" if series["trend"]["direction"] == "increasing" else "decrease")
                        if series["trend"]["significant"] else "no_reliable_difference")
            self.assertEqual(trend["verdict"], expected)
        tests = self.data["statistical_validation"]["tests"]
        stats = [item for item in findings if item["engine"] == "statistical_validation"]
        self.assertEqual(len(stats), len(tests))
        for item, test in zip(stats, tests):
            self.assertEqual(item["verdict"] == "association",
                             bool(test["significant"]) and not test.get("structural_dependency"))

    def test_decision_brief_ignores_findings(self):
        without = {key: value for key, value in self.data.items() if key != "findings"}
        self.assertEqual(build_decision_brief(without, self.data["readiness"]),
                         build_decision_brief(self.data, self.data["readiness"]))

    def test_empty_table(self):
        result = generate_dashboard_data(pd.DataFrame(), parse_prompt_to_viz_spec("x", []), prompt="x")["findings"]
        self.assertEqual(result["answered"], sum(item["engine"] == "insights" for item in result["findings"]))
        readiness = result["findings"][0]
        self.assertEqual((readiness["engine"], readiness["status"]), ("readiness", "blocked"))

    def test_a_broken_adapter_yields_an_error_finding(self):
        with mock.patch.dict(ADAPTERS, {"ab_test": mock.Mock(side_effect=KeyError("x"))}):
            result = collect_findings(self.data, self.frame)
        broken = [item for item in result["findings"] if item["engine"] == "ab_test"]
        self.assertEqual([(item["status"], item["verdict"]) for item in broken], [("error", "not_answered")])
        self.assertIn("KeyError", broken[0]["headline"])

    def test_refresh_keeps_provenance_and_adds_a_forecast(self):
        data = dict(self.data)
        data["forecast"] = {"status": "ok", "model_name": "ets", "baseline_name": "seasonal_naive",
                            "predictive_support": {"status": "observed_holdout_improvement"},
                            "holdout": {"mae_improvement": 0.12}, "result_integrity": {"status": "consistent"}}
        result = refresh_findings(data)
        self.assertEqual(result["provenance"], self.data["findings"]["provenance"])
        forecast = result["findings"][-1]
        self.assertEqual((forecast["engine"], forecast["verdict"], forecast["evidence"]), ("daily_forecast", "better", "weak"))


class ExperimentAndChangeTests(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")

    def test_ab_recommendation_and_metrics(self):
        report = ABTestEngine(_users(np.random.default_rng(3), users=80_000, lift=0.15), prompt="Analyze the A/B test").analyze()
        findings = ab_test_findings(report)
        head = findings[0]
        self.assertEqual((head.kind, head.verdict, head.evidence), ("recommendation", "better", "strong"))
        primary = next(row for row in report["results"] if row["primary"])
        self.assertAlmostEqual(head.effect.estimate, primary["relative"])
        self.assertEqual([head.effect.low, head.effect.high], primary["relative_interval"])
        self.assertEqual(head.checks[0].status, "passed")
        self.assertEqual(len(findings), 1 + len(report["results"]))

    def test_every_ab_decision_maps_to_one_verdict(self):
        for decision, (verdict, _, _) in dashboard_findings._DECISION.items():
            report = {"status": "ok", "summary": "s", "design": {"control": "A"}, "primary_metric": "m",
                      "recommendation": {"decision": decision, "variant": "B"}, "srm": {"flagged": decision == "fix_the_split"},
                      "results": [{"metric": "m", "variant": "B", "primary": True, "verdict": "no_detectable_effect",
                                   "relative": 0.0, "relative_interval": [-0.1, 0.1]}]}
            with self.subTest(decision=decision):
                self.assertEqual(ab_test_findings(report)[0].verdict, verdict)

    def test_no_effect_and_too_small(self):
        report = ABTestEngine(_users(np.random.default_rng(5), users=20_000), prompt="Analyze the A/B test").analyze()
        self.assertEqual(ab_test_findings(report)[0].verdict,
                         dashboard_findings._DECISION[report["recommendation"]["decision"]][0])
        tiny = {"status": "ok", "summary": "too small", "design": {"control": "A"}, "results": [
            {"metric": "m", "variant": "B", "primary": True, "verdict": "too_small"}],
            "recommendation": {"decision": "too_small"}}
        self.assertEqual([item.status for item in ab_test_findings(tiny)], ["insufficient_data", "insufficient_data"])

    def test_change_effect(self):
        case = _stores(np.random.default_rng(1), effect=15.0)
        report = ChangeEffectEngine(case.frame, prompt=case.prompt, draws=199).analyze()
        findings = change_effect_findings(report)
        self.assertEqual(len(findings), len(report["results"]))
        for finding, item in zip(findings, report["results"]):
            if item["verdict"] in {"increase", "decrease"}:
                self.assertEqual(finding.verdict, item["verdict"])
                self.assertEqual(finding.evidence, "strong" if item["design"] == "comparison_units" else "moderate")
                self.assertAlmostEqual(finding.effect.estimate, item["effect"])
        self.assertIn(findings[0].verdict, {"increase", "decrease"})
        self.assertEqual(change_effect_findings({"status": "not_requested", "summary": "No date."})[0].status,
                         "not_applicable")


class StandaloneAdapterTests(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")

    def _panel(self, generate, seed):
        report = backtest_panel(generate(np.random.default_rng(seed)), horizon=14, period=7, origins=1,
                                methods=("naive", "seasonal_naive", "theta", "global_gbm"), reference="naive", seed=0)
        return report, panel_forecast_findings(report)[0]

    def test_panel_forecast_copies_the_comparison(self):
        report, finding = self._panel(_shared_week, 1)
        comparison = report["comparisons"][report["best_baseline"]]
        self.assertEqual((finding.verdict, finding.evidence), ("better", "strong"))
        self.assertAlmostEqual(finding.effect.estimate, comparison["ratio"])
        self.assertEqual([finding.effect.low, finding.effect.high], comparison["ratio_interval"])
        _, walk = self._panel(_random_walks, 2)
        self.assertNotEqual(walk.verdict, "better")
        self.assertEqual(panel_forecast_findings({"best_baseline": "naive", "comparisons": {}})[0].status, "not_applicable")

    def test_prediction(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(600, 3))
        frame = pd.DataFrame(features, columns=["a", "b", "c"])
        frame["churn"] = np.where(features[:, 0] + 0.5 * rng.normal(size=600) > 0, "yes", "no")
        from src.ml_predictor import predict_target
        report = predict_target(frame, "churn")
        finding = prediction_findings(report)[0]
        self.assertEqual((finding.verdict, finding.evidence), ("better", "moderate"))
        self.assertEqual(finding.effect.estimate, report["predictive_support"]["absolute_lift"])
        unsupported = dict(report, predictive_support=dict(report["predictive_support"], status="not_supported_on_holdout"))
        self.assertEqual(prediction_findings(unsupported)[0].verdict, "no_reliable_difference")
        self.assertEqual(prediction_findings({"status": "error", "evaluation_notes": ["No target."]})[0].headline, "No target.")

    def test_series_forecast(self):
        base = {"status": "ok", "model_name": "ets", "baseline_name": "naive", "holdout": {"mae_improvement": -0.05}}
        for support, verdict in (("observed_holdout_improvement", "better"), ("no_holdout_improvement", "no_reliable_difference"),
                                 ("baseline_selected", "no_reliable_difference")):
            with self.subTest(support=support):
                finding = series_forecast_findings(dict(base, predictive_support={"status": support}))[0]
                self.assertEqual(finding.verdict, verdict)
        self.assertEqual(series_forecast_findings({"status": "error"})[0].status, "insufficient_data")


if __name__ == "__main__":
    unittest.main()
