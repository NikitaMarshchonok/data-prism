import json
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from flask import Flask, render_template
from vibedash.i18n import install as install_i18n

from src.change_effect import (
    as_times,
    before_after,
    choose_grain,
    imputation_effect,
    permutation_test,
    pretrend_check,
)
from vibedash.audit_report import build_audit_report_context
from vibedash.change_effect_engine import (
    ChangeEffectEngine,
    mentioned_values,
    parse_change_dates,
    switch_schedule,
    wants_change_effect,
)
from vibedash.change_effect_quality import _daily_total, _states, _stores, evaluate_change_effect, two_way_fixed_effects
from vibedash.decision_brief import build_decision_brief
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.plain_language import (
    KNOWN_PRIORITY_CATEGORIES,
    explain_change_effect,
    explain_change_effect_result,
    explain_priority,
)
from vibedash.spec import parse_prompt_to_viz_spec


ROOT = Path(__file__).resolve().parents[1]
DRAWS = 199


def analyze(case, **options):
    return ChangeEffectEngine(case.frame, prompt=case.prompt, draws=DRAWS, **options).analyze()


def two_way_panel(units=8, periods=30, starts=None, effect=5.0, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.normal(0, 10, units)[:, None] + rng.normal(0, 3, periods)[None, :]
    starts = starts if starts is not None else [20, 20] + [None] * (units - 2)
    for unit, start in enumerate(starts):
        if start is not None:
            values[unit, start:] += effect
    return values, starts


class ParseQuestionTests(unittest.TestCase):
    def dates(self, prompt):
        return [str(item["date"].date()) for item in parse_change_dates(prompt)]

    def test_reads_common_date_formats(self):
        self.assertEqual(self.dates("Did the promo from 2025-05-01 work?"), ["2025-05-01"])
        self.assertEqual(self.dates("Сработала ли акция с 01.05.2025?"), ["2025-05-01"])
        self.assertEqual(self.dates("Did prices change after March 3, 2025?"), ["2025-03-03"])
        self.assertEqual(self.dates("Помог ли запуск 3 марта 2025?"), ["2025-03-03"])
        self.assertEqual(self.dates("Effect of the redesign in May 2024"), ["2024-05-01"])
        self.assertEqual(self.dates("Снизил ли закон продажи после 1989 года?"), ["1989-01-01"])

    def test_slash_dates_follow_the_language(self):
        self.assertEqual(self.dates("Did the launch on 4/5/2025 help?"), ["2025-04-05"])
        self.assertEqual(self.dates("Сработал ли запуск 4/5/2025?"), ["2025-05-04"])
        self.assertEqual(self.dates("Did the launch on 25/5/2025 help?"), ["2025-05-25"])

    def test_needs_a_date_and_a_change_word(self):
        self.assertTrue(wants_change_effect("Did the promo launched on 2025-05-01 work?"))
        self.assertTrue(wants_change_effect("Сработала ли акция с 01.05.2025?"))
        self.assertFalse(wants_change_effect("Show revenue by region"))
        self.assertFalse(wants_change_effect("Did the promo work?"))

    def test_numbers_name_units_only_after_the_column_name(self):
        frame = pd.DataFrame({"state": np.arange(1, 40), "value": 1.0})
        self.assertEqual(mentioned_values("Did the 1989 law reduce sales in state 3?", frame, "state"), [3])
        self.assertEqual(mentioned_values("Did 3 laws passed in 1989 work?", frame, "state"), [])
        stores = pd.DataFrame({"Store": ["North", "South", "Northgate"], "value": 1.0})
        self.assertEqual(mentioned_values("Did the promo in North work?", stores, "Store"), ["North"])

    def test_switch_schedule_reads_a_flag_that_stays_on(self):
        times = pd.Series(pd.date_range("2025-01-01", periods=6).tolist() * 3)
        units = pd.Series(["A"] * 6 + ["B"] * 6 + ["C"] * 6)
        flag = pd.Series(["No", "No", "No", "Yes", "Yes", "Yes"] + ["No"] * 6 + ["Yes"] * 6)
        schedule = switch_schedule(times, flag, units)
        self.assertEqual(schedule["starts"]["A"], pd.Timestamp("2025-01-04"))
        self.assertIsNone(schedule["starts"]["B"])
        self.assertEqual(schedule["always_on"], ["C"])
        toggling = pd.Series(["No", "Yes", "No", "Yes", "No", "Yes"] * 3)
        self.assertIsNone(switch_schedule(times, toggling, units))


class EstimatorTests(unittest.TestCase):
    def test_imputation_recovers_an_exact_additive_effect(self):
        values, starts = two_way_panel(starts=[12, 20, None, None, None, None, None, None])
        estimate = imputation_effect(values, starts)
        self.assertAlmostEqual(estimate.effect, 5.0, places=6)
        self.assertTrue(all(abs(gap) < 1e-6 for gap in estimate.pre_effects.values()))

    def test_imputation_is_unbiased_where_two_way_fixed_effects_is_not(self):
        # Staggered starts with an effect that grows: the textbook regression
        # compares late units with early ones that are still gaining.
        values, starts = two_way_panel(units=6, periods=40, starts=[10, 20, 30, 30, None, None], effect=0.0)
        mask = np.zeros_like(values, dtype=bool)
        for unit, start in enumerate(starts):
            if start is not None:
                mask[unit, start:] = True
                values[unit, start:] += np.arange(40 - start)
        truth = float(np.concatenate([np.arange(40 - start) for start in starts if start is not None]).mean())
        self.assertAlmostEqual(imputation_effect(values, starts).effect, truth, places=6)
        self.assertLess(two_way_fixed_effects(values, mask), 0.8 * truth)

    def test_permutation_enumerates_small_designs(self):
        values, starts = two_way_panel(units=6, starts=[20, None, None, None, None, None], effect=50.0)
        result = permutation_test(values, starts, horizon=10, split=False, draws=999, seed=1)
        self.assertTrue(result.exact)
        self.assertEqual(result.draws, 6)
        self.assertAlmostEqual(result.smallest_p, 1 / 6)
        self.assertAlmostEqual(result.p_value, 1 / 6)

    def test_pretrend_check_sees_units_drifting_apart(self):
        case = _stores(np.random.default_rng(3), drift=4.0)
        starts = [int(np.argmax(row)) if row.any() else None for row in case.treated_mask]
        check = pretrend_check(case.values, starts, 14, draws=DRAWS, seed=0)
        self.assertLessEqual(check["p_value"], 0.05)
        self.assertGreater(check["effect"], 0)

    def test_before_after_reports_a_jump_and_its_uncertainty(self):
        rng = np.random.default_rng(4)
        series = rng.normal(100, 5, 300)
        flat = before_after(series, "day", 200, split=False)
        series[200:] += 40
        jump = before_after(series, "day", 200, split=False)
        self.assertGreater(flat["p_value"], 0.01)
        self.assertLess(jump["p_value"], 0.001)
        self.assertAlmostEqual(jump["effect"], 40, delta=8)
        self.assertLess(jump["interval"][0], jump["effect"])

    def test_integer_years_are_read_as_years(self):
        times = as_times(pd.Series(np.arange(1970, 2001)))
        self.assertEqual(times.iloc[0], pd.Timestamp("1970-01-01"))
        self.assertEqual(choose_grain(times), "year")


class EngineTests(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")

    def test_comparison_units_named_in_the_question(self):
        report = analyze(_stores(np.random.default_rng(1), effect=15.0))
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["design"], "comparison_units")
        item = report["results"][0]
        self.assertEqual(item["verdict"], "increase")
        self.assertAlmostEqual(item["effect"], 15.0, delta=6.0)
        self.assertEqual(len(item["changed_units"]), 5)
        self.assertEqual(item["control_units"], 15)
        self.assertGreater(item["pretrend"]["p_value"], 0.05)
        json.dumps(report, allow_nan=False)

    def test_no_effect_is_not_reported_as_one(self):
        item = analyze(_stores(np.random.default_rng(5)))["results"][0]
        self.assertEqual(item["verdict"], "no_detectable_effect")
        self.assertLessEqual(item["interval"][0], 0.0)
        self.assertGreaterEqual(item["interval"][1], 0.0)

    def test_staggered_flag_column(self):
        report = analyze(_stores(np.random.default_rng(3), flag=True, stagger=(84, 98, 112), effect=20.0))
        self.assertEqual(report["request"]["source"], "column")
        self.assertEqual(report["request"]["flag_column"], "Promo")
        item = report["results"][0]
        self.assertTrue(item["staggered"])
        self.assertEqual(item["verdict"], "increase")

    def test_flag_column_alone_does_not_answer_an_unasked_question(self):
        case = _stores(np.random.default_rng(3), flag=True, stagger=(84, 98, 112))
        self.assertEqual(ChangeEffectEngine(case.frame, prompt="Analyze the data").analyze()["status"], "not_requested")
        self.assertEqual(ChangeEffectEngine(case.frame, prompt="Summarize Promo").analyze()["status"], "ok")

    def test_units_drifting_before_the_change_block_the_claim(self):
        item = analyze(_stores(np.random.default_rng(4), drift=4.0))["results"][0]
        self.assertEqual(item["verdict"], "pretrend_violation")
        self.assertFalse(item["significant"])

    def test_yearly_panel_with_one_changed_state(self):
        report = analyze(_states(np.random.default_rng(5), effect=-40.0))
        self.assertEqual(report["grain"], "year")
        item = report["results"][0]
        self.assertEqual(item["changed_units"], [report["request"]["changed_units"][0]])
        self.assertAlmostEqual(item["smallest_possible_p"], 1 / 39)
        self.assertEqual(item["verdict"], "decrease")

    def test_too_few_comparison_units(self):
        case = _stores(np.random.default_rng(6), units=3, treated=1, effect=30.0)
        item = analyze(case)["results"][0]
        self.assertEqual(item["verdict"], "too_few_units")
        self.assertFalse(item["significant"])

    def test_single_series_without_comparison_units(self):
        report = analyze(_daily_total(np.random.default_rng(7), effect=150.0))
        self.assertEqual(report["design"], "single_series")
        item = report["results"][0]
        self.assertEqual(item["verdict"], "increase")
        self.assertTrue(item["seasonal_adjustment"])
        self.assertIn("No unit kept the old way", " ".join(report["notes"]))

    def test_large_panels_use_fewer_draws(self):
        case = _stores(np.random.default_rng(10), effect=15.0)
        with mock.patch("vibedash.change_effect_engine.CELL_BUDGET", 100_000):
            item = ChangeEffectEngine(case.frame, prompt=case.prompt).analyze()["results"][0]
        self.assertIn("from 199 random reassignments", item["method"])
        self.assertAlmostEqual(item["smallest_possible_p"], 1 / 200)

    def test_statuses_when_the_change_cannot_be_checked(self):
        case = _stores(np.random.default_rng(8))
        self.assertEqual(ChangeEffectEngine(case.frame, prompt="Show sales").analyze()["status"], "not_requested")
        outside = ChangeEffectEngine(case.frame, prompt="Did the promo launched on 2030-01-01 work?").analyze()
        self.assertEqual(outside["status"], "insufficient_data")
        undated = ChangeEffectEngine(case.frame.drop(columns="Date"), prompt=case.prompt).analyze()
        self.assertEqual(undated["status"], "insufficient_data")
        self.assertEqual(ChangeEffectEngine(case.frame.iloc[0:0], prompt=case.prompt).analyze()["status"], "not_requested")


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore")
        case = _stores(np.random.default_rng(9), effect=15.0)
        spec = parse_prompt_to_viz_spec(case.prompt, list(case.frame.columns), dataframe=case.frame)
        cls.case = case
        cls.dashboard = generate_dashboard_data(case.frame, spec, prompt=case.prompt)
        cls.app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
        install_i18n(cls.app)
        for endpoint in ["analysis_history", "decision_cases", "export", "audit_report", "index"]:
            cls.app.add_url_rule("/" + endpoint, endpoint="vibedash." + endpoint, view_func=lambda: "")

    def test_dashboard_answers_the_question_first(self):
        change = self.dashboard["change_effect"]
        self.assertEqual(change["status"], "ok")
        json.dumps(change, allow_nan=False)
        first = self.dashboard["decision_brief"]["priorities"][0]
        self.assertEqual(first["category"], "change-effect")
        self.assertIn("raised Sales", first["title"])
        self.assertIn("change-effect", KNOWN_PRIORITY_CATEGORIES)
        plain = explain_priority(first, self.dashboard)
        self.assertIn("rose by", plain["headline"])
        self.assertIn("per store per day", plain["headline"])

    def test_brief_keeps_the_answer_when_nothing_was_found(self):
        dashboard = dict(self.dashboard)
        change = json.loads(json.dumps(dashboard["change_effect"]))
        change["results"][0].update(verdict="no_detectable_effect", significant=False)
        dashboard["change_effect"] = change
        brief = build_decision_brief(dashboard, {"status": "ready", "status_label": "Ready", "checks": []})
        self.assertEqual(brief["priorities"][0]["category"], "change-effect")
        self.assertIn("No detectable effect", brief["priorities"][0]["title"])

    def test_every_verdict_has_plain_wording(self):
        item = json.loads(json.dumps(self.dashboard["change_effect"]["results"][0]))
        request, grain = self.dashboard["change_effect"]["request"], "day"
        for verdict in ("increase", "decrease", "no_detectable_effect", "pretrend_violation", "too_few_units", "too_short"):
            item["verdict"] = verdict
            explanation = explain_change_effect_result(item, request, grain)
            self.assertTrue(explanation and all(explanation.values()), verdict)
        self.assertIsNone(explain_change_effect({"status": "not_requested"}))
        self.assertIn("could not check", explain_change_effect({"status": "insufficient_data", "summary": "x"})["headline"])

    def test_report_has_a_change_section(self):
        report = build_audit_report_context({"dashboard_data": self.dashboard, "prompt": self.case.prompt})
        with self.app.test_request_context("/"):
            html = render_template("vibedash_audit_report.html", report=report, report_css="")
        self.assertTrue(report["change_effect"]["shown"])
        self.assertIn("4. Did the change work?", html)
        self.assertIn("Parallel-trends check", html)
        self.assertIn("Apart from the estimate of the change", html)


class QualityGateTests(unittest.TestCase):
    def test_quality_gate(self):
        warnings.simplefilter("ignore")
        report = evaluate_change_effect(seeds=40, draws=99)
        failed = [item for item in report["scenarios"] if not item["passed"]]
        self.assertEqual(failed, [], json.dumps(failed, indent=1))
        rows = {item["name"]: item for item in report["scenarios"]}
        self.assertGreater(rows["panel_null"]["naive_rate"], rows["panel_null"]["rate"])
        self.assertGreater(rows["staggered_growing_effect"]["naive_relative_bias"], rows["staggered_growing_effect"]["relative_bias"])


if __name__ == "__main__":
    unittest.main()
