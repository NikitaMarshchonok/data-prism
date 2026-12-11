import json
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, render_template
from vibedash.i18n import install as install_i18n

from scipy import stats

from src.ab_test import (
    Look, compare_counts, compare_means, compare_means_cuped, compare_ratios, heterogeneity, holm, segment_effect,
    sequential_test, srm_check,
)
from vibedash.ab_test_engine import ABTestEngine, parse_expected_split, planned_stop, wants_ab_test
from vibedash.ab_test_quality import (
    _dated_users, _events, _segmented, _stopped_when_significant, _users, _with_history, evaluate_ab_tests,
)
from vibedash.audit_report import build_audit_report_context
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.plain_language import (
    KNOWN_PRIORITY_CATEGORIES, explain_ab_result, explain_ab_segment, explain_ab_test, explain_priority,
)
from vibedash.spec import parse_prompt_to_viz_spec


ROOT = Path(__file__).resolve().parents[1]


class PrimitiveTests(unittest.TestCase):
    def test_counts_match_rows_of_zeros_and_ones(self):
        control = np.r_[np.ones(120), np.zeros(880)]
        variant = np.r_[np.ones(150), np.zeros(850)]
        rows, counts = compare_means(control, variant), compare_counts(120, 1000, 150, 1000)
        self.assertAlmostEqual(rows.p_value, counts.p_value, places=10)
        self.assertAlmostEqual(rows.difference, 0.03)
        self.assertAlmostEqual(counts.relative, 0.25)

    def test_relative_interval_agrees_with_the_test(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            control, variant = rng.lognormal(3, 1, 400), rng.lognormal(3.05, 1, 400)
            result = compare_means(control, variant)
            low, high = result.relative_interval
            self.assertEqual(result.p_value <= 0.05, not (low <= 0 <= high))

    def test_cuped_sharpens_and_steps_aside_when_it_should(self):
        rng = np.random.default_rng(1)
        before = rng.normal(100, 30, 4000)
        after = 0.8 * before + rng.normal(0, 15, 4000)
        plain = compare_means(after[:2000], after[2000:])
        adjusted = compare_means_cuped(after[:2000], after[2000:], before[:2000], before[2000:])
        self.assertLess(adjusted.standard_error, 0.7 * plain.standard_error)
        self.assertGreater(adjusted.adjustment["variance_reduction"], 0.5)
        self.assertAlmostEqual(adjusted.mean_control, plain.mean_control)
        shifted = before.copy()
        shifted[2000:] += 30  # "before" values that differ by variant were measured too late
        self.assertIsNone(compare_means_cuped(after[:2000], after[2000:], shifted[:2000], shifted[2000:]))
        self.assertIsNone(compare_means_cuped(after[:2000], after[2000:], rng.normal(0, 1, 2000), rng.normal(0, 1, 2000)))

    def test_ratio_uses_users_not_orders(self):
        rng = np.random.default_rng(2)
        orders = rng.poisson(3, 2000) + 1
        revenue = orders * rng.lognormal(3, 1, 2000)
        result = compare_ratios(revenue[:1000], orders[:1000], revenue[1000:], orders[1000:])
        self.assertAlmostEqual(result.mean_control, revenue[:1000].sum() / orders[:1000].sum())
        self.assertGreater(result.p_value, 0.0)

    def test_split_check_and_holm(self):
        self.assertFalse(srm_check({"A": 5000, "B": 5050})["flagged"])
        self.assertTrue(srm_check({"A": 5000, "B": 5600})["flagged"])
        self.assertFalse(srm_check({"A": 9000, "B": 1000}, {"A": 0.9, "B": 0.1})["flagged"])
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


class SequentialTests(unittest.TestCase):
    @staticmethod
    def looks(rng, days, per_day, lift):
        control = rng.random((days, per_day)) < 0.05
        variant = rng.random((days, per_day)) < 0.05 * (1 + lift)
        result, fixed = [], []
        for day in range(days):
            c, v = control[: day + 1].ravel(), variant[: day + 1].ravel()
            result.append(Look(str(day), c.size, c.mean(), c.var(ddof=1), v.size, v.mean(), v.var(ddof=1)))
            fixed.append(stats.ttest_ind(v, c, equal_var=False).pvalue)
        return result, np.array(fixed)

    def test_stopping_at_the_first_significant_day_does_not_fool_it(self):
        rng = np.random.default_rng(10)
        fooled_fixed = fooled_sequential = 0
        for _ in range(300):
            looks, fixed = self.looks(rng, 21, 500, 0.0)
            stop = int(np.argmax(fixed <= 0.05)) if (fixed <= 0.05).any() else len(looks) - 1
            fooled_fixed += fixed[stop] <= 0.05
            fooled_sequential += sequential_test(looks[: stop + 1])["p_value"] <= 0.05
        self.assertGreater(fooled_fixed / 300, 0.15)
        self.assertLessEqual(fooled_sequential / 300, 0.05)

    def test_real_effects_are_found_and_covered(self):
        rng = np.random.default_rng(11)
        looks, _ = self.looks(rng, 28, 2000, 0.3)
        result = sequential_test(looks)
        self.assertLess(result["p_value"], 0.05)
        self.assertIsNotNone(result["first_conclusive_look"])
        low, high = result["interval"]
        self.assertLess(low, 0.015)
        self.assertGreater(high, 0.015)
        self.assertIsNone(result["sample_factor_needed"])

    def test_suggests_how_much_more_data_is_needed(self):
        looks = [Look(str(day), 1000 * day, 0.05, 0.0475, 1000 * day, 0.054, 0.0511) for day in range(1, 8)]
        result = sequential_test(looks)
        self.assertGreater(result["p_value"], 0.05)
        self.assertGreater(result["sample_factor_needed"], 1)


class SegmentStatisticsTests(unittest.TestCase):
    def test_one_test_per_split_keeps_false_alarms_at_five_percent(self):
        rng = np.random.default_rng(3)
        alarms = naive = 0
        for _ in range(400):
            effects = [segment_effect(rng.random(3_000) < 0.05, rng.random(3_000) < 0.05) for _ in range(8)]
            effects = [effect for effect in effects if effect is not None]
            summary = heterogeneity([e.estimate for e in effects], [e.standard_error for e in effects])
            alarms += summary["p_value"] <= 0.05
            naive += any(abs(e.estimate / e.standard_error) >= 1.96 for e in effects)
        self.assertLess(alarms / 400, 0.09)
        self.assertGreater(naive / 400, 0.25)

    def test_same_relative_lift_with_different_baselines_is_the_same_effect(self):
        rng = np.random.default_rng(4)
        low = segment_effect(rng.random(200_000) < 0.02, rng.random(200_000) < 0.022)
        high = segment_effect(rng.random(200_000) < 0.08, rng.random(200_000) < 0.088)
        self.assertAlmostEqual(low.estimate, high.estimate, delta=3 * np.hypot(low.standard_error, high.standard_error))
        self.assertIsNone(segment_effect(np.zeros(50), np.zeros(50)))
        self.assertEqual(segment_effect(np.r_[np.zeros(40), -np.ones(10)], np.zeros(50), scale="absolute").scale, "absolute")

    def test_shrinkage_pulls_noisy_segments_to_the_common_effect(self):
        summary = heterogeneity([0.0, 0.01, -0.01, 0.30], [0.1, 0.1, 0.1, 0.3])
        self.assertEqual(summary["tau2"], 0.0)
        self.assertTrue(all(abs(value - summary["pooled"]) < 1e-12 for value in summary["shrunken"]))
        spread = heterogeneity([0.0, 0.5, -0.5], [0.05, 0.05, 0.05])
        self.assertGreater(spread["tau2"], 0)
        self.assertLess(spread["shrunken"][1], 0.5)
        self.assertIsNone(heterogeneity([0.1], [0.1]))


class ReadingTheQuestionTests(unittest.TestCase):
    def test_intent_and_planned_split(self):
        self.assertTrue(wants_ab_test("Which variant won the A/B test?"))
        self.assertTrue(wants_ab_test("Какой вариант победил в эксперименте?"))
        self.assertFalse(wants_ab_test("Show revenue by region"))
        self.assertEqual(parse_expected_split("The test was split 90/10", 2), [0.9, 0.1])
        self.assertEqual(parse_expected_split("33/33/34 traffic", 3), [0.33, 0.33, 0.34])
        self.assertIsNone(parse_expected_split("90/10", 3))
        self.assertTrue(planned_stop("We planned the test for 28 days in advance"))
        self.assertTrue(planned_stop("Тест длину определили заранее"))
        self.assertFalse(planned_stop("Analyze the A/B test"))


class EngineTests(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")

    def test_user_level_test_with_a_lift(self):
        frame = _users(np.random.default_rng(3), users=80_000, lift=0.15)
        report = ABTestEngine(frame, prompt="Analyze the A/B test").analyze()
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["design"]["variant_column"], "group")
        self.assertEqual(report["design"]["control"], "control")
        self.assertEqual(report["primary_metric"], "converted")
        self.assertEqual(report["recommendation"]["decision"], "ship")
        self.assertNotIn("user_id", {item["metric"] for item in report["results"]})
        json.dumps(report, allow_nan=False)

    def test_runs_without_a_question_only_for_an_unmistakable_split(self):
        frame = _users(np.random.default_rng(4), users=2000)
        self.assertEqual(ABTestEngine(frame).analyze()["status"], "ok")
        cookie = pd.DataFrame({"version": ["gate_30", "gate_40"] * 500, "retained": [0, 1, 1, 0] * 250})
        self.assertEqual(ABTestEngine(cookie, prompt="Analyze the data").analyze()["status"], "not_requested")
        asked = ABTestEngine(cookie, prompt="Which version won the A/B test?").analyze()
        self.assertEqual(asked["design"]["control"], "gate_30")
        self.assertIn("first label", asked["design"]["control_reason"])

    def test_plain_groups_and_variants_run_one_after_another_are_not_experiments(self):
        days = pd.date_range("2025-01-01", periods=400, freq="D")
        frame = pd.DataFrame({"Date": days, "group": ["A"] * 200 + ["B"] * 200, "sales": np.arange(400.0)})
        self.assertEqual(ABTestEngine(frame).analyze()["status"], "not_requested")
        sequential = ABTestEngine(frame, prompt="Which variant won the A/B test?").analyze()
        self.assertEqual(sequential["status"], "insufficient_data")
        self.assertIn("ran at different times", sequential["summary"])

    def test_a_yes_no_outcome_is_not_the_split(self):
        frame = pd.DataFrame({"converted": [0, 1] * 500, "revenue": np.arange(1000.0)})
        self.assertEqual(ABTestEngine(frame, prompt="Did the experiment work?").analyze()["status"], "insufficient_data")

    def test_events_are_rolled_up_per_user(self):
        frame = _events(np.random.default_rng(5))
        mixed = frame.iloc[:3].copy()
        mixed["variant"] = np.where(frame.iloc[:3]["variant"] == "control", "treatment", "control")
        report = ABTestEngine(pd.concat([frame, mixed]), prompt="Did the experiment work?").analyze()
        self.assertTrue(report["design"]["event_level"])
        self.assertEqual(report["design"]["unit_column"], "customer_id")
        self.assertGreaterEqual(report["design"]["mixed_users"], 1)
        self.assertEqual(sum(report["counts"].values()) + report["design"]["mixed_users"], frame["customer_id"].nunique())
        self.assertIn("rows per customer_id", {item["metric"] for item in report["results"]})

    def test_summary_table_of_visitors_and_purchases(self):
        frame = pd.DataFrame({"variant": ["A", "B"], "visitors": [10_000, 10_000], "purchases": [400, 480]})
        report = ABTestEngine(frame, prompt="Did B beat A?").analyze()
        self.assertEqual(report["design"]["kind"], "summary_table")
        item = report["results"][0]
        self.assertAlmostEqual(item["control_value"], 0.04)
        self.assertAlmostEqual(item["relative"], 0.2)
        self.assertEqual(report["recommendation"]["decision"], "ship")

    def test_broken_split_stops_the_readout(self):
        frame = pd.DataFrame({"group": ["control"] * 5000 + ["treatment"] * 4500, "converted": ([1] + [0] * 9) * 950})
        report = ABTestEngine(frame).analyze()
        self.assertTrue(report["srm"]["flagged"])
        self.assertEqual(report["recommendation"]["decision"], "fix_the_split")
        self.assertTrue(all(item["verdict"] == "invalid_split" for item in report["results"]))
        planned = ABTestEngine(frame.iloc[:9450], prompt="Analyze the A/B test, split 53/47").analyze()
        self.assertFalse(planned["srm"]["flagged"])
        self.assertEqual(planned["srm"]["planned"], "from the question")

    def test_lower_is_better_and_trade_offs(self):
        rng = np.random.default_rng(6)
        users = 40_000
        group = rng.choice(["control", "treatment"], users)
        treated = group == "treatment"
        frame = pd.DataFrame({
            "group": group,
            "purchased": (rng.random(users) < np.where(treated, 0.12, 0.10)).astype(int),
            "refund_requested": (rng.random(users) < np.where(treated, 0.05, 0.03)).astype(int),
        })
        report = ABTestEngine(frame, prompt="Analyze the A/B test").analyze()
        refund = next(item for item in report["results"] if item["metric"] == "refund_requested")
        self.assertTrue(refund["lower_is_better"])
        self.assertFalse(refund["good"])
        self.assertEqual(report["recommendation"]["decision"], "trade_off")
        self.assertEqual(report["recommendation"]["harmed_metrics"], ["refund_requested"])

    def test_cuped_is_used_when_a_before_value_exists(self):
        report = ABTestEngine(_with_history(np.random.default_rng(7), lift=0.05), prompt="Analyze the experiment").analyze()
        item = report["results"][0]
        self.assertEqual(item["cuped"]["covariate"], "spend_before")
        self.assertNotIn("spend_before", {entry["metric"] for entry in report["results"]})

    def test_too_small_and_statuses(self):
        tiny = pd.DataFrame({"group": ["control", "treatment"] * 20, "converted": [0, 1, 0, 0] * 10})
        self.assertEqual(ABTestEngine(tiny).analyze()["recommendation"]["decision"], "too_small")
        self.assertEqual(ABTestEngine(pd.DataFrame({"x": [1.0, 2.0]}), prompt="Show x").analyze()["status"], "not_requested")
        self.assertEqual(ABTestEngine(pd.DataFrame(), prompt="A/B test").analyze()["status"], "not_requested")

    def test_dated_tests_are_judged_as_if_checked_every_day(self):
        report = ABTestEngine(_dated_users(np.random.default_rng(12), lift=0.3), prompt="Analyze the A/B test").analyze()
        self.assertEqual(report["monitoring"]["mode"], "sequential")
        self.assertEqual(report["monitoring"]["looks"], 28)
        item = report["results"][0]
        self.assertLess(item["sequential"]["adjusted_p_value"], 0.05)
        self.assertEqual(report["recommendation"]["decision"], "ship")
        planned = ABTestEngine(_dated_users(np.random.default_rng(12), lift=0.3), prompt="Analyze the A/B test, duration planned in advance").analyze()
        self.assertEqual(planned["monitoring"]["mode"], "fixed")
        self.assertEqual(ABTestEngine(_users(np.random.default_rng(12), users=2000)).analyze()["monitoring"]["mode"], "fixed")

    def test_a_test_stopped_when_it_looked_good_is_told_to_keep_running(self):
        decisions = set()
        for seed in range(12):
            frame = _stopped_when_significant(np.random.default_rng(seed))
            report = ABTestEngine(frame, prompt="Analyze the A/B test").analyze()
            decisions.add(report["recommendation"]["decision"])
            if report["recommendation"]["decision"] == "keep_running":
                self.assertEqual(report["results"][0]["verdict"], "not_yet_confirmed")
                self.assertFalse(report["results"][0]["significant"])
                self.assertIn("keep the test running", report["summary"])
        self.assertIn("keep_running", decisions)
        self.assertNotIn("ship", decisions)

    def test_novelty_warning(self):
        report = ABTestEngine(_dated_users(np.random.default_rng(13), lift=0.3, early_only=True), prompt="Analyze the A/B test").analyze()
        self.assertTrue(report["results"][0]["novelty"]["flagged"])
        self.assertTrue(any("novelty effect" in note for note in report["notes"]))

    def test_a_second_column_that_disagrees_with_the_split_is_reported(self):
        frame = _users(np.random.default_rng(8), users=4000)
        frame["landing_page"] = np.where(frame["group"] == "control", "old_page", "new_page")
        frame.loc[:39, "landing_page"] = "new_page"
        report = ABTestEngine(frame).analyze()
        self.assertTrue(any("landing_page does not match group" in note for note in report["notes"]))


class SegmentEngineTests(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")

    def test_finds_the_segment_where_it_worked(self):
        report = ABTestEngine(_segmented(np.random.default_rng(11), lift={"mobile": 0.25}), prompt="Analyze the A/B test").analyze()
        segments = report["segments"]
        self.assertEqual([item["column"] for item in segments["differs"]], ["device"])
        device = segments["differs"][0]
        self.assertEqual(device["levels"][0]["segment"], "mobile")
        self.assertEqual(device["levels"][0]["verdict"], "better")
        self.assertEqual({item["column"] for item in segments["tested"]}, {"device", "country", "new_user"})
        self.assertNotIn("new_user", [item["metric"] for item in report["results"]])
        json.dumps(segments, allow_nan=False)

    def test_no_effect_means_no_segment_story(self):
        report = ABTestEngine(_segmented(np.random.default_rng(12), users=20_000), prompt="Analyze the A/B test").analyze()
        self.assertEqual(report["segments"]["differs"], [])
        self.assertNotIn("segment_hypotheses", report["recommendation"])
        for item in report["segments"]["tested"]:
            self.assertTrue(all(row["verdict"] == "no_reliable_effect" for row in item["levels"]))
            self.assertIsNotNone(explain_ab_segment(item, "converted"))

    def test_a_harmed_segment_is_named_without_changing_the_decision(self):
        frame = _segmented(np.random.default_rng(13), lift={"mobile": 0.2, "desktop": 0.2, "tablet": -0.4})
        report = ABTestEngine(frame, prompt="Analyze the A/B test").analyze()
        self.assertEqual(report["recommendation"]["decision"], "ship")
        warning = report["recommendation"]["segment_warnings"][0]
        self.assertEqual((warning["column"], warning["segment"]), ("device", "tablet"))
        self.assertIn("tablet", report["summary"])
        self.assertIn("before a full rollout", report["summary"])

    def test_a_column_the_variant_changed_does_not_split_users(self):
        frame = _segmented(np.random.default_rng(14), users=20_000, plan_effect=0.05)
        report = ABTestEngine(frame, prompt="Analyze the A/B test: for whom did it work?").analyze()
        self.assertIn("plan_chosen", [item["column"] for item in report["segments"]["skipped"]])
        self.assertNotIn("plan_chosen", [item["column"] for item in report["segments"]["tested"]])
        self.assertTrue(any("plan_chosen was not used" in note for note in report["notes"]))
        # Without a question about segments an unnamed label column is not even considered.
        quiet = ABTestEngine(frame, prompt="Analyze the A/B test").analyze()
        self.assertNotIn("plan_chosen", [item["column"] for item in quiet["segments"]["tested"] + quiet["segments"]["skipped"]])

    def test_event_rows_use_attributes_fixed_per_user_and_pre_test_quarters(self):
        rng = np.random.default_rng(15)
        users = 6_000
        group = rng.choice(["control", "treatment"], users)
        country = rng.choice(["US", "DE", "FR"], users)
        before = rng.gamma(2.0, 20.0, users)
        orders = rng.integers(1, 4, users)
        owner = np.repeat(np.arange(users), orders)
        frame = pd.DataFrame({
            "user_id": owner, "variant": group[owner], "country": country[owner],
            "device": rng.choice(["mobile", "desktop"], owner.size),  # changes between a user's orders
            "spend_before": before[owner], "spend": before[owner] * rng.lognormal(0, 0.3, owner.size),
        })
        report = ABTestEngine(frame, prompt="Did the treatment raise spend in the experiment?").analyze()
        tested = {item["column"]: item for item in report["segments"]["tested"]}
        self.assertIn("country", tested)
        self.assertIn("device", [item["column"] for item in report["segments"]["skipped"]])
        self.assertTrue(all(row["segment"].startswith(("Q1", "Q2", "Q3", "Q4")) for row in tested["spend_before"]["levels"]))

    def test_a_broken_split_has_no_segments(self):
        broken = _segmented(np.random.default_rng(16), users=40_000)
        broken = broken[~((broken["group"] == "treatment") & (np.random.default_rng(1).random(len(broken)) < 0.06))]
        self.assertIsNone(ABTestEngine(broken, prompt="Analyze the A/B test").analyze()["segments"])


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore")
        frame = _users(np.random.default_rng(9), users=60_000, lift=0.15)
        cls.prompt = "Which variant won the A/B test?"
        spec = parse_prompt_to_viz_spec(cls.prompt, list(frame.columns), dataframe=frame)
        cls.dashboard = generate_dashboard_data(frame, spec, prompt=cls.prompt)
        cls.app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
        install_i18n(cls.app)
        for endpoint in ["analysis_history", "decision_cases", "export", "audit_report", "index"]:
            cls.app.add_url_rule("/" + endpoint, endpoint="vibedash." + endpoint, view_func=lambda: "")

    def test_brief_answers_with_the_winner_first(self):
        experiment = self.dashboard["ab_test"]
        self.assertEqual(experiment["status"], "ok")
        json.dumps(experiment, allow_nan=False)
        first = self.dashboard["decision_brief"]["priorities"][0]
        self.assertEqual(first["category"], "ab-test")
        self.assertIn("beats control", first["title"])
        self.assertIn("ab-test", KNOWN_PRIORITY_CATEGORIES)
        self.assertTrue(explain_priority(first, self.dashboard)["headline"].startswith("“treatment” wins"))

    def test_every_verdict_has_plain_wording(self):
        experiment = json.loads(json.dumps(self.dashboard["ab_test"]))
        item = experiment["results"][0]
        for verdict, good in (("increase", True), ("decrease", False), ("no_detectable_effect", None),
                              ("too_small", None), ("invalid_split", None), ("not_yet_confirmed", None)):
            item.update(verdict=verdict, good=good)
            explanation = explain_ab_result(item, experiment["design"])
            self.assertTrue(explanation and all(explanation.values()), verdict)
        for decision in ("ship", "trade_off", "keep_control", "no_winner", "too_small", "fix_the_split", "keep_running"):
            experiment["recommendation"] = {"decision": decision, "variant": "treatment", "harmed_metrics": ["revenue"]}
            self.assertTrue(explain_ab_test(experiment)["headline"], decision)
        self.assertIsNone(explain_ab_test({"status": "not_requested"}))

    def test_report_has_a_variant_section(self):
        report = build_audit_report_context({"dashboard_data": self.dashboard, "prompt": self.prompt})
        with self.app.test_request_context("/"):
            html = render_template("vibedash_audit_report.html", report=report, report_css="")
        self.assertTrue(report["ab_test"]["shown"])
        self.assertIn("4. Which variant won?", html)
        self.assertIn("Fieller 95% CI", html)
        self.assertIn("Apart from the experiment comparison", html)

    def test_segments_reach_the_brief_the_plain_answer_and_the_report(self):
        frame = _segmented(np.random.default_rng(21), lift={"mobile": 0.2, "desktop": 0.2, "tablet": -0.4})
        prompt = "Which variant won the A/B test?"
        spec = parse_prompt_to_viz_spec(prompt, list(frame.columns), dataframe=frame)
        dashboard = generate_dashboard_data(frame, spec, prompt=prompt)
        first = dashboard["decision_brief"]["priorities"][0]
        self.assertTrue(any("differs by device" in line for line in first["evidence"]))
        self.assertIn("tablet is reliably worse", first["action"])
        plain = explain_ab_test(dashboard["ab_test"])
        self.assertIn("“tablet”", plain["action"])
        report = build_audit_report_context({"dashboard_data": dashboard, "prompt": prompt})
        with self.app.test_request_context("/"):
            html = render_template("vibedash_audit_report.html", report=report, report_css="")
        self.assertIn("For whom · device · Effect differs", html)
        self.assertIn("Cochran", html)
        self.assertIn("Same effect within noise", html)


class QualityGateTests(unittest.TestCase):
    def test_quality_gate(self):
        warnings.simplefilter("ignore")
        report = evaluate_ab_tests(seeds=60)
        failed = [item for item in report["scenarios"] if not item["passed"]]
        self.assertEqual(failed, [], json.dumps(failed, indent=1))
        rows = {item["name"]: item for item in report["scenarios"]}
        self.assertGreater(rows["aa_orders_of_repeat_customers"]["naive_rate"], 2 * rows["aa_orders_of_repeat_customers"]["rate"])
        self.assertGreater(rows["cuped_small_lift"]["rate"], rows["cuped_small_lift"]["naive_rate"])
        self.assertGreater(rows["aa_checked_daily"]["naive_rate"], 3 * rows["aa_checked_daily"]["rate"] + 0.05)
        self.assertGreater(rows["aa_segments"]["naive_rate"], 3 * rows["aa_segments"]["rate"] + 0.1)
        self.assertGreater(rows["uniform_lift_segments"]["naive_rate"], 3 * rows["uniform_lift_segments"]["rate"] + 0.1)


if __name__ == "__main__":
    unittest.main()
