"""Step 32: the effect of a dated event without an experiment.

Interrupted time series for one series, the question and data readers that find the event, the
on/off column choice, short histories in panels, and two answers the blind exam had wrong
(a lake level with strong memory, heights and weights of 15 groups).
"""

import hashlib
import io
import unittest
import warnings

import numpy as np
import pandas as pd

from src.change_effect import before_after, interrupted_series
from src.core.contract import Check, Effect, Finding
from src.table_reader import convert_quarter_labels, read_table
from vibedash import event_cases
from vibedash.change_effect_engine import ChangeEffectEngine, choose_switch, flag_view, parse_change_dates
from vibedash.data_profile import profile_data
from vibedash.findings import change_effect_findings
from vibedash.statistical_engine import StatisticalValidationEngine
from vibedash.task_router import route_task
from vibedash.two_level_report import plain_view



def _ar(rng, size, rho, scale):
    noise = np.zeros(size)
    shocks = rng.normal(0.0, scale, size)
    for index in range(size):
        noise[index] = shocks[index] + (rho * noise[index - 1] if index else 0.0)
    return noise


def _weekly(seed, *, slope=0.0, jump=0.0, earlier=0, growth=0.004, size=110, start=80):
    rng = np.random.default_rng(seed)
    t = np.arange(size)
    log = growth * t + 0.1 * np.sin(2 * np.pi * t / 52) + _ar(rng, size, 0.5, 0.04)
    log[start:] += jump + slope * (t[start:] - start + 1)
    if earlier:
        log[start - earlier:] += 0.15
    return np.exp(np.log(1000) + log), start


class InterruptedSeriesTests(unittest.TestCase):
    def test_growth_after_the_change_is_found_where_the_jump_test_misses_it(self):
        values, start = _weekly(1, slope=0.006)
        model = interrupted_series(values, "week", start)
        jump = before_after(values, "week", start)
        self.assertLess(model["p_value"], 0.05)
        self.assertGreater(model["effect"], 0)
        self.assertGreater(jump["p_value"], 0.05)
        self.assertTrue(model["log_scale"])
        self.assertTrue(model["seasonal_adjustment"])
        self.assertLess(model["interval"][0], model["effect"])

    def test_steady_growth_is_not_an_effect(self):
        flagged = 0
        for seed in range(20):
            values, start = _weekly(100 + seed, growth=0.006)
            flagged += interrupted_series(values, "week", start, sims=99)["p_value"] < 0.05
        self.assertLessEqual(flagged, 3)

    def test_a_move_before_the_date_is_not_credited_to_the_change(self):
        values, start = _weekly(5, earlier=6)
        model = interrupted_series(values, "week", start)
        self.assertGreaterEqual(model["moved_before"], 4)

    def test_negative_values_stay_on_their_own_scale(self):
        values, start = _weekly(6, jump=0.2)
        shifted = np.log(values) - 7.5
        model = interrupted_series(shifted, "week", start)
        self.assertFalse(model["log_scale"])
        self.assertAlmostEqual(model["effect"], 0.2, delta=0.08)

    def test_engine_says_too_early_with_two_periods_after(self):
        rng = np.random.default_rng(3)
        weeks = pd.date_range("2023-01-02", periods=90, freq="W-MON")
        frame = pd.DataFrame({"week": weeks, "tickets": 700 * np.exp(_ar(rng, 90, 0.4, 0.06))})
        report = ChangeEffectEngine(frame, prompt=f"Did tickets fall after the new page on {weeks[88].date()}?").analyze()
        self.assertEqual(report["results"], [])
        self.assertIn("only 2 week(s) after the change", report["summary"])

    def test_engine_names_a_move_before_the_date_in_plain_words(self):
        values, start = _weekly(5, earlier=6)
        weeks = pd.date_range("2022-01-03", periods=len(values), freq="W-MON")
        frame = pd.DataFrame({"week": weeks, "users": values})
        report = ChangeEffectEngine(frame, prompt=f"Did users change after the update on {weeks[start].date()}?").analyze()
        item = report["results"][0]
        self.assertEqual(item["verdict"], "moved_before")
        finding = change_effect_findings(report)[0]
        self.assertEqual(finding.verdict, "no_reliable_difference")
        self.assertIn("before the change", plain_view(finding)["headline"])
        self.assertIn("ещё до изменения", plain_view(finding, language="ru")["headline"])

    def test_engine_uses_the_trend_model_for_one_series(self):
        values, start = _weekly(1, slope=0.006)
        weeks = pd.date_range("2022-01-03", periods=len(values), freq="W-MON")
        frame = pd.DataFrame({"week": weeks, "orders": values})
        report = ChangeEffectEngine(frame, prompt=f"Did orders grow after the launch on {weeks[start].date()}?").analyze()
        item = report["results"][0]
        self.assertEqual(item["verdict"], "increase")
        self.assertIn("Segmented regression", item["method"])
        self.assertIsNotNone(item["lead_check"]["p_value"])


class FindingTheEventTests(unittest.TestCase):
    def test_quarters_in_questions(self):
        for text in ("after Q3 2011", "after 2011Q3", "since the 3rd quarter of 2011", "после 3 квартала 2011"):
            self.assertEqual(parse_change_dates(text)[0]["date"], pd.Timestamp("2011-07-01"), text)

    def test_quarter_labels_in_data(self):
        frame = pd.DataFrame({"Quarter": ["Q42010", "Q1 2011", "2011-Q2", "3 кв. 2011"], "code": ["Q1", "x", "y", "z"]})
        converted, columns = convert_quarter_labels(frame)
        self.assertEqual(columns, ["Quarter"])
        self.assertEqual(list(converted["Quarter"].dt.month), [10, 1, 4, 7])
        self.assertEqual(converted["code"].tolist(), ["Q1", "x", "y", "z"])
        twice = pd.DataFrame([["Q1 2011", "a"]] * 4, columns=["when", "when"])
        self.assertEqual(convert_quarter_labels(twice)[1], ["when"])
        read = read_table(b"Quarter,Rate\nQ42010,1\nQ12011,2\nQ22011,3\nQ32011,4\n")
        self.assertEqual(read.report.get("quarter_dates"), ["Quarter"])

    def test_after_a_date_routes_to_the_change(self):
        years = pd.DataFrame({"time": np.arange(1871, 1971), "value": np.linspace(1100, 900, 100)})
        for question in ("Did value drop after 1898?", "Выросло ли value после 1898 года?"):
            profile = profile_data(years, prompt=question)
            route = route_task(profile, question)
            self.assertEqual((route["task"], route["status"]), ("change_effect", "routed"), question)
        forecast = "Forecast value for the next 5 years after 1960"
        self.assertNotEqual(route_task(profile_data(years, prompt=forecast), forecast)["task"], "change_effect")

    def test_named_switch_column_wins_and_unnamed_ones_are_not_guessed(self):
        candidates = [("r20101", {"column": "r20101"}), ("r20102", {"column": "r20102"}), ("post", {"column": "post"})]
        self.assertEqual(choose_switch(candidates, "Did homicide rise after the law (post)?")[0], "post")
        self.assertEqual(choose_switch(candidates[:2], "Did homicide rise after the law?"), None)
        self.assertEqual(choose_switch(candidates[:1], "Did homicide rise?")[0], "r20101")
        hinted = [("r1", {}), ("policy_on", {})]
        self.assertEqual(choose_switch(hinted, "Did it work?")[0], "policy_on")

    def test_a_share_of_the_period_switches_on_at_its_first_value_above_zero(self):
        flag = flag_view(pd.Series([0, 0, 0.25, 1, 1, 0, 0, 0, 0, 0]))
        self.assertEqual(flag.tolist(), [0, 0, 1, 1, 1, 0, 0, 0, 0, 0])
        self.assertIsNone(flag_view(pd.Series([0.1, 0.5, 0.7])))

    def test_units_with_a_short_history_stay_in_a_panel(self):
        rng = np.random.default_rng(2)
        rows = []
        for state in range(30):
            adopt = 2005 if state < 10 else None
            for year in range(2000, 2011):
                on = adopt is not None and year >= adopt
                rows.append({"state": f"S{state}", "year": year, "law": int(on),
                             "rate": 5 + state * 0.1 + 0.05 * (year - 2000) + rng.normal(0, 0.1) + (0.4 if on else 0)})
        report = ChangeEffectEngine(pd.DataFrame(rows), prompt="Did rate rise after the law?", draws=199).analyze()
        item = report["results"][0]
        self.assertEqual(len(item["changed_units"]), 10)
        self.assertEqual(item["verdict"], "increase")
        self.assertIsNotNone(item["pretrend"])


class BlindExamAnswerTests(unittest.TestCase):
    def test_strong_link_on_fifteen_rows_is_a_link_not_a_copy(self):
        heights = np.arange(58, 73)
        weights = np.array([115, 117, 120, 123, 126, 129, 132, 135, 139, 142, 146, 150, 154, 159, 164])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = StatisticalValidationEngine(pd.DataFrame({"height": heights, "weight": weights})).analyze()
        test = next(item for item in report["tests"] if set(item["columns"]) == {"height", "weight"})
        self.assertFalse(test.get("structural_dependency"))
        self.assertTrue(test["significant"])

    def test_drift_with_strong_memory_is_described_not_called_a_trend(self):
        finding = Finding(engine="temporal", task="trends", status="answered", verdict="no_reliable_difference",
                          evidence="none", kind="trend", subject=("level",), headline="level: no reliable trend.",
                          effect=Effect.build(-0.004, "relative", "change in level over the analysed period"),
                          checks=(Check("values independent of their neighbours", "warning", "x"),))
        self.assertIn("ended about 0.4% lower", plain_view(finding)["headline"])
        self.assertIn("ниже", plain_view(finding, language="ru")["headline"])


class ExamTests(unittest.TestCase):
    def test_exam_is_frozen_and_reproducible(self):
        self.assertEqual(event_cases.WRITTEN, "2026-12-17")
        self.assertEqual(len(event_cases.CASES), 16)
        for name, build in event_cases.SYNTHETIC.items():
            self.assertEqual(hashlib.sha256(build()).hexdigest(), hashlib.sha256(build()).hexdigest(), name)
        for case in event_cases.CASES:
            self.assertEqual(case.task, "change_effect")
            self.assertTrue(case.dataset in event_cases.DATASETS or case.dataset in event_cases.SYNTHETIC)
        frame = pd.read_csv(io.BytesIO(event_cases.launch_level()))
        self.assertEqual(len(frame), 48)


if __name__ == "__main__":
    unittest.main()
