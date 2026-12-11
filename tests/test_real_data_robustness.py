"""Fixes found by running 42 real public datasets through the product, each checked on a small table.

The full check on the real files needs the network (``evaluate_real_data.py``); these tests rebuild
the problem each file showed, so CI keeps them fixed without downloading anything.
"""

import io
import unittest
import warnings

import numpy as np
import pandas as pd

from src.column_semantics import is_code_name, is_count_like, profile_dataframe_columns
from src.core.adapters import series_interval_forecast_findings
from src.panel_forecast_intervals import forecast_panel_with_intervals
from src.serial_windows import record_windows, series_windows
from src.table_reader import convert_compact_dates, describe_read, drop_total_rows, read_numbers, read_table
from vibedash.data_profile import profile_data
from vibedash.driver_analysis import comparison_windows
from vibedash.panel_forecast_task import run_series_forecast
from vibedash.real_data_cases import CASES, DATASETS, VARIANTS, Case, score
from vibedash.task_router import route_task
from vibedash.temporal_engine import TemporalAnalysisEngine, prepare_series
from vibedash.two_level_report import _scope_note

warnings.simplefilter("ignore")


def _roles(frame):
    return {column: profile["role"] for column, profile in profile_dataframe_columns(frame).items()}


def _monthly_passengers(months=144, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(months)
    values = (120 + 2.5 * t) * (1 + 0.2 * np.sin(2 * np.pi * t / 12)) + rng.normal(0, 4, months)
    return pd.DataFrame({"Month": pd.date_range("1949-01-01", periods=months, freq="MS").strftime("%Y-%m"),
                         "Passengers": np.round(values).astype(int)})


class ReaderTests(unittest.TestCase):
    def test_placeholders_in_a_number_column_become_missing_values(self):
        # telco TotalCharges (" "), police_killings age ("Unknown") and share_white ("-")
        frame = pd.DataFrame({"TotalCharges": ["29.85", " ", "1889.5", "108.15", ""],
                              "age": ["16", "27", "Unknown", "36", "22"],
                              "share": ["60.5", "-", "73.1", "18.0", "?"]})
        frame, converted, missing = read_numbers(frame, comma_delimited=True)
        self.assertTrue(all(pd.api.types.is_float_dtype(frame[column]) for column in frame))
        self.assertEqual(int(frame["age"].isna().sum()), 1)
        self.assertEqual(missing["share"]["cells"], 2)
        self.assertEqual(converted, {})  # plain numbers: no format to report

    def test_codes_with_leading_zeros_and_mostly_dashes_stay_text(self):
        frame = pd.DataFrame({"zip": ["02134", "10001", "-", "00501"], "note": ["-", "-", "-", "4"]})
        frame, _, missing = read_numbers(frame, comma_delimited=True)
        self.assertEqual(frame["zip"].tolist(), ["02134", "10001", "-", "00501"])
        self.assertEqual(frame["note"].tolist(), ["-", "-", "-", "4"])
        self.assertEqual(missing, {})

    def test_currency_percent_and_accounting_negatives(self):
        frame = pd.DataFrame({"Sales": ["$221.98", "$3,709.40", "$12.00"], "Profit": ["$62.15", "($288.77)", "$1.00"],
                              "Discount": ["0%", "10%", "25%"], "Цена": ["1 200 ₽", "350 ₽", "99 ₽"]})
        frame, converted, _ = read_numbers(frame, comma_delimited=True)
        self.assertEqual(frame["Sales"].tolist(), [221.98, 3709.40, 12.0])
        self.assertEqual(frame["Profit"].tolist(), [62.15, -288.77, 1.0])
        self.assertEqual(frame["Discount"].tolist(), [0.0, 10.0, 25.0])
        self.assertEqual(frame["Цена"].tolist(), [1200.0, 350.0, 99.0])
        self.assertIn("currency sign", converted["Profit"])
        self.assertIn("percent sign", converted["Discount"])

    def test_a_values_left_empty_are_reported(self):
        frame = pd.DataFrame({"value": [str(number) for number in range(60)] + ["about 7"]})
        frame, _, missing = read_numbers(frame, comma_delimited=True)
        self.assertEqual(missing["value"]["unreadable"], ["about 7"])

    def test_total_row_is_dropped_only_when_it_is_a_total(self):
        frame = pd.DataFrame({"Region": ["North", "South", "East", "Total"], "Sales": [10.0, 20.0, 30.0, 60.0]})
        kept, dropped = drop_total_rows(frame)
        self.assertEqual(len(kept), 3)
        self.assertEqual(dropped[0]["matches_sum_of"], ["Sales"])
        team = pd.DataFrame({"Team": ["A", "B", "C", "Total"], "City": ["x", "y", "z", "w"], "Goals": [1, 2, 3, 4]})
        self.assertEqual(len(drop_total_rows(team)[0]), 4)  # a team called "Total" whose goals are not the sum

    def test_compact_dates_need_a_date_name_and_valid_days(self):
        frame = pd.DataFrame({"Date": [20250131, 20250201, 20250202], "order_id": [20250131, 20250132, 20250133]})
        frame, converted = convert_compact_dates(frame)
        self.assertEqual(converted, ["Date"])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(frame["Date"]))
        self.assertEqual(frame["order_id"].tolist(), [20250131, 20250132, 20250133])
        bad = pd.DataFrame({"date": [20250131, 20251399]})
        self.assertEqual(convert_compact_dates(bad)[1], [])

    def test_a_russian_report_with_totals_reads_end_to_end(self):
        text = "Месяц;Выручка\n2024-01;1 200,50\n2024-02;-\n2024-03;980,25\nИтого;2 180,75\n"
        result = read_table(text.encode("cp1251"))
        self.assertEqual(len(result.frame), 3)
        self.assertTrue(np.isnan(result.frame["Выручка"].iloc[1]))
        sentence = describe_read(result.report)
        self.assertIn("totals row", sentence)
        self.assertIn("read as missing", sentence)


class RoleTests(unittest.TestCase):
    def test_written_months_before_1800_are_dates(self):
        # sunspots: monthly counts since 1749
        frame = pd.DataFrame({"Month": pd.date_range("1749-01-01", periods=40, freq="MS").strftime("%Y-%m"),
                              "Sunspots": np.arange(40.0)})
        self.assertEqual(_roles(frame)["Month"], "temporal")

    def test_russian_and_unnamed_month_columns_are_dates(self):
        frame = _monthly_passengers(36).rename(columns={"Month": "Месяц"})
        self.assertEqual(_roles(frame)["Месяц"], "temporal")
        frame = _monthly_passengers(36).rename(columns={"Month": "period_label"})
        self.assertEqual(_roles(frame)["period_label"], "temporal")

    def test_numeric_codes_are_not_measures(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame({"Postal Code": rng.integers(10000, 99999, 300), "Major_code": rng.integers(1100, 6403, 300),
                              "lines_of_code": rng.integers(0, 5000, 300), "Sales": rng.gamma(2, 50, 300)})
        roles = _roles(frame)
        self.assertEqual(roles["Postal Code"], "identifier")
        self.assertEqual(roles["Major_code"], "identifier")
        self.assertEqual(roles["lines_of_code"], "measure")
        self.assertTrue(is_code_name("isbn13") and is_code_name("fips") and not is_code_name("lines_of_code"))

    def test_a_number_that_matches_a_text_column_one_to_one_is_its_code(self):
        states = np.array([f"State {index}" for index in range(30)])
        codes = np.arange(30) * 2 + 1
        rng = np.random.default_rng(1)
        pick = np.concatenate([np.arange(30), rng.integers(0, 30, 170)])
        frame = pd.DataFrame({"state": states[pick], "state_fp": codes[pick], "income": rng.normal(50, 10, 200)})
        profiles = profile_dataframe_columns(frame)
        self.assertEqual(profiles["state_fp"]["role"], "category")
        self.assertEqual(profiles["state_fp"]["code_of"], "state")

    def test_counts_with_few_values_are_measures_and_codes_stay_categories(self):
        rng = np.random.default_rng(2)
        frame = pd.DataFrame({"goals": rng.poisson(1.6, 800), "defects": rng.poisson(6, 800),
                              "incidents": np.minimum(rng.negative_binomial(1, 0.15, 800), 76),
                              "region_code": rng.integers(0, 12, 800)})
        roles = _roles(frame)
        self.assertEqual((roles["goals"], roles["defects"], roles["incidents"]), ("measure", "measure", "measure"))
        self.assertEqual(roles["region_code"], "category")
        self.assertFalse(is_count_like(pd.Series([1, 2, 3, 4, 5, 6] * 20), 6))


class TaskTests(unittest.TestCase):
    def test_a_target_named_by_a_verb_form(self):
        # titanic: "Predict who will survive" -> Survived
        frame = pd.DataFrame({"Survived": [0, 1] * 50, "Age": np.arange(100.0), "Sex": ["m", "f"] * 50})
        route = route_task(profile_data(frame, prompt="Predict who will survive"), "Predict who will survive")
        self.assertEqual((route["task"], route["target"]), ("predict", "Survived"))

    def test_one_series_is_forecast_with_checked_intervals(self):
        frame = _monthly_passengers()
        question = "Forecast Passengers for the next 12 months"
        profile = profile_data(frame, prompt=question)
        self.assertEqual(route_task(profile, question)["task"], "forecast_series")
        report = run_series_forecast(frame, profile, question)
        self.assertEqual((report["status"], report["mode"], report["horizon"], report["units"]), ("ok", "series", 12, 1))
        self.assertEqual(report["window_stride"], 1)
        self.assertGreaterEqual(report["check"]["calibration_scores_per_step"], 19)  # enough for the 95% interval
        self.assertEqual(set(report["check"]["coverage"]), {"0.80", "0.95"})
        self.assertLess(report["methods"][report["method"]], report["naive_mase"])
        self.assertEqual(len(report["forecasts"][0]["point"]), 12)
        finding = series_interval_forecast_findings(report)[0]
        self.assertEqual((finding.task, finding.verdict, finding.subject), ("forecast_series", "observed", ("Passengers",)))

    def test_a_series_too_short_for_the_horizon_is_refused_with_a_reason(self):
        frame = _monthly_passengers(20)
        profile = profile_data(frame)
        report = run_series_forecast(frame, profile, "Forecast Passengers for the next 12 months")
        self.assertEqual(report["status"], "insufficient_data")
        self.assertIn("longest horizon", report["summary"])

    def test_overlapping_windows_never_calibrate_on_the_checked_window(self):
        rng = np.random.default_rng(3)
        series = np.cumsum(rng.normal(0, 1, 120)) + 50
        result = forecast_panel_with_intervals([series], horizon=6, period=1, windows=30, methods=("naive", "theta"),
                                               stride=1)
        self.assertEqual(result["check"]["calibration_scores_per_step"], 30 - 6)
        with self.assertRaises(ValueError):
            forecast_panel_with_intervals([series], horizon=6, period=1, windows=4, stride=7)


class TimeTests(unittest.TestCase):
    def test_two_centuries_of_months_are_read_by_quarter(self):
        dates = pd.Series(pd.date_range("1749-01-01", periods=2400, freq="MS"))
        prepared = prepare_series(dates, pd.Series(np.arange(2400.0)), column="x", unit="number")
        self.assertEqual(prepared.grain, "quarter")

    def test_every_fifth_year_is_a_regular_series(self):
        # gapminder: 142 countries, 1952, 1957, ..., 2007
        years = np.arange(1952, 2008, 5)
        frame = pd.DataFrame({"year": np.tile(years, 20), "country": np.repeat([f"c{i}" for i in range(20)], len(years)),
                              "lifeExp": np.tile(np.linspace(48, 67, len(years)), 20)})
        prepared = prepare_series(frame["year"], frame["lifeExp"], column="lifeExp", unit="number")
        self.assertEqual((prepared.grain, prepared.step, prepared.period_count), ("year", 5, 12))
        result = TemporalAnalysisEngine(frame).analyze()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["series"][0]["trend"]["direction"], "increasing")

    def test_windows_for_quarters_and_years(self):
        self.assertEqual(comparison_windows("year", "1970-01-01", "2020-01-01")[0][2], pd.Timestamp("2019-01-01"))
        self.assertEqual(comparison_windows("quarter", "2020-01-01", "2024-07-01")[0][2], pd.Timestamp("2023-07-01"))

    def test_records_that_carry_a_year_are_compared_within_years(self):
        # planets: about 40 discoveries a year; each row is a separate planet, not a point of a series
        rng = np.random.default_rng(4)
        years = rng.integers(1999, 2015, 800)
        frame = pd.DataFrame({"year": years, "method": rng.choice(["Transit", "Radial Velocity"], 800),
                              "mass": rng.gamma(2, 1, 800)})
        design = series_windows(frame, "year")
        self.assertEqual((design["resolution"], design["grain"], design["windows"]), ("yearly records", "year", 16))
        # the same countries every year are a panel, not records
        panel = pd.DataFrame({"Year": np.repeat(np.arange(1970, 2021), 12),
                              "Country": np.tile([f"k{i}" for i in range(12)], 51), "Life": rng.normal(75, 3, 612)})
        self.assertIsNone(record_windows(panel, "Year"))


class AnswerTests(unittest.TestCase):
    def test_a_named_group_without_a_result_gets_a_note(self):
        from src.core.contract import Finding

        finding = Finding(engine="statistical", task="associations", status="answered", verdict="association",
                          evidence="moderate", headline="Sales and Profit move together", subject=("Sales", "Profit"))
        note = _scope_note(["Sales"], [finding], [], ["Region"])
        self.assertIn("Region", note)
        self.assertEqual(_scope_note(["Sales"], [finding], []), "")
        self.assertIn("read as a category", _scope_note(["goals"], [finding], ["goals"]))


class EvaluationTests(unittest.TestCase):
    def test_manifest_is_complete(self):
        self.assertEqual(len(DATASETS), 42)
        self.assertGreaterEqual(len(CASES), 40)
        for case in CASES:
            self.assertIn(case.dataset, DATASETS)
            self.assertTrue(case.variant is None or case.variant in VARIANTS)
        self.assertTrue(all(len(item.sha256) == 64 and item.url.startswith("https://") for item in DATASETS.values()))

    def test_variants_build_readable_files(self):
        superstore = pd.DataFrame({"Order Date": ["1/2/2014", "1/3/2014", "1/4/2014"], "Region": ["A", "B", "A"],
                                   "Category": ["x", "y", "x"], "Sales": [10.5, 2000.25, 7.0],
                                   "Profit": [1.0, -30.5, 2.0], "Quantity": [1, 2, 3], "Discount": [0.0, 0.1, 0.25]})
        raw = superstore.to_csv(index=False).encode()
        for name in ("excel_with_title", "russian_excel_csv", "money_and_total"):
            filename, data = VARIANTS[name](raw)
            frame = read_table(io.BytesIO(data)).frame
            self.assertEqual(len(frame), 3, name)
            sales = "Выручка" if name == "russian_excel_csv" else "Sales"
            self.assertAlmostEqual(float(frame[sales].sum()), 2017.75, places=2, msg=name)

    def test_scoring(self):
        case = Case("diamonds", "Does price differ between cut groups?", "associations", "price", also="cut")
        right = {"task": "associations", "route_status": "routed", "headline": "price differs by cut",
                 "caution": "", "answer_subjects": [["price", "cut"]]}
        self.assertEqual(score(case, right), "correct")
        self.assertEqual(score(case, dict(right, answer_subjects=[["price", "carat"]])), "wrong")
        self.assertEqual(score(case, dict(right, answer_subjects=[["price", "carat"]], caution="no result about cut")),
                         "honest_miss")


if __name__ == "__main__":
    unittest.main()
