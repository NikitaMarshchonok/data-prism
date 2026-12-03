"""Failures found by running the engine on public datasets, each rebuilt as a small table.

Every test names the public table that showed the problem (seaborn, UCI and
plotly sample data); the data here is synthetic and only keeps the feature
that broke the engine.
"""

import json
import unittest

import numpy as np
import pandas as pd

from src.column_semantics import profile_dataframe_columns
from src.repeated_entities import detect_entity_column
from src.semantic_contract import infer_semantic_contract
from src.serial_windows import series_shortfall
from src.table_reader import derive_calendar_date, describe_read, numeric_header, read_table
from vibedash.decision_brief import build_decision_brief
from vibedash.group_quality import _weather_days
from vibedash.plain_language import explain_statistics
from vibedash.statistical_engine import StatisticalValidationEngine


def _roles(frame):
    return {column: profile["role"] for column, profile in profile_dataframe_columns(frame).items()}


class ColumnRoleTests(unittest.TestCase):
    def test_true_false_columns_are_categories(self):
        # titanic: adult_male and alone are bool columns and crashed the profiler.
        rng = np.random.default_rng(1)
        frame = pd.DataFrame({
            "fare": rng.gamma(2.0, 15.0, 300),
            "alone": rng.random(300) < 0.6,
            "adult_male": rng.random(300) < 0.5,
        })
        profiles = profile_dataframe_columns(frame)
        self.assertEqual(profiles["alone"]["role"], "category")
        self.assertFalse(profiles["alone"]["is_numeric"])
        report = StatisticalValidationEngine(frame).analyze(max_results=10)
        self.assertEqual(report["status"], "ok")
        json.dumps(report, allow_nan=False)

    def test_calendar_words_hold_dates_only_when_the_values_are_dates(self):
        # tips (day = Thur/Fri, time = Lunch/Dinner), exercise (time = "15 min"),
        # flights (month = January...), mpg (model_year = 70-82).
        rng = np.random.default_rng(2)
        n = 240
        frame = pd.DataFrame({
            "day": rng.choice(["Thur", "Fri", "Sat", "Sun"], n),
            "time": rng.choice(["Lunch", "Dinner"], n),
            "duration time": rng.choice(["1 min", "15 min", "30 min"], n),
            "month": rng.choice(["January", "February", "March"], n),
            "model_year": rng.integers(70, 83, n),
            "week": rng.integers(1, 53, n),
            "clock time": rng.choice(["12:30", "13:45", "18:00"], n),
            "tip": rng.gamma(2.0, 1.5, n),
        })
        roles = _roles(frame)
        for column in ("day", "time", "duration time", "month", "model_year", "week", "clock time"):
            self.assertNotEqual(roles[column], "temporal", column)
        self.assertEqual(roles["model_year"], "category")

    def test_real_dates_and_years_stay_temporal(self):
        frame = pd.DataFrame({
            "Year": np.repeat(np.arange(1990, 2010), 3),
            "Month": [f"{1990 + i // 12}-{i % 12 + 1:02d}" for i in range(60)],
            "Quarter": [f"{2000 + i // 4}Q{i % 4 + 1}" for i in range(60)],
            "Value": np.arange(60.0),
        })
        roles = _roles(frame)
        self.assertEqual(roles["Year"], "temporal")
        self.assertEqual(roles["Month"], "temporal")
        self.assertEqual(roles["Quarter"], "temporal")

    def test_a_score_with_many_values_is_a_measure(self):
        # nba: points per game (about 120 distinct integers) were read as a category.
        rng = np.random.default_rng(3)
        frame = pd.DataFrame({"pts": rng.integers(60, 180, 20_000), "children": rng.integers(0, 6, 20_000)})
        roles = _roles(frame)
        self.assertEqual(roles["pts"], "measure")
        self.assertEqual(roles["children"], "category")

    def test_the_time_axis_is_the_date_not_the_year(self):
        # nba: year_id comes before date_game, and the year was taken as the time axis.
        dates = pd.date_range("2010-01-01", periods=400)
        frame = pd.DataFrame({
            "year_id": dates.year,
            "date_game": dates.strftime("%m/%d/%Y"),
            "pts": np.random.default_rng(4).normal(100, 10, 400),
        })
        contract = infer_semantic_contract(frame)
        time_axis = [item["name"] for item in contract["columns"] if item["is_time"]]
        self.assertEqual(time_axis, ["date_game"])


class TableReadingTests(unittest.TestCase):
    def test_a_file_without_a_header_row_keeps_its_first_row(self):
        # pima-indians-diabetes.data: the first patient became the column names.
        body = "6,148,72,35,0,33.6,0.627,50,1\n1,85,66,29,0,26.6,0.351,31,0\n8,183,64,0,0,23.3,0.672,32,1\n"
        result = read_table(body.encode())
        self.assertEqual(list(result.frame.columns), [f"Column {index}" for index in range(1, 10)])
        self.assertEqual(len(result.frame), 3)
        self.assertEqual(result.frame.iloc[0, 1], 148)
        self.assertIsNone(result.report["header_row"])
        self.assertTrue(any("first row holds only numbers" in warning for warning in result.report["warnings"]))
        self.assertIn("Column 1", describe_read(result.report))

    def test_year_headers_and_named_headers_are_kept(self):
        self.assertFalse(numeric_header(["2019", "2020", "2021"]))
        self.assertFalse(numeric_header(["Region", "2020", "2021"]))
        self.assertTrue(numeric_header(["6", "148", "33.6"]))
        result = read_table(b"Revenue,Visitors\n10,3\n12,4\n")
        self.assertEqual(list(result.frame.columns), ["Revenue", "Visitors"])
        self.assertEqual(result.report["header_row"], 1)

    def test_year_and_month_columns_become_one_date(self):
        # seaborn flights: year and month (names) in separate columns.
        months = ["January", "February", "March", "April", "May", "June", "July",
                  "August", "September", "October", "November", "December"]
        body = "year,month,passengers\n" + "".join(
            f"{1949 + index // 12},{months[index % 12]},{100 + index}\n" for index in range(144)
        )
        result = read_table(body.encode())
        frame = result.frame
        self.assertEqual(list(frame.columns), ["Date", "year", "month", "passengers"])
        self.assertEqual(frame["Date"].iloc[13], pd.Timestamp("1950-02-01"))
        self.assertEqual(result.report["derived_date"], {"column": "Date", "from": ["year", "month"]})
        self.assertIn("built from year + month", describe_read(result.report))
        contract = infer_semantic_contract(frame)
        self.assertEqual([item["name"] for item in contract["columns"] if item["is_time"]], ["Date"])

    def test_russian_month_names_and_a_day_column(self):
        frame = pd.DataFrame({
            "Год": [2024] * 6,
            "Месяц": ["январь", "января", "фев", "март", "мая", "июнь"],
            "День": [1, 2, 3, 4, 5, 6],
            "Продажи": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        })
        built, derived = derive_calendar_date(frame)
        self.assertEqual(derived["from"], ["Год", "Месяц", "День"])
        self.assertEqual(
            list(built["Date"]),
            [pd.Timestamp(day) for day in ("2024-01-01", "2024-01-02", "2024-02-03", "2024-03-04", "2024-05-05", "2024-06-06")],
        )

    def test_no_date_is_built_when_one_already_exists_or_parts_are_not_calendar(self):
        dated = pd.DataFrame({"Date": ["2024-01-05", "2024-02-05", "2024-03-05"], "year": [2024] * 3, "month": [1, 2, 3]})
        self.assertIsNone(derive_calendar_date(dated)[1])
        bike = pd.DataFrame({"yr": [0, 0, 1, 1], "mnth": [1, 2, 1, 2], "cnt": [1, 2, 3, 4]})
        self.assertIsNone(derive_calendar_date(bike)[1])


class EntityTests(unittest.TestCase):
    def test_month_names_are_not_entities(self):
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        frame = pd.DataFrame({"month": months * 12, "passengers": np.arange(144.0)})
        self.assertIsNone(detect_entity_column(frame, profile_dataframe_columns(frame), min_entities=8))

    def test_a_column_with_too_few_values_gives_way_to_one_with_enough(self):
        # nba: lg_id (NBA/ABA) was chosen over the team column.
        rng = np.random.default_rng(5)
        teams = np.array([f"T{index}" for index in range(30)])
        team = rng.choice(teams, 3000)
        frame = pd.DataFrame({
            "lg_id": np.where(np.isin(team, teams[:4]), "ABA", "NBA"),
            "fran_id": team,
            "pts": rng.normal(100, 10, 3000),
        })
        design = detect_entity_column(frame, profile_dataframe_columns(frame), min_entities=8)
        self.assertEqual(design["entity_column"], "fran_id")


class PanelUnitTests(unittest.TestCase):
    def _panel(self, units):
        dates = pd.date_range("2024-01-01", periods=60)
        rng = np.random.default_rng(6)
        return pd.DataFrame({
            "Date": np.tile(dates, units),
            "Area": np.repeat([f"Area {index}" for index in range(units)], len(dates)),
            "Sales": rng.normal(100, 10, units * len(dates)),
        })

    def test_units_seen_once_per_date_form_a_panel(self):
        frame = self._panel(10)
        design = detect_entity_column(frame, profile_dataframe_columns(frame), min_entities=8)
        self.assertEqual((design["entity_column"], design["reason"]), ("Area", "panel_unit"))

    def test_few_units_or_one_label_per_date_are_not_a_panel(self):
        frame = self._panel(4)
        self.assertIsNone(detect_entity_column(frame, profile_dataframe_columns(frame), min_entities=8))
        dates = pd.date_range("2024-01-01", periods=200)
        series = pd.DataFrame({"Date": dates, "Promo": np.where(dates.day % 3 == 0, "Yes", "No"), "Sales": np.arange(200.0)})
        self.assertIsNone(detect_entity_column(series, profile_dataframe_columns(series), min_entities=8))


class StatisticsTests(unittest.TestCase):
    def test_rare_weather_kinds_do_not_hide_a_clear_difference(self):
        # seattle-weather: snow, drizzle and fog left the joint test with 1.3 df (p=0.14)
        # while rain against sun alone had p=1.8e-8.
        frame = _weather_days(np.random.default_rng(13), effect=1.0)
        report = StatisticalValidationEngine(frame).analyze(max_results=20)
        test = next(item for item in report["tests"] if set(item["columns"]) == {"Rainfall", "Weather"})
        self.assertTrue(test["significant"])
        json.dumps(report, allow_nan=False)

    def test_the_overall_test_switches_to_bonferroni_when_the_joint_test_is_weak(self):
        found = None
        for seed in range(40):
            frame = _weather_days(np.random.default_rng(200 + seed), effect=1.0)
            report = StatisticalValidationEngine(frame).analyze(max_results=20)
            test = next(item for item in report["tests"] if set(item["columns"]) == {"Rainfall", "Weather"})
            if test["estimates"].get("overall_test") == "bonferroni_pairs":
                found = test
                break
        self.assertIsNotNone(found)
        self.assertIn("overall test: Bonferroni over pairs", found["method"])
        self.assertTrue(any("(Bonferroni)" in item for item in found["limitations"]))
        smallest = min(pair["adjusted_p_value"] for pair in found["estimates"]["pairwise"]) if found["estimates"].get("pairwise") else None
        if smallest is not None:
            self.assertGreaterEqual(found["raw_p_value"], smallest - 1e-12)

    def test_columns_that_move_in_lockstep_are_not_a_discovery(self):
        # 2011_us_ag_exports: fresh and processed fruit exports correlate at r = 1.000.
        rng = np.random.default_rng(7)
        total = rng.gamma(2.0, 50.0, 50)
        frame = pd.DataFrame({
            "fruits fresh": 0.4 * total + rng.normal(0, 0.05, 50),
            "fruits proc": 0.6 * total + rng.normal(0, 0.05, 50),
            "beef": rng.gamma(2.0, 30.0, 50),
        })
        report = StatisticalValidationEngine(frame).analyze(max_results=10)
        test = next(item for item in report["tests"] if set(item["columns"]) == {"fruits fresh", "fruits proc"})
        self.assertEqual(test["structural_dependency"]["kind"], "near_identical")
        self.assertIn("move in lockstep", test["interpretation"])
        brief = build_decision_brief({"statistical_validation": report}, {})
        self.assertFalse(any("fruits proc" in item["title"] and "fruits fresh" in item["title"] for item in brief["priorities"]))

    def test_yearly_data_is_explained_as_too_coarse_not_too_short(self):
        # healthexp: 6 countries, one row per country and year, 50 years.
        rng = np.random.default_rng(8)
        years = np.arange(1970, 2021)
        frame = pd.DataFrame({
            "Year": np.tile(years, 6),
            "Country": np.repeat(list("ABCDEF"), len(years)),
            "Spending": rng.gamma(2.0, 500.0, 6 * len(years)),
            "Life": rng.normal(75, 3, 6 * len(years)),
        })
        self.assertEqual(series_shortfall(frame, "Year"), "coarse")
        report = StatisticalValidationEngine(frame).analyze()
        self.assertEqual(report["series_shortfall"], "coarse")
        self.assertIn("one point per year", report["summary"])
        self.assertIn("one point per year", explain_statistics(report)["headline"])
        brief = build_decision_brief({"statistical_validation": report}, {})
        self.assertTrue(any(item["title"].startswith("Add finer time points") for item in brief["priorities"]))

    def test_a_short_daily_history_is_still_called_short(self):
        dates = pd.date_range("2025-01-01", periods=40)
        frame = pd.DataFrame({"Date": dates, "Revenue": np.arange(40.0), "Visitors": np.arange(40.0) ** 0.5})
        self.assertEqual(series_shortfall(frame, "Date"), "short")
        report = StatisticalValidationEngine(frame).analyze()
        self.assertEqual(report["series_shortfall"], "short")


if __name__ == "__main__":
    unittest.main()
