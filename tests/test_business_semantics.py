"""Role, scale and arithmetic checks on small tables independent of the exam generator."""

import unittest

import pandas as pd

from evaluate_cross_domain import ask
from src.column_semantics import profile_dataframe_columns
from src.direct_answers import calculate, default_operation
from src.semantic_contract import infer_semantic_contract, profiles_from_semantic_contract
from vibedash.chart_theme import _axis_format, _display_value
from vibedash.direct_answers import add_calculation
from vibedash.generator_bridge import _format_audit_value, _generate_kpis
from vibedash.question_gate import check_upload
from vibedash.spec import Metric, VizSpec, _sanitize_generated_spec


def proposals(frame):
    return {c["name"]: (c["role"], c["unit"]) for c in infer_semantic_contract(frame)["columns"]}


class BusinessSemanticsTests(unittest.TestCase):
    def test_repeated_values_do_not_turn_known_quantities_into_group_codes(self):
        frame = pd.DataFrame({"Area": ["A", "B", "C"] * 4})
        for name in ("TargetKWh", "energy_kWh", "BufferMWh", "CapacityMW", "WeightKg",
                     "LatencyMs", "DelayDays", "PassMark", "Passing Mark", "Порог"):
            frame[name] = [5, 10, 15] * 4
        for name, profile in proposals(frame).items():
            with self.subTest(name=name):
                self.assertEqual(profile, ("category", "none") if name == "Area" else ("measure", "number"))

    def test_qualified_names_preserve_business_meaning(self):
        groups = {
            ("measure", "currency"): ["Commission", "Payout", "Reserve", "Royalty", "Budget",
                                      "MRR", "ARPU", "AverageOrderValue", "HourlyRate", "Бюджет"],
            ("measure", "count"): ["Printed", "Boarded", "Sold", "Nights", "TicketsSold", "SalesUnits",
                                   "CommissionCount", "Seats", "Продано"],
            ("measure", "number"): ["BudgetHours", "ReserveKWh", "ExchangeRate"],
            ("identifier", "none"): ["CommissionID", "BudgetKey", "SoldID"],
            ("category", "none"): ["PayoutCode", "BudgetFlag", "SalesRegion", "CommissionType"],
        }
        frame = pd.DataFrame({name: [2, 3, 4] * 4 for names in groups.values() for name in names})
        actual = proposals(frame)
        for expected, names in groups.items():
            for name in names:
                with self.subTest(name=name):
                    self.assertEqual(actual[name], expected)

    def test_ambiguous_actions_and_fractional_counts(self):
        frame = pd.DataFrame({"Sold": [1, 0, 0], "IsPrinted": [1, 1, 0], "Boarded": [True, False, True],
                              "Printed": ["yes", "no", "yes"], "Nights": [1.5, 2, 3],
                              "TicketsSold": pd.Series([0, pd.NA, 1], dtype="Int64")})
        columns = proposals(frame)
        for name in ("Sold", "IsPrinted", "Boarded", "Printed"):
            self.assertEqual(columns[name], ("category", "none"))
        self.assertEqual(columns["Nights"], ("measure", "number"))
        self.assertEqual(columns["TicketsSold"], ("measure", "count"))

    def test_equal_values_can_mean_different_scales_in_filters_and_cards(self):
        frame = pd.DataFrame({name: [.25, .75] * 8 for name in ("CommissionPct", "CommissionRate", "Fee %")})
        profiles = profile_dataframe_columns(frame)
        for column, kind, count, card in [("CommissionPct", "percent", 8, "0.5%"),
                                          ("CommissionRate", "ratio", 16, "50.0%"),
                                          ("Fee %", "percent", 8, "0.5%")]:
            with self.subTest(column=column):
                self.assertEqual(proposals(frame)[column], ("measure", kind))
                self.assertEqual(_display_value(frame, column, .5, profiles), card)
                name = column if column.isidentifier() else f"`{column}`"
                metric = Metric(title=column, expr=f"mean({name})", fmt="percent")
                self.assertEqual(_generate_kpis(frame, [metric], profiles)[0]["value"], card)
                if column.isidentifier():
                    gate = check_upload(frame, f"Count rows where {column} >= 0.5%")
                    self.assertEqual(calculate(frame, gate["calculation"])["rows"][0]["value"], count)
                    self.assertEqual(check_upload(frame, f"Total {column}")["codes"], ["sum_rate"])

    def test_reviewed_units_win_and_counts_have_no_currency_or_percent_sign(self):
        frame = pd.DataFrame({"Commission": [3, 4, 5], "FeePct": [.1, .2, .3], "PayoutEUR": [12, 15, 18]})
        contract = infer_semantic_contract(frame, confirmed=True)
        contract["columns"][0]["unit"] = "number"
        contract["columns"][1]["unit"] = "ratio"
        profiles = profiles_from_semantic_contract(frame, contract)
        metrics = [Metric(title=expr, expr=expr, fmt="currency") for expr in (
            "mean(Commission)", "mean(FeePct)", "count(PayoutEUR)", "sum(PayoutEUR)", "sum(FeePct)",
        )]
        spec = _sanitize_generated_spec(VizSpec(title="Figures", metrics=metrics), list(frame), profiles)
        self.assertEqual([x["value"] for x in _generate_kpis(frame, spec.metrics, profiles)],
                         ["4", "20.0%", "3", "€45.00"])
        self.assertEqual(_axis_format(frame, "PayoutEUR", profiles)["tickprefix"], "€")
        self.assertEqual(_format_audit_value(frame, "PayoutEUR", 12, column_profiles=profiles), "€12.00")

    def test_snapshot_fields_require_an_operation(self):
        for column in ("Reserve", "Budget", "SalesBudget", "RevenueTarget", "Seats", "MRR", "Nights"):
            self.assertIsNone(default_operation(column), column)
        frame = pd.DataFrame({"Cost": [50, 15, 30, 20], "Budget": [20, 30, 10, 25]})
        result = check_upload(frame, "Average Cost - Budget where Cost > Budget")["direct_answer"]
        self.assertEqual((result["unit"], result["rows"][0]["value"]), ("currency", 25))

    def test_arithmetic_and_ratios_require_compatible_inputs(self):
        frame = pd.DataFrame({name: [20, 40, 60, 20] for name in (
            "UsedKWh", "PlannedMWh", "PowerKW", "DemandKWh", "SalesUSD", "BudgetEUR", "CostGBP",
            "Nights", "Sold", "LatencyMs", "WaitSeconds",
        )})
        for expression in ("Total UsedKWh - PlannedMWh", "Count rows where UsedKWh > PowerKW",
                           "Percentage of total UsedKWh divided by total PlannedMWh",
                           "Median WaitSeconds + LatencyMs", "Total Nights + Sold"):
            with self.subTest(expression=expression):
                self.assertEqual(check_upload(frame, expression)["codes"], ["business_units"])
        for expression in ("Total SalesUSD - BudgetEUR", "Count rows where BudgetEUR > CostGBP",
                           "Percentage of total BudgetEUR divided by total SalesUSD"):
            with self.subTest(expression=expression):
                self.assertEqual(check_upload(frame, expression)["codes"], ["mixed_currency"])
        self.assertEqual(check_upload(frame, "Total DemandKWh + UsedKWh")["direct_answer"]["rows"][0]["value"], 280)

    def test_currency_conflicts_outside_the_commerce_pack(self):
        frame = pd.DataFrame({"Payout": [20, 40, 10, 50], "Currency": ["EUR", "GBP"] * 2})
        gate = check_upload(frame, "Total Payout")
        self.assertEqual(gate["status"], "stop")
        self.assertNotIn("calculation", gate)
        add_calculation(gate, frame, profile_dataframe_columns(frame), {})
        self.assertEqual(gate["codes"], ["mixed_currency"])
        self.assertNotIn("direct_answer", gate)
        metric = Metric(title="Total payout", expr="sum(Payout)", fmt="currency")
        self.assertEqual(_generate_kpis(frame, [metric]), [])
        gate = check_upload(frame, "Total Payout where Currency = EUR")
        add_calculation(gate, frame, profile_dataframe_columns(frame),
                        {"checks": [{"id": "mixed_currency", "status": "failed"}]})
        self.assertEqual(gate["direct_answer"]["rows"][0]["value"], 30)
        frame = frame.assign(Currency="EUR", BudgetUSD=20)
        self.assertEqual(_generate_kpis(frame, [metric])[0]["value"], "€120.00")
        self.assertEqual(check_upload(frame, "Total Payout - BudgetUSD")["codes"], ["mixed_currency"])

    def test_web_preflight_and_visible_preview_agree_without_edits(self):
        frame = pd.DataFrame({
            "BatchID": range(32), "Payout": [20, 40, 10, 50] * 8, "Currency": ["EUR", "GBP"] * 16,
            "FeePct": [.25, .75] * 16, "DemandKWh": [5, 10, 15, 20] * 8, "LimitMWh": [1, 2] * 16,
        })
        raw = frame.to_csv(index=False).encode()
        for question, code in (("Total Payout", "mixed_currency"),
                               ("Total DemandKWh - LimitMWh", "business_units")):
            with self.subTest(question=question):
                result = ask(raw, question)
                self.assertEqual((result["preflight_codes"], result["codes"]), ([code], [code]))
                self.assertIsNone(result["direct"])
        for question, unit, value in (("Average FeePct", "percent", .5),
                                      ("Total Payout where Currency = EUR", "currency", 240)):
            with self.subTest(question=question):
                result = ask(raw, question)
                self.assertEqual((result["preflight"], result["status"]), ("answer", "answer"))
                self.assertEqual(result["direct"]["unit"], unit)
                self.assertEqual(result["direct"]["rows"][0]["value"], value)
                self.assertIn("0.50%" if unit == "percent" else "240", result["headline"])
