"""Engine passports: what each engine answers, on what data, against what reference.

A task router reads these passports instead of engine code, so adding a
method means adding a passport and an adapter, not editing the router.  The
catalog is checked by tests: every engine the dashboard runs has a passport,
every passport points to an adapter that exists, and every task and data shape
comes from the fixed lists below.
"""

from __future__ import annotations

import importlib
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


CATALOG_CONTRACT = "engine-catalog-v1"

# What a person can ask for.  The router of step 15 maps questions to these.
TASKS = {
    "data_readiness": "Can this table be analysed, and what is wrong with it?",
    "describe": "What is in the data?",
    "associations": "Which measures move together, or differ between groups?",
    "trends": "How did each measure change over time?",
    "change_drivers": "What drove the latest change?",
    "group_gaps": "Do segments differ consistently over time?",
    "change_effect": "Did a change (a promotion, a law, a launch) have an effect?",
    "experiment": "Did the new version win the A/B test?",
    "anomalies": "What is unusual, and which natural groups exist?",
    "forecast_series": "What will one series be in the coming days?",
    "forecast_panel": "What will each of many series (stores, products) be?",
    "predict": "Which outcome will each row (customer, loan, patient) have?",
}

# How the rows are organised.  The profiler of step 14 detects these.
DATA_SHAPES = {
    "table": "independent rows with measures and categories",
    "time_series": "one measure over dated periods",
    "panel": "many series over the same periods (one row per series and period)",
    "experiment": "units assigned to variants, with outcome measures",
    "before_after": "a dated change, ideally with units it did not affect",
}

# Where a person can run the engine today.
AVAILABILITY = {
    "dashboard": "runs on every upload in VibeDash",
    "workflow": "a confirmed VibeDash task",
    "python": "Python API and command line only",
}


@dataclass(frozen=True)
class Passport:
    name: str
    title: str
    task: str
    data_shapes: Tuple[str, ...]
    questions: Tuple[str, ...]
    minimum_data: str
    reference: str  # what the result is compared with
    checks: Tuple[str, ...]
    entry_point: str  # module:callable that runs the engine
    adapter: str  # module:callable that turns its report into findings
    availability: str
    report_key: Optional[str] = None  # key of the report in the dashboard data

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


PASSPORTS: Tuple[Passport, ...] = (
    Passport(
        name="readiness", title="Data readiness checks", task="data_readiness", data_shapes=("table",),
        questions=("Can I analyse this file?", "What is wrong with my data?"),
        minimum_data="any table",
        reference="fixed rules for size, column identity, missing values, duplicates and types",
        checks=("blocking problems stop the analysis",),
        entry_point="vibedash.readiness_engine:DatasetReadinessEngine", adapter="vibedash.findings:readiness_findings",
        availability="dashboard", report_key="readiness",
    ),
    Passport(
        name="domain_checks", title="Checks of the field (domain pack)", task="data_readiness",
        data_shapes=("table", "time_series", "panel", "experiment", "before_after"),
        questions=("Can I add up these amounts?", "Is my conversion rate computed right?"),
        minimum_data="a table whose columns a domain pack recognises",
        reference="the field's rules, written in its domain pack",
        checks=("amounts in several currencies", "repeated order ids", "impossible values",
                "rates averaged over rows instead of total over total", "a part larger than its whole"),
        entry_point="src.core.domain_pack:apply_domain", adapter="vibedash.findings:domain_findings",
        availability="dashboard", report_key="domain",
    ),
    Passport(
        name="privacy", title="Personal data check", task="data_readiness",
        data_shapes=("table", "time_series", "panel", "experiment", "before_after"),
        questions=("Is there personal data in my table?", "Can I share these results?"),
        minimum_data="any table",
        reference="direct identifiers by name and value shape (Luhn, mod-97); k-anonymity of quasi-identifiers",
        checks=("e-mails, phones, card and account numbers, ids, names, addresses", "dates of birth",
                "personal data inside free text", "rows unique on sex, age, postcode and similar columns"),
        entry_point="src.core.privacy:protect", adapter="vibedash.findings:privacy_findings",
        availability="dashboard", report_key="privacy",
    ),
    Passport(
        name="insights", title="Evidence-based description", task="describe", data_shapes=("table", "time_series"),
        questions=("What is in my data?", "Give me an overview."),
        minimum_data="a non-empty table",
        reference="none: descriptive facts",
        checks=("relationships are reported only with their test",),
        entry_point="vibedash.insight_engine:EvidenceBasedInsightEngine", adapter="vibedash.findings:insight_findings",
        availability="dashboard", report_key="insights",
    ),
    Passport(
        name="statistical_validation", title="Tested relationships and group differences", task="associations",
        data_shapes=("table", "time_series"),
        questions=("Is revenue related to customer count?", "Do regions differ in churn?"),
        minimum_data="enough independent units (rows, or time windows when rows run over time)",
        reference="no relationship (null hypothesis)",
        checks=("Benjamini-Hochberg false discovery rate", "clustered errors when rows repeat over time",
                "structural (formula) dependencies excluded", "inference withheld with too few units"),
        entry_point="vibedash.statistical_engine:StatisticalValidationEngine",
        adapter="vibedash.findings:statistical_findings", availability="dashboard", report_key="statistical_validation",
    ),
    Passport(
        name="temporal", title="Trends, seasonality, level shifts and the latest period", task="trends",
        data_shapes=("time_series", "panel"),
        questions=("Is revenue growing?", "Was last week unusual?"),
        minimum_data="a date column and enough complete periods",
        reference="no trend; the recent average for the latest period",
        checks=("autocorrelation-corrected trend test", "false discovery rate across measures",
                "partial edge periods excluded"),
        entry_point="vibedash.temporal_engine:TemporalAnalysisEngine", adapter="vibedash.findings:temporal_findings",
        availability="dashboard", report_key="temporal_analysis",
    ),
    Passport(
        name="drivers", title="Drivers of the latest change", task="change_drivers", data_shapes=("time_series", "panel"),
        questions=("Why did sales drop last month?", "Which region drove the growth?"),
        minimum_data="a date column, measures and categories, a history of comparable changes",
        reference="the typical change of the same comparison over history",
        checks=("the change is tested against its own history before it is explained",),
        entry_point="vibedash.driver_analysis:DriverAnalysisEngine", adapter="vibedash.findings:driver_findings",
        availability="dashboard", report_key="driver_analysis",
    ),
    Passport(
        name="segments_over_time", title="Consistent segment gaps over time", task="group_gaps",
        data_shapes=("time_series", "panel"),
        questions=("Does the Enterprise plan always earn more than Starter?",),
        minimum_data="a date column, a segment column and enough periods",
        reference="no gap between segments within the same period",
        checks=("within-period comparison", "batch means for autocorrelation", "false discovery rate"),
        entry_point="vibedash.segment_time_engine:SegmentTimeEngine", adapter="vibedash.findings:segment_findings",
        availability="dashboard", report_key="segment_analysis",
    ),
    Passport(
        name="change_effect", title="Effect of a dated change (difference-in-differences)", task="change_effect",
        data_shapes=("before_after", "panel"),
        questions=("Did the promotion from 1 May work?", "Did the law change sales?"),
        minimum_data="a dated change in the question or an on/off column; units without the change for a causal estimate",
        reference="units without the change (or the period before it)",
        checks=("pre-trend test", "placebo reassignment p-value", "smallest achievable p-value"),
        entry_point="vibedash.change_effect_engine:ChangeEffectEngine", adapter="vibedash.findings:change_effect_findings",
        availability="dashboard", report_key="change_effect",
    ),
    Passport(
        name="ab_test", title="A/B test readout", task="experiment", data_shapes=("experiment",),
        questions=("Did version B win?", "Which variant should we ship?"),
        minimum_data="a variant column and an outcome; 200+ users per variant for segments",
        reference="the control variant",
        checks=("sample ratio mismatch", "Holm correction across variants and metrics",
                "always-valid p-values when checked daily", "segment heterogeneity test"),
        entry_point="vibedash.ab_test_engine:ABTestEngine", adapter="vibedash.findings:ab_test_findings",
        availability="dashboard", report_key="ab_test",
    ),
    Passport(
        name="patterns", title="Anomaly candidates and exploratory clusters", task="anomalies", data_shapes=("table",),
        questions=("Which rows look unusual?", "What kinds of customers do we have?"),
        minimum_data="enough rows with numeric measures",
        reference="the rest of the rows",
        checks=("fixed review budget", "cluster stability and gap statistic"),
        entry_point="vibedash.anomaly_segmentation_engine:AnomalySegmentationEngine",
        adapter="vibedash.findings:pattern_findings", availability="dashboard", report_key="pattern_analysis",
    ),
    Passport(
        name="daily_forecast", title="Forecast of one daily series", task="forecast_series", data_shapes=("time_series",),
        questions=("How many orders will we get next week?",),
        minimum_data="one complete daily series, a confirmed target and horizon",
        reference="the best simple method (naive, seasonal naive)",
        checks=("time-ordered holdout", "recomputed metrics", "historical backtest"),
        entry_point="vibedash.forecast_tasks:run_confirmed_forecast", adapter="src.core.adapters:series_forecast_findings",
        availability="workflow", report_key="forecast",
    ),
    Passport(
        name="series_forecast", title="Forecast of one series with intervals", task="forecast_series",
        data_shapes=("time_series",),
        questions=("How many passengers will we have in the next 12 months?",),
        minimum_data="one series of equal calendar steps, long enough for the horizon plus at least four past windows",
        reference="repeating the last value (naive); the best of naive, seasonal naive, Naive2 and Theta is used",
        checks=("overlapping rolling-origin windows", "conformal intervals checked on the last past window, "
                "calibrated only on windows that end before it"),
        entry_point="vibedash.panel_forecast_task:run_series_forecast",
        adapter="src.core.adapters:series_interval_forecast_findings",
        availability="dashboard", report_key="series_forecast",
    ),
    Passport(
        name="panel_forecast", title="Forecast of many series with one global model", task="forecast_panel",
        data_shapes=("panel",),
        questions=("What will each store sell in the next 13 weeks?",),
        minimum_data="many series of equal steps, each long enough to forecast two or more past windows of the horizon",
        reference="the best of naive, seasonal naive, Naive2 and Theta",
        checks=("no feature uses the future", "rolling-origin backtest",
                "bootstrap of typical and average error ratios; both must agree",
                "conformal intervals with coverage measured on the last past window"),
        entry_point="vibedash.panel_forecast_task:run_panel_forecast", adapter="src.core.adapters:panel_forecast_findings",
        availability="dashboard", report_key="panel_forecast",
    ),
    Passport(
        name="predict", title="Prediction of a target column per row", task="predict", data_shapes=("table",),
        questions=("Which customers will churn?", "What price will this house sell for?"),
        minimum_data="a target column and at least 60 rows; at least 10 rows of every class",
        reference="a naive baseline (class shares or mean)",
        checks=("validation split by the data: latest rows, unseen units or random rows",
                "model ladder with the one-standard-error rule on paired folds", "untouched holdout",
                "permutation test against the baseline", "probability calibration kept only if it helps",
                "decision threshold from the costs of errors", "leakage and identifier columns dropped"),
        entry_point="vibedash.prediction_task:run_prediction", adapter="src.core.adapters:prediction_findings",
        availability="dashboard", report_key="prediction",
    ),
)


def _validate_catalog() -> None:
    names = [passport.name for passport in PASSPORTS]
    if len(set(names)) != len(names):
        raise ValueError("passport names must be unique")
    for passport in PASSPORTS:
        if passport.task not in TASKS:
            raise ValueError(f"{passport.name}: unknown task {passport.task!r}")
        if not passport.data_shapes or set(passport.data_shapes) - set(DATA_SHAPES):
            raise ValueError(f"{passport.name}: unknown data shape")
        if passport.availability not in AVAILABILITY:
            raise ValueError(f"{passport.name}: unknown availability {passport.availability!r}")


_validate_catalog()


def passport(name: str) -> Passport:
    for item in PASSPORTS:
        if item.name == name:
            return item
    raise KeyError(name)


def passports_for(*, task: Optional[str] = None, shape: Optional[str] = None) -> List[Passport]:
    """Passports that answer a task and accept a data shape (either may be omitted)."""
    return [
        item for item in PASSPORTS
        if (task is None or item.task == task) and (shape is None or shape in item.data_shapes)
    ]


def resolve(path: str) -> Callable[..., Any]:
    """Import ``module:attribute``."""
    module, _, attribute = path.partition(":")
    return getattr(importlib.import_module(module), attribute)


def catalog() -> Dict[str, Any]:
    return {
        "contract": CATALOG_CONTRACT,
        "tasks": dict(TASKS),
        "data_shapes": dict(DATA_SHAPES),
        "engines": [item.to_dict() for item in PASSPORTS],
    }
