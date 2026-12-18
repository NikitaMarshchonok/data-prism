"""Findings from the dashboard engines, in the shared result contract.

Every dashboard engine already returns a detailed report.  The adapters here
copy each report's conclusions into :class:`src.core.contract.Finding` without
recomputing anything, and :func:`collect_findings` gathers them for one upload.
An adapter that fails yields an ``error`` finding instead of breaking the
dashboard; tests run every adapter on real engine output.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from src.core.adapters import (panel_forecast_findings, prediction_findings, series_forecast_findings,
                               series_interval_forecast_findings)
from src.core.catalog import PASSPORTS
from src.core.contract import Check, Effect, Finding, bundle, data_fingerprint, unanswered
from .direct_answers import direct_finding


_STATUS = {
    "ok": "answered",
    "not_applicable": "not_applicable",
    "not_requested": "not_applicable",
    "insufficient_data": "insufficient_data",
    "insufficient_evidence": "insufficient_data",
    "inference_withheld": "withheld",
    "withheld": "withheld",
    "error": "error",
}


def _status(report: Mapping[str, Any]) -> str:
    return _STATUS.get(str(report.get("status")), "not_applicable")


def _text(value: Any, fallback: str) -> str:
    text = str(value).strip() if value is not None else ""
    return text or fallback


def _texts(values: Any, limit: int = 4) -> tuple:
    return tuple(str(item) for item in (values or [])[:limit] if str(item).strip())


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _pct(value: Any) -> str:
    number = _number(value)
    return "n/a" if number is None else f"{number:+.1%}"


def _num(value: Any) -> str:
    number = _number(value)
    return "n/a" if number is None else f"{number:.4g}"


def _not_answered(engine: str, task: str, report: Mapping[str, Any], source: str) -> List[Finding]:
    return [unanswered(engine, task, _status(report), _text(report.get("summary"), f"{engine} did not run."), source=source)]


# ------------------------------------------------------------------ readiness

_CHECK = {"passed": "passed", "informational": "passed", "warning": "warning", "blocked": "failed"}
_READINESS = {"ready": "passed", "ready_with_warnings": "passed_with_warnings", "blocked": "failed"}


def readiness_findings(report: Mapping[str, Any]) -> List[Finding]:
    verdict = _READINESS.get(str(report.get("status")))
    if verdict is None:
        return [unanswered("readiness", "data_readiness", "error", "Readiness was not assessed.", source="readiness")]
    checks = tuple(
        Check(_text(check.get("title"), "check"), _CHECK.get(str(check.get("status")), "warning"),
              _text(check.get("description"), ""))
        for check in report.get("checks") or [] if isinstance(check, Mapping)
    )
    action = next((str(check.get("recommendation")) for check in report.get("checks") or []
                   if isinstance(check, Mapping) and check.get("status") in {"blocked", "warning"}
                   and check.get("recommendation")), "")
    return [Finding(
        engine="readiness", task="data_readiness", status="blocked" if verdict == "failed" else "answered",
        verdict="not_answered" if verdict == "failed" else verdict, evidence="none" if verdict == "failed" else "exact",
        headline=_text(report.get("summary"), "Data readiness was assessed."), kind="readiness",
        checks=checks, action=action, source="readiness",
    )]


# --------------------------------------------------------------- domain pack

def domain_findings(report: Mapping[str, Any]) -> List[Finding]:
    """The domain pack's checks (``src.core.domain_pack``) -> one finding; none when no pack fits."""
    if not isinstance(report, Mapping) or not report.get("pack"):
        return []
    raw = [check for check in report.get("checks") or [] if isinstance(check, Mapping)]
    if not raw:
        return []
    checks = tuple(Check(_text(check.get("title"), "check"), str(check.get("status")), _text(check.get("detail"), ""))
                   for check in raw)
    problems = [check for check in raw if check.get("status") in {"warning", "failed"}]
    failed = any(check.get("status") == "failed" for check in raw)
    title = _text(report.get("title"), "Domain")
    headline = (f"{_text(problems[0].get('title'), 'A check of the field needs attention')}." if problems
                else f"The {title} checks passed.")
    return [Finding(
        engine="domain_checks", task="data_readiness", status="answered",
        verdict="failed" if failed else "passed_with_warnings" if problems else "passed", evidence="exact",
        headline=headline, kind="domain_checks", subject=tuple(str(item.get("column")) for item in
                                                               report.get("metrics") or [])[:6],
        checks=checks, action=_text(problems[0].get("action"), "") if problems else "", source="domain",
        limitations=(f"Columns were read as {title} metrics from their names; check the reading.",),
    )]


def privacy_findings(report: Mapping[str, Any]) -> List[Finding]:
    """Personal data found (and replaced) when the table was read (``src.core.privacy``); none when there is none."""
    if not isinstance(report, Mapping):
        return []
    from src.core.privacy import describe_risk

    columns = [item for item in report.get("columns") or [] if isinstance(item, Mapping)]
    redacted = [item for item in report.get("redacted") or [] if isinstance(item, Mapping)]
    risk_text = describe_risk(report.get("reidentification"))
    if not columns and not redacted and not risk_text:
        return []
    masked = report.get("policy") == "mask"
    checks = [Check(f"'{item.get('column')}' holds {item.get('title')}", "warning", _text(item.get("action"), ""))
              for item in columns]
    checks += [Check(f"'{item.get('column')}' contains personal data inside the text", "warning",
                     f"{item.get('cells')} entries, {_text(item.get('action'), '')}") for item in redacted]
    if risk_text:
        checks.append(Check("rows that can point to one person", "warning", risk_text))
    if columns or redacted:
        headline = _text(report.get("summary"), "Personal data was found in the table.")
        action = ("Nothing to do for the analysis: each value got the same code everywhere, so counts and "
                  "repeats still work." if masked else
                  "Remove or replace these columns before you share the data or the results.")
    else:
        headline = "Some rows can point to one person through a combination of their columns."
        action = ""
    if risk_text:
        action = (action + " " if action else "") + ("Before sharing the rows, coarsen those columns: ages in "
                                                     "bands, only the first part of a postcode.")
    return [Finding(
        engine="privacy", task="data_readiness", status="answered", verdict="passed_with_warnings",
        evidence="exact", headline=headline, kind="personal_data",
        subject=tuple(str(item.get("column")) for item in columns + redacted)[:6], checks=tuple(checks),
        action=action, source="privacy",
        limitations=("A code stands for one value; whoever holds the key can check a guess, so coded data still "
                     "counts as personal data.",
                     "Columns are found by their names and the shape of their values; a name in an oddly named "
                     "column can be missed."),
    )]


# ------------------------------------------------------------------- insights

_INFERENTIAL = {"relationship", "trend", "statistical-validation"}
_CONFIDENCE = {"high": "moderate", "medium": "weak", "low": "weak", "exploratory": "weak"}


def insight_findings(insights: Sequence[Mapping[str, Any]]) -> List[Finding]:
    findings = []
    for index, insight in enumerate(insights or []):
        if not isinstance(insight, Mapping):
            continue
        category = str(insight.get("category") or "insight")
        evidence = _CONFIDENCE.get(str(insight.get("confidence")), "weak") if category in _INFERENTIAL else "exact"
        findings.append(Finding(
            engine="insights", task="describe", status="answered", verdict="observed", evidence=evidence,
            headline=_text(insight.get("statement") or insight.get("title"), "Descriptive finding."),
            kind=category, subject=_texts(insight.get("columns"), 6),
            limitations=() if category not in _INFERENTIAL else ("Observational: does not establish a cause.",),
            action=_text(insight.get("recommendation"), ""), source=f"insights[{index}]",
        ))
    return findings


# ------------------------------------------------------- statistical tests

def _effect_scale(name: str) -> str:
    lowered = name.lower()
    return "correlation" if any(word in lowered for word in ("pearson", "spearman", "kendall")) else "effect_size"


def statistical_findings(report: Mapping[str, Any]) -> List[Finding]:
    engine, task = "statistical_validation", "associations"
    if report.get("inference_status") == "withheld" and report.get("status") == "ok":
        return [unanswered(engine, task, "withheld", _text(report.get("summary"), "Inference was withheld."), source=engine)]
    if report.get("status") != "ok":
        return _not_answered(engine, task, report, engine)
    findings = []
    for index, test in enumerate(report.get("tests") or []):
        if not isinstance(test, Mapping):
            continue
        effect_size = test.get("effect_size") or {}
        name = str(effect_size.get("name") or "effect size")
        interval = test.get("confidence_interval") or {}
        # Group tests report the interval of a raw difference next to a standardized effect size;
        # it is not an interval of that effect size, so the effect carries none.
        own = isinstance(interval, Mapping) and str(interval.get("parameter") or name) == name
        effect = Effect.build(effect_size.get("value"), _effect_scale(name), name, interval if own else None,
                              interval.get("level", 0.95) if own else None, magnitude=effect_size.get("magnitude"))
        limitations = _texts(test.get("limitations"), 3)
        if (effect is not None and effect.low is not None and not test.get("significant")
                and (effect.low > 0 or effect.high < 0)):
            limitations += ("The interval covers this test alone and excludes zero; after the false discovery "
                            f"correction across all {len(report.get('tests') or [])} tests the link is not reliable.",)
        common = dict(engine=engine, task=task, status="answered", kind=str(test.get("family") or "test"),
                      subject=_texts(test.get("columns"), 6), effect=effect, baseline="no relationship",
                      limitations=limitations, source=f"{engine}.tests[{index}]")
        title = _text(test.get("title"), "Statistical test")
        if test.get("structural_dependency"):
            findings.append(Finding(verdict="observed", evidence="exact",
                                    headline=f"{title}: the columns are linked by a formula, not by behaviour.",
                                    **common))
        elif test.get("significant"):
            negligible = effect_size.get("magnitude") == "negligible"
            findings.append(Finding(verdict="association", evidence="weak" if negligible else "moderate",
                                    headline=_text(test.get("interpretation"), title),
                                    action="Check the relationship with an experiment or a dated change before acting on it.",
                                    **common))
        else:
            findings.append(Finding(verdict="no_reliable_difference", evidence="none",
                                    headline=f"{title}: not detectable after the false discovery correction.", **common))
    if not findings:
        findings.append(unanswered(engine, task, "insufficient_data", _text(report.get("summary"), "No test was run."),
                                   source=engine))
    return findings


# ------------------------------------------------------------------ trends

MEMORY_CHECK = "values independent of their neighbours"
#: Variance inflation from autocorrelation at which a drift is called out as possibly chance.
MEMORY_INFLATION = 3.0


def temporal_findings(report: Mapping[str, Any]) -> List[Finding]:
    engine, task = "temporal", "trends"
    if report.get("status") != "ok":
        return _not_answered(engine, task, report, "temporal_analysis")
    findings = []
    for index, series in enumerate(report.get("series") or []):
        if not isinstance(series, Mapping):
            continue
        column = str(series.get("column"))
        grain = str(series.get("grain") or "period")
        source = f"temporal_analysis.series[{index}]"
        span = f"{series.get('period_count')} {grain}s ({series.get('first_period')} to {series.get('last_period')})"
        trend = series.get("trend") or {}
        change = series.get("change_over_period") or {}
        effect = Effect.build(change.get("relative_change"), "relative", f"change in {column} over the analysed period",
                              change.get("relative_change_ci"))
        common = dict(engine=engine, task=task, status="answered", subject=(column,), source=source)
        if trend.get("significant"):
            rising = trend.get("direction") == "increasing"
            interval = change.get("relative_change_ci") or [None, None]
            findings.append(Finding(
                verdict="increase" if rising else "decrease", evidence="moderate", kind="trend",
                headline=(f"{column} {'rose' if rising else 'fell'} by {_pct(change.get('relative_change'))} over {span}; "
                          f"95% interval {_pct(interval[0])} to {_pct(interval[1])}."),
                effect=effect, baseline="no trend",
                limitations=("A historical trend is not a forecast and does not identify its cause.",),
                **common))
        else:
            # Strong memory between neighbouring values (a lake level, a stock of anything) makes slow drifts
            # common by chance; the plain text then says the series did move, and why that is not a trend.
            inflation = _number(trend.get("variance_inflation")) or 1.0
            memory = (Check(MEMORY_CHECK, "warning",
                            f"neighbouring values move together: the test's variance is {inflation:.1f} times larger"),
                      ) if inflation >= MEMORY_INFLATION else ()
            findings.append(Finding(verdict="no_reliable_difference", evidence="none", kind="trend",
                                    headline=f"{column}: no reliable trend over {span}.", effect=effect,
                                    baseline="no trend", checks=memory, **common))
        latest = series.get("latest_period") or {}
        if latest.get("significant"):
            deviation = _number(latest.get("relative_deviation")) or 0.0
            findings.append(Finding(
                verdict="increase" if deviation > 0 else "decrease", evidence="moderate", kind="latest_period",
                headline=(f"{column} in the {grain} of {latest.get('period')} was {_pct(deviation)} against the recent "
                          f"average ({_num(latest.get('observed'))} vs {_num(latest.get('expected'))})."),
                effect=Effect.build(deviation, "relative", f"latest {grain} against the recent average"),
                baseline="the recent average", **common))
        shift = series.get("level_shift") or {}
        if shift.get("significant"):
            relative = _number(shift.get("relative_shift")) or 0.0
            findings.append(Finding(
                verdict="increase" if relative > 0 else "decrease", evidence="moderate", kind="level_shift",
                headline=f"{column} shifted by {_pct(relative)} around {shift.get('change_period')}.",
                effect=Effect.build(relative, "relative", "level after the shift against before"),
                baseline="the level before the shift", **common))
        season = series.get("seasonality") or {}
        if season.get("significant"):
            peak, trough = season.get("peak") or {}, season.get("trough") or {}
            findings.append(Finding(
                verdict="detected", evidence="moderate", kind="seasonality",
                headline=(f"{column} has a {season.get('cycle')} rhythm: highest on {peak.get('label')}, "
                          f"lowest on {trough.get('label')}."),
                effect=Effect.build(season.get("amplitude"), "relative", "peak-to-trough amplitude"), **common))
    if not findings:
        findings.append(unanswered(engine, task, "insufficient_data", _text(report.get("summary"), "No series."),
                                   source="temporal_analysis"))
    return findings


# ------------------------------------------------------------------ drivers

def driver_findings(report: Mapping[str, Any]) -> List[Finding]:
    engine, task = "drivers", "change_drivers"
    if report.get("status") != "ok":
        return _not_answered(engine, task, report, "driver_analysis")
    findings = []
    for index, measure in enumerate(report.get("measures") or []):
        if not isinstance(measure, Mapping):
            continue
        column = str(measure.get("column"))
        unusual = measure.get("unusual") or {}
        relative = _number(measure.get("relative_change"))
        dimensions = [item for item in measure.get("dimensions") or [] if isinstance(item, Mapping) and item.get("driver")]
        top = max(dimensions, key=lambda item: abs(_number(item.get("driver_excess")) or 0.0), default=None)
        contributor = ""
        if top:
            driver = top["driver"]
            contributor = (f" Largest contributor: {top.get('dimension')} = {driver.get('segment')} "
                           f"({_num(driver.get('contribution'))}).")
        window = _text(measure.get("window"), "the latest window against the one before")
        common = dict(engine=engine, task=task, status="answered", kind="latest_change", subject=(column,),
                      effect=Effect.build(relative, "relative", f"change in {column}, {window}"),
                      baseline="the typical change over history",
                      limitations=("The decomposition shows where the change happened, not why.",),
                      source=f"driver_analysis.measures[{index}]")
        if unusual.get("significant"):
            findings.append(Finding(
                verdict="increase" if (relative or 0.0) > 0 else "decrease", evidence="moderate",
                headline=f"{column} changed by {_pct(relative)} ({window}), more than usual.{contributor}",
                action="Ask the owners of the largest contributor what changed.", **common))
        else:
            findings.append(Finding(
                verdict="no_reliable_difference", evidence="none",
                headline=f"{column} changed by {_pct(relative)} ({window}), within its usual range.{contributor}",
                **common))
    if not findings:
        findings.append(unanswered(engine, task, "insufficient_data", _text(report.get("summary"), "No measure."),
                                   source="driver_analysis"))
    return findings


# ------------------------------------------------------------- segment gaps

def segment_findings(report: Mapping[str, Any]) -> List[Finding]:
    engine, task = "segments_over_time", "group_gaps"
    if report.get("status") != "ok":
        return _not_answered(engine, task, report, "segment_analysis")
    findings = []
    for index, test in enumerate(report.get("tests") or []):
        if not isinstance(test, Mapping):
            continue
        measure, column = str(test.get("measure")), str(test.get("segment_column"))
        high, low, grain = test.get("highest_segment"), test.get("lowest_segment"), test.get("grain") or "period"
        common = dict(engine=engine, task=task, status="answered", kind="segment_gap", subject=(measure, column),
                      effect=Effect.build(test.get("gap"), "absolute",
                                          f"average {measure} per {grain}: {high} minus {low}", test.get("gap_ci"),
                                          magnitude=test.get("magnitude")),
                      baseline="no gap within the same period",
                      limitations=("A consistent gap is not evidence of what causes it.",),
                      source=f"segment_analysis.tests[{index}]")
        consistency = _number(test.get("consistency"))
        consistent = f" in {consistency:.0%} of {grain}s" if consistency is not None else ""
        if test.get("significant"):
            findings.append(Finding(
                verdict="association", evidence="weak" if test.get("magnitude") == "negligible" else "moderate",
                headline=f"{measure}: {high} is above {low} by {_num(test.get('gap'))} per {grain}{consistent}.",
                **common))
        else:
            findings.append(Finding(verdict="no_reliable_difference", evidence="none",
                                    headline=f"{measure}: no consistent gap between {column} segments.", **common))
    if not findings:
        findings.append(unanswered(engine, task, "insufficient_data", _text(report.get("summary"), "No test."),
                                   source="segment_analysis"))
    return findings


# ------------------------------------------------------------ change effect

def change_effect_findings(report: Mapping[str, Any]) -> List[Finding]:
    engine, task = "change_effect", "change_effect"
    if report.get("status") != "ok":
        return _not_answered(engine, task, report, "change_effect")
    findings = []
    alpha = _number(report.get("alpha")) or 0.05
    # The on/off column that marks the change is part of what each result is about.
    flag = (report.get("request") or {}).get("flag_column")
    for index, item in enumerate(report.get("results") or []):
        if not isinstance(item, Mapping):
            continue
        measure, verdict = str(item.get("measure")), str(item.get("verdict"))
        source = f"change_effect.results[{index}]"
        if verdict in {"too_short", "too_few_units"}:
            reason = ("The history is too short to estimate the effect." if verdict == "too_short" else
                      "Too few units without the change to reach a reliable p-value.")
            findings.append(unanswered(engine, task, "insufficient_data", f"{measure}: {reason}", source=source))
            continue
        comparison = item.get("design") == "comparison_units"
        baseline = (f"{item.get('control_units')} units without the change" if comparison
                    else "the period before the change")
        pretrend = item.get("pretrend") or {}
        checks = []
        if pretrend.get("p_value") is not None:
            checks.append(Check("no difference before the change (pre-trend)",
                                "failed" if verdict == "pretrend_violation" else "passed",
                                f"p = {pretrend.get('p_value')}"))
        lead = item.get("lead_check") or {}
        if item.get("moved_before"):
            checks.append(Check("no move before the change date", "failed",
                                f"a step fits best {item['moved_before']} period(s) earlier"))
        elif lead.get("p_value") is not None:
            checks.append(Check("no move just before the change date", "passed",
                                f"p = {_number(lead.get('p_value')):.3g} over the last {lead.get('periods')} periods"))
        smallest = _number(item.get("smallest_possible_p"))
        if smallest is not None:
            checks.append(Check("enough comparison units for the test", "passed" if smallest <= alpha else "failed",
                                f"smallest possible p = {smallest:.3g}"))
        interval = item.get("interval") or [None, None]
        common = dict(engine=engine, task=task, status="answered", kind=str(item.get("design") or "change"),
                      subject=(measure,) + ((str(flag),) if flag and str(flag) != measure else ()),
                      effect=Effect.build(item.get("effect"), "absolute", f"effect of the change on {measure}",
                                          item.get("interval")),
                      baseline=baseline, checks=tuple(checks), source=source,
                      limitations=() if comparison else (
                          "Without units the change did not reach, anything else that changed at the same time is "
                          "included in the estimate.",))
        if verdict in {"increase", "decrease"}:
            findings.append(Finding(
                verdict=verdict, evidence="strong" if comparison else "moderate",
                headline=(f"{measure} {'rose' if verdict == 'increase' else 'fell'} by {_num(abs(item.get('effect') or 0))} "
                          f"({_pct(item.get('relative_effect'))}) after the change; 95% interval "
                          f"{_num(interval[0])} to {_num(interval[1])}."),
                action="Check that nothing else changed at the same time before scaling the change.", **common))
        elif verdict == "moved_before":
            findings.append(Finding(
                verdict="no_reliable_difference", evidence="none",
                headline=(f"{measure} moved about {item['moved_before']} period(s) before the change date, not at it: "
                          "the change does not explain that move."),
                action="Check the date of the change, or what happened at the time of the move.", **common))
        elif verdict == "pretrend_violation":
            findings.append(Finding(
                verdict="invalid_design", evidence="moderate",
                headline=f"{measure}: the units already differed before the change, so the effect cannot be separated.",
                action="Choose comparison units that moved like the changed ones before the change.", **common))
        else:
            findings.append(Finding(
                verdict="no_reliable_difference", evidence="none",
                headline=(f"{measure}: no reliable effect (estimate {_num(item.get('effect'))}, 95% interval "
                          f"{_num(interval[0])} to {_num(interval[1])})."), **common))
    if not findings:
        findings.append(unanswered(engine, task, "insufficient_data", _text(report.get("summary"), "No result."),
                                   source="change_effect"))
    return findings


# ------------------------------------------------------------------ A/B test

_DECISION = {
    "ship": ("better", "strong", "Ship the winning variant."),
    "trade_off": ("mixed", "strong", "Decide whether the gain is worth the harmed metrics before shipping."),
    "keep_control": ("worse", "strong", "Keep the control."),
    "no_winner": ("no_reliable_difference", "none", "Keep the control or test a bolder change; this one shows no effect."),
    "keep_running": ("keep_collecting", "weak", "Keep the test running until the result is confirmed."),
    "fix_the_split": ("invalid_design", "strong", "Fix the assignment before reading any result."),
}


def _metric_verdict(row: Mapping[str, Any]) -> tuple:
    verdict = str(row.get("verdict"))
    if verdict in {"increase", "decrease"}:
        return ("better" if row.get("good") else "worse"), "strong"
    return {"not_yet_confirmed": ("keep_collecting", "weak"),
            "invalid_split": ("invalid_design", "strong")}.get(verdict, ("no_reliable_difference", "none"))


def ab_test_findings(report: Mapping[str, Any]) -> List[Finding]:
    engine, task = "ab_test", "experiment"
    if report.get("status") != "ok" or not report.get("results"):
        return _not_answered(engine, task, report, "ab_test")
    design = report.get("design") or {}
    control = str(design.get("control"))
    recommendation = report.get("recommendation") or {}
    decision = str(recommendation.get("decision"))
    results = [row for row in report["results"] if isinstance(row, Mapping)]
    primary = [row for row in results if row.get("primary")] or results
    shown = next((row for row in primary if row.get("variant") == recommendation.get("variant")), primary[0])
    srm = report.get("srm") or {}
    checks = [Check("sample ratio matches the planned split", "failed" if srm.get("flagged") else "passed",
                    f"p = {srm.get('p_value')}")]
    if (report.get("monitoring") or {}).get("mode") == "sequential":
        checks.append(Check("valid when the test is checked every day (always-valid p-values)", "passed"))
    if any((row.get("novelty") or {}).get("flagged") for row in primary if isinstance(row.get("novelty"), Mapping)):
        checks.append(Check("effect stable over the test (novelty)", "warning", "the effect fades over time"))
    limitations = _texts(recommendation.get("segment_warnings"), 2)
    harmed = ", ".join(str(item) for item in recommendation.get("harmed_metrics") or [])
    if harmed:
        limitations += (f"Harmed metrics: {harmed}.",)
    metric = str(report.get("primary_metric") or shown.get("metric"))
    effect = Effect.build(shown.get("relative"), "relative",
                          f"relative change in {metric}, {shown.get('variant')} vs {control}", shown.get("relative_interval"))
    findings = []
    if decision == "too_small":
        findings.append(unanswered(engine, task, "insufficient_data",
                                   _text(report.get("summary"), "Too few users per variant."), source="ab_test",
                                   kind="recommendation"))
    else:
        verdict, evidence, action = _DECISION.get(decision, ("no_reliable_difference", "none", ""))
        findings.append(Finding(
            engine=engine, task=task, status="answered", verdict=verdict, evidence=evidence,
            headline=_text(report.get("summary"), "A/B test readout."), kind="recommendation",
            subject=(metric,), effect=effect, baseline=f"control ({control})", checks=tuple(checks),
            limitations=limitations, action=action, source="ab_test",
        ))
    for index, row in enumerate(report["results"]):
        if not isinstance(row, Mapping):
            continue
        name, variant = str(row.get("metric")), str(row.get("variant"))
        source = f"ab_test.results[{index}]"
        if row.get("verdict") == "too_small":
            findings.append(unanswered(engine, task, "insufficient_data", f"{name}, {variant}: too few users.",
                                       source=source, kind="metric"))
            continue
        verdict, evidence = _metric_verdict(row)
        interval = row.get("relative_interval") or [None, None]
        findings.append(Finding(
            engine=engine, task=task, status="answered", verdict=verdict, evidence=evidence,
            headline=(f"{name}: {variant} vs {control} {_pct(row.get('relative'))} "
                      f"(95% interval {_pct(interval[0])} to {_pct(interval[1])})"
                      + ("" if row.get("primary") else ", guardrail metric") + "."),
            kind="metric", subject=(name,),
            effect=Effect.build(row.get("relative"), "relative", f"relative change in {name}, {variant} vs {control}",
                                row.get("relative_interval")),
            baseline=f"control ({control})", source=source,
        ))
    return findings


# --------------------------------------------------------------- patterns

def pattern_findings(report: Mapping[str, Any]) -> List[Finding]:
    engine, task = "patterns", "anomalies"
    if report.get("status") != "ok":
        return _not_answered(engine, task, report, "pattern_analysis")
    findings = []
    anomaly = report.get("anomaly_detection") or {}
    if anomaly.get("status") == "ok":
        flagged = int(anomaly.get("flagged_count") or 0)
        top = (anomaly.get("top_anomalies") or [{}])[0] or {}
        features = tuple(str(reason.get("feature")) for reason in top.get("reasons") or [] if isinstance(reason, Mapping))
        findings.append(Finding(
            engine=engine, task=task, status="answered", verdict="detected" if flagged else "no_reliable_difference",
            evidence="weak" if flagged else "none", kind="anomaly_candidates", subject=features[:3],
            headline=_text(anomaly.get("summary"), f"{flagged} rows were flagged for review."),
            limitations=("Candidates for review, not confirmed errors, fraud or incidents.",),
            action="Review the top rows with someone who knows how the data was collected." if flagged else "",
            source="pattern_analysis.anomaly_detection",
        ))
    else:
        findings.append(unanswered(engine, task, _status(anomaly),
                                   _text(anomaly.get("summary"), "Anomaly review was not run."),
                                   source="pattern_analysis.anomaly_detection", kind="anomaly_candidates"))
    segmentation = report.get("segmentation") or {}
    if segmentation.get("status") == "ok":
        findings.append(Finding(
            engine=engine, task=task, status="answered", verdict="detected",
            evidence="moderate" if segmentation.get("quality") == "strong" else "weak", kind="clusters",
            headline=_text(segmentation.get("summary"), "Exploratory groups were found."),
            limitations=("Exploratory groups; confirm that they are useful before acting on them.",),
            source="pattern_analysis.segmentation",
        ))
    elif segmentation.get("status") == "insufficient_evidence":
        findings.append(Finding(
            engine=engine, task=task, status="answered", verdict="no_reliable_difference", evidence="none",
            kind="clusters", headline=_text(segmentation.get("summary"), "No stable groups were found."),
            source="pattern_analysis.segmentation",
        ))
    return findings


# ------------------------------------------------------------- collection

ADAPTERS: Dict[str, Callable[[Any], List[Finding]]] = {
    "readiness": readiness_findings,
    "domain": domain_findings,
    "privacy": privacy_findings,
    "insights": insight_findings,
    "statistical_validation": statistical_findings,
    "temporal_analysis": temporal_findings,
    "driver_analysis": driver_findings,
    "segment_analysis": segment_findings,
    "change_effect": change_effect_findings,
    "ab_test": ab_test_findings,
    "pattern_analysis": pattern_findings,
    "forecast": series_forecast_findings,
    "series_forecast": series_interval_forecast_findings,
    "panel_forecast": panel_forecast_findings,
    "prediction": prediction_findings,
}

_PASSPORT_BY_KEY = {passport.report_key: passport for passport in PASSPORTS if passport.report_key}


def _safe(key: str, report: Any) -> List[Finding]:
    passport = _PASSPORT_BY_KEY[key]
    try:
        return ADAPTERS[key](report)
    except Exception as error:  # an adapter bug must not break the dashboard
        return [unanswered(passport.name, passport.task, "error",
                           f"The {passport.title.lower()} result could not be summarised ({type(error).__name__}).",
                           source=key)]


def collect_findings(
    dashboard_data: Mapping[str, Any],
    frame: Optional[pd.DataFrame] = None,
    *,
    provenance: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Findings of every engine report present in ``dashboard_data``, in catalog order."""
    if provenance is None:
        provenance = {
            "rows": int(frame.shape[0]) if frame is not None else None,
            "columns": int(frame.shape[1]) if frame is not None else None,
            "data_fingerprint": data_fingerprint(frame),
        }
    findings: List[Finding] = []
    direct = (dashboard_data.get("question_check") or {}).get("direct_answer")
    if direct:
        findings.append(direct_finding(direct))
    for key in ADAPTERS:
        if key in dashboard_data and dashboard_data[key] is not None:
            findings.extend(_safe(key, dashboard_data[key]))
    return bundle(findings, provenance=provenance)


def refresh_findings(dashboard_data: Mapping[str, Any]) -> Dict[str, Any]:
    """Rebuild findings after reports were replaced or added, keeping the original provenance."""
    previous = dashboard_data.get("findings") or {}
    return collect_findings(dashboard_data, provenance=previous.get("provenance") or {})
