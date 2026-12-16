"""Findings from the engines outside the dashboard: prediction and forecasting.

Each adapter reads an existing report and copies its conclusion into the
result contract; none of them recomputes a statistic.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional

from .contract import Check, Effect, Finding, unanswered


def _percent(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:+.1%}"


def _ratio_text(value: Any, interval: Any) -> str:
    try:
        return f"{float(value):.2f} [{float(interval[0]):.2f}, {float(interval[1]):.2f}]"
    except (TypeError, ValueError, IndexError):
        return "n/a"


# --------------------------------------------------------------- prediction

_SCHEME_TEXT = {"random": "random rows", "group": "unseen units", "time": "the latest rows"}


def _prediction_v2_findings(report: Mapping[str, Any]) -> List[Finding]:
    """``src.model_selection.select_model`` report -> one finding."""
    engine, task = "predict", "predict"
    status = report.get("status")
    if status != "ok":
        reason = {"needs_target": "blocked"}.get(str(status), "error")
        return [unanswered(engine, task, reason, str(report.get("summary") or ""), source="prediction")]
    holdout = report.get("holdout") or {}
    supported = bool(report.get("supported"))
    checks = [Check(f"validated on {_SCHEME_TEXT.get(str(report.get('scheme')), 'held-out rows')}", "passed",
                    str(report.get("scheme_reason") or ""))]
    if holdout.get("p_value") is not None:
        checks.append(Check("holdout permutation test against the baseline", "passed" if supported else "warning",
                            f"p = {float(holdout['p_value']):.3f}"))
    calibration = report.get("calibration")
    if calibration and report.get("model") != "baseline":
        after = float(calibration.get("holdout_ece_after", 0.0))
        checks.append(Check("probabilities match observed rates on the holdout",
                            "passed" if after <= 0.05 else "warning",
                            f"calibration error {after:.3f}; {calibration.get('reason')}"))
    threshold = report.get("threshold")
    if threshold:
        checks.append(Check("decision threshold from the costs of errors",
                            "passed" if threshold.get("source") == "costs" else "warning",
                            f"threshold {float(threshold['value']):.2f} ({threshold.get('reason')})"))
    if report.get("target_source") == "question":
        checks.append(Check("target confirmed by a person", "warning", "the target was read from the question"))
    reduction, interval, label = None, None, "holdout {} reduction against the baseline (positive is better)"
    if holdout.get("baseline"):
        reduction = 1 - float(holdout["model"]) / float(holdout["baseline"])
    # The score of one holdout moves with the rows that land in it: the mean of repeated holdouts and its
    # corrected interval when there were repeats, else the bootstrap range of the one holdout.
    repeats, single = holdout.get("repeats") or {}, holdout.get("reduction") or {}
    if repeats.get("low") is not None:
        reduction, interval = repeats["estimate"], (repeats["low"], repeats["high"])
        label += f"; mean of {repeats['count']} holdouts of other rows"
        checks.append(Check(f"score repeated on {repeats['count']} holdouts of other rows", "passed",
                            f"reduction {repeats['estimate']:.2f}, {int(round(repeats['level'] * 100))}% interval "
                            f"{repeats['low']:.2f} to {repeats['high']:.2f} ({repeats['method']})"))
    elif single.get("low") is not None:
        interval = (single["low"], single["high"])
    return [Finding(
        engine=engine, task=task, status="answered",
        verdict="better" if supported else "no_reliable_difference",
        evidence="moderate" if supported else "none",
        headline=str(report.get("summary")), kind=str(report.get("task_type") or "prediction"),
        subject=(str(report.get("target")),),
        effect=Effect.build(reduction, "relative", label.format(holdout.get("metric")), interval=interval)
        if supported else None,
        baseline="naive baseline (class shares or mean)",
        checks=tuple(checks),
        limitations=("A model that predicts well is not a model of causes: features are not levers.",
                     "Scores hold for data like the holdout; check again when the data changes."),
        action=("Use the model to rank or estimate similar rows at the stated threshold, and compare with actual "
                "outcomes as they arrive." if supported else
                "Do not base decisions on a model: none predicts reliably better than the baseline."),
        source="prediction",
    )]


def prediction_findings(report: Mapping[str, Any]) -> List[Finding]:
    """Prediction report (``src.model_selection`` v2 or ``src.ml_predictor`` v1) -> one finding."""
    if isinstance(report, Mapping) and report.get("contract") == "prediction-v2":
        return _prediction_v2_findings(report)
    engine, task = "predict", "predict"
    if not isinstance(report, Mapping) or report.get("status") != "ok":
        notes = (report or {}).get("evaluation_notes") or [] if isinstance(report, Mapping) else []
        return [unanswered(engine, task, "error", str(notes[0]) if notes else "The prediction could not be evaluated.")]
    support = report.get("predictive_support") or {}
    target = str(report.get("target_col"))
    metric = str(support.get("primary_metric") or "score")
    supported = support.get("status") == "supported_on_holdout"
    p_value = support.get("permutation_p_value")
    checks = [Check(
        "holdout permutation test against the naive baseline",
        "passed" if supported else "warning",
        f"p = {p_value}" if p_value is not None else "not evaluated",
    )]
    if report.get("target_selection") != "explicit":
        checks.append(Check("target confirmed by a person", "warning", "the target column was inferred"))
    limitations = (
        "Rows are assumed independent; the evaluation does not cover future periods or repeated customers.",
        "Feature importance is descriptive, not causal.",
    )
    model = str(report.get("model_name"))
    headline = (
        f"{model} predicts {target} better than the naive baseline on held-out rows ({metric})."
        if supported else
        f"No model predicts {target} reliably better than the naive baseline on held-out rows ({metric})."
    )
    return [Finding(
        engine=engine, task=task, status="answered",
        verdict="better" if supported else "no_reliable_difference",
        evidence="moderate" if supported else "none",
        headline=headline, kind=str(report.get("task_type") or "prediction"), subject=(target,),
        effect=Effect.build(support.get("absolute_lift"), "score_difference",
                            f"{metric} improvement over the naive baseline (positive is better)"),
        baseline="naive baseline (most frequent class or mean)",
        checks=tuple(checks), limitations=limitations,
        action=("Use the model to rank or estimate similar rows, and confirm it on newer data before automating decisions."
                if supported else "Do not base decisions on this model: it does not beat the naive baseline."),
        source="prediction",
    )]


# ------------------------------------------------------- many-series forecast

_PANEL_ACTIONS = {
    "better": "Use the global model for these series and keep the best simple method as a fallback.",
    "worse": "Keep the simple method: the global model is less accurate.",
    "mixed": "Do not switch yet: the model wins on most series but not once large misses count (or the reverse); "
             "inspect the series where it loses.",
    "no_reliable_difference": "Keep the simpler method: the global model is not reliably more accurate.",
}


_PANEL_STATUS = {"needs_target": "blocked", "insufficient_data": "insufficient_data", "not_applicable": "not_applicable",
                 "error": "error"}


def _coverage_checks(report: Mapping[str, Any]) -> List[Check]:
    """Measured coverage of each interval on the last past window, forecast as if it were the future."""
    check = report.get("check") or {}
    checks = []
    for level, value in (check.get("coverage") or {}).items():
        level, value = float(level), float(value)
        status = "passed" if value >= level - 0.1 else "warning" if value >= level - 0.2 else "failed"
        checks.append(Check(f"{level:.0%} interval coverage on the last past window", status,
                            f"{value:.0%} of values inside"))
    for level in check.get("unchecked_levels") or []:
        checks.append(Check(f"{float(level):.0%} interval coverage on the last past window", "warning",
                            "too few past errors to check"))
    return checks


def panel_forecast_findings(report: Mapping[str, Any]) -> List[Finding]:
    """Many-series forecast -> one finding.

    Reads both the benchmark reports of ``src.panel_forecast`` (``evaluate_panel`` /
    ``backtest_panel``) and the dashboard report of ``vibedash.panel_forecast_task``,
    which adds the chosen method, intervals and their measured coverage.
    """
    engine, task = "panel_forecast", "forecast_panel"
    report = report if isinstance(report, Mapping) else {}
    status = report.get("status")
    if status in _PANEL_STATUS:
        return [unanswered(engine, task, _PANEL_STATUS[status], str(report.get("summary") or ""), source="panel_forecast")]
    intervals = "check" in report
    checks = tuple(_coverage_checks(report)) if intervals else ()
    limitations = (
        ("Intervals hold for about the stated share of values across series and steps if the coming periods behave "
         "like the recent ones; they are not a promise for each series, and a sudden change breaks them.",)
        if intervals else ("Point forecasts only: no prediction intervals.",)
    ) + ("No calendar, holiday, price or promotion features.",)
    subject = (str(report["target"]),) if report.get("target") else ()
    best = report.get("best_baseline")
    comparison = (report.get("comparisons") or {}).get(best) if best else None
    if not comparison:
        if intervals and report.get("method"):
            return [Finding(engine=engine, task=task, status="answered", verdict="observed", evidence="weak",
                            headline=str(report.get("summary")), kind="forecast", subject=subject,
                            baseline=str(best or report.get("method")), checks=checks, limitations=limitations,
                            action="Plan with the interval, not the point, and compare with actuals as they arrive.",
                            source="panel_forecast")]
        return [unanswered(engine, task, "not_applicable",
                           "The global model was not compared with a simple method.")]
    verdict = str(comparison.get("verdict"))
    if verdict not in _PANEL_ACTIONS:
        return [unanswered(engine, task, "insufficient_data", "Too few series to compare the methods.")]
    typical = _ratio_text(comparison.get("ratio"), comparison.get("ratio_interval"))
    average = _ratio_text(comparison.get("mean_ratio"), comparison.get("mean_ratio_interval"))
    improved = comparison.get("series_improved")
    share = f"; better on {float(improved):.0%} of series" if improved is not None else ""
    wording = {"better": "beats", "worse": "loses to", "mixed": "has mixed results against",
               "no_reliable_difference": "is not reliably better than"}[verdict]
    headline = (f"The global model {wording} {best} over {report.get('horizon')} steps: "
                f"error ratio {typical} on a typical series, {average} on average{share}.")
    if intervals:
        headline += " " + str(report.get("summary"))
    return [Finding(
        engine=engine, task=task, status="answered", verdict=verdict,
        evidence={"better": "strong", "worse": "strong", "mixed": "moderate"}.get(verdict, "none"),
        headline=headline, kind="global_model_vs_best_simple", subject=subject,
        effect=Effect.build(comparison.get("ratio"), "ratio",
                            f"global model MASE / {best} MASE, typical series (below 1 is better)",
                            comparison.get("ratio_interval")),
        baseline=str(best), checks=checks, limitations=limitations,
        action=_PANEL_ACTIONS[verdict], source="panel_forecast",
    )]


# --------------------------------------------------------- one-series forecast

def series_interval_forecast_findings(report: Mapping[str, Any]) -> List[Finding]:
    """One-series forecast with intervals (``vibedash.panel_forecast_task.run_series_forecast``) -> one finding."""
    engine, task = "series_forecast", "forecast_series"
    report = report if isinstance(report, Mapping) else {}
    status = report.get("status")
    if status != "ok":
        reason = _PANEL_STATUS.get(str(status), "error")
        return [unanswered(engine, task, reason, str(report.get("summary") or "The forecast could not be made."),
                           source="series_forecast")]
    method = str(report.get("method"))
    methods = report.get("methods") or {}
    chosen, naive = methods.get(method), report.get("naive_mase")
    ratio = float(chosen) / float(naive) if chosen is not None and naive else None
    headline = str(report.get("summary"))
    if ratio is not None and method != "naive":
        headline += (f" On the past windows its errors were {ratio:.0%} of those of repeating the last value.")
    elif method == "naive":
        headline += " Repeating the last value was the most accurate method: the series gives little to forecast from."
    subject = (str(report["target"]),) if report.get("target") else ()
    return [Finding(
        engine=engine, task=task, status="answered", verdict="observed", evidence="weak", headline=headline,
        kind="forecast", subject=subject,
        effect=Effect.build(ratio, "ratio", f"{method} MASE / naive MASE over the past windows (below 1 is better)"),
        baseline="naive", checks=tuple(_coverage_checks(report)),
        limitations=("Intervals hold for about the stated share of values if the coming periods behave like the "
                     "recent ones; a sudden change breaks them.",
                     "Only past values of the measure are used: no calendar, holiday, price or promotion features."),
        action="Plan with the interval, not the point, and compare with actuals as they arrive.",
        source="series_forecast",
    )]


def series_forecast_findings(report: Mapping[str, Any]) -> List[Finding]:
    """Confirmed daily forecast report (``vibedash.forecast_tasks``) -> one finding."""
    engine, task = "daily_forecast", "forecast_series"
    if not isinstance(report, Mapping) or report.get("status") != "ok":
        return [unanswered(engine, task, "insufficient_data", "The forecast could not be evaluated.", source="forecast")]
    support = str((report.get("predictive_support") or {}).get("status"))
    holdout = report.get("holdout") or {}
    model, baseline = str(report.get("model_name")), str(report.get("baseline_name"))
    improvement = holdout.get("mae_improvement")
    checks = []
    integrity = (report.get("result_integrity") or {}).get("status")
    if integrity:
        checks.append(Check("metrics recomputed from the uploaded facts",
                            "passed" if integrity == "consistent" else "failed", str(integrity)))
    domain = (report.get("domain_constraints") or {}).get("status")
    if domain in {"passed", "failed"}:
        checks.append(Check("domain constraints (for example, counts are not negative)",
                            "passed" if domain == "passed" else "failed", str(domain)))
    if support == "observed_holdout_improvement":
        verdict, evidence = "better", "weak"
        headline = (f"{model} was more accurate than {baseline} on the held-out days "
                    f"(MAE {_percent(improvement)} lower); one holdout, not a significance test.")
        action = "Use the forecast as a planning estimate and keep comparing it with the simple method as new days arrive."
    else:
        verdict, evidence = "no_reliable_difference", "none"
        headline = (f"The simple method {baseline} was selected: no model was more accurate on the held-out days."
                    if support == "baseline_selected" else
                    f"{model} was not more accurate than {baseline} on the held-out days.")
        action = f"Plan with the simple method ({baseline})."
    return [Finding(
        engine=engine, task=task, status="answered", verdict=verdict, evidence=evidence, headline=headline,
        kind="model_vs_simple_method",
        effect=Effect.build(improvement, "relative", f"MAE reduction against {baseline} on the holdout"),
        baseline=baseline, checks=tuple(checks),
        limitations=("No calibrated prediction interval.", "Only past values of the target are used."),
        action=action, source="forecast",
    )]
