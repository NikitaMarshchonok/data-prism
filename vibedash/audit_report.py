"""Build the client-facing Data Audit report from one retained analysis.

The report is a deterministic, source-row-free view of results that the
evidence engines already computed.  It never recalculates statistics and never
sends data to an LLM: it selects, orders and labels existing evidence so a
reader without statistical training can act on it, while the appendix keeps
the methodology needed to defend each statement.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from .plain_language import (
    explain_ab_result,
    explain_ab_segment,
    explain_ab_test,
    explain_change_effect,
    explain_change_effect_result,
    explain_check,
    explain_driver,
    explain_drivers,
    explain_insight,
    explain_priority,
    explain_statistics,
    explain_temporal,
    explain_temporal_patterns,
    explain_temporal_series,
    explain_segment_gap,
    explain_segments,
    explain_test,
    segments_checked,
    temporal_checked,
)
from .i18n import gettext as _
from .i18n import language as _language
from .two_level_report import report_in, safe_build_two_level_report


REPORT_CONTRACT = "data-audit-report-v1"
MAX_LABEL_LENGTH = 120
MAX_TEXT_LENGTH = 1200
MAX_PRIORITIES = 3
MAX_QUALITY_ISSUES = 8
MAX_FINDINGS = 6
MAX_TESTS = 8
MAX_EVIDENCE_ITEMS = 4
MAX_NOTES = 8
MAX_TREND_SERIES = 5
MAX_SEGMENT_TESTS = 4

_READINESS_VERDICTS = {
    "ready": ("good", "Your data is ready for analysis."),
    "ready_with_warnings": (
        "caution",
        "Your data can be analyzed, but some issues should be checked first.",
    ),
    "blocked": (
        "bad",
        "Your data has blocking problems. Fix them before relying on any conclusion.",
    ),
}
_CHECK_STATUS_LABELS = {"blocked": "Must fix", "warning": "Check"}
_CHECK_STATUS_ORDER = {"blocked": 0, "warning": 1}
_CONFIDENCE_LABELS = {
    "high": "Strong evidence",
    "medium": "Moderate evidence",
    "moderate": "Moderate evidence",
    "low": "Weak evidence",
    "exploratory": "Exploratory: verify before acting",
}
_SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}
_CONFIDENCE_ORDER = {"high": 0, "medium": 1, "moderate": 1, "low": 2, "exploratory": 3}
_EXCLUDED_FINDING_CATEGORIES = frozenset({"coverage"})
# Data quality has its own section built from readiness checks; repeating the
# quality insight under findings would show the same numbers twice.
_EXCLUDED_FINDING_IDS = frozenset({"data-quality"})
_MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

# PDF rendering is CPU-bound and runs inside the request thread.  The
# deployment serves requests from a small, fixed thread pool, so concurrent
# renders are capped per process; callers that cannot get a slot quickly
# receive a retryable "busy" response instead of starving every other route.
MAX_CONCURRENT_PDF_RENDERS = 2
PDF_RENDER_WAIT_SECONDS = 5.0
PDF_RENDER_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_PDF_RENDERS)


def clean_text(value: Any, *, maximum: int = MAX_TEXT_LENGTH) -> str:
    """Collapse whitespace and bound user- or engine-provided text."""
    if value is None:
        return ""
    text = " ".join(str(value).split())
    if len(text) > maximum:
        text = text[: maximum - 1].rstrip() + "…"
    return text


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> Sequence[Any]:
    if isinstance(value, (list, tuple)):
        return value
    return ()


def _text_list(values: Any, limit: int = MAX_EVIDENCE_ITEMS) -> list[str]:
    items = [clean_text(item, maximum=400) for item in _sequence(values)]
    return [item for item in items if item][:limit]


def _confidence(value: Any) -> tuple[str, str]:
    key = clean_text(value, maximum=32).lower()
    return key, _CONFIDENCE_LABELS.get(key, "Evidence level not stated")


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _format_p_value(value: Any) -> str:
    if not _finite(value):
        return "n/a"
    if value < 0.0001:
        return "<0.0001"
    return f"{value:.4f}"


def _dataset_shape(dashboard: Mapping[str, Any], readiness: Mapping[str, Any]) -> tuple[int | None, int | None]:
    dataset = _mapping(readiness.get("dataset"))
    rows = _int_or_none(dataset.get("row_count"))
    columns = _int_or_none(dataset.get("column_count"))
    shape = dashboard.get("df_shape")
    if (rows is None or columns is None) and isinstance(shape, (list, tuple)) and len(shape) == 2:
        rows = rows if rows is not None else _int_or_none(shape[0])
        columns = columns if columns is not None else _int_or_none(shape[1])
    return rows, columns


def _readiness_section(readiness: Mapping[str, Any]) -> dict[str, Any]:
    status = clean_text(readiness.get("status"), maximum=40)
    tone, verdict = _READINESS_VERDICTS.get(
        status, ("caution", "Data readiness could not be fully assessed.")
    )
    issues = []
    for check in _sequence(readiness.get("checks")):
        check = _mapping(check)
        check_status = clean_text(check.get("status"), maximum=40)
        if check_status not in _CHECK_STATUS_LABELS:
            continue
        issues.append(
            {
                "plain": explain_check(check),
                "status": check_status,
                "status_label": _CHECK_STATUS_LABELS[check_status],
                "title": clean_text(check.get("title"), maximum=MAX_LABEL_LENGTH),
                "description": clean_text(check.get("description")),
                "recommendation": clean_text(check.get("recommendation")),
                "evidence": _text_list(check.get("evidence"), 3),
            }
        )
    issues.sort(key=lambda item: _CHECK_STATUS_ORDER[item["status"]])
    counts = _mapping(readiness.get("counts"))
    score = _int_or_none(readiness.get("score"))
    return {
        "status": status or "unknown",
        "tone": tone,
        "verdict": verdict,
        "score": score,
        "summary": clean_text(readiness.get("summary")),
        "passed_count": _int_or_none(counts.get("passed")) or 0,
        "issue_count": len(issues),
        "issues": issues[:MAX_QUALITY_ISSUES],
        "hidden_issue_count": max(0, len(issues) - MAX_QUALITY_ISSUES),
    }


def _priorities_section(brief: Mapping[str, Any], dashboard: Mapping[str, Any]) -> list[dict[str, Any]]:
    priorities = []
    for item in _sequence(brief.get("priorities"))[:MAX_PRIORITIES]:
        item = _mapping(item)
        confidence_key, confidence_label = _confidence(item.get("confidence"))
        priorities.append(
            {
                "plain": explain_priority(item, dashboard),
                "title": clean_text(item.get("title"), maximum=MAX_LABEL_LENGTH * 2),
                "finding": clean_text(item.get("finding")),
                "action": clean_text(item.get("action")),
                "risk": clean_text(item.get("risk")),
                "confidence": confidence_key,
                "confidence_label": confidence_label,
            }
        )
    return priorities


def _findings_section(insights: Any) -> list[dict[str, Any]]:
    candidates = []
    for index, item in enumerate(_sequence(insights)):
        item = _mapping(item)
        category = clean_text(item.get("category"), maximum=40).lower()
        if category in _EXCLUDED_FINDING_CATEGORIES or item.get("insight_id") in _EXCLUDED_FINDING_IDS:
            continue
        statement = clean_text(item.get("statement"))
        if not statement:
            continue
        confidence_key, confidence_label = _confidence(item.get("confidence"))
        severity = clean_text(item.get("severity"), maximum=20).lower()
        candidates.append(
            (
                _SEVERITY_ORDER.get(severity, 3),
                _CONFIDENCE_ORDER.get(confidence_key, 4),
                index,
                {
                    "plain": explain_insight(item),
                    "title": clean_text(item.get("title"), maximum=MAX_LABEL_LENGTH),
                    "category": category or "finding",
                    "statement": statement,
                    "recommendation": clean_text(item.get("recommendation")),
                    "evidence": _text_list(item.get("evidence")),
                    "sample_size": _int_or_none(item.get("sample_size")),
                    "severity": severity or "info",
                    "confidence": confidence_key,
                    "confidence_label": confidence_label,
                },
            )
        )
    candidates.sort(key=lambda entry: entry[:3])
    return [entry[3] for entry in candidates[:MAX_FINDINGS]]


_DIRECTION_LABELS = {"increasing": "Rising", "decreasing": "Falling", "no_trend": "No reliable trend"}
_GRAIN_LABELS = {"day": "Daily", "week": "Weekly", "month": "Monthly"}


def _signed_rate(value: Any) -> str:
    return f"{value:+.1%}" if _finite(value) else "n/a"


def _pattern_details(item: Mapping[str, Any]) -> list[str]:
    """One technical line per pattern check that ran, significant or not."""
    lines = []
    seasonality = _mapping(item.get("seasonality"))
    if seasonality:
        lines.append(
            f"{'Weekly' if seasonality.get('cycle') == 'weekday' else 'Yearly'} pattern: "
            f"peak-to-trough {_signed_rate(seasonality.get('amplitude'))} over "
            f"{_int_or_none(seasonality.get('cycles_used')) or 'n/a'} cycles; adjusted p "
            f"{_format_p_value(seasonality.get('adjusted_p_value'))}"
            f"{'; reliable' if seasonality.get('significant') is True else ''}."
        )
    shift = _mapping(item.get("level_shift"))
    if shift:
        lines.append(
            f"Largest level shift: {_signed_rate(shift.get('relative_shift'))} at "
            f"{clean_text(shift.get('change_period'), maximum=10)}; adjusted p "
            f"{_format_p_value(shift.get('adjusted_p_value'))}{'; reliable' if shift.get('significant') is True else ''}."
        )
    last = _mapping(item.get("latest_period"))
    if last:
        lines.append(
            f"Latest period {clean_text(last.get('period'), maximum=10)}: "
            f"{_signed_rate(last.get('relative_deviation'))} versus baseline; adjusted p "
            f"{_format_p_value(last.get('adjusted_p_value'))}{'; unusual' if last.get('significant') is True else ''}."
        )
    return lines


def _temporal_section(temporal: Mapping[str, Any]) -> dict[str, Any]:
    status = clean_text(temporal.get("status"), maximum=40) or "unavailable"
    series = []
    for item in _sequence(temporal.get("series")):
        item = _mapping(item)
        trend = _mapping(item.get("trend"))
        change = _mapping(item.get("change_over_period"))
        interval = _sequence(change.get("relative_change_ci"))
        direction = clean_text(trend.get("direction"), maximum=20)
        grain = clean_text(item.get("grain"), maximum=10)
        series.append(
            {
                "plain": explain_temporal_series(item),
                "column": clean_text(item.get("column"), maximum=MAX_LABEL_LENGTH),
                "direction": direction,
                "direction_label": _DIRECTION_LABELS.get(direction, "Not assessed"),
                "significant": trend.get("significant") is True,
                "grain_label": _GRAIN_LABELS.get(grain, "n/a"),
                "aggregation": clean_text(item.get("aggregation"), maximum=10),
                "calendar_adjusted": item.get("calendar_adjusted") is True,
                "period_count": _int_or_none(item.get("period_count")),
                "first_period": clean_text(item.get("first_period"), maximum=10),
                "last_period": clean_text(item.get("last_period"), maximum=10),
                "change": _signed_rate(change.get("relative_change")),
                "interval": (
                    f"[{_signed_rate(interval[0])}, {_signed_rate(interval[1])}]"
                    if len(interval) == 2 and _finite(interval[0]) and _finite(interval[1])
                    else "n/a"
                ),
                "adjusted_p_value": _format_p_value(trend.get("adjusted_p_value")),
                "variance_inflation": (
                    f"{trend['variance_inflation']:.2f}" if _finite(trend.get("variance_inflation")) else "n/a"
                ),
                "excluded_edge_periods": _text_list(item.get("excluded_edge_periods"), 2),
                "patterns": explain_temporal_patterns(item),
                "pattern_details": _pattern_details(item),
            }
        )
    # Measures with a reliable trend or pattern first, then the rest in engine order.
    series.sort(key=lambda entry: not (entry["significant"] or entry["patterns"]))
    return {
        "shown": status in {"ok", "insufficient_data"},
        "status": status,
        "plain": explain_temporal(temporal),
        "summary": clean_text(temporal.get("summary")),
        "time_column": clean_text(temporal.get("time_column"), maximum=MAX_LABEL_LENGTH),
        "correction": clean_text(temporal.get("correction"), maximum=MAX_LABEL_LENGTH),
        "series": series[:MAX_TREND_SERIES],
        "skipped_count": len(_sequence(temporal.get("skipped"))),
        "methodology_notes": _text_list(temporal.get("methodology_notes"), MAX_NOTES),
    }


def _ab_value_text(value: Any, kind: Any) -> str:
    if not _finite(value):
        return "n/a"
    return f"{value * 100:.2f}%" if kind == "rate" else _number_text(value)


def _ab_test_section(experiment: Mapping[str, Any]) -> dict[str, Any]:
    """Which variant won, with the split check and one card per comparison."""
    status = clean_text(experiment.get("status"), maximum=40)
    design = _mapping(experiment.get("design"))
    srm = _mapping(experiment.get("srm"))
    results = []
    for item in _sequence(experiment.get("results")):
        item = _mapping(item)
        interval = _sequence(item.get("interval"))
        relative = _sequence(item.get("relative_interval"))
        cuped = _mapping(item.get("cuped"))
        kind = item.get("kind")
        details = [clean_text(
            f"{item.get('variant')} vs {design.get('control')} on {item.get('metric')}: "
            f"{_ab_value_text(item.get('control_value'), kind)} → {_ab_value_text(item.get('variant_value'), kind)} "
            f"(n = {item.get('n_control')} / {item.get('n_variant')}); difference {_number_text(item.get('difference'), signed=True)}, "
            f"95% CI [{_number_text(interval[0] if len(interval) == 2 else None)}, {_number_text(interval[1] if len(interval) == 2 else None)}]; "
            f"relative {_signed_rate(item.get('relative'))}, Fieller 95% CI "
            f"[{_signed_rate(relative[0]) if len(relative) == 2 else 'n/a'}, {_signed_rate(relative[1]) if len(relative) == 2 else 'n/a'}]; "
            f"p {_format_p_value(item.get('p_value'))}, adjusted p {_format_p_value(item.get('adjusted_p_value'))}; "
            f"detectable effect ±{_number_text(item.get('detectable_effect'))}."
        )]
        sequential = _mapping(item.get("sequential"))
        if sequential:
            seq_interval = _sequence(sequential.get("interval"))
            details.append(clean_text(
                f"Always-valid (mixture SPRT) over {sequential.get('checks')} daily checks: p {_format_p_value(sequential.get('p_value'))}, "
                f"adjusted p {_format_p_value(sequential.get('adjusted_p_value'))}, confidence sequence "
                f"[{_number_text(seq_interval[0] if len(seq_interval) == 2 else None)}, {_number_text(seq_interval[1] if len(seq_interval) == 2 else None)}]"
                + (f"; first conclusive on {sequential.get('first_conclusive_check')}" if sequential.get("first_conclusive_check") else "")
                + "."
            ))
        novelty = _mapping(item.get("novelty"))
        if novelty:
            details.append(clean_text(
                f"Early vs late users (split on {novelty.get('split_day')}): lift {_signed_rate(novelty.get('early_relative'))} vs "
                f"{_signed_rate(novelty.get('late_relative'))}, p {_format_p_value(novelty.get('p_value'))}"
                + (" — possible novelty effect." if novelty.get("flagged") else ".")
            ))
        if cuped:
            details.append(clean_text(
                f"CUPED with {cuped.get('covariate')}: variance reduced by {_signed_rate(cuped.get('variance_reduction')).lstrip('+')}."
            ))
        results.append({
            "plain": explain_ab_result(item, design),
            "metric": clean_text(item.get("metric"), maximum=MAX_LABEL_LENGTH),
            "variant": clean_text(item.get("variant"), maximum=MAX_LABEL_LENGTH),
            "primary": item.get("primary") is True,
            "significant": item.get("significant") is True,
            "pending": item.get("verdict") == "not_yet_confirmed",
            "details": details,
        })
    counts = _mapping(experiment.get("counts"))
    split = clean_text(
        "Users per variant: " + ", ".join(f"{name} {value}" for name, value in counts.items())
        + f"; split check ({clean_text(srm.get('planned'), maximum=40)}) p {_format_p_value(srm.get('p_value'))}"
        + (" — broken split." if srm.get("flagged") else ".")
    ) if counts else ""
    segments = _mapping(experiment.get("segments"))
    splits = []
    for item in _sequence(segments.get("tested")):
        item = _mapping(item)
        scale = item.get("scale")

        def effect(value: Any, scale: Any = scale) -> str:
            return _signed_rate(value) if scale == "relative" else _number_text(value, signed=True)

        details = [clean_text(
            f"Does the effect of {item.get('variant')} differ by {item.get('column')}? Cochran's Q p {_format_p_value(item.get('p_value'))}, "
            f"Holm-adjusted across splits p {_format_p_value(item.get('adjusted_p_value'))}; common effect {effect(item.get('common_effect'))}."
        )]
        for row in _sequence(item.get("levels")):
            row = _mapping(row)
            interval = _sequence(row.get("interval"))
            details.append(clean_text(
                f"{row.get('segment')}: n = {row.get('n_control')} / {row.get('n_variant')}, effect {effect(row.get('effect'))} "
                f"(95% CI [{effect(interval[0]) if len(interval) == 2 else 'n/a'}, {effect(interval[1]) if len(interval) == 2 else 'n/a'}]), "
                f"shrunk toward the common effect {effect(row.get('shrunken_effect'))}"
                + (f" — reliably {row.get('verdict')}." if row.get("verdict") in {"better", "worse"} else ".")
            ))
        splits.append({
            "plain": explain_ab_segment(item, segments.get("metric")),
            "column": clean_text(item.get("column"), maximum=MAX_LABEL_LENGTH),
            "differs": item.get("differs") is True,
            "details": details,
        })
    return {
        "shown": status in {"ok", "insufficient_data"},
        "plain": explain_ab_test(experiment),
        "summary": clean_text(experiment.get("summary")),
        "split": split,
        "results": results,
        "segments": splits,
        "methodology_notes": _text_list(experiment.get("notes"), MAX_NOTES),
    }


def _panel_forecast_section(panel: Mapping[str, Any]) -> dict[str, Any]:
    """Forecast of every series with its intervals, when the question asked for one."""
    status = clean_text(panel.get("status"), maximum=40)
    if status != "ok":
        return {"shown": bool(status), "summary": clean_text(panel.get("summary")), "rows": [], "details": []}
    dates = [clean_text(date, maximum=32) for date in _sequence(panel.get("dates"))]

    def cell(row: Mapping[str, Any], index: int) -> str:
        point = _sequence(row.get("point"))
        lower, upper = _sequence(row.get("lower_80")), _sequence(row.get("upper_80"))
        if index >= len(point):
            return ""
        return (f"{_number_text(point[index])} (80%: {_number_text(lower[index] if index < len(lower) else None)} to "
                f"{_number_text(upper[index] if index < len(upper) else None)})")

    rows = [{"unit": clean_text(_mapping(row).get("unit"), maximum=MAX_LABEL_LENGTH),
             "first": cell(_mapping(row), 0), "last": cell(_mapping(row), len(dates) - 1)}
            for row in list(_sequence(panel.get("forecasts")))[:30]]
    check = _mapping(panel.get("check"))
    details = [
        clean_text(f"Method: {panel.get('method')} ({panel.get('method_reason')}). Mean scaled error (MASE) over "
                   f"{panel.get('windows')} past windows: "
                   + ", ".join(f"{name} {_number_text(value)}" for name, value in _mapping(panel.get("methods")).items()) + "."),
        clean_text("Intervals: split conformal, from the chosen method's scaled errors on the past windows; "
                   + ", ".join(f"the {float(level):.0%} interval held {float(value):.0%} on the last window"
                               for level, value in _mapping(check.get("coverage")).items()) + "."),
    ]
    return {
        "shown": True,
        "summary": clean_text(panel.get("summary")),
        "unit": clean_text(panel.get("unit_column"), maximum=MAX_LABEL_LENGTH),
        "first_date": dates[0] if dates else "",
        "last_date": dates[-1] if dates else "",
        "rows": rows,
        "more": max(0, len(_sequence(panel.get("forecasts"))) - len(rows)),
        "details": details,
        "notes": _text_list(panel.get("notes"), MAX_NOTES),
    }


def _series_forecast_section(series: Mapping[str, Any]) -> dict[str, Any]:
    """Forecast of one series with its intervals, when the question asked for one."""
    status = clean_text(series.get("status"), maximum=40)
    if status != "ok":
        return {"shown": bool(status), "summary": clean_text(series.get("summary")), "rows": [], "details": []}
    dates = [clean_text(date, maximum=32) for date in _sequence(series.get("dates"))]
    forecast = _mapping((list(_sequence(series.get("forecasts"))) or [{}])[0])

    def value(key: str, index: int) -> Any:
        values = _sequence(forecast.get(key))
        return values[index] if index < len(values) else None

    rows = [{"date": date, "point": _number_text(value("point", index)),
             "range_80": f"{_number_text(value('lower_80', index))} to {_number_text(value('upper_80', index))}",
             "range_95": f"{_number_text(value('lower_95', index))} to {_number_text(value('upper_95', index))}"}
            for index, date in enumerate(dates[:60])]
    check = _mapping(series.get("check"))
    details = [
        clean_text(f"Method: {series.get('method')}, the most accurate simple method. Mean scaled error (MASE) over "
                   f"{series.get('windows')} overlapping past windows: "
                   + ", ".join(f"{name} {_number_text(item)}" for name, item in _mapping(series.get("methods")).items()) + "."),
        clean_text("Intervals: split conformal, from the chosen method's scaled errors on the past windows; the check "
                   "calibrates only on windows that end before the last one; "
                   + ", ".join(f"the {float(level):.0%} interval held {float(item):.0%} on the last window"
                               for level, item in _mapping(check.get("coverage")).items()) + "."),
    ]
    return {"shown": True, "summary": clean_text(series.get("summary")), "rows": rows, "details": details,
            "notes": _text_list(series.get("notes"), MAX_NOTES)}


def _prediction_section(prediction: Mapping[str, Any]) -> dict[str, Any]:
    """Prediction per row (model ladder, validation, threshold), when the question asked for one."""
    status = clean_text(prediction.get("status"), maximum=40)
    if not status:
        return {"shown": False}
    details = []
    if status == "ok":
        details.append(clean_text("Model ladder (cross-validated " + str(prediction.get("selection_metric")) + "): " + ", ".join(
            f"{_mapping(rung).get('title')} {_number_text(_mapping(rung).get('cv_score'))}"
            + (" (chosen)" if _mapping(rung).get("chosen") else "") for rung in _sequence(prediction.get("ladder"))) + "."))
        calibration = _mapping(prediction.get("calibration"))
        if calibration:
            details.append(clean_text(f"Probabilities: {calibration.get('reason')}."))
        threshold = _mapping(prediction.get("threshold"))
        if threshold:
            details.append(clean_text(f"Decision threshold {_number_text(threshold.get('value'))}: {threshold.get('reason')}."))
    return {"shown": True, "summary": clean_text(prediction.get("summary")), "details": details,
            "notes": _text_list(prediction.get("notes"), MAX_NOTES)}


def _change_effect_section(change: Mapping[str, Any]) -> dict[str, Any]:
    """The answer to "did the change work?" when the question asked it."""
    status = clean_text(change.get("status"), maximum=40)
    request = _mapping(change.get("request"))
    results = []
    for item in _sequence(change.get("results")):
        item = _mapping(item)
        interval = _sequence(item.get("interval"))
        pretrend = _mapping(item.get("pretrend"))
        details = [
            clean_text(item.get("method"), maximum=MAX_TEXT_LENGTH),
            clean_text(
                f"Effect {_number_text(item.get('effect'), signed=True)} "
                + (f"per {request.get('unit_column') or 'unit'} per {change.get('grain') or 'period'}"
                   if item.get("design") == "comparison_units"
                   else f"per {change.get('grain') or 'period'} ({'total' if item.get('aggregation') == 'sum' else 'average'})")
                + f" (baseline {_number_text(item.get('baseline'))}); 95% interval "
                f"[{_number_text(interval[0] if len(interval) == 2 else None)}, {_number_text(interval[1] if len(interval) == 2 else None)}]"
                f" ({item.get('interval_kind')}); p {_format_p_value(item.get('p_value'))}, adjusted p "
                f"{_format_p_value(item.get('adjusted_p_value'))}."
            ),
            clean_text(
                f"{item.get('periods_before')} periods before and {item.get('periods_after')} after the change; "
                f"{len(_sequence(item.get('changed_units'))) or 'all'} changed unit(s), {item.get('control_units')} comparison unit(s)."
            ),
        ]
        if pretrend:
            details.append(clean_text(
                f"Parallel-trends check over {pretrend.get('leads')} periods before the change: gap "
                f"{_number_text(pretrend.get('effect'), signed=True)}, p {_format_p_value(pretrend.get('p_value'))}."
            ))
        results.append({
            "plain": explain_change_effect_result(item, request, change.get("grain")),
            "measure": clean_text(item.get("measure"), maximum=MAX_LABEL_LENGTH),
            "verdict": clean_text(item.get("verdict"), maximum=40),
            "significant": item.get("significant") is True,
            "details": details,
        })
    return {
        "shown": status in {"ok", "insufficient_data"},
        "plain": explain_change_effect(change),
        "summary": clean_text(change.get("summary")),
        "design": clean_text(change.get("design"), maximum=40),
        "results": results,
        "methodology_notes": _text_list(change.get("notes"), MAX_NOTES),
    }


def _driver_section(drivers: Mapping[str, Any]) -> dict[str, Any]:
    measures = []
    for measure in _sequence(drivers.get("measures")):
        measure = _mapping(measure)
        unit = measure.get("unit")
        unusual = _mapping(measure.get("unusual"))
        details = [
            f"{clean_text(measure.get('kind'), maximum=10).capitalize()} of {clean_text(measure.get('column'), maximum=MAX_LABEL_LENGTH)}: "
            f"{' to '.join(_text_list(measure.get('current_window'), 2))} vs {' to '.join(_text_list(measure.get('base_window'), 2))}"
            f"{' (per day)' if measure.get('per_day') else ''}; "
            f"{_number_text(measure.get('before'))} → {_number_text(measure.get('after'))}"
            f" ({_signed_rate(measure.get('relative_change'))}).",
            (
                f"Compared with {unusual.get('history_comparisons')} earlier comparisons: robust z "
                f"{_number_text(unusual.get('robust_z'))}, adjusted p {_format_p_value(unusual.get('adjusted_p_value'))}."
                if unusual else "Too little history to judge whether the change is unusual."
            ),
        ]
        for dimension in _sequence(measure.get("dimensions"))[:2]:
            dimension = _mapping(dimension)
            parts = [
                f"{clean_text(row.get('segment'), maximum=40)} {_number_text(row.get('contribution'), signed=True)}"
                for row in (_mapping(item) for item in _sequence(dimension.get("segments")))
            ]
            mix = (
                f"; mix {_number_text(dimension.get('mix_effect'), signed=True)}, rate {_number_text(dimension.get('rate_effect'), signed=True)}"
                if "mix_effect" in dimension else ""
            )
            details.append(f"By {clean_text(dimension.get('dimension'), maximum=60)}: {', '.join(parts)}{mix}.")
        measures.append(
            {
                "plain": explain_driver(measure),
                "column": clean_text(measure.get("column"), maximum=MAX_LABEL_LENGTH),
                "material": measure.get("material") is True,
                "details": details,
                "unit": clean_text(unit, maximum=20),
            }
        )
    measures.sort(key=lambda entry: not entry["material"])
    return {
        "shown": clean_text(drivers.get("status"), maximum=40) == "ok" and bool(measures),
        "plain": explain_drivers(drivers),
        "summary": clean_text(drivers.get("summary")),
        "measures": measures,
        "methodology_notes": _text_list(drivers.get("methodology_notes"), MAX_NOTES),
    }


def _number_text(value: Any, *, signed: bool = False) -> str:
    if not _finite(value):
        return "n/a"
    magnitude = abs(value)
    text = f"{value:,.0f}" if magnitude >= 1000 else f"{value:,.2f}" if magnitude >= 1 else f"{value:.4g}"
    return f"+{text}" if signed and value > 0 else text


def _segment_section(segments: Mapping[str, Any]) -> dict[str, Any]:
    tests = []
    for test in _sequence(segments.get("tests")):
        test = _mapping(test)
        interval = _sequence(test.get("gap_ci"))
        tests.append({
            "plain": explain_segment_gap(test),
            "significant": test.get("significant") is True,
            "title": clean_text(f"{test.get('measure')} by {test.get('segment_column')}", maximum=MAX_LABEL_LENGTH * 2),
            "method": clean_text(test.get("method"), maximum=MAX_LABEL_LENGTH),
            "detail": clean_text(
                f"{test.get('periods_compared')} {test.get('grain')}s compared side by side in "
                f"{test.get('batches')} batches; gap {_number_text(test.get('gap'))}, simultaneous 95% CI "
                f"[{_number_text(interval[0] if len(interval) == 2 else None)}, "
                f"{_number_text(interval[1] if len(interval) == 2 else None)}]; adjusted p "
                f"{_format_p_value(test.get('adjusted_p_value'))}."
            ),
        })
    # Reliable gaps first, in engine order (largest practical gaps lead).
    tests.sort(key=lambda entry: not entry["significant"])
    return {
        "shown": clean_text(segments.get("status"), maximum=40) == "ok" and bool(tests),
        "plain": explain_segments(segments),
        "summary": clean_text(segments.get("summary")),
        "tests": tests[:MAX_SEGMENT_TESTS],
        "methodology_notes": _text_list(segments.get("methodology_notes"), MAX_NOTES),
    }


def _statistics_section(
    validation: Mapping[str, Any],
    *,
    temporal_ran: bool = False,
    segments_ran: bool = False,
) -> dict[str, Any]:
    tests = []
    for test in _sequence(validation.get("tests")):
        test = _mapping(test)
        effect = _mapping(test.get("effect_size"))
        interval = _mapping(test.get("confidence_interval"))
        effect_value = effect.get("value")
        lower, upper = interval.get("lower"), interval.get("upper")
        tests.append(
            {
                "plain": explain_test(test),
                "title": clean_text(test.get("title"), maximum=MAX_LABEL_LENGTH * 2),
                "method": clean_text(test.get("method"), maximum=MAX_LABEL_LENGTH),
                "sample_size": _int_or_none(test.get("sample_size")),
                "adjusted_p_value": _format_p_value(test.get("adjusted_p_value")),
                "significant": test.get("significant") is True,
                "effect": (
                    f"{clean_text(effect.get('name'), maximum=40)} = {effect_value:.3f}"
                    f" ({clean_text(effect.get('magnitude'), maximum=20)})"
                    if _finite(effect_value)
                    else "n/a"
                ),
                "interval": (
                    f"[{lower:.3f}, {upper:.3f}]"
                    if _finite(lower) and _finite(upper)
                    else "n/a"
                ),
                "interpretation": clean_text(test.get("interpretation")),
            }
        )
    status = clean_text(validation.get("status"), maximum=40) or "unavailable"
    return {
        "plain": explain_statistics(validation, temporal_checked=temporal_ran, segments_checked=segments_ran),
        "status": status,
        "withheld": status != "ok",
        "summary": clean_text(validation.get("summary")),
        "correction": clean_text(validation.get("correction"), maximum=MAX_LABEL_LENGTH),
        "alpha": validation.get("alpha") if _finite(validation.get("alpha")) else None,
        "candidate_test_count": _int_or_none(validation.get("candidate_test_count")) or 0,
        "significant_test_count": _int_or_none(validation.get("significant_test_count")),
        "tests": tests[:MAX_TESTS],
        "methodology_notes": _text_list(validation.get("methodology_notes"), MAX_NOTES),
    }


def _domain_lines(domain: Mapping[str, Any]) -> dict[str, Any] | None:
    if not domain.get("pack"):
        return None
    metrics = []
    for item in _sequence(domain.get("metrics")):
        item = _mapping(item)
        side = {"up": " (higher is better)", "down": " (lower is better)"}.get(str(item.get("direction")), "")
        metrics.append(f"{item.get('column')}: {item.get('title')}{side}")
    return {"title": clean_text(domain.get("title"), maximum=80), "metrics": clean_text(" · ".join(metrics)),
            "questions": [clean_text(_mapping(item).get("text"), maximum=200) for item in _sequence(domain.get("suggestions"))]}


def _levels_section(dashboard: Mapping[str, Any]) -> dict[str, Any]:
    """The two-level answer: stored with the analysis, or rebuilt from its findings for older analyses."""
    language = _language()
    levels = _mapping(report_in(dashboard, language))
    if not levels and dashboard.get("findings"):
        levels = safe_build_two_level_report(_mapping(dashboard.get("findings")), _mapping(dashboard.get("task_route")),
                                             _mapping(dashboard.get("domain")), _mapping(dashboard.get("analysis_context")),
                                             language, gate=_mapping(dashboard.get("question_check")))
    appendix = []
    for item in _sequence(levels.get("appendix")):
        if not isinstance(item, Mapping):
            continue
        expert = _mapping(item.get("expert"))
        checks = [_mapping(check) for check in _sequence(expert.get("checks"))]
        lines = [f"Effect: {expert.get('effect')}" if expert.get("effect") else "",
                 f"Compared with: {expert.get('baseline')}" if expert.get("baseline") else "",
                 *(f"Check {check.get('status')}: {check.get('name')}"
                   + (f" ({check.get('detail')})" if check.get("detail") else "") for check in checks),
                 *(f"Limitation: {text}" for text in _sequence(expert.get("limitations"))),
                 f"Method reference: {expert.get('reference')}" if expert.get("reference") else "",
                 f"Source: {expert.get('source')}" if expert.get("source") else ""]
        appendix.append({**item, "lines": [clean_text(line) for line in lines if line]})
    return {
        "shown": bool(appendix),
        "headline": clean_text(levels.get("headline"), maximum=300),
        "question_task_title": clean_text(levels.get("question_task_title"), maximum=80),
        "caution": clean_text(levels.get("caution"), maximum=300),
        "cards": [{**item, "label": label} for key, label in (
            ("data_checks", _("Data check")),
            ("answer", _("Answer") + " · " + clean_text(levels.get("question_task_title"), maximum=80)),
            ("highlights", _("Also stands out")), ("not_checked", _("Not checked")),
        ) for item in _sequence(levels.get(key)) if isinstance(item, Mapping)],
        "data": levels.get("data") if isinstance(levels.get("data"), Mapping) else None,
        "also_checked": clean_text(_mapping(levels.get("also_checked")).get("text")),
        "domain": _domain_lines(_mapping(levels.get("domain"))),
        "appendix": appendix,
    }


def _plain_headline(brief: Mapping[str, Any]) -> str:
    count = min(len(_sequence(brief.get("priorities"))), MAX_PRIORITIES)
    if count == 0:
        return "Nothing in this data needs urgent attention."
    if count == 1:
        return "One thing in this data deserves your attention."
    return f"{('Two', 'Three')[count - 2]} things in this data deserve your attention."


def build_audit_report_context(
    session_data: Mapping[str, Any],
    *,
    prepared_for: str = "",
    prepared_by: str = "",
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Return the deterministic view model for the Data Audit report."""
    if not isinstance(session_data, Mapping):
        raise ValueError("The analysis result is invalid.")
    dashboard = session_data.get("dashboard_data")
    if not isinstance(dashboard, Mapping):
        raise ValueError("The analysis result has no evidence to report.")

    readiness = _mapping(dashboard.get("readiness"))
    brief = _mapping(dashboard.get("decision_brief"))
    manifest = _mapping(session_data.get("audit_manifest"))
    dataset_manifest = _mapping(manifest.get("dataset"))
    rows, columns = _dataset_shape(dashboard, readiness)
    moment = (generated_at or datetime.now(timezone.utc)).astimezone(timezone.utc)

    return {
        "contract": REPORT_CONTRACT,
        "title": "Data Audit Report",
        "prepared_for": clean_text(prepared_for, maximum=MAX_LABEL_LENGTH),
        "prepared_by": clean_text(prepared_by, maximum=MAX_LABEL_LENGTH),
        # Month names are spelled explicitly: strftime("%B") follows the
        # server locale and would make the same report differ by host.
        "generated_on": f"{moment.day} {_MONTH_NAMES[moment.month - 1]} {moment.year}",
        "generated_at": moment.strftime("%Y-%m-%d %H:%M UTC"),
        "dataset": {
            "name": clean_text(session_data.get("filename"), maximum=255) or "Uploaded dataset",
            "rows": rows,
            "columns": columns,
            "question": clean_text(session_data.get("prompt"), maximum=600),
        },
        "summary": {
            "plain_headline": _plain_headline(brief),
            "headline": clean_text(brief.get("headline"), maximum=300),
            "text": clean_text(brief.get("summary")),
            "guardrail": clean_text(brief.get("guardrail")),
        },
        "levels": _levels_section(dashboard),
        "priorities": _priorities_section(brief, dashboard),
        "readiness": _readiness_section(readiness),
        "findings": _findings_section(dashboard.get("insights")),
        "ab_test": _ab_test_section(_mapping(dashboard.get("ab_test"))),
        "change_effect": _change_effect_section(_mapping(dashboard.get("change_effect"))),
        "panel_forecast": _panel_forecast_section(_mapping(dashboard.get("panel_forecast"))),
        "series_forecast": _series_forecast_section(_mapping(dashboard.get("series_forecast"))),
        "prediction": _prediction_section(_mapping(dashboard.get("prediction"))),
        "temporal": _temporal_section(_mapping(dashboard.get("temporal_analysis"))),
        "drivers": _driver_section(_mapping(dashboard.get("driver_analysis"))),
        "statistics": _statistics_section(
            _mapping(dashboard.get("statistical_validation")),
            temporal_ran=temporal_checked(dashboard),
            segments_ran=segments_checked(dashboard),
        ),
        "segments": _segment_section(_mapping(dashboard.get("segment_analysis"))),
        "audit": {
            "analysis_contract": clean_text(manifest.get("analysis_contract"), maximum=80),
            "engine_version": clean_text(manifest.get("engine_version"), maximum=128),
            "content_sha256": clean_text(dataset_manifest.get("content_sha256"), maximum=64),
            "analyzed_rows": _int_or_none(dataset_manifest.get("analyzed_rows")),
            "truncated": dataset_manifest.get("truncated") is True,
        },
    }
