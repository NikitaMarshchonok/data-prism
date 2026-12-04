"""Build a concise action-oriented brief from already calculated evidence."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping
from src.analysis_context import finding_columns, is_relevant
from src.structural_dependencies import additive_pair_dependency


DECISION_BRIEF_CONTRACT = "decision-brief-v1"
MAX_TEMPORAL_PRIORITIES = 2
_MAGNITUDE_RANK = {"large": 0, "medium": 1, "small": 2, "negligible": 3}
TEMPORAL_CATEGORIES = frozenset({"last-period-alert", "change-driver", "validated-trend", "level-shift"})


def build_decision_brief(
    dashboard_data: Mapping[str, Any],
    readiness: Mapping[str, Any],
    *,
    max_priorities: int = 3,
) -> Dict[str, Any]:
    """Rank calculated findings without creating unsupported claims."""
    if max_priorities < 1:
        raise ValueError("max_priorities must be at least 1")

    priorities: List[Dict[str, Any]] = []
    statistics = dashboard_data.get("statistical_validation") or {}
    context = dashboard_data.get("analysis_context") or {}
    focused = bool(context.get("focus_columns"))
    inference_withheld = statistics.get("inference_status") == "withheld"
    if inference_withheld:
        few_entities = statistics.get("reason") == "too_few_entities"
        short_series = bool(statistics.get("series_too_short"))
        coarse_series = short_series and statistics.get("series_shortfall") == "coarse"
        priorities.append({
            "category": "assumption-review",
            "title": (
                "Collect data on more entities before statistical inference"
                if few_entities
                else "Add finer time points or more units before testing links between columns"
                if coarse_series
                else "Collect a longer history before testing links between columns"
                if short_series
                else "Review the temporal sampling design before statistical inference"
            ),
            "finding": str(statistics.get("summary") or "Statistical inference was withheld."),
            "evidence": [str(note) for note in statistics.get("methodology_notes") or []],
            "risk": "Ordinary p-values and confidence intervals may be misleading when observations are dependent.",
            "action": (
                "Add more independent entities, or pre-specify a within-entity comparison, before testing patterns."
                if few_entities
                else "Add monthly or weekly values, or at least 8 independent units (countries, stores) observed over the same years; links are then tested within periods or across units."
                if coarse_series
                else "Extend the series to at least 8 weeks, months, quarters or years with four or more time points each; links are then tested within those windows."
                if short_series
                else "Establish the sampling unit and temporal dependence, then choose and validate an appropriate inferential method."
            ),
            "confidence": "exploratory",
            "source": "statistical_validation",
        })
    temporal = dashboard_data.get("temporal_analysis") or {}
    # Unlike IID tests on dated rows, the time-series checks are built for
    # serial dependence, so they rank ahead of the sampling-design caveat.
    # An unusual latest period is the most time-sensitive, then an unusual
    # recent change with its main driver, the trend, and an abrupt shift.
    # At most two keep room for other evidence types.
    temporal_priorities = [
        priority
        for priority in (
            _last_period_priority(temporal, context),
            _change_driver_priority(dashboard_data.get("driver_analysis") or {}, context),
            _validated_trend_priority(temporal, context),
            _level_shift_priority(temporal, context),
        )
        if priority is not None
    ][:MAX_TEMPORAL_PRIORITIES]
    priorities[0:0] = temporal_priorities
    segment_priority = _segment_gap_priority(dashboard_data.get("segment_analysis") or {}, context)
    if segment_priority is not None:
        # Time-aware evidence goes before the caveat that ordinary tests were
        # withheld; the caveat stays, since the other tests still are.
        priorities.insert(len(temporal_priorities), segment_priority)
    significant = [
        test
        for test in statistics.get("tests") or []
        if not inference_withheld and isinstance(test, Mapping)
        and test.get("significant") and is_relevant(test, context)
        and not test.get("structural_dependency")
        and not additive_pair_dependency(test.get("columns") or [], dashboard_data.get("structural_dependencies") or [])
    ]
    # A negligible effect can be "significant" in a large file; it is not a
    # business priority. Larger practical effects lead.
    significant = [
        test for test in significant
        if (test.get("effect_size") or {}).get("magnitude") != "negligible"
    ]
    significant.sort(key=lambda test: (
        _MAGNITUDE_RANK.get((test.get("effect_size") or {}).get("magnitude"), len(_MAGNITUDE_RANK)),
        _sortable_number(test.get("adjusted_p_value")),
    ))
    selected_signal_columns = finding_columns(significant[0]) if significant else set()
    if significant:
        test = significant[0]
        effect = test.get("effect_size") or {}
        interval = test.get("confidence_interval") or {}
        priorities.append(
            {
                "category": "validated-signal",
                "title": str(test.get("title") or "Validated statistical signal"),
                "finding": str(test.get("interpretation") or ""),
                "evidence": [
                    f"FDR-adjusted p-value: {_probability(test.get('adjusted_p_value'))}",
                    f"{effect.get('name', 'Effect size')}: {_number(effect.get('value'))}",
                    (
                        f"95% CI: [{_number(interval.get('lower'))}, "
                        f"{_number(interval.get('upper'))}] · n={int(test.get('sample_size') or 0)}"
                    ),
                ],
                "risk": _first(test.get("limitations"), "Association does not establish causality."),
                "action": "Validate the business mechanism and reproduce the signal on a future period before acting.",
                "confidence": _sample_support(int(test.get("sample_size") or 0)),
                "source": "statistical_validation",
            }
        )

    patterns = dashboard_data.get("pattern_analysis") or {}
    anomaly = patterns.get("anomaly_detection") or {}
    if anomaly.get("status") == "ok" and int(anomaly.get("flagged_count") or 0) > 0:
        top = (anomaly.get("top_anomalies") or [{}])[0]
        reasons = top.get("reasons") or []
        leading_reason = reasons[0] if reasons else {}
        priorities.append(
            {
                "category": "anomaly-review",
                "title": (
                    "Review dataset-wide unusual observations (not task-specific)"
                    if focused else "Review the highest-ranked unusual observations"
                ),
                "finding": str(anomaly.get("summary") or "Anomaly candidates were detected."),
                "evidence": [
                    f"Flagged rows: {int(anomaly.get('flagged_count') or 0)} of {int(anomaly.get('evaluated_rows') or 0)}",
                    (
                        "Candidate policy: fixed review budget"
                        if anomaly.get("candidate_policy") == "fixed_review_budget"
                        else "Candidate policy: unspecified"
                    ),
                    f"Top candidate row: {top.get('row_index', 'unavailable')}",
                    (
                        f"Leading deviation: {leading_reason.get('feature', 'unavailable')} "
                        f"({_number(leading_reason.get('robust_deviation'))} robust deviations)"
                    ),
                ],
                "risk": "Anomaly scores identify review candidates, not errors, fraud, or causal events.",
                "action": "Verify the top rows against source systems and operational event logs.",
                "confidence": "exploratory",
                "source": "pattern_analysis",
            }
        )

    warning_checks = [
        check
        for check in readiness.get("checks") or []
        if isinstance(check, Mapping) and check.get("status") in {"warning", "blocked"}
    ]
    warning_checks.sort(
        key=lambda check: (
            0 if check.get("status") == "blocked" else 1,
            -int(check.get("penalty") or 0),
        )
    )
    if warning_checks:
        check = warning_checks[0]
        priorities.append(
            {
                "category": "data-readiness",
                "title": str(check.get("title") or "Resolve a data readiness issue"),
                "finding": str(check.get("description") or ""),
                "evidence": [str(item) for item in (check.get("evidence") or [])[:3]],
                "risk": "Data limitations can change aggregates, statistical power, or model coverage.",
                "action": str(check.get("recommendation") or "Review the source data."),
                "confidence": "high",
                "source": "dataset_readiness",
            }
        )

    existing_categories = {priority["category"] for priority in priorities}
    for insight in dashboard_data.get("insights") or []:
        if not isinstance(insight, Mapping) or insight.get("insight_id") in {
            "dataset-overview",
            "data-quality",
        }:
            continue
        if insight.get("category") != "limitation" and not is_relevant(insight, context):
            continue
        if (insight.get("category") == "relationship" and selected_signal_columns
                and finding_columns(insight) == selected_signal_columns):
            continue
        category = f"evidence-{insight.get('category', 'finding')}"
        if category in existing_categories:
            continue
        priorities.append(
            {
                "category": category,
                "title": str(insight.get("title") or "Evidence-backed finding"),
                "finding": str(insight.get("statement") or ""),
                "evidence": [str(item) for item in (insight.get("evidence") or [])[:3]],
                "risk": (
                    "An observed arithmetic equality does not establish business definitions, future validity, or predictor availability."
                    if insight.get("category") == "structural-dependency"
                    else "The finding is observational and may be affected by confounding or selection bias."
                ),
                "action": str(insight.get("recommendation") or "Validate the finding."),
                "confidence": (
                    "exploratory"
                    if inference_withheld and insight.get("category") in {"relationship", "trend", "statistical-validation"}
                    else str(insight.get("confidence") or "unknown")
                ),
                "source": "evidence_engine",
            }
        )
        existing_categories.add(category)

    change_priority = _change_effect_priority(dashboard_data.get("change_effect") or {})
    if change_priority is not None:
        # The person asked whether a change worked: that answer comes first,
        # whatever it is (an effect, no effect, or why it cannot be told).
        priorities.insert(0, change_priority)
    experiment_priority = _ab_test_priority(dashboard_data.get("ab_test") or {})
    if experiment_priority is not None:
        # The table is an experiment: which variant won (or why no one can
        # tell) is the answer the person came for.
        priorities.insert(0, experiment_priority)

    if focused:
        # Global safety warnings remain visible. Task findings precede the
        # dataset-wide anomaly ranking, which has no task-specific fit.
        # Time-series findings have already passed the task-relevance filter.
        priorities.sort(key=lambda item: (
            -2 if item["category"] in {"change-effect", "ab-test"}
            else -1 if item["category"] in TEMPORAL_CATEGORIES or item["category"] == "segment-gap"
            else 0 if item["category"] in {"assumption-review", "data-readiness", "evidence-limitation", "evidence-structural-dependency"}
            else 2 if item["category"] == "anomaly-review" else 1
        ))
    priorities = priorities[:max_priorities]
    for index, priority in enumerate(priorities, start=1):
        priority["priority"] = index

    if readiness.get("status") == "blocked":
        status = "blocked"
        headline = "Resolve data readiness issues before making a decision"
    elif priorities:
        status = "review_required"
        headline = f"{len(priorities)} evidence-backed priorities require review"
    else:
        status = "insufficient_evidence"
        headline = "No decision-ready signal was detected"

    return {
        "contract": DECISION_BRIEF_CONTRACT,
        "status": status,
        "headline": headline,
        "summary": (
            f"Dataset readiness is {str(readiness.get('status_label', 'unknown')).lower()}. "
            f"The brief ranks {len(priorities)} calculated item(s); it does not establish causality."
        ),
        "priority_count": len(priorities),
        "priorities": priorities,
        "guardrail": (
            "Confirm business definitions, source-system accuracy, and decision costs with a domain owner."
        ),
    }


def _change_effect_priority(change: Mapping[str, Any]) -> Dict[str, Any] | None:
    """The answer to "did the change work?" for the first evaluated measure."""
    if change.get("status") != "ok" or not change.get("results"):
        return None
    item = change["results"][0]
    request = change.get("request") or {}
    measure = str(item.get("measure"))
    verdict = str(item.get("verdict"))
    grain = change.get("grain") or "period"
    shown = {"year": 4, "month": 7}.get(grain, 10)
    date, last = (str(value)[:shown] if value else None for value in (request.get("date"), request.get("last_date")))
    when = f" of {date}" if date and last in (None, date) else (f" from {date} to {last}" if date else "")
    who = ""
    changed = item.get("changed_units") or []
    if changed:
        who = f" in {', '.join(changed[:3])}" + (f" and {len(changed) - 3} more" if len(changed) > 3 else "")
    relative = item.get("relative_effect")
    share = f" ({float(relative):+.1%})" if isinstance(relative, (int, float)) else ""
    effect = float(item.get("effect") or 0.0)
    per = (
        f"per {request.get('unit_column') or 'unit'} per {grain}" if item.get("design") == "comparison_units"
        else f"per {grain} ({'total' if item.get('aggregation') == 'sum' else 'average'})"
    )
    titles = {
        "increase": f"The change{when} raised {measure}{who} by {_number(abs(effect))}{share} {per}",
        "decrease": f"The change{when} lowered {measure}{who} by {_number(abs(effect))}{share} {per}",
        "no_detectable_effect": f"No detectable effect of the change{when} on {measure}",
        "pretrend_violation": f"Cannot tell whether the change{when} worked: {measure} was already drifting before it",
        "too_few_units": f"Too few comparison units to tell whether the change{when} worked",
        "too_short": f"Too little history to tell whether the change{when} worked",
    }
    interval = item.get("interval") or [None, None]
    evidence = [
        f"Estimated effect: {_number(effect)}{share} {per}",
        f"Interval: [{_number(interval[0])}, {_number(interval[1])}] ({item.get('interval_kind')})",
        f"p-value: {_probability(item.get('adjusted_p_value', item.get('p_value')))}; method: {item.get('method')}",
    ]
    pretrend = item.get("pretrend")
    if isinstance(pretrend, Mapping):
        evidence.append(
            f"Parallel-trends check ({pretrend.get('leads')} periods before the change): gap {_number(pretrend.get('effect'))}, "
            f"p={_probability(pretrend.get('p_value'))}"
        )
    if item.get("design") == "comparison_units":
        risk = (
            f"Compared with {item.get('control_units')} unit(s) without the change; if the changed units were picked because "
            "they were unusual, or something else changed only for them, the estimate is biased."
        )
    else:
        risk = "No unit kept the old way: anything else that happened on the same date is mixed into this estimate."
    actions = {
        "increase": "Keep the change and consider extending it; confirm on the next periods that the effect holds.",
        "decrease": "Review the change: it is associated with a reliable drop; consider rolling it back or testing a variant.",
        "no_detectable_effect": (
            f"Do not count on this change: with this data, effects smaller than about ±{_number(item.get('detectable_effect'))} "
            "cannot be told from chance. To detect smaller ones, run it longer or on more units, ideally picked at random."
        ),
        "pretrend_violation": "Choose comparison units that moved like the changed ones before the change, or run a randomized test.",
        "too_few_units": "Add more comparison units (stores, regions) or more changed units; with this few, no result can be significant.",
        "too_short": "Collect more periods before and after the change.",
    }
    return {
        "category": "change-effect",
        "title": titles.get(verdict, f"Effect of the change on {measure}"),
        "finding": str(change.get("summary") or ""),
        "evidence": evidence,
        "risk": risk,
        "action": actions.get(verdict, "Review the estimate with a domain owner."),
        "confidence": "high" if verdict in {"increase", "decrease"} and item.get("design") == "comparison_units" else "medium" if verdict in {"increase", "decrease"} else "exploratory",
        "source": "change_effect",
        "columns": [measure],
    }


def _ab_value(value: Any, kind: str) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "unavailable"
    return f"{number:.2%}" if kind == "rate" else f"{number:,.4g}"


def _segment_text(value: Any, scale: Any) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{float(value):+.1%}" if scale == "relative" else f"{float(value):+.3g}"


def _ab_test_priority(experiment: Mapping[str, Any]) -> Dict[str, Any] | None:
    """Which variant won the experiment, or why the test cannot name one."""
    if experiment.get("status") != "ok" or not experiment.get("results"):
        return None
    design = experiment.get("design") or {}
    recommendation = experiment.get("recommendation") or {}
    decision = str(recommendation.get("decision"))
    primary = [item for item in experiment["results"] if item.get("primary")]
    metric = str(experiment.get("primary_metric") or primary[0]["metric"])
    control = str(design.get("control"))
    winner = recommendation.get("variant")
    shown = next((item for item in primary if item.get("variant") == winner), primary[0])
    relative = shown.get("relative")
    lift = f" ({float(relative):+.1%})" if isinstance(relative, (int, float)) else ""
    harmed = ", ".join(recommendation.get("harmed_metrics") or [])
    titles = {
        "ship": f"Variant {winner} beats {control} on {metric}{lift}",
        "trade_off": f"Variant {winner} wins on {metric}{lift} but is worse on {harmed}",
        "keep_control": f"Keep {control}: no variant improves {metric}" + (f" and {harmed} got worse" if harmed else ""),
        "no_winner": f"No variant reliably beats {control} on {metric}",
        "too_small": f"The experiment is too small to compare variants on {metric}",
        "keep_running": (
            f"Variant {winner} looks {'better' if recommendation.get('direction_good') else 'worse'} on {metric}{lift}, "
            "but it is too early to call"
        ),
        "fix_the_split": "The experiment's split is broken: do not read a winner from it",
    }
    srm = experiment.get("srm") or {}
    counts = experiment.get("counts") or {}
    evidence = [
        "Users per variant: " + ", ".join(f"{name} {int(value):,}" for name, value in counts.items())
        + f" (split check p={_probability(srm.get('p_value'))})",
    ]
    monitoring = experiment.get("monitoring") or {}
    if monitoring.get("mode") == "sequential":
        sequential = shown.get("sequential") or {}
        evidence.append(
            f"Checked as if every day was looked at ({monitoring.get('looks')} checks): always-valid p="
            f"{_probability(sequential.get('adjusted_p_value'))}"
        )
    for item in primary[:3]:
        interval = item.get("relative_interval") or [None, None]
        evidence.append(
            f"{metric}: {control} {_ab_value(item.get('control_value'), item.get('kind'))} vs {item.get('variant')} "
            f"{_ab_value(item.get('variant_value'), item.get('kind'))}; relative lift 95% CI "
            f"[{_ab_value(interval[0], 'rate')}, {_ab_value(interval[1], 'rate')}]; adjusted p={_probability(item.get('adjusted_p_value'))}"
        )
    segments = experiment.get("segments") or {}
    for split in (segments.get("differs") or [])[:2]:
        rows = ", ".join(
            f"{row.get('segment')} {_segment_text(row.get('effect'), split.get('scale'))}" for row in (split.get("levels") or [])[:4]
        )
        evidence.append(
            f"Effect of {split.get('variant')} differs by {split.get('column')} (one test per split, adjusted "
            f"p={_probability(split.get('adjusted_p_value'))}): {rows}"
        )
    detectable = shown.get("detectable_relative")
    actions = {
        "ship": f"Roll out {winner}, and keep watching {metric} for a few weeks to confirm the lift holds.",
        "trade_off": f"Decide whether the gain in {metric} is worth the loss in {harmed} before rolling out {winner}.",
        "keep_control": f"Keep {control}; look into why the variant hurt before testing a new version.",
        "no_winner": (
            "Do not roll out on this evidence. "
            + (f"The test could only detect changes of about ±{float(detectable):.1%}; " if isinstance(detectable, (int, float)) else "")
            + "a smaller real effect needs more users or a longer run."
        ),
        "too_small": "Run the test longer or on more users before deciding.",
        "keep_running": (
            "Keep the test running and do not roll out yet"
            + (f": about {recommendation['extra_days_needed']} more days would settle it if the difference is as large as it "
               "looks now (early differences usually shrink)."
               if recommendation.get("extra_days_needed") else ".")
            + " The difference passes a one-time test, but results checked every day need stronger evidence."
        ),
        "fix_the_split": "Find where users were lost or moved (assignment, tracking, bots, redirects) and rerun the test.",
    }
    action = actions.get(decision, "Review the experiment with its owner.")
    for warning in (recommendation.get("segment_warnings") or [])[:2]:
        action += (f" {warning.get('column')} = {warning.get('segment')} is reliably worse "
                   f"({_segment_text(warning.get('effect'), warning.get('scale'))}): "
                   + ("check it before a full rollout." if decision in {"ship", "trade_off"} else "fix it before testing again."))
    for hint in (recommendation.get("segment_hypotheses") or [])[:1]:
        action += (f" {hint.get('column')} = {hint.get('segment')} did better "
                   f"({_segment_text(hint.get('effect'), hint.get('scale'))}); test that segment on its own before acting on it.")
    risk = (
        "A broken split means the groups differ for reasons other than the variant."
        if decision == "fix_the_split" else
        "The result holds for the users and the period tested; novelty effects and seasons can change it later."
    )
    return {
        "category": "ab-test",
        "title": titles.get(decision, f"Experiment result on {metric}"),
        "finding": str(experiment.get("summary") or ""),
        "evidence": evidence,
        "risk": risk,
        "action": action,
        "confidence": "high" if decision in {"ship", "trade_off", "keep_control"} else "medium" if decision == "no_winner" else "exploratory",
        "source": "ab_test",
        "columns": [str(primary[0].get("column") or metric)],
    }


def _segment_gap_priority(segments: Mapping[str, Any], context: Mapping[str, Any]) -> Dict[str, Any] | None:
    """The largest reliable, non-negligible difference between segments over time."""
    if segments.get("status") != "ok":
        return None
    candidates = [
        test
        for test in segments.get("tests") or []
        if isinstance(test, Mapping)
        and test.get("significant") is True
        and test.get("magnitude") != "negligible"
        and is_relevant({"columns": [test.get("measure"), test.get("segment_column")]}, context)
    ]
    if not candidates:
        return None
    test = min(candidates, key=lambda item: (
        _MAGNITUDE_RANK.get(item.get("magnitude"), len(_MAGNITUDE_RANK)),
        _sortable_number(item.get("adjusted_p_value")),
    ))
    grain = str(test.get("grain") or "period")
    periods = int(test.get("periods_compared") or 0)
    consistency = test.get("consistency")
    share = f"; higher in {float(consistency):.0%} of them" if isinstance(consistency, (int, float)) else ""
    measure, segment = str(test.get("measure")), str(test.get("segment_column"))
    interval = test.get("gap_ci") or [None, None]
    return {
        "category": "segment-gap",
        "title": f"Segment gap over time: {measure} by {segment}",
        "finding": (
            f"Across {periods} {grain}s compared side by side, {test.get('highest_segment')} averaged "
            f"{_number(test.get('highest_average'))} and {test.get('lowest_segment')} {_number(test.get('lowest_average'))}"
            f"{share}."
        ),
        "evidence": [
            f"FDR-adjusted p-value: {_probability(test.get('adjusted_p_value'))}",
            f"Gap 95% CI (simultaneous): [{_number(interval[0])}, {_number(interval[1])}]",
            f"Method: {test.get('method')}; {int(test.get('batches') or 0)} batches",
        ],
        "risk": "Segments can differ in customers, prices or mix; the gap shows where results differ, not why.",
        "action": "Look for what sets the leading segment apart and check whether it can be applied to the others.",
        "confidence": "high" if periods >= 52 else "medium",
        "source": "segment_analysis",
        "columns": [measure, segment],
    }


def _relevant_series(temporal: Mapping[str, Any], context: Mapping[str, Any], key: str) -> List[Mapping[str, Any]]:
    if temporal.get("status") != "ok":
        return []
    return [
        item
        for item in temporal.get("series") or []
        if isinstance(item, Mapping)
        and isinstance(item.get(key), Mapping)
        and item[key].get("significant") is True
        and is_relevant({"columns": [item.get("column")]}, context)
    ]


def _last_period_priority(temporal: Mapping[str, Any], context: Mapping[str, Any]) -> Dict[str, Any] | None:
    candidates = _relevant_series(temporal, context, "latest_period")
    if not candidates:
        return None
    item = min(candidates, key=lambda entry: _sortable_number(entry["latest_period"].get("adjusted_p_value")))
    check = item["latest_period"]
    grain = str(item.get("grain") or "period")
    deviation = check.get("relative_deviation")
    size = f" ({float(deviation):+.1%} versus the recent baseline)" if isinstance(deviation, (int, float)) else ""
    return {
        "category": "last-period-alert",
        "title": f"The latest {grain} of {item.get('column')} is unusual",
        "finding": (
            f"{item.get('column')} for the {grain} starting {check.get('period')} was {_number(check.get('observed'))} "
            f"against an expected {_number(check.get('expected'))}{size}."
        ),
        "evidence": [
            f"FDR-adjusted p-value: {_probability(check.get('adjusted_p_value'))}",
            f"Robust z-score: {_number(check.get('robust_z'))}",
            f"Baseline history: {int(check.get('history_periods') or 0)} periods",
        ],
        "columns": [str(item.get("column"))],
        "risk": "The latest period may be incomplete or affected by a data delay.",
        "action": "Confirm the latest figures in the source system before acting, then identify the cause.",
        "confidence": "medium",
        "source": "temporal_analysis",
    }


def _change_driver_priority(drivers: Mapping[str, Any], context: Mapping[str, Any]) -> Dict[str, Any] | None:
    """The recent change that is larger than usual, with the segment it came from."""
    if drivers.get("status") != "ok":
        return None
    candidates = [
        measure
        for measure in drivers.get("measures") or []
        if isinstance(measure, Mapping)
        and isinstance(measure.get("unusual"), Mapping)
        and measure["unusual"].get("significant") is True
        and is_relevant({"columns": [measure.get("column")]}, context)
    ]
    if not candidates:
        return None
    measure = min(candidates, key=lambda entry: _sortable_number(entry["unusual"].get("adjusted_p_value")))
    relative = measure.get("relative_change")
    size = f"{float(relative):+.1%}" if isinstance(relative, (int, float)) else _number(measure.get("change"))
    top = (measure.get("dimensions") or [None])[0] or {}
    driver = top.get("mix_driver") if top.get("mix_story") else top.get("driver")
    source = (
        f"; mix shift in {top.get('dimension')} ({driver.get('segment')})" if top.get("mix_story") and driver
        else f"; main driver {top.get('dimension')} = {driver.get('segment')}" if driver
        else "; spread across segments" if top else ""
    )
    return {
        "category": "change-driver",
        "title": f"{measure.get('column')} changed more than usual recently",
        "finding": f"{measure.get('column')}: {size} ({measure.get('window')}){source}.",
        "evidence": [
            f"FDR-adjusted p-value: {_probability(measure['unusual'].get('adjusted_p_value'))}",
            f"Comparable past comparisons: {int(measure['unusual'].get('history_comparisons') or 0)}",
            f"Windows: {' to '.join(measure.get('current_window') or [])} vs {' to '.join(measure.get('base_window') or [])}",
        ],
        "columns": [str(measure.get("column"))],
        "risk": "A decomposition shows where a change happened, not what caused it.",
        "action": "Investigate the named segment first, then confirm the cause with the people who run it.",
        "confidence": "medium",
        "source": "driver_analysis",
    }


def _level_shift_priority(temporal: Mapping[str, Any], context: Mapping[str, Any]) -> Dict[str, Any] | None:
    candidates = _relevant_series(temporal, context, "level_shift")
    if not candidates:
        return None
    item = max(candidates, key=lambda entry: abs(float(entry["level_shift"].get("relative_shift") or 0.0)))
    shift = item["level_shift"]
    relative = shift.get("relative_shift")
    size = f" by {float(relative):+.1%}" if isinstance(relative, (int, float)) else ""
    return {
        "category": "level-shift",
        "title": f"{item.get('column')} shifted abruptly around {shift.get('change_period')}",
        "finding": (
            f"Allowing for the trend, {item.get('column')} changed level{size} at the {item.get('grain')} starting "
            f"{shift.get('change_period')} (median {_number(shift.get('median_before'))} before, "
            f"{_number(shift.get('median_after'))} after)."
        ),
        "evidence": [
            f"FDR-adjusted p-value: {_probability(shift.get('adjusted_p_value'))}",
            f"Periods before / after: {int(shift.get('periods_before') or 0)} / {int(shift.get('periods_after') or 0)}",
        ],
        "columns": [str(item.get("column"))],
        "risk": "The shift may reflect a change in data collection rather than in the business.",
        "action": "Identify what changed around this date (pricing, clients, tracking) before comparing periods across it.",
        "confidence": "medium",
        "source": "temporal_analysis",
    }


def _validated_trend_priority(temporal: Mapping[str, Any], context: Mapping[str, Any]) -> Dict[str, Any] | None:
    """Return the largest reliable trend among relevant measures, if any."""
    if temporal.get("status") != "ok":
        return None
    candidates = []
    for item in temporal.get("series") or []:
        if not isinstance(item, Mapping):
            continue
        trend = item.get("trend") or {}
        if trend.get("significant") is not True or not is_relevant({"columns": [item.get("column")]}, context):
            continue
        change = (item.get("change_over_period") or {}).get("relative_change")
        magnitude = abs(float(change)) if isinstance(change, (int, float)) else 0.0
        candidates.append((-magnitude, _sortable_number(trend.get("adjusted_p_value")), item))
    if not candidates:
        return None
    candidates.sort(key=lambda entry: entry[:2])
    item = candidates[0][2]
    trend = item["trend"]
    change = item.get("change_over_period") or {}
    direction = "increasing" if trend.get("direction") == "increasing" else "decreasing"
    relative = change.get("relative_change")
    interval = change.get("relative_change_ci") or [None, None]
    grain = str(item.get("grain") or "period")
    periods = int(item.get("period_count") or 0)
    magnitude = (
        f" by {float(relative):+.1%} (95% CI {float(interval[0]):+.1%} to {float(interval[1]):+.1%})"
        if isinstance(relative, (int, float)) and None not in interval
        else ""
    )
    return {
        "category": "validated-trend",
        "title": f"{item.get('column')} shows a reliable {direction} trend",
        "finding": (
            f"{item.get('column')} changed{magnitude} over {periods} complete {grain}s "
            f"({item.get('first_period')} to {item.get('last_period')})."
        ),
        "evidence": [
            f"FDR-adjusted p-value: {_probability(trend.get('adjusted_p_value'))}",
            f"Theil-Sen slope per {grain}: {_number(trend.get('slope_per_period'))}",
            f"Autocorrelation variance inflation: {_number(trend.get('variance_inflation'))}",
        ],
        "columns": [str(item.get("column"))],
        "risk": "A historical trend describes the analyzed period. It is not a forecast and does not identify its cause.",
        "action": "Identify what changed over this period (pricing, marketing, product, data collection) before planning on the trend continuing.",
        "confidence": "high" if periods >= 24 else "medium",
        "source": "temporal_analysis",
    }


def _first(values: Any, fallback: str) -> str:
    return str(values[0]) if isinstance(values, list) and values else fallback


def _number(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "unavailable"


def _probability(value: Any) -> str:
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return "unavailable"
    return "<0.0001" if probability < 0.0001 else f"{probability:.4f}"


def _sample_support(sample_size: int) -> str:
    if sample_size >= 100:
        return "high"
    if sample_size >= 30:
        return "medium"
    return "low"


def _sortable_number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("inf")
