"""What kind of data is this?  One profile of the table for every later step.

A data scientist's first question about a new table is not "which model?" but
"what is one row, and how are the rows organised?".  The answer decides which
methods are valid: rows of one store over time are not independent, a split
into control and treatment allows causal claims, a dated switch allows a
before/after estimate.

The profiler answers it once, from the same detectors the engines use
(column roles, the time axis, the repeated entity, the experiment split and
the on/off switch), and reports:

* the time axis: step, number of periods, gaps, whether it is a date or a
  number (scientific time such as MJD);
* the entity whose rows repeat (store, patient, player, sensor);
* the experiment split and the dated change, if any;
* every data shape that fits, with a confidence and the reasons, and the
  primary one;
* the tasks of the engine catalog that accept those shapes.

It never changes the data or the engines' choices; the task router (step 15)
reads it.  Every conclusion carries its reason so a person can check it.
"""

from __future__ import annotations

import re

import warnings
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from src.change_effect import as_times
from src.column_semantics import column_terms, profile_dataframe_columns
from src.core.catalog import DATA_SHAPES, TASKS, passports_for
from src.repeated_entities import detect_entity_column

from .ab_test_engine import CONTROL_LABELS, EXPLICIT_LABELS, TREATMENT_LABELS, VARIANT_TERMS, ABTestEngine, _label
from .change_effect_engine import choose_switch, flag_view, parse_change_dates, switch_schedule


PROFILE_CONTRACT = "data-profile-v1"
CONFIDENCE_RANK = {"high": 0, "medium": 1, "low": 2}
SHAPE_PRIORITY = ("experiment", "before_after", "panel", "time_series", "table")
MIN_SERIES_PERIODS = 8
NUMERIC_TIME_TERMS = frozenset({"mjd", "jd", "bjd", "hjd", "epoch", "time", "t", "seconds", "elapsed", "время"})

_STEPS = (  # (name, smallest step in days, largest step in days)
    ("minute", 0.5 / 1440, 1.5 / 1440),
    ("hourly", 0.5 / 24, 1.5 / 24),
    ("daily", 0.9, 1.1),
    ("weekly", 6.5, 7.5),
    ("monthly", 27.5, 31.5),
    ("quarterly", 88.0, 93.0),
    ("yearly", 360.0, 367.0),
)


def _shape(shape: str, confidence: str, reasons: List[str]) -> Dict[str, Any]:
    return {"shape": shape, "confidence": confidence, "reasons": reasons}


# ------------------------------------------------------------------ time axis

def _time_candidates(frame: pd.DataFrame, profiles: Mapping[Any, Mapping[str, Any]]) -> List[Any]:
    temporal = [column for column in frame.columns if (profiles.get(column) or {}).get("role") == "temporal"]
    return sorted(temporal, key=lambda column: (
        (profiles.get(column) or {}).get("is_time") is not True,
        not (profiles.get(column) or {}).get("is_temporal"),
        list(frame.columns).index(column),
    ))


def _numeric_time_column(frame: pd.DataFrame, profiles: Mapping[Any, Mapping[str, Any]]) -> Optional[Any]:
    """A number named like time (MJD, epoch, seconds): scientific time that is not a calendar date."""
    for column in frame.columns:
        profile = profiles.get(column) or {}
        if profile.get("role") in {"identifier", "temporal"} or not profile.get("is_numeric"):
            continue
        if column_terms(column) & NUMERIC_TIME_TERMS and int(profile.get("unique_count") or 0) >= MIN_SERIES_PERIODS:
            return column
    return None


def _step_name(days: float) -> str:
    for name, low, high in _STEPS:
        if low <= days <= high:
            return name
    return "irregular"


def _time_axis(frame: pd.DataFrame, column: Any, numeric: bool) -> Optional[Dict[str, Any]]:
    raw = frame[column]
    if numeric:
        values = pd.to_numeric(raw, errors="coerce")
    else:
        stamps = as_times(raw)
        values = stamps
    present = values.dropna()
    if present.nunique() < 2:
        return None
    unique = np.sort(present.unique())
    if numeric:
        steps = np.diff(unique.astype(float))
        typical = float(np.median(steps))
        resolution, step_days = "numeric", None
        regular = bool(np.mean(np.isclose(steps, typical, rtol=0.05)) >= 0.9)
        first, last = float(unique[0]), float(unique[-1])
    else:
        steps = np.diff(unique).astype("timedelta64[s]").astype(float) / 86400.0
        typical = float(np.median(steps))
        resolution = _step_name(typical)
        step_days = typical
        if resolution == "irregular":
            regular = False
        else:
            _, low, high = next(item for item in _STEPS if item[0] == resolution)
            regular = bool(np.mean((steps >= low) & (steps <= high)) >= 0.9)
        first, last = str(pd.Timestamp(unique[0]).date()), str(pd.Timestamp(unique[-1]).date())
    gaps = int(np.sum(steps > 1.5 * typical)) if typical > 0 else 0
    return {
        "column": str(column),
        "kind": "number" if numeric else "date",
        "resolution": resolution,
        "typical_step_days": round(step_days, 4) if step_days is not None else None,
        "typical_step": round(typical, 6),
        "periods": int(len(unique)),
        "first": first,
        "last": last,
        "regular": regular,
        "gaps": gaps,
        "rows_per_period": round(len(present) / len(unique), 3),
        "rows_without_time": int(len(raw) - len(present)),
    }


# ----------------------------------------------------------------- the profile

def _entity(frame: pd.DataFrame, profiles: Mapping[Any, Mapping[str, Any]], time: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = detect_entity_column(frame, profiles)
    if not design:
        return None
    column = design["column"]
    result = {
        "column": str(column),
        "count": int(design["entity_count"]),
        "reason": str(design["reason"]),
        "median_rows": float(design["median_rows_per_entity"]),
        "single_row_entities": int(design["single_row_entities"]),
    }
    if time is not None:
        pairs = pd.DataFrame({"unit": frame[column], "time": frame[time["column"]]}).dropna()
        per_unit = pairs.groupby("unit")["time"].nunique()
        result["median_periods"] = float(per_unit.median()) if len(per_unit) else 0.0
        result["balanced_share"] = float((per_unit == time["periods"]).mean()) if len(per_unit) else 0.0
        result["duplicate_cells"] = int(pairs.duplicated(["unit", "time"]).sum())
    return result


#: Level names that mark arms of a trial even when the A/B engine's strict
#: rule does not fire, such as placebo/treatment in a clinical trial.
TRIAL_LABELS = frozenset(EXPLICIT_LABELS) | {"placebo", "плацебо", "sham", "standard care", "standard of care"}


def _arm_labels(design: Mapping[str, Any]) -> bool:
    """Whether the levels look like arms of a test, not ordinary groups."""
    labels = {_label(level) for level in design["levels"]}
    if labels & TRIAL_LABELS:
        return True
    named = bool(column_terms(design["column"]) & VARIANT_TERMS)
    arm_like = set(CONTROL_LABELS) | set(TREATMENT_LABELS)
    if named and labels <= arm_like and not labels <= {"0", "1"}:
        return True
    # "old_subject" / "new_subject", "old-design" / "new-design": every label carries an arm word.
    words = [set(re.split(r"[^a-zа-яё0-9]+", label)) - {""} for label in labels]
    long_arms = {word for word in arm_like if len(word) > 1 and not word.isdigit()}
    return len(words) >= 2 and all(word_set & long_arms for word_set in words) and len(
        {frozenset(word_set & long_arms) for word_set in words}) == len(words)


def _experiment(frame: pd.DataFrame, profiles: Mapping[Any, Mapping[str, Any]], prompt: str) -> Optional[Dict[str, Any]]:
    """The split the A/B engine would read, with how sure we are that it is an experiment."""
    strict = ABTestEngine(frame, prompt=prompt, column_profiles=profiles)
    design = strict.find_variant()
    confidence = "high"
    if design is None:
        relaxed = ABTestEngine(frame, prompt=f"{prompt} A/B test", column_profiles=profiles)
        design, confidence = relaxed.find_variant(), "low"
        strict = relaxed
        if design is not None and not _arm_labels(design):
            design = None  # 'age_group' holds groups of people, not arms of a test
    if design is None:
        return None
    sequential = strict._ran_at_different_times(design)
    return {
        "column": str(design["column"]),
        "levels": [str(level) for level in design["levels"]],
        "control": str(design["control"]),
        "confidence": confidence,
        "ran_at_different_times": sequential,
    }


def _change(frame: pd.DataFrame, profiles: Mapping[Any, Mapping[str, Any]], prompt: str,
            time: Optional[Mapping[str, Any]], entity: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if time is None or time["kind"] != "date":
        return None
    dates = parse_change_dates(prompt)
    if dates:
        return {"source": "question", "date": str(dates[0]["date"].date()), "column": None}
    units = frame[entity["column"]] if entity else None
    candidates = []
    for column in frame.columns:
        profile = profiles.get(column) or {}
        if column == time["column"] or profile.get("role") == "temporal":
            continue
        flag = flag_view(frame[column]) if int(profile.get("unique_count") or 0) >= 2 else None
        if flag is None:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            schedule = switch_schedule(frame[time["column"]], flag, units)
        if schedule:
            starts = [start for start in schedule["starts"].values() if start is not None]
            candidates.append((column, {
                "source": "column", "column": str(column), "date": str(min(starts).date()),
                "switched_units": len(starts),
                "comparison_units": sum(start is None for start in schedule["starts"].values()),
            }))
    chosen = choose_switch(candidates, prompt)
    return dict(chosen[1]) if chosen else None


def profile_data(
    frame: pd.DataFrame,
    *,
    column_profiles: Optional[Mapping[Any, Mapping[str, Any]]] = None,
    prompt: str = "",
    confirmed: bool = False,
) -> Dict[str, Any]:
    """Profile one table: roles, time axis, entity, split, change, shapes and the tasks they allow."""
    if frame is None or frame.empty:
        return {"contract": PROFILE_CONTRACT, "rows": 0, "columns": 0 if frame is None else int(frame.shape[1]),
                "roles": {}, "roles_source": "inferred", "time": None, "entity": None, "experiment": None,
                "change": None, "target": None, "shapes": [], "primary_shape": None, "tasks": [],
                "warnings": ["The table is empty."]}
    profiles = dict(column_profiles) if column_profiles is not None else profile_dataframe_columns(frame)
    prompt = str(prompt or "")
    warnings_: List[str] = []

    candidates = _time_candidates(frame, profiles)
    time = None
    for column in candidates:
        time = _time_axis(frame, column, numeric=False)
        if time:
            break
    if time is None:
        numeric_time = _numeric_time_column(frame, profiles)
        if numeric_time is not None:
            time = _time_axis(frame, numeric_time, numeric=True)
            if time:
                warnings_.append(f"Time in '{time['column']}' is a number, not a date: trend and forecast engines "
                                 "need calendar dates and will not use it.")
    entity = _entity(frame, profiles, time)
    experiment = _experiment(frame, profiles, prompt)
    change = _change(frame, profiles, prompt, time, entity)
    target = next((str(column) for column, profile in profiles.items() if profile.get("is_target")), None)

    shapes: List[Dict[str, Any]] = []
    if experiment:
        if experiment["ran_at_different_times"]:
            shapes.append(_shape("before_after", "medium", [
                f"'{experiment['column']}' splits rows into {', '.join(experiment['levels'])}, but the groups ran at "
                f"different times ({experiment['ran_at_different_times']}): a before/after comparison, not a randomized test."]))
        else:
            reason = (f"'{experiment['column']}' assigns rows to {', '.join(experiment['levels'])} "
                      f"(control: {experiment['control']})")
            shapes.append(_shape("experiment", experiment["confidence"], [
                reason + ("." if experiment["confidence"] == "high" else
                          "; it is an experiment only if the assignment was random.")]))
    if change:
        reason = (f"the question names a change on {change['date']}" if change["source"] == "question" else
                  f"'{change['column']}' switches on once (first on {change['date']}) in {change['switched_units']} "
                  f"unit(s), with {change['comparison_units']} unit(s) that never switch")
        shapes.append(_shape("before_after", "high", [reason + "."]))
    if time:
        span = f"{time['periods']} {time['resolution']} periods from {time['first']} to {time['last']}"
        if entity and entity["count"] >= 2 and entity.get("median_periods", 0) >= 3:
            confidence = "high" if entity["reason"] == "panel_unit" or entity.get("balanced_share", 0) >= 0.5 else "medium"
            shapes.append(_shape("panel", confidence, [
                f"{entity['count']} '{entity['column']}' units, each observed over a median of "
                f"{entity['median_periods']:.0f} of {span}."]))
            shapes.append(_shape("time_series", "medium", [
                f"The units can be added up into one series over {span}."]))
        else:
            confidence = "high" if time["periods"] >= MIN_SERIES_PERIODS else "low"
            note = "" if time["rows_per_period"] <= 1.0 else f"; {time['rows_per_period']:.1f} rows per period are combined"
            shapes.append(_shape("time_series", confidence, [f"One series over {span}{note}."]))
        shapes.append(_shape("table", "medium", [
            "Rows can be compared as a table, but rows close in time are not independent."]))
    else:
        reason = "No time axis: rows are compared as independent records."
        if entity:
            reason = (f"No time axis; '{entity['column']}' repeats ({entity['count']} units, median "
                      f"{entity['median_rows']:.1f} rows each), so rows of one unit are not independent.")
        shapes.append(_shape("table", "high", [reason]))

    shapes.sort(key=lambda item: (CONFIDENCE_RANK[item["confidence"]], SHAPE_PRIORITY.index(item["shape"])))
    primary = shapes[0]["shape"] if shapes else None

    if time:
        if not time["regular"]:
            warnings_.append(f"The time steps in '{time['column']}' are uneven.")
        if time["gaps"]:
            warnings_.append(f"{time['gaps']} gap(s) in '{time['column']}': missing periods.")
    if entity and entity.get("duplicate_cells"):
        warnings_.append(f"{entity['duplicate_cells']} row(s) repeat the same '{entity['column']}' and period; "
                         "they will be combined.")
    if target is None and any(item["shape"] == "table" for item in shapes):
        warnings_.append("No target column is confirmed; prediction needs one.")

    usable = {item["shape"] for item in shapes if item["confidence"] in {"high", "medium"}}
    allowed = {passport.task for shape in usable for passport in passports_for(shape=shape)}
    tasks = [task for task in TASKS if task in allowed]
    if target is None and "predict" in tasks:
        tasks.remove("predict")
    return {
        "contract": PROFILE_CONTRACT,
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "roles": {str(column): str((profiles.get(column) or {}).get("role")) for column in frame.columns},
        "roles_source": "confirmed" if confirmed else "inferred",
        "time": time,
        "entity": entity,
        "experiment": experiment,
        "change": change,
        "target": target,
        "shapes": shapes,
        "primary_shape": primary,
        "tasks": tasks,
        "warnings": warnings_,
    }


def safe_profile_data(frame: pd.DataFrame, **options: Any) -> Dict[str, Any]:
    """``profile_data`` for the dashboard: a failure gives an empty profile with the error, not a broken upload."""
    try:
        return profile_data(frame, **options)
    except Exception as error:  # noqa: BLE001 - the dashboard must still render
        rows, columns = (0, 0) if frame is None else (int(frame.shape[0]), int(frame.shape[1]))
        return {"contract": PROFILE_CONTRACT, "rows": rows, "columns": columns, "roles": {},
                "roles_source": "inferred", "time": None, "entity": None, "experiment": None, "change": None,
                "target": None, "shapes": [], "primary_shape": None, "tasks": [],
                "warnings": [f"The data profile failed: {type(error).__name__}: {error}"], "error": True}

assert set(SHAPE_PRIORITY) == set(DATA_SHAPES), "every data shape has a priority"
