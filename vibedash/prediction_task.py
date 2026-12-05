"""Prediction per row in the dashboard: the ``predict`` task of the router.

A question such as "which clients will default?" names the column to predict;
the task router checks that a target is named or confirmed.  This module reads
the rest from the data profile, because the way a model must be validated
depends on how the rows are organised:

* a calendar time axis: train on the past, test on the latest rows;
* a column that repeats (customer, patient, store): keep each unit's rows
  together, so the score is for new units;
* otherwise: rows at random.

It then calls ``src.model_selection.select_model``.  Costs of a false alarm
and of a miss, when the question gives them ("a missed default costs 10 times
a false alarm"), set the decision threshold; otherwise the report asks for
them.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Mapping, Optional

import pandas as pd

from src.model_selection import REPORT_CONTRACT, select_model

_RATIO = re.compile(
    r"(?:miss(?:ed|ing)?\s+\w+|false\s+negative|пропуск\w*)\D{0,40}?(\d+(?:[.,]\d+)?)\s*(?:x|times|раз)",
    re.IGNORECASE,
)


def parse_costs(question: str) -> Optional[Dict[str, float]]:
    """Relative costs from "a miss costs 10 times a false alarm"; a false alarm counts as 1."""
    match = _RATIO.search(str(question or ""))
    if not match:
        return None
    ratio = float(match[1].replace(",", "."))
    return {"false_positive": 1.0, "false_negative": ratio} if ratio > 0 else None


def run_prediction(frame: pd.DataFrame, profile: Mapping[str, Any], route: Mapping[str, Any], question: str = "",
                   *, costs: Optional[Mapping[str, float]] = None, seed: int = 0) -> Dict[str, Any]:
    target = route.get("target")
    if not target or target not in frame.columns:
        return {"contract": REPORT_CONTRACT, "status": "needs_target", "target": None,
                "summary": "Which column should be predicted? Name it in the question or confirm it as the target."}
    time = profile.get("time") or {}
    entity = profile.get("entity") or {}
    time_column = str(time["column"]) if time.get("kind") == "date" else None
    group_column = str(entity["column"]) if entity.get("column") and entity.get("column") != target else None
    costs = costs if costs is not None else parse_costs(question)
    report = select_model(frame, str(target), time_column=time_column, group_column=group_column,
                          costs=costs, seed=seed)
    report["target_source"] = route.get("target_source")
    if report.get("status") == "ok":
        if route.get("target_source") == "question":
            report["notes"].append(f"'{target}' was read from the question; confirm it is the outcome to predict.")
        if report.get("threshold", {}).get("source") == "default":
            report["notes"].append("Say what a miss costs compared with a false alarm (for example \"a missed "
                                   "default costs 10 times a false alarm\") to set the decision threshold.")
    return report


def safe_run_prediction(frame: pd.DataFrame, profile: Mapping[str, Any], route: Mapping[str, Any],
                        question: str = "", **options: Any) -> Dict[str, Any]:
    """``run_prediction`` for the dashboard: a failure gives an error report, not a broken upload."""
    try:
        return run_prediction(frame, profile, route, question, **options)
    except Exception as error:  # noqa: BLE001 - the dashboard must still render
        return {"contract": REPORT_CONTRACT, "status": "error", "target": route.get("target"),
                "summary": f"The prediction failed: {type(error).__name__}: {error}"}
