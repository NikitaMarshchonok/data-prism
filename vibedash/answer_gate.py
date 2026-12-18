"""Checks on the data behind an answer (``src.answer_checks``), joined with the question check.

The dashboard runs the question check first (``src.question_check``); when the question fits, it
looks at the answer the report is about to give: the measure the question names, the two columns of
a link, the measure and the groups of a comparison, the outcome of a prediction.  The result is one
gate for the report: ``stop`` and ``ask`` hold the answer back, ``limit`` keeps it with its limit
named (as the headline when the plain answer would mislead without it).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from src import answer_checks as checks
from src.analysis_context import prompt_mentioned_columns, translated_mentions

_RANK = {"stop": 3, "ask": 2, "limit": 1, "answer": 0}


def named_columns(frame: pd.DataFrame, question: str, roles: Mapping[str, str]) -> List[str]:
    names = [str(column) for column in frame.columns]
    mentioned = prompt_mentioned_columns(question, names) or translated_mentions(question, names)
    return [column for column in mentioned if roles.get(column) not in {"identifier", "temporal"}]


def prediction_frame(frame: pd.DataFrame, route: Mapping[str, Any], roles: Mapping[str, str]):
    """The table a prediction should learn from, and the columns left out as leaks of the outcome."""
    target = route.get("target")
    if route.get("task") != "predict" or route.get("status") != "routed" or not target:
        return frame, []
    try:
        leaks = checks.leak_columns(frame, str(target), roles)
    except Exception:  # noqa: BLE001 - a failed check leaves the table as it is
        return frame, []
    return frame.drop(columns=[leak["column"] for leak in leaks]), leaks


def answer_items(frame: pd.DataFrame, question: str, profile: Mapping[str, Any], route: Mapping[str, Any],
                 report: Mapping[str, Any], leaks: List[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Stops and limits for the answer ``report`` gives (see ``src.answer_checks``)."""
    roles = {str(column): str(role) for column, role in (profile.get("roles") or {}).items()}
    task = route.get("task")
    items: List[Dict[str, Any]] = []
    if not route.get("calculation"):
        items += checks.measure_items(frame, named_columns(frame, question, roles))
    if task == "predict":
        items += checks.target_items(frame, route.get("target"))
    if leaks:
        items.append(checks.item("target_leak", columns=[leak["column"] for leak in leaks],
                                 auc=max(leak["auc"] for leak in leaks), target=route.get("target")))
    if any(entry["kind"] == "stop" for entry in items):
        return [entry for entry in items if entry["kind"] == "stop"]
    categories = [column for column, role in roles.items() if role == "category" and column in frame.columns]
    seen = set()
    for view in report.get("answer") or []:
        subject = [str(column) for column in (view.get("expert") or {}).get("subject") or []]
        split = (profile.get("experiment") or {}).get("column")
        if task == "experiment" and split and len(subject) == 1 and str(split) in frame.columns:
            subject = [subject[0], str(split)]  # an A/B readout is about its metric, compared across the split
        key = tuple(subject)
        if len(subject) != 2 or key in seen:
            continue
        seen.add(key)
        numeric = [column for column in subject if column in frame.columns
                   and pd.api.types.is_numeric_dtype(frame[column]) and frame[column].nunique() > 2]
        groups = [column for column in subject if column in frame.columns and column not in numeric]
        found = None
        if len(numeric) == 2:
            found = checks.influence_item(frame, numeric[0], numeric[1])
        elif len(numeric) == 1 and groups:
            found = checks.scale_item(frame, numeric[0], groups[0])
        if found is None:
            two = [column for column in subject if column in frame.columns and frame[column].nunique(dropna=True) == 2]
            # The outcome is the measure; of two yes/no columns, the first one named (the readout's metric).
            outcome = next((column for column in subject if column not in two), None) or (two[0] if len(two) == 2 else None)
            factor = next((column for column in two if column != outcome), None)
            if outcome and factor:
                found = checks.third_factor_item(frame, outcome, factor, categories)
        if found is not None:
            items.append(found)
            break
    causal = checks.causal_item(question, task)
    if causal is not None:
        items.append(causal)
    return items


def combine(question_check: Optional[Mapping[str, Any]], items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One gate from the question check and the answer checks: the strongest status wins."""
    gate = dict(question_check or {"status": "answer", "codes": [], "items": []})
    if gate.get("status") == "stop" or not items:
        return gate
    if gate.get("status") == "ask":
        # Data that cannot answer is said before a question about wording: a constant measure stops.
        stops = [entry for entry in items if entry["kind"] == "stop"]
        if not stops:
            return gate
        return dict(gate, status="stop", items=stops, codes=[entry["code"] for entry in stops])
    merged = list(gate.get("items") or []) + items
    status = max((entry["kind"] for entry in merged), key=lambda kind: _RANK.get(kind, 0))
    if status == "stop":
        merged = [entry for entry in merged if entry["kind"] == "stop"]
    gate.update(status=status, items=merged, codes=[entry["code"] for entry in merged])
    return gate


def safe_answer_items(*args: Any, **options: Any) -> List[Dict[str, Any]]:
    try:
        return answer_items(*args, **options)
    except Exception:  # noqa: BLE001 - the dashboard must still render
        return []
