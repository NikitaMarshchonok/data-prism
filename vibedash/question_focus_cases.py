"""Does the answer talk about the measure the question names?

"Why did revenue change?" must be answered about revenue, even when another
column of the same table (an average age, a temperature) moved more. Each
case is a dated table from one field with several measures; the measure the
question does *not* name gets the larger recent change, which is what used
to push it to the top of the answer. Questions are asked in English and in
Russian, for three kinds of question (latest change, trend, difference
between groups).

``evaluate_question_focus`` runs the whole product path (profile, route,
engines, findings, two-level report) and counts, for every question the
router sends to a task with a result, whether the first answer is about the
named measure. The same findings are also ranked the old way (no focus) to
show what the fix changes. When the first answer is about another column,
the report must say so above the answer (``off_question_without_a_note``
counts the times it does not).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
from unittest import mock

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FocusCase:
    name: str
    field: str
    build: Callable[[np.random.Generator], pd.DataFrame]
    group: str
    asked: Tuple[str, ...]  # measures a question names; one is asked at a time


def _dated(rng: np.random.Generator, date: str, group: str, labels: List[str], days: int = 280) -> pd.DataFrame:
    rows = days * 3
    return pd.DataFrame({date: np.repeat(pd.date_range("2025-01-01", periods=days, freq="D"), 3).strftime("%Y-%m-%d"),
                         group: rng.choice(labels, rows)})


def _recent(frame: pd.DataFrame, factor: float, days: int = 28) -> np.ndarray:
    """1 before the last ``days`` days, ``factor`` after: a big recent move for a column nobody asked about."""
    cutoff = pd.to_datetime(frame.iloc[:, 0]).max() - pd.Timedelta(days=days)
    return np.where(pd.to_datetime(frame.iloc[:, 0]) > cutoff, factor, 1.0)


def _shop(rng):
    frame = _dated(rng, "order_date", "channel", ["web", "app", "store"])
    n = len(frame)
    frame["revenue"] = np.round(rng.lognormal(4.0, 0.4, n), 2)
    frame["orders"] = rng.poisson(12, n)
    frame["customer_age"] = np.round(rng.normal(38, 9, n) * _recent(frame, 1.25)).astype(int)
    return frame


def _saas(rng):
    frame = _dated(rng, "day", "plan", ["starter", "pro", "enterprise"])
    n = len(frame)
    frame["mrr"] = np.round(rng.lognormal(6.0, 0.3, n), 2)
    frame["signups"] = rng.poisson(20, n)
    frame["support_tickets"] = rng.poisson(8 * _recent(frame, 1.8))
    return frame


def _clinic(rng):
    frame = _dated(rng, "visit_date", "department", ["cardiology", "surgery", "therapy"])
    n = len(frame)
    frame["wait_minutes"] = np.round(rng.gamma(4.0, 6.0, n), 1)
    frame["patients"] = rng.poisson(30, n)
    frame["room_temperature"] = np.round(rng.normal(21, 0.6, n) * _recent(frame, 1.15), 1)
    return frame


def _sport(rng):
    frame = _dated(rng, "match_date", "team", ["north", "south", "east"])
    n = len(frame)
    frame["goals"] = rng.poisson(1.6, n)
    frame["distance_km"] = np.round(rng.normal(105, 6, n), 1)
    frame["ticket_price"] = np.round(rng.normal(40, 4, n) * _recent(frame, 1.4), 2)
    return frame


def _factory(rng):
    frame = _dated(rng, "shift_date", "line", ["L1", "L2", "L3"])
    n = len(frame)
    frame["output_units"] = rng.poisson(500, n)
    frame["defects"] = rng.poisson(6, n)
    frame["humidity"] = np.round(rng.normal(45, 3, n) * _recent(frame, 1.3), 1)
    return frame


def _russian_shop(rng):
    frame = _dated(rng, "дата", "канал", ["сайт", "приложение", "магазин"])
    n = len(frame)
    frame["выручка"] = np.round(rng.lognormal(4.5, 0.4, n), 2)
    frame["заказы"] = rng.poisson(15, n)
    frame["возраст"] = np.round(rng.normal(36, 8, n) * _recent(frame, 1.3)).astype(int)
    return frame


FOCUS_CASES = (
    FocusCase("shop_orders", "commerce", _shop, "channel", ("revenue", "orders")),
    FocusCase("saas_daily", "saas", _saas, "plan", ("mrr", "signups")),
    FocusCase("clinic_visits", "medicine", _clinic, "department", ("wait_minutes", "patients")),
    FocusCase("sport_matches", "sport", _sport, "team", ("goals", "distance_km")),
    FocusCase("factory_shifts", "industry", _factory, "line", ("output_units", "defects")),
    FocusCase("russian_shop", "commerce (Russian)", _russian_shop, "канал", ("выручка", "заказы")),
)

QUESTIONS: Dict[str, Tuple[str, ...]] = {
    "change_drivers": ("Why did {m} change in the latest period?", "Почему изменился показатель {m} за последний период?"),
    "trends": ("How does {m} change over time?", "Как меняется {m} со временем?"),
    "associations": ("Does {m} differ between {g} groups?", "Отличается ли {m} между группами {g}?"),
}


def _run(frame: pd.DataFrame, prompt: str) -> dict:
    from .generator_bridge import generate_dashboard_data
    from .spec import VizSpec

    with warnings.catch_warnings(), mock.patch("vibedash.generator_bridge.AnomalySegmentationEngine") as patterns:
        warnings.simplefilter("ignore")
        patterns.return_value.analyze.return_value = {"status": "insufficient_data"}
        return generate_dashboard_data(frame, VizSpec(title="Focus"), prompt=prompt)


def evaluate_question_focus(seeds: int = 1, cases=FOCUS_CASES) -> dict:
    """Share of answered questions whose first answer is about the named measure, now and ranked the old way."""
    from .two_level_report import build_two_level_report

    runs, answered, first_ok, old_first_ok, other_in_answer, routed_elsewhere, unexplained = 0, 0, 0, 0, 0, 0, 0
    failures = []
    for seed in range(seeds):
        for case in cases:
            frame = case.build(np.random.default_rng(seed))
            for task, templates in QUESTIONS.items():
                for template in templates:
                    for measure in case.asked:
                        prompt = template.format(m=measure, g=case.group)
                        runs += 1
                        data = _run(frame, prompt)
                        route = data.get("task_route") or {}
                        if route.get("task") != task or route.get("status") != "routed":
                            routed_elsewhere += 1
                            continue
                        report = data["two_level_report"]
                        if not report.get("answer"):
                            continue
                        answered += 1
                        subjects = [set(item["expert"].get("subject") or []) for item in report["answer"]]
                        if measure in subjects[0]:
                            first_ok += 1
                        else:
                            if measure not in report.get("caution", ""):
                                unexplained += 1  # another column answered, and nothing says so
                            failures.append({"case": case.name, "prompt": prompt, "first": sorted(subjects[0]),
                                             "caution": report.get("caution", "")})
                        if any(measure not in subject for subject in subjects):
                            other_in_answer += 1
                        old = build_two_level_report(data["findings"], route, data.get("domain"))
                        if old.get("answer") and measure in (old["answer"][0]["expert"].get("subject") or []):
                            old_first_ok += 1
    return {"runs": runs, "routed_elsewhere": routed_elsewhere, "answered": answered,
            "first_answer_about_named_measure": first_ok, "old_ranking_first_answer_about_named_measure": old_first_ok,
            "answers_with_another_measure": other_in_answer, "off_question_without_a_note": unexplained,
            "failures": failures}
