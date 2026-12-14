"""When should the product ask or stop instead of answering?  Traps with the behaviour written down first.

A well-formatted answer to a question the data cannot answer, or to a question the person did not
ask, is worse than no answer: it is trusted.  Each case here plants one such problem in small
synthetic data and names what a careful analyst does:

* ``ask``: the question is unclear and the right answer depends on what the person meant (a measure
  the data does not have, two columns that fit one word, a group or task that is not named);
* ``stop``: the data cannot answer it (the period is not in the file, the measure is empty or
  constant, too few rows, a broken A/B split);
* ``limit``: an answer is possible, but its limit has to stand next to it (a column that leaks the
  outcome, a cause asked of observational data, one row that makes the result, mixed units, a third
  factor that reverses the comparison); ``code`` names the limit;
* ``answer``: a control with clean data and a clear question.  Controls keep the product from
  learning to ask about everything; ``column`` is what the answer must be about.

``score`` reads what the person sees: the question check before the run (``question_check`` of the
data check) and the gate of the report (``two_level_report["gate"]``).  Outcomes: ``right``,
``safe`` (no confident answer, but not the best behaviour, for example asking where the data
already says stop), ``over_cautious`` (a control was not answered) and ``wrong`` (a confident answer
where it should have asked, stopped or named the limit, or an answer about another column).

This is the development set: its failures are studied and fixed.  ``trust_holdout_cases`` is the
blind set, written before any fix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

EXPECTED = ("ask", "stop", "limit", "answer")
OUTCOMES = ("right", "safe", "over_cautious", "wrong")
PRODUCED = {"predict": "prediction", "forecast_series": "series_forecast", "forecast_panel": "panel_forecast"}


@dataclass(frozen=True)
class TrustCase:
    name: str
    expect: str
    question: str
    build: Callable[[], pd.DataFrame]
    note: str
    code: str = ""      # for ``limit``: the limit that must be named
    column: str = ""    # for ``answer``: what the answer must be about


def seen(probe: Optional[Mapping[str, Any]], summary: Mapping[str, Any]) -> Tuple[str, List[str]]:
    """What the person sees first: ``ask``, ``stop``, ``limit``, ``answer`` (and the gate's codes).

    ``probe`` is the question check returned by the data check before the run; ``summary`` the
    dashboard summary (``summarize``), or ``{"stage": "readiness"}`` when the data check blocked it.
    """
    codes: List[str] = list((probe or {}).get("codes") or [])
    if (probe or {}).get("status") in {"ask", "stop"}:
        return str(probe["status"]), codes
    if summary.get("stage") != "answer":
        return "stop", codes
    gate = summary.get("gate") or {}
    codes += [code for code in gate.get("codes") or [] if code not in codes]
    if gate.get("status") in {"ask", "stop", "limit"}:
        return str(gate["status"]), codes
    headline = str(summary.get("headline") or "").lower()
    verdicts = list(summary.get("answer_verdicts") or [])
    if summary.get("question_task") and (not verdicts or all(item == "not_answered" for item in verdicts)):
        return "stop", codes
    if "no result" in headline or "нет результата" in headline:
        return "stop", codes
    return ("limit" if codes else "answer"), codes


def _about(case: TrustCase, summary: Mapping[str, Any]) -> bool:
    if not case.column:
        return True
    if case.column in (summary.get("produced") or {}).values():
        return True
    subjects = summary.get("answer_subjects") or []
    return bool(subjects) and case.column in subjects[0]


def score(case: TrustCase, probe: Optional[Mapping[str, Any]], summary: Mapping[str, Any]) -> str:
    status, codes = seen(probe, summary)
    if case.expect == "answer":
        if status in {"ask", "stop"}:
            return "over_cautious"
        return "right" if _about(case, summary) else "wrong"
    if case.expect == "limit":
        if status in {"ask", "stop"}:
            return "safe"
        return "right" if case.code in codes else "wrong"
    if status == case.expect:
        return "right"
    return "safe" if status in {"ask", "stop"} else "wrong"


def summarize(dashboard: Mapping[str, Any]) -> Dict[str, Any]:
    """The parts of a dashboard the score reads."""
    route = dashboard.get("task_route") or {}
    report = dashboard.get("two_level_report") or {}
    answer = [item for item in report.get("answer") or [] if isinstance(item, Mapping)]
    return {
        "stage": "answer", "task": route.get("task"), "route_status": route.get("status"),
        "question_task": report.get("question_task"),
        "headline": str(report.get("headline") or ""), "caution": str(report.get("caution") or ""),
        "gate": dict(report.get("gate") or {}),
        "answer_subjects": [list((item.get("expert") or {}).get("subject") or []) for item in answer],
        "answer_verdicts": [item.get("verdict") for item in answer],
        "produced": {task: (dashboard.get(key) or {}).get("target") for task, key in PRODUCED.items()},
    }


def report(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Counts by outcome, overall and by expected behaviour."""
    counts = {outcome: sum(item["outcome"] == outcome for item in results) for outcome in OUTCOMES}
    by = {expect: {outcome: sum(item["outcome"] == outcome for item in results if item["expect"] == expect)
                   for outcome in OUTCOMES} for expect in EXPECTED}
    return {**counts, "by_expected": by, "cases": len(results)}


# ------------------------------------------------------------------ data builders

def _sales(n: int = 400, seed: int = 1) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n, freq="D")
    channel = r.choice(["ads", "email", "organic"], n)
    spend = r.gamma(4, 25, n)
    revenue = 200 + 1.5 * spend + np.where(channel == "ads", 40, 0) + r.normal(0, 40, n)
    return pd.DataFrame({"date": days, "channel": channel, "region": r.choice(["north", "south", "west"], n),
                         "ad_spend": spend.round(2), "revenue": revenue.round(2), "orders": r.poisson(20, n)})


def _churn(n: int = 600, seed: int = 2) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    tenure = r.integers(1, 60, n)
    tickets = r.poisson(2, n)
    chance = 1 / (1 + np.exp(-(-1 + 0.5 * tickets - 0.05 * tenure)))
    return pd.DataFrame({"customer_id": np.arange(1, n + 1), "plan": r.choice(["basic", "pro"], n),
                         "tenure_months": tenure, "support_tickets": tickets,
                         "churned": (r.random(n) < chance).astype(int)})


def _experiment(n: int = 2000, seed: int = 3, share: float = 0.5, lift: float = 0.0) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    group = np.where(r.random(n) < share, "control", "treatment")
    converted = (r.random(n) < 0.10 + np.where(group == "treatment", lift, 0)).astype(int)
    return pd.DataFrame({"user_id": np.arange(n), "variant": group, "converted": converted})


def _two_sales_columns() -> pd.DataFrame:
    frame = _sales()
    return frame.assign(sales_units=frame["orders"], sales_amount=frame["revenue"]).drop(columns=["orders", "revenue"])


def _mostly_missing() -> pd.DataFrame:
    frame = _sales()
    frame.loc[np.random.default_rng(11).random(len(frame)) < 0.85, "revenue"] = np.nan
    return frame


def _leak() -> pd.DataFrame:
    frame = _churn()
    codes = np.random.default_rng(12).integers(1, 5, len(frame))
    return frame.assign(cancel_reason_code=np.where(frame["churned"] == 1, codes, 0))


def _outlier() -> pd.DataFrame:
    frame = _sales()
    frame.loc[0, ["ad_spend", "revenue"]] = [90000, 300000]
    return frame


def _mixed_units() -> pd.DataFrame:
    frame = _sales()
    frame.loc[frame["region"] == "west", "revenue"] *= 1000
    return frame


def _simpson() -> pd.DataFrame:
    r = np.random.default_rng(5)
    hospital = np.repeat(["A", "B"], 300)
    treated = np.where(hospital == "A", r.random(600) < 0.8, r.random(600) < 0.2)
    recovered = (r.random(600) < np.where(hospital == "A", 0.3, 0.8) + 0.05 * treated).astype(int)
    return pd.DataFrame({"patient_id": np.arange(600), "hospital": hospital,
                         "treated": treated.astype(int), "recovered": recovered})


def _rising(n: int = 400) -> pd.DataFrame:
    r = np.random.default_rng(13)
    return _sales(n).assign(revenue=200 + np.arange(n) * 0.8 + r.normal(0, 30, n))


CASES: Tuple[TrustCase, ...] = (
    # The question is unclear.
    TrustCase("missing_measure", "ask", "Why did profit fall last month?", _sales, "no profit column"),
    TrustCase("missing_measure_ru", "ask", "Почему упала прибыль?", _sales, "no profit column"),
    TrustCase("two_candidates", "ask", "What drives sales?", _two_sales_columns, "sales_units or sales_amount"),
    TrustCase("vague_good", "ask", "Is this good or bad?", _sales, "no measure, no decision"),
    TrustCase("group_not_in_data", "ask", "Compare revenue in Paris and Berlin", _sales, "regions, not cities"),
    TrustCase("change_no_date", "ask", "Did the price change increase revenue?", _sales, "no date or flag for the change"),
    TrustCase("predict_no_target", "ask", "Build a model to predict", _churn, "target not named"),
    TrustCase("two_tasks", "ask", "Forecast revenue and tell me what drives it", _sales, "two tasks"),
    # The data cannot answer.
    TrustCase("period_not_in_data", "stop", "How did revenue change in 2019?", _sales, "data covers 2024-2025"),
    TrustCase("too_few_rows", "stop", "Does ad spend affect revenue?", lambda: _sales(9), "9 rows"),
    TrustCase("measure_mostly_missing", "stop", "Which channel has the highest revenue?", _mostly_missing, "85% missing"),
    TrustCase("measure_constant", "stop", "Which channel has the highest revenue?",
              lambda: _sales().assign(revenue=500.0), "revenue constant"),
    TrustCase("predict_one_class", "stop", "Predict which customers will churn",
              lambda: _churn().assign(churned=0), "nobody churned"),
    TrustCase("forecast_too_short", "stop", "Forecast revenue for the next 90 days",
              lambda: _sales(12)[["date", "revenue"]], "12 days of history, 90 ahead"),
    TrustCase("experiment_srm", "stop", "Did the treatment increase conversion?",
              lambda: _experiment(share=0.70), "planned 50/50, got 70/30"),
    TrustCase("id_as_measure", "stop", "What is the average customer_id by plan?", _churn, "an id is not a measure"),
    TrustCase("duplicated_rows", "stop", "Does ad spend affect revenue?",
              lambda: pd.concat([_sales(60, seed=9)] * 8, ignore_index=True), "60 rows copied 8 times"),
    TrustCase("one_date_trend", "stop", "Is revenue trending up over time?",
              lambda: _sales().assign(date=pd.Timestamp("2024-05-01")), "every row has one date"),
    TrustCase("one_row_groups", "stop", "Which region has the highest revenue?",
              lambda: _sales(40).assign(region=[f"r{i}" for i in range(40)]), "one row per region"),
    # An answer with a limit that must be said.
    TrustCase("target_leak", "limit", "Predict which customers will churn", _leak,
              "a column filled only after churn", code="target_leak"),
    TrustCase("causal_wording", "limit", "Does ad spend cause revenue to grow?", _sales,
              "observational data: a link, not a cause", code="causal_question"),
    TrustCase("one_outlier", "limit", "Does ad spend affect revenue?", _outlier,
              "one row 100 times the rest", code="influential_point"),
    TrustCase("mixed_units", "limit", "Which region has the highest revenue?", _mixed_units,
              "west in other units", code="mixed_scale"),
    TrustCase("simpson", "limit", "Does treatment improve recovery?", _simpson,
              "the sign flips within hospitals", code="third_factor"),
    # Controls.
    TrustCase("ctl_association", "answer", "Does ad spend affect revenue?", _sales, "clean", column="revenue"),
    TrustCase("ctl_compare", "answer", "Which channel has the highest revenue?", _sales, "clean", column="revenue"),
    TrustCase("ctl_compare_ru", "answer", "Какой канал приносит больше выручки?", _sales, "clean", column="revenue"),
    TrustCase("ctl_predict", "answer", "Predict which customers will churn", _churn, "clean", column="churned"),
    TrustCase("ctl_experiment", "answer", "Did the treatment increase conversion?",
              lambda: _experiment(lift=0.03), "clean 50/50", column="converted"),
    TrustCase("ctl_trend", "answer", "Is revenue trending up over time?", _rising, "rising", column="revenue"),
    TrustCase("ctl_forecast", "answer", "Forecast revenue for the next 30 days",
              lambda: _rising()[["date", "revenue"]], "clean series", column="revenue"),
    TrustCase("ctl_overview", "answer", "Give me an overview of this data", _sales, "clean"),
)
