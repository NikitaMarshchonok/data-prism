"""Bounded descriptive questions. Keep the operation, measure and group together."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

import pandas as pd

from src.answer_filters import filter_rows, split_scope
from src.business_calculations import calculate_business
from src.business_questions import parse_business
from src.column_semantics import business_columns, column_terms, financial_concept, is_count_name, is_rate_name
from src.industry_questions import Unresolved, industry_request
from src.natural_questions import normalize_question
from src.question_metrics import METRICS, calculate_metric, parse_metric


_RANK = re.compile(
    r"(?:which|what) (?P<group>[\w -]+?) (?:has|had|have|generate[sd]?|brings?(?: in)?|brought(?: in)?|"
    r"earns?|earned|handled|received|processed|makes?|scores?|ships?|shipped|sells?|sold) "
    r"(?:the )?(?P<order>highest|largest|most|lowest|smallest|least|more|fewer|fewest|less) (?P<value>.+)", re.I)
_RANK_RU = re.compile(
    r"(?:какой|какое|какая|у какого|у какой|в каком|на каком) (?P<group>[\w -]+?) "
    r"(?:(?:приносит|прин[её]с\w*|да[её]т|показал\w*|отгруз\w*|отгружа\w*|отправ\w*|прода[её]т) )?"
    r"(?P<order>больше|меньше|выше|ниже|(?:самая )?(?:высокая|низкая|большая|маленькая)|"
    r"максимальн\w+|минимальн\w+|наибольш\w+|наименьш\w+)"
    r"(?: всего)? (?P<value>.+)", re.I)
_TOP = re.compile(r"(?P<order>top|bottom|топ)[ -](?P<count>\d{1,3}) (?P<group>.+?) (?:by|по) (?P<value>.+)", re.I)
_OPERATIONS = {
    "sum": r"total|sum|сумм[аыу]|общ(?:ая|ую|ий|ее)|суммарн(?:ая|ую|ый|ое)",
    "mean": r"average|avg|mean|средн(?:яя|юю|ий|ее|ей|его|ему)",
    "median": r"median|медиан(?:а|у|ная|ный|ное|ную|ной)",
    "max": r"max(?:imum)?|highest|максимум|максимальн(?:ая|ый|ое|ую)",
    "min": r"min(?:imum)?|lowest|минимум|минимальн(?:ая|ый|ое|ую)",
}
_LOW = re.compile(r"lowest|smallest|least|bottom|less|fewer|fewest|меньше|ниже|(?:самая )?(?:низкая|маленькая)|"
                  r"минимальн\w+|наименьш\w+", re.I)
_PREFIX = re.compile(r"^(?:please )?(?:(?:what is|what's|what was|show(?: me)?|calculate|give me|"
                     r"(?:can|could) you tell me|какова?|какая|какой|"
                     r"покажи|посчитай|рассчитай) )?(?:the )?", re.I)


def parse_calculation(question: str, *, columns: Iterable[str] = ()) -> dict | None:
    """Recognize a whole request, never an aggregate mentioned inside a different task."""
    text = " ".join(question.strip().rstrip("?.!").split())
    columns = tuple(columns)
    choice = re.search(r" using ([\w-]+(?: [\w-]+){0,4}) as (billings|payments received|revenue)$", text, re.I)
    if choice and len(text) <= 700:
        text = text[:choice.start()].rstrip("?.!")
    else:
        choice = None
    try:
        request = industry_request(text, columns)
    except Unresolved:
        # A recognized but ambiguous operation must not fall back to a simpler one.
        return {"operation": "business", "kind": "invalid", "measure": "", "group": None, "limit": None}
    plan = _parse(request.text if request else normalize_question(text, columns), columns)
    if plan and choice:
        plan["finance_choice"] = [choice[1], choice[2].lower()]
    if plan and request and request.observation:
        plan["observation"] = request.observation
    return plan


def _parse(text, columns):
    core = _PREFIX.sub("", text, count=1)
    if business := parse_business(core, columns):
        return business
    # "Какая доля ... больше 35" uses a threshold, not a request to rank groups.
    if metric := parse_metric(core):
        return metric
    rank = _RANK_RU.fullmatch(text)
    if not rank:
        text = core
        rank = _RANK.fullmatch(text) or _TOP.fullmatch(text)
    group = None
    limit = None
    ascending = False
    if rank:
        group, text = rank["group"], rank["value"]
        ascending = bool(_LOW.fullmatch(rank["order"]))
        limit = int(rank.groupdict().get("count") or 1)
    else:
        parts = re.split(r" (?:by|по(?! \d{4}\b)) ", text, maxsplit=1, flags=re.I)
        if len(parts) == 2:
            text, group = parts
    if rank:
        text = re.sub(r"^([\w-]+(?: [\w-]+){0,3}) on average(?= |$)", r"average \1", text, flags=re.I)
        text = re.sub(r"^([\w-]+(?: [\w-]+){0,3}) in total(?= |$)", r"total \1", text, flags=re.I)
    text, scope = split_scope(text)
    if group and not rank:
        group, tail = split_scope(group)
        scope = " ".join(part for part in (scope, tail) if part)
    operation = None
    for name, pattern in _OPERATIONS.items():
        prefix = re.match(rf"(?:{pattern}) (?:of (?:the )?)?", text, re.I)
        if prefix:
            operation = name
            text = text[prefix.end():]
            break
    # "Sales per hour" may be a single measured rate. Split only if no such field exists.
    if group is None and re.search(r" per ", text, re.I) and not business_columns(text, columns):
        text, group = re.split(r" per ", text, maxsplit=1, flags=re.I)
    if not operation and not rank and not (group and re.fullmatch(r"[\w-]+", text)):
        return None
    request = {"measure": text, "group": group, "operation": operation, "ascending": ascending, "limit": limit}
    if scope:
        request["scope"] = scope
    return request


def default_operation(column: str, unit: str | None = None) -> str | None:
    """A default is allowed only when the measure supports that interpretation."""
    terms = column_terms(column)
    # A pooled rate needs denominators. Stocks and unique populations may overlap.
    if unit in {"ratio", "percent"} or is_rate_name(column) or terms & {
        "per", "average", "avg", "mean", "median", "balance", "inventory", "stock", "active",
        "unique", "distinct", "cumulative", "growth", "margin", "остаток", "доля", "рост",
        "snapshot", "remaining", "outstanding", "running", "ytd", "mtd", "budget", "reserve",
        "бюджет", "резерв", "mrr", "arr", "arpu", "aov", "target", "threshold",
        "nights", "ночей", "ночи",
    }:
        return None
    if terms & {"price", "score", "rating", "temperature", "age", "speed", "duration",
                "hours", "minutes", "seconds", "цена", "оценка", "возраст", "температура"}:
        return "mean"
    if terms == {"basket", "value"}:
        return "mean"
    if financial_concept(column) or is_count_name(column) or terms & {
        "revenue", "sales", "profit", "spend", "quantity", "amount", "income", "expense", "expenses", "produced",
        "выручка", "продажи", "прибыль", "расходы", "сумма", "доход",
    }:
        return "sum"
    return None


def calculate(frame: pd.DataFrame, plan: dict) -> dict | None:
    """Compute only from complete, finite rows. Keep ties at the requested boundary."""
    if "scope" in plan or "condition" in plan or (plan["operation"] == "business" and "input_unit" not in plan):
        return None  # Only the resolved plan may run.
    total = len(frame)
    if plan.get("filters"):
        frame = filter_rows(frame, plan["filters"])
    if plan["operation"] == "business":
        return calculate_business(frame, plan, total)
    if plan["operation"] in METRICS:
        return calculate_metric(frame, plan, total)
    measure, group = plan["measure"], plan["group"]
    values = pd.to_numeric(frame[measure], errors="coerce").astype(float)
    valid = values.notna() & values.abs().lt(float("inf"))
    if group:
        valid &= frame[group].notna() & frame[group].astype(str).str.strip().ne("")
    values = values[valid]
    if values.empty:
        return None
    operation = plan["operation"]
    if group:
        groups = values.groupby(frame.loc[valid, group], observed=True, sort=False)
        counts = groups.size()
        if len(counts) < 2 or counts.max() == 1:
            return None
        scores = groups.agg(operation).sort_values(ascending=plan["ascending"], kind="stable")
        if not scores.abs().lt(float("inf")).all():
            return None
        limit = min(plan["limit"] or len(scores), len(scores))
        boundary = scores.iloc[limit - 1]
        # Floating sums such as 0.1 + 0.2 and 0.3 represent the same amount.
        ties = sum(math.isclose(value, boundary, rel_tol=1e-14) for value in scores.iloc[limit:])
        selected = scores.iloc[:limit + ties]
        rows = [{"label": str(label), "value": float(value), "count": int(counts[label])}
                for label, value in selected.head(10).items()]
        selected_count = len(selected)
        group_count = len(scores)
    else:
        rows = [{"label": "", "value": float(values.agg(operation)), "count": len(values)}]
        selected_count = group_count = 1
    if not all(math.isfinite(row["value"]) for row in rows):
        return None
    return {**plan, "rows": rows, "used": len(values), "total": total, "matched": len(frame),
            "group_count": group_count, "selected_count": selected_count}
