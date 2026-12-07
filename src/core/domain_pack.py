"""Domain packs: what a field's columns mean, which questions fit, and which checks it needs.

The statistics of an A/B test are the same for a shop and a clinic; the words,
the metrics, the ranges and the traps are not.  A domain pack is a settings
file (``src/domain_packs/<id>.json``), not code:

* a metric dictionary: column names in English and Russian, the kind of
  number (money, count, share, yes/no outcome), how it adds up (a sum, a
  mean, a ratio of two sums, or not at all), which direction is good, and its
  allowed range;
* column roles of the field (customer, order id, currency, segment);
* questions a person in the field asks, each tied to a catalog task and to
  what the data must have;
* the checks the field needs (mixed currencies, rates averaged over rows...).

This module reads and validates packs, recognises which pack fits a table and
which column is which metric, proposes the questions the table can answer
and runs the pack's checks.  It never changes the data; nothing here is
specific to one field.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.column_semantics import column_terms

from .catalog import TASKS

PACK_CONTRACT = "domain-pack-v1"
DOMAIN_CONTRACT = "domain-v1"
PACK_DIR = Path(__file__).resolve().parents[1] / "domain_packs"

KINDS = ("money", "count", "share", "outcome")
AGGREGATES = ("sum", "mean", "ratio", "none")
DIRECTIONS = ("up", "down", "neutral")
ROLES = ("customer", "order_id", "currency", "segment", "product")
CHECKS = ("mixed_currency", "duplicate_ids", "range", "ratio_of_sums", "part_exceeds_whole", "negative_values")
QUESTION_TASKS = tuple(TASKS) + ("forecast",)
NEEDS = ("time", "no_time", "segment", "experiment", "no_experiment", "change")
MAX_SUGGESTIONS = 6
SEGMENT_LEVELS = (2, 8)  # the segment engine compares 2 to 8 segments
_PERCENT_TERMS = frozenset({"percentage", "percent", "pct", "rate", "ratio", "share"})
RATIO_TOLERANCE = 0.05  # an average of a rate this far from the ratio of totals is worth a warning


class PackError(ValueError):
    """A domain pack file does not follow the pack format."""


@dataclass(frozen=True)
class Metric:
    id: str
    title: str
    kind: str
    direction: str
    names: Tuple[str, ...]
    aggregate: str = "sum"
    core: bool = False
    numerator: Optional[str] = None
    denominator: Optional[str] = None
    min: Optional[float] = None
    max: Optional[float] = None
    allow_negative: Optional[str] = None
    question: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Pack:
    id: str
    title: str
    version: int
    description: str
    words: Mapping[str, Sequence[str]]
    activation: Mapping[str, int]
    metrics: Tuple[Metric, ...]
    roles: Mapping[str, Tuple[str, ...]]
    questions: Tuple[Mapping[str, Any], ...]
    checks: Tuple[str, ...]
    derived: Tuple[Mapping[str, Any], ...] = ()
    contract: str = field(default=PACK_CONTRACT)

    def metric(self, metric_id: str) -> Metric:
        return next(item for item in self.metrics if item.id == metric_id)


def _strings(value: Any, where: str) -> Tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise PackError(f"{where}: a list of non-empty strings")
    return tuple(item.strip().lower() for item in value)


def parse_pack(data: Mapping[str, Any]) -> Pack:
    """A pack from its JSON, or PackError naming the first problem."""
    for key in ("id", "title", "version", "metrics", "questions", "checks"):
        if key not in data:
            raise PackError(f"missing {key!r}")
    metrics = []
    for raw in data["metrics"]:
        where = f"metric {raw.get('id')!r}"
        unknown = set(raw) - set(Metric.__dataclass_fields__)
        if unknown:
            raise PackError(f"{where}: unknown fields {sorted(unknown)}")
        if raw.get("kind") not in KINDS or raw.get("direction") not in DIRECTIONS:
            raise PackError(f"{where}: kind must be one of {KINDS} and direction one of {DIRECTIONS}")
        if raw.get("aggregate", "sum") not in AGGREGATES:
            raise PackError(f"{where}: aggregate must be one of {AGGREGATES}")
        for pattern in raw.get("question", []):
            re.compile(pattern)
        metrics.append(Metric(**{**raw, "names": _strings(raw.get("names"), where),
                                 "question": tuple(raw.get("question", ()))}))
    ids = [metric.id for metric in metrics]
    if len(set(ids)) != len(ids):
        raise PackError("metric ids must be unique")
    for metric in metrics:
        if (metric.numerator is None) != (metric.denominator is None):
            raise PackError(f"metric {metric.id!r}: a ratio has both a numerator and a denominator")
        for part in (metric.numerator, metric.denominator):
            if part is not None and part not in ids:
                raise PackError(f"metric {metric.id!r}: unknown metric {part!r}")
    roles = {role: _strings(names, f"role {role!r}") for role, names in (data.get("roles") or {}).items()}
    if set(roles) - set(ROLES):
        raise PackError(f"unknown roles {sorted(set(roles) - set(ROLES))}")
    for question in data["questions"]:
        if question.get("task") not in QUESTION_TASKS:
            raise PackError(f"question {question.get('en')!r}: unknown task {question.get('task')!r}")
        if not question.get("en") or not question.get("ru"):
            raise PackError("every question has English and Russian text")
        for need in question.get("needs", []):
            if not (need in NEEDS or (need.startswith("metric:") and set(need[7:].split("|")) <= set(ids))):
                raise PackError(f"question {question['en']!r}: unknown need {need!r}")
    for rule in data.get("derived", []):
        parts = rule.get("product_of") or rule.get("ratio_of")
        if rule.get("metric") not in ids or not parts or len(parts) != 2 or set(parts) - set(ids):
            raise PackError(f"derived metric {rule.get('metric')!r}: a known metric from two known metrics")
    if set(data["checks"]) - set(CHECKS):
        raise PackError(f"unknown checks {sorted(set(data['checks']) - set(CHECKS))}")
    return Pack(id=str(data["id"]), title=str(data["title"]), version=int(data["version"]),
                description=str(data.get("description") or ""), words=dict(data.get("words") or {}),
                activation=dict(data.get("activation") or {"core_metrics": 1, "any_metrics": 2}),
                metrics=tuple(metrics), roles=roles, questions=tuple(data["questions"]),
                checks=tuple(data["checks"]), derived=tuple(data.get("derived", ())))


def load_packs(directory: Path = PACK_DIR) -> Dict[str, Pack]:
    packs = {}
    for path in sorted(directory.glob("*.json")):
        pack = parse_pack(json.loads(path.read_text(encoding="utf-8")))
        packs[pack.id] = pack
    return packs


PACKS = load_packs()


# ------------------------------------------------------------- recognising

def _normal(column: Any) -> str:
    """Lower case, camel case split, every run of other characters one underscore: 'AvgOrderValue' -> 'avg_order_value'."""
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(column)).lower()
    return re.sub(r"[^0-9a-zа-яё]+", "_", split).strip("_")


_ROLE_SUFFIXES = ("", "_id", "_name", "_code", "_type", "_no")


def _role_match(column: Any, names: Sequence[str]) -> Optional[Tuple[int, int]]:
    """A role needs the whole name ('channel', 'device_type'), not one word of it ('DeviceProtection')."""
    normal = _normal(column)
    for name in names:
        if any(normal == name + suffix for suffix in _ROLE_SUFFIXES):
            return (1 if normal == name else 0, len(name.split("_")))
    return None


def _name_score(column: Any, names: Sequence[str]) -> Optional[Tuple[int, int]]:
    """How well a column name matches a list of names: (exact, words in the name), or None."""
    normal, terms = _normal(column), column_terms(column)
    best = None
    for name in names:
        if name.endswith("*"):
            hit = any(term.startswith(name[:-1]) for term in terms)
            score = (0, 1)
        else:
            parts = set(name.split("_"))
            hit = normal == name or parts <= terms
            score = (1 if normal == name else 0, len(parts))
        if hit and (best is None or score > best):
            best = score
    return best


def _numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def _fits(metric: Metric, values: pd.Series) -> Optional[str]:
    """Why a column cannot be this metric, or None when it can."""
    present = values.dropna()
    if present.empty:
        return "the column is empty"
    if metric.kind == "outcome":
        return None if present.nunique() == 2 else "a yes/no outcome has exactly two values"
    numbers = _numeric(present)
    if numbers.notna().mean() < 0.9:
        return "the column is not numeric"
    return None


def detect_domain(frame: pd.DataFrame, profile: Optional[Mapping[str, Any]] = None,
                  packs: Optional[Mapping[str, Pack]] = None) -> Dict[str, Any]:
    """Which pack fits the table, which column is which metric and role, and why."""
    packs = PACKS if packs is None else packs
    roles = (profile or {}).get("roles") or {}
    best: Optional[Dict[str, Any]] = None
    for pack in packs.values():
        result = _match(pack, frame, roles)
        rank = (result["active"], result["core"], len(result["metrics"]))
        if best is None or rank > best["_rank"]:
            best = {**result, "_rank": rank}
    if best is None or not best["active"]:
        return {"contract": DOMAIN_CONTRACT, "pack": None, "title": None, "metrics": [], "roles": {},
                "rejected": (best or {}).get("rejected", []),
                "reasons": ["No domain pack fits: the column names do not match a field's metrics."]}
    best.pop("_rank")
    return best


def _match(pack: Pack, frame: pd.DataFrame, roles: Mapping[str, str]) -> Dict[str, Any]:
    matched_roles: Dict[str, List[str]] = {}
    role_columns = set()
    for column in frame.columns:
        scores = [(score, role) for role, names in pack.roles.items()
                  if (score := _role_match(column, names)) is not None]
        if scores:
            role = max(scores)[1]
            matched_roles.setdefault(role, []).append(str(column))
            if role != "segment":
                role_columns.add(str(column))
    metrics, rejected = [], []
    for column in frame.columns:
        if str(column) in role_columns or roles.get(str(column)) in {"identifier", "temporal"}:
            continue
        percent = bool(column_terms(column) & _PERCENT_TERMS)  # "Unit Price Discount Pct" is a share, not a price
        scores = [(score, metric) for metric in pack.metrics
                  if (score := _name_score(column, metric.names)) is not None
                  and not (percent and metric.kind in {"money", "count"})]
        if not scores:
            continue
        metric = max(scores, key=lambda item: item[0])[1]
        problem = _fits(metric, frame[column])
        if problem:
            rejected.append({"column": str(column), "metric": metric.id, "reason": problem})
            continue
        metrics.append({"column": str(column), "metric": metric.id, "title": metric.title, "kind": metric.kind,
                        "direction": metric.direction, "core": metric.core})
    core = len({item["metric"] for item in metrics if item["core"]})
    distinct = len({item["metric"] for item in metrics})
    active = core >= int(pack.activation.get("core_metrics", 1)) or distinct >= int(pack.activation.get("any_metrics", 2))
    reasons = [f"'{item['column']}' reads as {item['title']}." for item in metrics]
    return {"contract": DOMAIN_CONTRACT, "pack": pack.id if active else None, "title": pack.title, "active": active,
            "core": core, "metrics": metrics, "roles": matched_roles, "rejected": rejected, "reasons": reasons}


def columns_of(domain: Mapping[str, Any], *metric_ids: str) -> List[str]:
    """Columns recognised as any of these metrics, in the order the ids are given."""
    found = []
    for metric_id in metric_ids:
        found.extend(item["column"] for item in domain.get("metrics") or [] if item["metric"] == metric_id)
    return found


def directions(domain: Mapping[str, Any]) -> Dict[str, str]:
    """Column -> 'up' or 'down' for the metrics whose good direction the pack knows."""
    return {item["column"]: item["direction"] for item in domain.get("metrics") or []
            if item.get("direction") in {"up", "down"}}


def target_for_question(domain: Mapping[str, Any], question: str) -> Optional[Tuple[str, str]]:
    """The outcome column a question asks about in the pack's words ("who will churn" -> churned), with the metric."""
    pack = PACKS.get(str(domain.get("pack")))
    if pack is None or not question:
        return None
    for metric in pack.metrics:
        if metric.kind != "outcome" or not metric.question:
            continue
        if any(re.search(pattern, question, re.IGNORECASE) for pattern in metric.question):
            columns = columns_of(domain, metric.id)
            if columns:
                return columns[0], metric.title
    return None


# -------------------------------------------------------------- questions

def _segments(frame: pd.DataFrame, domain: Mapping[str, Any]) -> List[str]:
    low, high = SEGMENT_LEVELS
    return [column for column in (domain.get("roles") or {}).get("segment", [])
            if column in frame.columns and low <= frame[column].nunique(dropna=True) <= high]


def suggest_questions(domain: Mapping[str, Any], profile: Mapping[str, Any], frame: pd.DataFrame,
                      language: str = "en") -> List[Dict[str, Any]]:
    """The pack's questions this table can answer, with its own column names filled in."""
    pack = PACKS.get(str(domain.get("pack")))
    if pack is None:
        return []
    time = (profile.get("time") or {}).get("kind") == "date"
    experiment = bool(profile.get("experiment")) and not (profile.get("experiment") or {}).get("ran_at_different_times")
    have = {"time": time, "no_time": not time, "experiment": experiment, "no_experiment": not experiment,
            "change": bool(profile.get("change")), "segment": bool(_segments(frame, domain))}
    suggestions = []
    for question in pack.questions:
        values: Dict[str, str] = {}
        ok = True
        for need in question.get("needs", []):
            if need.startswith("metric:"):
                columns = columns_of(domain, *need[7:].split("|"))
                ok = ok and bool(columns)
                if columns:
                    values.setdefault("metric", columns[0])
            else:
                ok = ok and have[need]
        if not ok:
            continue
        segments = _segments(frame, domain)
        if segments:
            values["segment"] = segments[0]
        text = str(question["ru" if language == "ru" else "en"]).format(**values)
        suggestions.append({"text": text, "task": question["task"], "metric": values.get("metric")})
    return suggestions[:MAX_SUGGESTIONS]


# ----------------------------------------------------------------- checks

def _share(count: int, total: int) -> str:
    return f"{count / total:.1%}" if total else "0%"


def _check(check_id: str, status: str, title: str, detail: str = "", action: str = "") -> Dict[str, str]:
    return {"id": check_id, "status": status, "title": title, "detail": detail, "action": action}


def _scaled(values: pd.Series, metric: Metric) -> Tuple[pd.Series, bool]:
    """A share stored in percent (0 to 100) is read as 0 to 1."""
    numbers = _numeric(values)
    percent = metric.kind == "share" and metric.max == 1 and numbers.max(skipna=True) > 1 \
        and numbers.min(skipna=True) >= 0 and numbers.max(skipna=True) <= 100
    return (numbers / 100 if percent else numbers), percent


def run_checks(domain: Mapping[str, Any], frame: pd.DataFrame) -> List[Dict[str, str]]:
    """The pack's checks on this table; each one passed, a warning, or failed."""
    pack = PACKS.get(str(domain.get("pack")))
    if pack is None:
        return []
    results: List[Dict[str, str]] = []
    roles = domain.get("roles") or {}
    by_metric = {metric.id: columns_of(domain, metric.id) for metric in pack.metrics}
    money = [column for metric in pack.metrics if metric.kind == "money" and metric.aggregate == "sum"
             for column in by_metric[metric.id]]

    if "mixed_currency" in pack.checks:
        for column in roles.get("currency", []):
            codes = sorted(str(value) for value in frame[column].dropna().unique())
            if len(codes) > 1 and money:
                results.append(_check(
                    "mixed_currency", "failed", f"Amounts in {len(codes)} currencies are added together",
                    f"'{column}' holds {', '.join(codes[:5])}; totals of {', '.join(money)} add them as if they "
                    "were one currency.",
                    "Convert the amounts to one currency, or analyse one currency at a time."))
            elif money:
                results.append(_check("mixed_currency", "passed", "One currency", f"'{column}': {codes[0] if codes else 'none'}."))

    if "duplicate_ids" in pack.checks:
        for column in roles.get("order_id", []):
            repeated = int(frame[column].dropna().duplicated().sum())
            lines = bool(roles.get("product"))
            if repeated and not lines:
                results.append(_check(
                    "duplicate_ids", "warning", "Some orders appear more than once",
                    f"{repeated} rows repeat an order id in '{column}' ({_share(repeated, len(frame))} of rows).",
                    "If each row is one order, remove the repeats before adding up; if each row is one item of an "
                    "order, this is expected."))
            else:
                results.append(_check("duplicate_ids", "passed", "Order ids",
                                      "Rows are items of orders." if repeated else f"Every id in '{column}' is unique."))

    if "range" in pack.checks:
        for metric in pack.metrics:
            for column in by_metric[metric.id]:
                if metric.kind == "outcome":
                    continue
                numbers, percent = _scaled(frame[column], metric)
                low = metric.min if metric.allow_negative is None else None
                below = int((numbers < low).sum()) if low is not None else 0
                above = int((numbers > metric.max).sum()) if metric.max is not None else 0
                if below or above:
                    parts = ([f"{below} below {low:g}"] if below else []) + ([f"{above} above {metric.max:g}"] if above else [])
                    results.append(_check(
                        "range", "warning", f"Impossible values of {metric.title}",
                        f"'{column}': {' and '.join(parts)}" + (" (read as percent)" if percent else "") + ".",
                        f"Check how '{column}' is recorded; a {metric.title} cannot take these values."))
                elif percent:
                    results.append(_check("range", "passed", f"{metric.title.capitalize()} in percent",
                                          f"'{column}' is recorded from 0 to 100 and read as a percentage."))

    if "negative_values" in pack.checks:
        for metric in pack.metrics:
            if metric.allow_negative is None:
                continue
            for column in by_metric[metric.id]:
                negative = int((_numeric(frame[column]) < 0).sum())
                if negative:
                    results.append(_check(
                        "negative_values", "warning", f"Negative {metric.title}",
                        f"{negative} rows of '{column}' ({_share(negative, len(frame))}) are below zero, probably "
                        f"{metric.allow_negative}; totals are net of them.",
                        f"Keep {metric.allow_negative} if you want net totals; filter them out for gross totals."))

    for metric in pack.metrics:
        if metric.numerator is None:
            continue
        parts = by_metric[metric.numerator][:1], by_metric[metric.denominator][:1]
        if not all(parts):
            continue
        numerator, denominator = parts[0][0], parts[1][0]
        top, bottom = _numeric(frame[numerator]), _numeric(frame[denominator])
        if "part_exceeds_whole" in pack.checks and metric.kind == "share":
            over = int((top > bottom).sum())
            results.append(_check(
                "part_exceeds_whole", "warning" if over else "passed",
                f"More {pack.metric(metric.numerator).title} than {pack.metric(metric.denominator).title}" if over
                else f"{pack.metric(metric.numerator).title.capitalize()} within {pack.metric(metric.denominator).title}",
                f"{over} rows have '{numerator}' above '{denominator}'." if over else
                f"'{numerator}' never exceeds '{denominator}'.",
                "Check that both columns count the same thing over the same period." if over else ""))
        if "ratio_of_sums" in pack.checks:
            total = float(top.sum()) / float(bottom.sum()) if float(bottom.sum()) else None
            for column in by_metric[metric.id]:
                values, _ = _scaled(frame[column], metric)
                average = float(values.mean())
                if total is None or not np.isfinite(average):
                    continue
                gap = abs(average - total) / abs(total) if total else 0.0
                form = (lambda value: f"{value:.2%}") if metric.kind == "share" else (lambda value: f"{value:,.2f}")
                if gap > RATIO_TOLERANCE:
                    results.append(_check(
                        "ratio_of_sums", "warning", f"An average of {metric.title} misstates the total",
                        f"The average of '{column}' over rows is {form(average)}, but total '{numerator}' / total "
                        f"'{denominator}' is {form(total)}: an average of rates gives a small row the weight of a "
                        "large one.",
                        f"Report {metric.title} as total '{numerator}' divided by total '{denominator}'."))
                else:
                    results.append(_check("ratio_of_sums", "passed", f"{metric.title.capitalize()} adds up",
                                          f"The average of '{column}' is within {RATIO_TOLERANCE:.0%} of the ratio "
                                          "of totals."))
    return results


def derivable(domain: Mapping[str, Any]) -> List[str]:
    """Metrics of the field that the table lacks but can compute from two of its columns."""
    pack = PACKS.get(str(domain.get("pack")))
    if pack is None:
        return []
    notes = []
    for rule in pack.derived:
        if columns_of(domain, rule["metric"]):
            continue
        first, second = (columns_of(domain, part) for part in rule.get("product_of") or rule["ratio_of"])
        if first and second:
            sign = "×" if rule.get("product_of") else "÷"
            notes.append(f"There is no {pack.metric(rule['metric']).title} column; it is '{first[0]}' {sign} "
                         f"'{second[0]}' for each row" + ("." if rule.get("product_of") else
                                                           ", added up over rows before dividing."))
    return notes


def apply_domain(frame: pd.DataFrame, profile: Mapping[str, Any], question: str = "") -> Dict[str, Any]:
    """Detect the pack, run its checks and propose questions, in the language of the question."""
    domain = detect_domain(frame, profile)
    if domain.get("pack") is None:
        return domain
    language = "ru" if re.search(r"[а-яё]", question or "", re.IGNORECASE) else "en"
    checks = run_checks(domain, frame)
    return {**domain, "checks": checks, "language": language, "notes": derivable(domain),
            "suggestions": suggest_questions(domain, profile, frame, language)}


def safe_apply_domain(frame: pd.DataFrame, profile: Mapping[str, Any], question: str = "") -> Dict[str, Any]:
    """``apply_domain`` for the dashboard: a failure gives no pack, not a broken upload."""
    try:
        return apply_domain(frame, profile, question)
    except Exception as error:  # noqa: BLE001 - the dashboard must still render
        return {"contract": DOMAIN_CONTRACT, "pack": None, "title": None, "metrics": [], "roles": {},
                "reasons": [f"The domain pack failed: {type(error).__name__}: {error}"], "error": True}
