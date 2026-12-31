"""Resolve the whole population of a descriptive question before doing arithmetic."""

from __future__ import annotations

import calendar
import math
import operator
import re
from datetime import date

import pandas as pd

from src.change_effect import as_times
from src.column_semantics import business_columns, measurement_scales
from src.semantic_contract import infer_column_unit


_LEAD = r"for|in|on|during|where|with|from|between|за|в|для|где|с|при|между"
# A physical unit belongs to the measure, unlike a place or period.
_START = re.compile(r"\s+(?!(?:in (?:milliseconds?|seconds?|minutes?|hours?|ms|km|kilometers|kilometres)"
                    r"|в (?:миллисекундах|км))\b)"
                    rf"(?=(?:{_LEAD})(?: |$))", re.I)
_NEXT = re.compile(rf"\s+(?=(?:and|и|{_LEAD})(?: |$))", re.I)
_ROWS = r"tickets?|shipments?|invoices?|transactions?|rows?|orders?|records?|заявок|заказов|строк"
_MONTHS = {name: index for index, names in enumerate((
    "january jan январь января январе", "february feb февраль февраля феврале",
    "march mar март марта марте", "april apr апрель апреля апреле", "may май мая мае",
    "june jun июнь июня июне", "july jul июль июля июле", "august aug август августа августе",
    "september sep sept сентябрь сентября сентябре", "october oct октябрь октября октябре",
    "november nov ноябрь ноября ноябре", "december dec декабрь декабря декабре",
), 1) for name in names.split()}
_DATE = r"(?:\d{4}(?:-\d{2}(?:-\d{2})?)?|[a-zа-яё]+ \d{4})"
_SPAN = re.compile(rf"(?:from|с) ({_DATE}) (?:to|through|до|по) ({_DATE})"
                   rf"|(?:between|между) ({_DATE}) (?:and|и) ({_DATE})", re.I)
_OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "=": operator.eq}
_WORDS = {
    ">=": ("at least", "не менее", "не меньше", "≥"),
    "<=": ("at most", "не более", "не больше", "≤"),
    ">": ("more than", "greater than", "above", "over", "больше", "выше"),
    "<": ("less than", "below", "under", "меньше", "ниже"),
    "=": ("equals", "is", "равно"),
}
_SYMBOL = {word: op for op, words in _WORDS.items() for word in words}
_OP = r"(?:>=|<=|>|<|=|≥|≤|\b(?:" + "|".join(_SYMBOL) + r")\b)"
_NUMBER = r"[-+]?\d+(?:\.\d+)?%?"
_FIELD = r"[\w-]+(?: [\w-]+){0,7}"
_COMPARE = re.compile(rf"({_FIELD}) *({_OP}) *({_NUMBER})", re.I)
_MILLISECONDS = re.compile(rf"({_FIELD}) *({_OP}) *([-+]?\d+(?:\.\d+)?) (?:ms|milliseconds?|мс)", re.I)
_REVERSE = re.compile(rf"({_OP}) *({_NUMBER}) ({_FIELD})", re.I)
_EQUAL = re.compile(rf"({_FIELD}) *(=|!=| is | equals ) *(.+)", re.I)
_BOUNDS = re.compile(rf"({_FIELD}) (?:between|между) ({_NUMBER}) (?:and|и) ({_NUMBER})", re.I)


class FilterIssue(ValueError):
    def __init__(self, code="filter_unclear", **values):
        super().__init__(code)
        self.code = code
        self.values = values


def split_scope(text: str) -> tuple[str, str]:
    """Keep the unresolved suffix intact until column roles and values are available."""
    head, *tail = _START.split(text, maxsplit=1)
    return head.rstrip(","), tail[0] if tail else ""


def _period(text):
    """Inclusive calendar boundaries, including the final day of a month."""
    try:
        if " " in text:
            name, year = text.casefold().split()
            text = f"{year}-" + format(_MONTHS[name], "02d")
        parts = [int(n) for n in text.split("-")]
        year = parts[0]
        if len(parts) == 1:
            return date(year, 1, 1), date(year, 12, 31)
        if len(parts) == 2:
            return date(*parts, 1), date(*parts, calendar.monthrange(*parts)[1])
        return date(*parts), date(*parts)
    except (ValueError, KeyError) as error:
        raise FilterIssue() from error


def _column(roles, role, name=None):
    matches = business_columns(name, roles) if name is not None else [c for c in roles if roles[c] == role]
    if len(matches) != 1 or roles[matches[0]] != role:
        raise FilterIssue("filter_date" if role == "temporal" else "filter_unclear")
    return matches[0]


def _dates(roles, first, last, field=None):
    start, end = _period(first)[0], _period(last)[1]
    if end < start:
        raise FilterIssue()
    if field is None and first == last:
        axes = [c for c, role in roles.items() if role == "temporal"]
        if len(axes) > 1:
            raise FilterIssue("filter_date", columns=axes[:6], clause=first)
    return dict(column=_column(roles, "temporal", field), op="dates",
                start=start.isoformat(), end=end.isoformat())


def _category(frame, roles, phrase, field=None):
    """Accept exact labels only. A value in two fields needs a named field."""
    columns = ([_column(roles, "category", field)] if field else
               [c for c, role in roles.items() if role == "category"])
    choices = re.split(r" (?:or|или) ", phrase, flags=re.I)
    if len(choices) > 10:
        raise FilterIssue()
    selected = []
    for choice in choices:
        if field and selected:
            choice = re.sub(rf"^{re.escape(field)} *= *", "", choice, flags=re.I)
        options = []
        prefix, _, value = choice.partition(" ")
        fields = business_columns(prefix, roles) if value and not field else []
        for column in columns:
            candidates = {choice}
            if not field:
                bare = re.sub(r"^the ", "", choice, flags=re.I)
                candidates.add(re.sub(rf" (?:{re.escape(column)}|{_ROWS})$", "", bare, flags=re.I))
                if fields == [column]:
                    candidates.add(value)
            candidates = {v[1:-1] if v.startswith('"') and v.endswith('"') else v for v in candidates}
            allowed = {v.casefold() for v in candidates if v and not re.search(r'[<>=!"]', v)}
            labels = frame[column].dropna().astype(str).str.strip().unique()
            options.extend((column, label) for label in labels if label.casefold() in allowed)
        if len(options) > 1:
            columns = list(dict.fromkeys(c for c, _ in options))
            # Only qualify an exact, single label. Never narrow an OR or guess a spelling.
            exact = not field and len(choices) == 1 and len(columns) == len(options) and all(
                label.casefold() == choice.casefold() for _, label in options)
            raise FilterIssue("filter_ambiguous", columns=columns[:6], clause=choice if exact else "")
        if not options or (selected and selected[0][0] != options[0][0]):
            raise FilterIssue()
        selected.append(options[0])
    return dict(column=selected[0][0], op="in", values=[v for _, v in selected])


def _threshold(frame, roles, units, field, op, raw):
    column = _column(roles, "measure", field)
    unit = units.get(column) or infer_column_unit(frame, column, {"role": "measure", "is_numeric": True})
    if raw.endswith("%") != (unit in {"ratio", "percent"}):
        raise FilterIssue("filter_unit")
    value = float(raw.rstrip("%"))
    if not math.isfinite(value):
        raise FilterIssue()
    return dict(column=column, op=_SYMBOL.get(op.lower(), op), value=value / 100 if unit == "ratio" else value,
                label=raw)


def _condition(frame, roles, units, text, date_field=None):
    if re.fullmatch(_DATE, text, re.I):
        return _dates(roles, text, text, date_field)
    equality = _EQUAL.fullmatch(text)
    if equality and equality[2] != "!=" and re.fullmatch(_DATE, equality[3], re.I) and any(
            key.casefold() == equality[1].casefold() and role == "temporal" for key, role in roles.items()):
        return _dates(roles, equality[3], equality[3], equality[1])
    if timed := _MILLISECONDS.fullmatch(text):
        field, op, raw = timed.groups()
        matches = set()
        for name in (field, field + " ms", field + " milliseconds"):
            matches.update(c for c in business_columns(name, roles) if measurement_scales(c) == {"ms"})
        if len(matches) != 1:
            raise FilterIssue("filter_unit")
        return _threshold(frame, roles, units, matches.pop(), op, raw)
    if forward := _COMPARE.fullmatch(text):
        return _threshold(frame, roles, units, *forward.groups())
    if reverse := _REVERSE.fullmatch(text):
        op, raw, field = reverse.groups()
        return _threshold(frame, roles, units, field, op, raw)
    if equality:
        condition = _category(frame, roles, equality[3], equality[1])
        if equality[2] == "!=":
            if len(condition["values"]) > 1:
                raise FilterIssue()
            condition["op"] = "!="
        return condition
    return _category(frame, roles, text)


def resolve_filters(scope, frame, roles, units, *, date_field=None):
    """Parse a conjunction. Never recover a partial plan by skipping a clause."""
    if len(scope) > 512:
        raise FilterIssue()
    scope = re.sub(rf"^for (?:the )?(?:{_ROWS}) (?=with |where )", "", scope, flags=re.I)
    conditions = []
    ungrouped_or = False
    while scope:
        body = re.sub(r"^(?:for|in|on|during|where|with|за|в|для|где|с|при) ", "", scope, flags=re.I)
        span = _SPAN.match(scope)
        bounds = _BOUNDS.match(body)
        if span or bounds:
            if span:
                first, last = span.groups()[:2] if span[1] else span.groups()[2:]
                conditions.append(_dates(roles, first, last, date_field))
                rest = scope[span.end():]
            else:
                field, low, high = bounds.groups()
                conditions.append(_threshold(frame, roles, units, field, ">=", low))
                conditions.append(_threshold(frame, roles, units, field, "<=", high))
                rest = body[bounds.end():]
            if rest and not _NEXT.match(rest):
                raise FilterIssue()
            scope = rest.lstrip()
        else:
            clause, *tail = _NEXT.split(body, maxsplit=1)
            grouped = clause.startswith("(") and clause.endswith(")")
            if grouped:
                clause = clause[1:-1].strip()
            if "(" in clause or ")" in clause:
                raise FilterIssue()
            condition = _condition(frame, roles, units, clause, date_field)
            if not grouped and len(condition.get("values", [])) > 1:
                ungrouped_or = True
            conditions.append(condition)
            scope = tail[0] if tail else ""
        if len(conditions) > 8 or re.fullmatch(r"and|и", scope, re.I):
            raise FilterIssue()
        scope = re.sub(r"^(?:and|и) ", "", scope, flags=re.I)
    if len(conditions) > 1 and ungrouped_or:
        raise FilterIssue()  # An unparenthesized mix of AND and OR has uncertain scope.
    return conditions


def filter_mask(frame, conditions):
    """Apply only bound predicates, never expressions supplied by the user."""
    mask = pd.Series(True, index=frame.index)
    for condition in conditions:
        column, op = condition["column"], condition["op"]
        series = frame[column]
        if op == "dates":
            first, last = condition["start"], condition["end"]
            try:
                if not pd.api.types.is_datetime64_any_dtype(series):
                    raw = series.dropna().astype(str).str.strip()
                    if raw.str.fullmatch(r"\d{4}(?:\.0)?").any() and (
                            not first.endswith("-01-01") or not last.endswith("-12-31")):
                        raise FilterIssue("filter_date")
                    if raw.str.fullmatch(r"\d{4}-\d{2}").any() and (
                            not first.endswith("-01") or last != _period(last[:7])[1].isoformat()):
                        raise FilterIssue("filter_date")
                days = as_times(series).dt.strftime("%Y-%m-%d")
            except (TypeError, ValueError, AttributeError) as error:
                raise FilterIssue("filter_date") from error
            valid = days.dropna()
            if valid.empty or (series.notna() & days.isna()).any():
                raise FilterIssue("filter_date")
            if last < valid.min() or first > valid.max():
                raise FilterIssue("period_outside", column=column, first=valid.min(), last=valid.max(),
                                  asked=[first] if first == last else [f"{first} – {last}"])
            mask &= days.between(first, last)
        elif op in {"in", "!="}:
            labels = series.astype(str).str.strip()
            matches = labels.isin(condition["values"])
            mask &= series.notna() & labels.ne("") & (matches if op == "in" else ~matches)
        else:
            numbers = pd.to_numeric(series, errors="coerce")
            mask &= numbers.abs().lt(math.inf) & _OPS[op](numbers, condition["value"])
    return mask.fillna(False)


def filter_rows(frame, conditions):
    return frame.loc[filter_mask(frame, conditions)]
