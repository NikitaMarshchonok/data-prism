"""Reconcile a question about a change in revenue to the rows of two calendar months."""

from __future__ import annotations

import re
from decimal import Decimal, DecimalException

import pandas as pd

from src.change_effect import as_times
from src.column_semantics import column_terms, named_columns
from src.question_check import CONTRACT, MAX_OPTIONS, calculation_columns, language_of, same_stem, word_variants
from src.revenue_factors import attach_factors, count_totals, scenario_bases
from src.revenue_scenarios import parse_scenario, simulate

from .driver_analysis import MAX_DIMENSION_CARDINALITY, decompose_sum


_MEASURE = re.compile(r"\b(?:(?:net|gross|monthly|total|чист\w*|валов\w*) )?(?:\w*revenue|выручк\w*)\b", re.I)
_MOVEMENT = re.compile(
    r"\b(?:drop\w*|fall\w*|fell|declin\w*|decreas\w*|down|dip\w*|lost|loss\w*|chang\w*|grew|grow\w*|rose|rise|"
    r"increas\w*|упал\w*|паден\w*|сни[зж]\w*|просе\w*|сокра\w*|измен\w*|вырос\w*|рост\w*)\b", re.I)
_FACTOR = re.compile(
    r"\b(?:(?:each|every|which|by|како\w*|кажд\w+|по)\s+)?"
    r"(?:factors?|drivers?|order volume|number of orders|orders?|average order value|aov|basket size|"
    r"unit price|units(?: sold)?|prices?|volume|quantity|traffic|visits?|sessions?|conversion(?: rate)?|"
    r"фактор\w*|количеств\w* заказ\w*|заказ\w*|средн\w* чек\w*|цен[аыуеой]*|объ[её]м\w* продаж\w*|"
    r"трафик\w*|визит\w*|конверси\w*)\b", re.I)
_GROUP = re.compile(
    r"\b(?:by|across|per|for each|each|по(?! сравнени)|в разрезе|вклад(?:а)?(?! в | внес)|кажд\w+|which|каки\w*)\s+"
    r"(?:(?:each|every|the|кажд\w+|всех)\s+)?(?P<name>(?:customer segments?|acquisition channels?|[\w-]+))", re.I)
_SEGMENT = re.compile(r"\b(?:segments?|сегмент\w*)\b", re.I)
_MONTHS = (
    "jan(?:uary)?|январ[ьяе]", "feb(?:ruary)?|феврал[ьяе]", "mar(?:ch)?|март[ае]?",
    "apr(?:il)?|апрел[ьяе]", "may|ма[йея]", "jun(?:e)?|июн[ьяе]", "jul(?:y)?|июл[ьяе]",
    "aug(?:ust)?|август[ае]?", "sep(?:t(?:ember)?)?|сентябр[ьяе]", "oct(?:ober)?|октябр[ьяе]",
    "nov(?:ember)?|ноябр[ьяе]", "dec(?:ember)?|декабр[ьяе]",
)
_MONTH = re.compile(r"\b(?:(?P<iso>\d{4}-(?:0[1-9]|1[0-2]))|(?P<name>" + "|".join(_MONTHS)
                    + r")(?:\s+(?P<year>\d{4}))?)\b", re.I)
_LATEST = re.compile(r"\b(?:(?:last|latest|previous)(?: full| complete)? month|"
                     r"(?:прошл|последн|предыдущ)\w* (?:полн\w* )?месяц\w*)\b", re.I)
_YOY = re.compile(r"\b(?:yoy|year[- ]over[- ]year|same month last year|год к году|год назад)\b", re.I)
# Only grammatical glue is allowed after consuming metric, dimension and periods.
# A remaining location, filter, second dimension or different time unit needs clarification.
_GLUE = re.compile(
    r"\b(?:why|did|does|has|have|our|the|a|in|from|to|vs|versus|and|with|between|compared|against|during|"
    r"what|which|how|much|went|go|was|is|of|for|each|every|by|please|show|me|explain|break|it|down|"
    r"within|inside|monetary|money|terms|split|into|decompose|between|versus|vs|fewer|lower|"
    r"breakdown|drove|drive|behind|caused|contribut\w*|accounted|most|biggest|largest|numbers?|figures?|amounts?|"
    r"почему|объясни\w*|разбер\w*|разложи|покажи\w*|како\w*|каки\w*|сколько|из-за|чего|что|"
    r"нас|наша|за|на|у|в|во|с|со|от|до|к|и|по|вклад\w*|вн[её]с\w*|кажд\w*|больше|всего|"
    r"внутри|сч[её]т|деньгах|денежн\w*|выражении|разбей|долю|"
    r"сравнению|сравнении|относительно|разрезе|конкретн\w*|цифр\w*|сумм\w*|наибольш\w*|года|г)\b", re.I)


def _issue(code, *, options=(), **values):
    clarify = {"revenue_scope", "group_column", "ambiguous_measure", "confirm_column", "scenario_scope", "scenario_overlap"}
    status = "ask" if code in clarify else "stop"
    item = {"code": code, "kind": status, "values": values, "options": list(options)[:MAX_OPTIONS]}
    return {"contract": CONTRACT, "status": status, "codes": [code], "items": [item]}


def _choices(question, match, names):
    start, end = len(question), len(question)
    if match:
        start, end = match.span("name") if "name" in match.groupdict() else match.span()
    prefix = "" if match else (" по " if language_of(question) == "ru" else " by ")
    return [{"label": name, "question": question[:start] + prefix + name + question[end:]} for name in names]


def _months(question, dates, *, latest_only=False):
    """Use dataset time, never the server clock. Do not skip a gap to find a better-looking pair."""
    periods = dates.dt.to_period("M")
    days = dates.dt.normalize()
    monthly = bool(days.dt.is_month_start.all() or days.dt.is_month_end.all())
    latest = periods.max()
    if not monthly and not days.max().is_month_end:
        latest -= 1
    if latest_only:
        if days[periods == latest].nunique() != (1 if monthly else latest.days_in_month):
            return _issue("revenue_coverage", month=str(latest))
        return latest
    named = []
    for match in _MONTH.finditer(question):
        if match["iso"]:
            year, month = map(int, match["iso"].split("-"))
            if not year:
                return None
            named.append(pd.Period(year=year, month=month, freq="M"))
            continue
        month = next(i for i, pattern in enumerate(_MONTHS, 1) if re.fullmatch(pattern, match["name"], re.I))
        years = periods[periods.dt.month == month].dt.year.unique()
        if not match["year"] and len(years) != 1:
            return None
        named.append(pd.Period(year=int(match["year"] or years[0]), month=month, freq="M"))
    yearly = bool(_YOY.search(question))
    if len(named) > 2 or (len(named) == 2 and yearly) or (named and _LATEST.search(question)):
        return None
    current = max(named) if named else latest
    prior = min(named) if len(named) == 2 else current - (12 if yearly else 1)
    if prior == current:
        return None
    for period in (prior, current):
        seen = days[periods == period].nunique()
        if seen != (1 if monthly else period.days_in_month):
            return _issue("revenue_coverage", month=str(period))
    return prior, current


def _amounts(frame, metric, group, periods, month, selected):
    # Sum in minor units. Reject values with unresolved precision and overflow
    # before passing integer cents to the shared additive decomposition.
    labels = (frame.loc[selected, group].astype("string").str.strip() if group else
              pd.Series("", index=month[selected].index, dtype="string"))
    missing = "(missing)"
    known = set(labels.dropna())
    while missing in known:
        missing = "(" + missing + ")"
    labels = labels.fillna(missing).replace("", missing)
    if labels.nunique() > MAX_DIMENSION_CARDINALITY:
        return _issue("revenue_groups", limit=MAX_DIMENSION_CARDINALITY)
    sums = {period: {} for period in periods}
    magnitude = 0
    try:
        for period, label, raw in zip(month[selected], labels, frame.loc[selected, metric]):
            amount = Decimal(str(raw)) * 100
            if not amount.is_finite() or abs(amount) > 2**52 or abs(amount - round(amount)) > Decimal("0.000001"):
                return _issue("revenue_amounts", column=metric)
            cents = round(amount)
            magnitude += abs(cents)
            sums[period][label] = sums[period].get(label, 0) + cents
    except (DecimalException, ValueError, OverflowError):
        return _issue("revenue_amounts", column=metric)
    if magnitude > 2**52:
        return _issue("revenue_amounts", column=metric)
    return sums, labels


def _breakdown(frame, dates, metric, group, periods, roles, profiles):
    before, after = periods
    month = dates.dt.to_period("M")
    selected = month.isin(periods)
    amounts = _amounts(frame, metric, group, periods, month, selected)
    if isinstance(amounts, dict):
        return amounts
    sums, labels = amounts
    split = decompose_sum(sums[before], sums[after])
    rows = sorted(split["segments"], key=lambda row: row["contribution"])
    losses = -sum(row["contribution"] for row in rows if row["contribution"] < 0)
    gains = sum(row["contribution"] for row in rows if row["contribution"] > 0)
    for row in rows:
        row["loss_share"] = -row["contribution"] / losses if row["contribution"] < 0 else None
        row["absent_before"] = row["segment"] not in sums[before]
        row["absent_after"] = row["segment"] not in sums[after]
        for key in ("before", "after", "contribution"):
            row[key] /= 100
    answer = {
        "operation": "revenue_change", "measure": metric, "group": group, "time": dates.name,
        "prior": str(before), "current": str(after), "rows": rows, "used": int(selected.sum()),
        "before": split["before"] / 100, "after": split["after"] / 100, "change": split["change"] / 100,
        "losses": losses / 100, "gains": gains / 100,
        "relative_change": split["change"] / split["before"] if split["before"] > 0 and split["after"] >= 0 else None,
    }
    if before.days_in_month != after.days_in_month and dates.dt.normalize().nunique() > month.nunique():
        answer["daily"] = [answer["before"] / before.days_in_month, answer["after"] / after.days_in_month]
    attach_factors(answer, frame.loc[selected], labels, month[selected], sums, roles, profiles or {})
    return {"contract": CONTRACT, "status": "answer", "items": [], "codes": [], "direct_answer": answer}


def revenue_change(frame, question, profile, domain, profiles=None):
    """Return a reviewed monthly comparison, a clarification, or None for the ordinary driver report."""
    question = " ".join(question.split()).rstrip("?.!")
    question = re.sub(r"(?<=\w)['’]s\b", "", question)
    metric_match = _MEASURE.search(question)
    if not metric_match or not _MOVEMENT.search(question):
        return None
    roles = profile.get("roles") or {}
    groups = [name for name, role in roles.items() if role == "category"
              and not column_terms(name) & {"currency", "валюта"}]
    group_match = next((m for m in _GROUP.finditer(question)
                        if not _MONTH.fullmatch(m["name"]) and not _FACTOR.fullmatch(m["name"])), None)
    group_match = group_match or _SEGMENT.search(question)
    if not group_match and not (_MONTH.search(question) or _LATEST.search(question) or _YOY.search(question)):
        if not (len(groups) == 1 or any("segment" in column_terms(g) for g in groups)):
            return None
        if re.search(r"\b(?:period|период\w*)\b", question, re.I):
            return None

    metric = revenue_measure(frame, question, metric_match, roles, profiles, domain)
    if isinstance(metric, dict):
        return metric
    return _by_group(frame, question, group_match, groups, profile, profiles, metric)


def revenue_measure(frame, question, metric_match, roles, profiles, domain):
    phrase = metric_match.group() if metric_match else "Revenue"
    # "Monthly" and "total" can describe the breakdown itself. Respect a literal field first.
    if phrase.casefold() in {"monthly revenue", "total revenue"} and not named_columns(phrase, roles):
        phrase = "Revenue"
    matches, usable = calculation_columns(phrase, list(roles))
    candidates = [name for name in matches if roles[name] == "measure"
                  and any(t == "revenue" or t.startswith("выручк") for t in column_terms(name))
                  and not column_terms(name) & {"rate", "per", "avg", "average", "share", "pct", "ratio",
                                                "growth", "percent", "margin", "доля", "рост", "средняя"}]
    if not candidates:
        return _issue("revenue_metric")
    if len(matches) != 1:
        if not metric_match:
            return _issue("ambiguous_measure", phrase="revenue", columns=candidates)
        return _issue("ambiguous_measure", phrase=metric_match.group(), columns=candidates,
                      options=_choices(question, metric_match, candidates))
    metric = candidates[0]
    if not usable:
        if not metric_match:
            return _issue("revenue_metric")
        return _issue("confirm_column", phrase=phrase, column=metric,
                      options=_choices(question, metric_match, candidates))
    if ((profiles or {}).get(metric) or {}).get("unit") in {"ratio", "percent"}:
        return _issue("sum_rate")
    if any(c["id"] == "mixed_currency" and c["status"] == "failed" for c in domain.get("checks", [])):
        return _issue("mixed_currency")
    for name in frame.columns:
        if column_terms(name) & {"currency", "валюта"} and frame[name].nunique(dropna=False) != 1:
            return _issue("mixed_currency")
    return metric


def _by_group(frame, question, group_match, groups, profile, profiles, metric):
    roles = profile.get("roles") or {}
    phrase = (group_match.groupdict().get("name") or group_match.group()) if group_match else "segment"
    generic = _SEGMENT.fullmatch(phrase)
    matches = [g for g in groups if g.casefold() == phrase.casefold()]
    if not matches and " " in phrase:
        matches = [g for g in groups if column_terms(phrase.lower().removesuffix("s")) == column_terms(g)]
    if not matches:
        words = {"segment", "сегмент"} if generic else word_variants(phrase.lower()) | {phrase.lower().removesuffix("s")}
        matches = [g for g in groups if any(same_stem(w, t) for w in words for t in column_terms(g))]
    if not matches and generic and len(groups) == 1:
        matches = groups
    if len(matches) != 1:
        if not groups:
            return _issue("revenue_no_group")
        return _issue("group_column", phrase=phrase, options=_choices(question, group_match, matches or groups))

    remainder = question
    if group_match:
        remainder = remainder[:group_match.start()] + " " + remainder[group_match.end():]
    for pattern in (_MEASURE, _MOVEMENT, _LATEST, _YOY, _MONTH, _FACTOR, _GLUE):
        remainder = pattern.sub(" ", remainder)
    if re.search(r"\w", remainder) or len(_MEASURE.findall(question)) > 1:
        return _issue("revenue_scope")
    time = profile.get("time") or {}
    if (time.get("kind") != "date" or
            (list(roles.values()).count("temporal") > 1 and
             not ((profiles or {}).get(time["column"]) or {}).get("is_time"))):
        return _issue("revenue_dates")
    dates = as_times(frame[time["column"]])
    if dates.isna().any():
        return _issue("revenue_dates")
    periods = _months(question, dates)
    if not periods:
        return _issue("revenue_scope")
    if isinstance(periods, dict):
        return periods
    return _breakdown(frame, dates, metric, matches[0], periods, roles, profiles)


def revenue_scenario(frame, question, profile, domain, profiles):
    """A scenario needs a current baseline, but no preceding comparison month."""
    plan = parse_scenario(question)
    if not plan:
        return _issue("scenario_scope")
    roles = profile.get("roles") or {}
    profiles = profiles or {}
    metric = revenue_measure(frame, question, None, roles, profiles, domain)
    if isinstance(metric, dict):
        return metric
    temporal = [c for c, role in roles.items() if role == "temporal"]
    time = (profile.get("time") or {}).get("column")
    if temporal or time:
        if not time and len(temporal) == 1:
            time = temporal[0]
        if not time or (len(temporal) > 1 and not profiles.get(time, {}).get("is_time")):
            return _issue("revenue_dates")
        dates = as_times(frame[time])
        if dates.isna().any() or pd.api.types.is_numeric_dtype(frame[time]):
            return _issue("revenue_dates")
        current = _months("", dates, latest_only=True)
        if isinstance(current, dict):
            return current
        month = dates.dt.to_period("M")
    else:
        current = ""
        month = pd.Series(current, index=frame.index)
    selected = month.eq(current)
    groups = [c for c, role in roles.items() if role == "category" and
              column_terms(c) & {"segment", "сегмент", "region", "регион", "plan", "тариф", "channel", "канал"}
              and frame.loc[selected, c].nunique(dropna=False) <= MAX_DIMENSION_CARDINALITY]
    group = next((g for g in groups if column_terms(g) & {"segment", "сегмент"}), None)
    if not group and len(groups) == 1:
        group = groups[0]
    amounts = _amounts(frame, metric, group, [current], month, selected)
    if isinstance(amounts, dict):
        return amounts
    sums, labels = amounts
    sources, counts, _ = count_totals(frame.loc[selected], labels, month[selected], roles, profiles)
    bases = scenario_bases(current, sums[current], counts)
    if not bases["total"]:
        return _issue("scenario_missing")
    if not group:
        bases["segments"] = []
    try:
        result = simulate(bases["total"], plan)
    except ValueError as exc:
        return _issue(str(exc))
    answer = {"operation": "revenue_scenario", "measure": metric, "group": group,
              "time": time, "current": str(current), "scenario_bases": bases, "plan": plan,
              "scenario": result, "factor_sources": sources, "used": int(selected.sum()), "total": len(frame)}
    return {"contract": CONTRACT, "status": "answer", "items": [], "codes": [], "direct_answer": answer}
