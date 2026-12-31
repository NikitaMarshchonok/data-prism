"""Bind a business question to reviewed columns and evaluate its ordered operations."""

from decimal import Decimal, DecimalException, localcontext
from fractions import Fraction
import math
import re

import pandas as pd

from src.answer_filters import FilterIssue, _MONTHS, _OPS, filter_mask, resolve_filters
from src.audience_questions import bind_audience
from src.change_effect import as_times
from src.column_semantics import (
    business_columns, column_terms, compatible_scales, conflicting_currencies, currency_columns,
    is_additive_quantity, is_rate_name, measurement_scales, named_columns, profile_dataframe_columns,
)
from src.event_questions import bind_event
from src.semantic_contract import infer_column_unit


def _field(name, roles, role, *, plural=False):
    resolve = business_columns if role in {"measure", "category"} else named_columns
    matches = resolve(name, roles)
    if not matches and plural:
        alternate = name[:-1] if name.lower().endswith("s") else name + "s"
        matches = resolve(alternate, roles)
    if len(matches) != 1:
        raise FilterIssue("metric_column")
    column = matches[0]
    if roles[column] != role:
        if role == "measure" and roles[column] == "identifier":
            raise FilterIssue("identifier_measure", column=column)
        if role in {"identifier", "temporal"}:
            raise FilterIssue("metric_column" if role == "identifier" else "filter_date")
        raise FilterIssue("column_role", column=column, role=role)
    return column


def _filters(plan, frame, roles, units):
    scope = plan.pop("scope", "")
    date = plan.pop("date_field", None)
    period = re.fullmatch(r"(?:in|during|за|в) ([a-zа-яё]+)(?: (\d{4}))?", scope, re.I)
    if period and period[1].lower() in _MONTHS:
        dates = [c for c in roles if roles[c] == "temporal"]
        if date:
            dates = [_field(date, roles, "temporal")]
        if len(dates) > 1 and period[2]:
            raise FilterIssue("filter_date", columns=dates[:6], clause=scope[period.start(1):])
        if len(dates) != 1:
            raise FilterIssue("filter_date")
        year = period[2]
        if not year:
            years = as_times(frame[dates[0]]).dropna().dt.year.unique()
            if len(years) != 1:
                raise FilterIssue("filter_date")
            year = str(years[0])
        scope = f"where {dates[0]} = {year}-{_MONTHS[period[1].lower()]:02d}"
    elif date:
        if not re.fullmatch(r"in \d{4}(?:-\d{2})?", scope, re.I):
            raise FilterIssue("filter_date")
        scope = f"where {_field(date, roles, 'temporal')} = {scope[3:]}"
    if scope:
        plan["filters"] = resolve_filters(scope, frame, roles, units)


def _entity_fields(plan, roles):
    """Only infer a key or an omitted budget operand when the schema is unambiguous."""
    def unique(names):
        choices = {c for name in names for c in named_columns(name, roles)}
        if len(choices) != 1:
            raise FilterIssue("metric_column")
        return choices.pop()

    if entity := plan.pop("entity", None):
        nouns = {"проектов": "project", "проекты": "project", "студентов": "student",
                 "студенты": "student", "клиентов": "customer", "policies": "policy",
                 "branches": "branch", "филиалов": "branch", "presses": "press", "facilities": "facility",
                 "грузовиков": "truck"}
        noun = nouns.get(entity, entity.removesuffix("s"))
        plan["key"] = unique(noun + suffix for suffix in ("ID", "Key", "Number"))
    if plan.get("implied_budget"):
        plan["measure"] = unique(("Cost", "Costs", "ActualCost", "ActualSpend", "Spend", "Expenses"))
        plan["other"] = unique(("Budget", "PlannedBudget", "BudgetAmount"))
    if plan.get("occupancy"):
        # One consistent capacity pair is required. Do not average stored percentages.
        pairs = []
        for noun in ("Rooms", "Beds", "Seats"):
            if named_columns("Occupied" + noun, roles):
                pairs.append((unique(["Occupied" + noun]), unique([noun, "Total" + noun])))
        if len(pairs) != 1:
            raise FilterIssue("metric_column")
        plan["measure"], plan["other"] = pairs[0]
    if plan.get("both_campuses"):
        plan["campus"] = _field("Campus", roles, "category")
    if plan.get("exams") and named_columns("ExamID", roles):
        plan["exam_id"] = unique(["ExamID"])


def bind_business(plan, frame, roles, units):
    """Resolve all operands and keys before reading any numeric values."""
    kind = plan["kind"]
    if kind == "invalid":
        raise FilterIssue("calculation_scope")
    if kind == "entity_analysis":
        _entity_fields(plan, roles)
    _filters(plan, frame, roles, units)
    if plan.get("observation") == "class day":
        plan["class_id"] = _field("ClassID", roles, "identifier")
        plan["class_date"] = _field("ClassDate" if named_columns("ClassDate", roles) else "Date", roles, "temporal")
    if plan["group"]:
        plan["group"] = _field(plan["group"], roles, "category", plural=True)
    if kind == "entity_audience":
        bind_audience(plan, frame, roles, units)
        return
    for key in ("key", "grain"):
        if plan.get(key):
            plan[key] = _field(plan[key], roles, "identifier")
    if plan.get("reduction") == "events":
        bind_event(plan, frame, roles, units)
        return
    if kind == "percentile":
        _field(plan["entity"] + "ID", roles, "identifier")
        if plan["cadence"]:
            dates = [c for c in roles if roles[c] == "temporal"]
            if len(dates) != 1 or (plan["cadence"] == "weekly" and "week" not in column_terms(dates[0])):
                raise FilterIssue("filter_date")
    if plan.get("capacity") and not named_columns(plan["other"], roles):
        competing = any("seats" in column_terms(c) and column_terms(c) & {"unpaid", "free", "licensed", "total"}
                        for c in roles)
        if plan["other"].lower() == "paid seats" and not competing:
            plan["other"] = "Seats"
            plan["assume_paid"] = True
        elif plan["other"].lower() == "seats" and named_columns("TotalSeats", roles):
            plan["other"] = "TotalSeats"
    if plan.get("implied") and kind == "unit_cost" and business_columns("Cost", roles):
        if business_columns("Spend", roles):
            raise FilterIssue("metric_column")
        plan["measure"] = "Cost"
    if plan.get("implied") and plan.get("signed") and any(
            named_columns(name, roles) for name in ("NetAmount", "RefundAmount", "ReturnAmount")):
        raise FilterIssue("metric_column")
    inputs = []
    for key in ("measure", "other"):
        if key not in plan:
            continue
        plural = (key == "other" and plan.get("plural")) or kind == "dedup_sum"
        column = plan[key] = _field(plan[key], roles, "measure", plural=plural)
        unit = units.get(column) or infer_column_unit(frame, column, profile_dataframe_columns(frame, [column])[column])
        if is_rate_name(column) or unit in {"percent", "ratio"}:
            raise FilterIssue("business_units")
        inputs.append(unit)
    if plan.get("other") == plan["measure"]:
        raise FilterIssue("calculation_scope")
    if plan.get("money") and inputs[0] != "currency":
        raise FilterIssue("business_units")
    if kind == "unit_cost":
        quantity = inputs[1] == "number" and is_additive_quantity(plan["other"])
        if inputs[0] != "currency" or (inputs[1] != "count" and not quantity):
            raise FilterIssue("business_units")
    elif len(inputs) == 2:
        if inputs[0] != inputs[1] or not compatible_scales(plan["measure"], plan["other"]):
            raise FilterIssue("business_units")
        if plan.get("duration") and measurement_scales(plan["measure"]) != {plan["duration"]}:
            raise FilterIssue("business_units")
        if kind == "rate" and inputs[0] == "currency":
            raise FilterIssue("business_units")
        if (plan.get("capacity") or plan.get("nonnegative")) and inputs[0] != "count":
            raise FilterIssue("business_units")
    plan["input_unit"] = inputs[0]
    plan["unit"] = {"entity_count": "count", "comparison_count": "count", "comparison_share": "percent",
                    "rate": "percent"}.get(kind, inputs[0])
    if kind == "entity_analysis":
        if plan["reduction"] == "rate" and inputs[0] != "count":
            raise FilterIssue("business_units")
        plan["unit"] = {"count": "count", "share": "percent", "excess": inputs[0]}[plan["output"]]
    if inputs[0] == "currency":
        plan["currencies"] = currency_columns(roles)
    if plan.get("signed"):
        events = [c for c in roles if roles[c] == "category" and
                  column_terms(c) & {"kind", "type", "event", "action"} and
                  frame[c].astype("string").str.strip().str.lower().isin(["return", "refund", "sale", "purchase"]).any()]
        if len(events) > 1:
            raise FilterIssue("event_column")
        if events:
            plan["event_column"] = events[0]


def _labels(frame, column):
    labels = frame[column].astype("string").str.strip()
    if labels.isna().any() or labels.eq("").any():
        raise FilterIssue("metric_incomplete")
    return labels


def _numbers(frame, column):
    values = pd.to_numeric(frame[column], errors="coerce").astype(float)
    if not values.abs().lt(math.inf).all():
        raise FilterIssue("metric_incomplete")
    return values


def _rank(plan, scores, counts, parts):
    if scores.empty or not scores.abs().lt(math.inf).all():
        raise FilterIssue("metric_incomplete")
    ordered = scores.sort_values(ascending=plan["ascending"], kind="stable")
    n = min(plan["limit"] or len(ordered), len(ordered))
    # Include every tie at the cutoff, even when the source rows are shuffled.
    boundary = ordered.iloc[n - 1]
    n += int(ordered.iloc[n:].eq(boundary).sum())
    rows = []
    for label, value in ordered.iloc[:min(n, 10)].items():
        row = dict(label=str(label), value=float(value), count=int(counts.loc[label]))
        if parts is not None:
            row.update(numerator=float(parts[0].loc[label]), denominator=float(parts[1].loc[label]))
        rows.append(row)
    return dict(rows=rows, selected_count=n, group_count=len(scores))


def _entity_totals(frame, plan, labels, answer):
    keys = _labels(frame, plan["key"])
    # Keep cents on the correct side of a strict threshold, including 0.10 + 0.20.
    amounts = frame[plan["measure"]].map(lambda value: Decimal(str(value)))
    totals = amounts.groupby([labels, keys], observed=True, sort=False).sum()
    by_group = totals.groupby(level=0, sort=False)
    entities = by_group.size()
    sums = by_group.sum().astype(float)
    if not sums.abs().lt(math.inf).all():
        raise FilterIssue("metric_incomplete")
    if plan["kind"] == "entity_mean":
        scores = sums / entities
    else:
        condition = _OPS[plan["compare"]](totals, Decimal(plan["threshold"]))
        scores = condition.groupby(level=0, sort=False).sum()
    counts = labels.groupby(labels, observed=True).size()
    result = _rank(plan, scores, counts, None)
    for row in result["rows"]:
        row.update(entities=int(entities.loc[row["label"]]), amount=float(sums.loc[row["label"]]))
    return dict(answer, used=len(frame), **result)


def _event_mask(frame, plan, keys):
    """Check event identity before filtering, even across segments."""
    if plan.get("money_fields") and conflicting_currencies(
            frame, currency_columns(frame.columns), *plan["money_fields"], "USD" if plan.get("usd") else None):
        raise FilterIssue("mixed_currency")
    if plan.get("event_id"):
        events = _labels(frame, plan["event_id"])
        if pd.MultiIndex.from_arrays([keys, events]).has_duplicates:
            raise FilterIssue("metric_grain")
    tests = plan.get("predicate", [])
    for rule in tests:
        if rule["op"] in {"in", "!="}:
            _labels(frame, rule["column"])
        else:
            _numbers(frame, rule["column"])
    return filter_mask(frame, tests)


def _event_hits(frame, plan, index):
    """Retain zero-hit IDs in every segment."""
    return _event_mask(frame, plan, index[1]).groupby(index, sort=False, observed=True).sum()


def _event_aggregates(frame, plan, index):
    """Compute both conditions on the same set of events for each ID."""
    metric = plan["event_metric"]
    mask = _event_mask(frame, plan, index[1])
    hits = mask.groupby(index, sort=False, observed=True).sum()
    frequency = _OPS[plan["compare"]](hits, int(plan["threshold"]))
    measure = plan["measure"]
    _numbers(frame.loc[mask], measure)
    values = frame[measure].astype(object).where(mask, 0).map(lambda x: Decimal(str(x).strip()))
    sums = values.groupby(index, sort=False, observed=True).sum()
    bound = Decimal(metric["threshold"])
    # Compare the products directly. A rounded mean can change a strict result.
    if metric["aggregation"] == "mean":
        bound = hits.astype(object) * bound
    qualifies = frequency & hits.gt(0) & _OPS[metric["compare"]](sums, bound)
    return qualifies, dict(matching_rows=hits, matching_total=sums, frequency_qualified=frequency)


def _entity_analysis(frame, plan, labels, answer):
    """Reduce rows within (segment, ID), qualify IDs, then summarize or rank segments."""
    keys = _labels(frame, plan["key"])
    index = [labels, keys]
    left, right = plan["measure"], plan.get("other")
    comparison = _OPS[plan["compare"]]
    # Both inputs have already passed the finite-number check. Compare in
    # decimal arithmetic so offsetting cents cannot create a spurious excess.
    def amounts_in(column):
        return frame[column].map(lambda x: Decimal(str(x).strip()))

    if "event_metric" in plan:
        qualifies, evidence = _event_aggregates(frame, plan, index)
    elif plan["reduction"] == "events":
        hits = _event_hits(frame, plan, index)
        qualifies = comparison(hits, int(plan["threshold"]))
        evidence = {"matching_rows": hits}
        # For a simple distinct count, only matching rows supply IDs.
        if plan["output"] == "count" and not plan["group"] and plan["compare"] == ">=" and plan["threshold"] == "1":
            answer["used"] = int(hits.sum())
    elif plan["reduction"] == "matches":
        a = amounts_in(left)
        b = amounts_in(right) if right else Decimal(plan["cutoff"])
        if plan.get("exam_id"):
            exams = _labels(frame, plan["exam_id"])
            if pd.MultiIndex.from_arrays([*index, exams]).has_duplicates:
                raise FilterIssue("metric_grain")
        hits = comparison(a, b).groupby(index, sort=False, observed=True).sum()
        qualifies = hits >= int(plan["threshold"])
        evidence = {"matching_rows": hits}
    else:
        a, b = amounts_in(left), amounts_in(right)
        amounts = a.groupby(index, sort=False, observed=True).sum()
        basis = plan.get("budget_basis")
        if basis == "entity":
            # Never allocate a single budget across segments or select an arbitrary revision.
            if b.groupby(keys).nunique().max() > 1 or labels.groupby(keys).nunique().max() > 1:
                raise FilterIssue("duplicate_conflict", column=plan["key"])
            bases = b.groupby(index, sort=False, observed=True).first()
        else:
            if (plan.get("implied_budget") and not basis and keys.duplicated().any()
                    and b.groupby(keys).nunique().max() == 1):
                raise FilterIssue("budget_grain", key=plan["key"], budget=right, cost=left)
            bases = b.groupby(index, sort=False, observed=True).sum()
        threshold = Decimal(plan["threshold"])
        evidence = {"left_total": amounts, "right_total": bases}
        if plan["reduction"] == "difference":
            difference = amounts - bases
            qualifies = comparison(difference, threshold)
            evidence["qualified_difference"] = difference.where(qualifies, Decimal(0))
        elif plan["reduction"] == "rate":
            if (a < 0).any() or (a > b).any() or (a % 1 != 0).any() or (b % 1 != 0).any():
                raise FilterIssue("share_invalid")
            if (bases <= 0).any():
                raise FilterIssue("business_denominator")
            # Compare exact products without rounding each entity's percentage.
            qualifies = comparison(amounts * 100, bases * threshold)
        else:
            raise FilterIssue("calculation_scope")

    # Retain non-qualifying entities for zero counts and share denominators.
    groups = qualifies.groupby(level=0, sort=False)
    qualified, entities = groups.sum(), groups.size()
    summary = {k: series.groupby(level=0, sort=False).sum().astype(float) for k, series in evidence.items()}
    if any(not s.abs().lt(math.inf).all() for s in summary.values()):
        raise FilterIssue("metric_incomplete")
    scores, parts = qualified, None
    if plan["output"] == "share":
        scores, parts = qualified / entities * 100, (qualified, entities)
    elif plan["output"] == "excess":
        scores = summary["qualified_difference"]
    result = _rank(plan, scores, labels.groupby(labels, observed=True).size(), parts)
    for row in result["rows"]:
        label = row["label"]
        row.update(entities=int(entities.loc[label]), qualified=int(qualified.loc[label]))
        row.update({name: float(series.loc[label]) for name, series in summary.items()})
    answer.setdefault("used", len(frame))
    return dict(answer, **result)


def _audience(frame, plan, answer):
    """Anchor membership first. A later event may occur in a different segment."""
    ids = _labels(frame, plan["key"])
    events = _labels(frame, plan["event_field"])
    if plan.get("event_id"):
        keys = _labels(frame, plan["event_id"])
        if pd.MultiIndex.from_arrays([ids, keys]).has_duplicates:
            raise FilterIssue("metric_grain")
    target = events.eq(plan["target_event"])
    if plan.get("order_key"):
        orders = _labels(frame.loc[target], plan["order_key"])
        if pd.MultiIndex.from_arrays([ids[target], orders]).has_duplicates:
            raise FilterIssue("metric_grain")
    scope = pd.Series(True, index=frame.index)
    if plan.get("date"):
        dates = as_times(frame[plan["date"]])
    if plan.get("period"):
        scope = dates.dt.strftime("%Y-%m").eq(plan["period"])
    outcome = plan["outcome"]
    if outcome == "spend":
        state = _labels(frame, plan["status"])
        if state.groupby(ids).nunique().gt(1).any():
            raise FilterIssue("audience_active")
        scope = dates.dt.normalize().between(plan["start"], plan["end"])
    if outcome == "conversion":
        anchor = events.eq(plan["entry_event"]) & dates.dt.strftime("%Y-%m").eq(plan["entry_period"])
    else:
        anchor = target & scope if plan["base"] == "buyers" else scope.copy()
    if outcome == "spend":
        anchor &= state.eq(plan["active"])
    population = ids[anchor].drop_duplicates()
    if population.empty:
        raise FilterIssue("filter_empty")
    eligible = ids.isin(population)
    if plan["group"]:
        segments = _labels(frame.loc[anchor], plan["group"]).groupby(ids[anchor], sort=False)
        if segments.nunique().gt(1).any():
            raise FilterIssue("audience_segment")
        labels = segments.first()
    else:
        labels = pd.Series("", index=population)
    matches = eligible & target & scope
    if outcome == "return":
        returned = events.eq(plan["returned"])
        pairs = [ids]
        if plan.get("item"):
            pairs.append(_labels(frame.loc[target | returned], plan["item"]).reindex(frame.index))
        first = dates.where(target).groupby(pairs, sort=False).transform("min")
        matches = eligible & returned & dates.gt(first)
    hits = matches.groupby(ids, sort=False).sum().reindex(labels.index)
    if outcome == "spend":
        metric = plan["event_metric"]
        selected = frame.loc[matches]
        if not selected.empty and conflicting_currencies(
                selected, currency_columns(frame.columns), plan["measure"], "USD" if plan["usd"] else None):
            raise FilterIssue("mixed_currency")
        _numbers(selected, plan["measure"])
        values = selected[plan["measure"]].map(lambda value: Decimal(str(value).strip()))
        if values.lt(0).any():
            raise FilterIssue("net_sign")
        amounts = values.groupby(ids[matches]).sum().reindex(labels.index, fill_value=Decimal(0))
        passing = _OPS[metric["compare"]](amounts, Decimal(metric["threshold"]))
    else:
        passing = hits.ge(plan.get("minimum", 2 if outcome == "repeat" else 1))
    groups = passing.groupby(labels, sort=True)
    qualified, entities = groups.sum(), groups.size()
    matched = hits.groupby(labels).sum()
    counts = ids[eligible].map(labels).value_counts()
    share = plan["output"] == "share"
    result = _rank(plan, qualified / entities * 100 if share else qualified, counts,
                   (qualified, entities) if share else None)
    for row in result["rows"]:
        label = row["label"]
        row.update(entities=int(entities[label]), qualified=int(qualified[label]), matching_rows=int(matched[label]))
    return dict(answer, used=int(eligible.sum()), **result)


def calculate_business(frame, plan, total):
    """Apply scope, check grain, derive row values, aggregate, then compare or rank."""
    frame = frame.reset_index(drop=True)
    if frame.empty:
        raise FilterIssue("filter_empty")
    kind, measure = plan["kind"], plan["measure"]
    answer = dict(plan, total=total, matched=len(frame))
    if kind == "entity_audience":
        with localcontext() as context:
            context.prec = 64
            return _audience(frame, plan, answer)
    if plan["input_unit"] == "currency" and conflicting_currencies(
        frame, plan["currencies"], measure, plan.get("other"), "USD" if plan.get("usd") else None,
    ):
        raise FilterIssue("mixed_currency")
    if plan.get("grain") and _labels(frame, plan["grain"]).duplicated().any():
        raise FilterIssue("metric_grain")
    if plan.get("class_id"):
        dates = as_times(frame[plan["class_date"]]).dt.date
        if dates.isna().any() or pd.MultiIndex.from_arrays([_labels(frame, plan["class_id"]), dates]).has_duplicates:
            raise FilterIssue("metric_grain")
    if plan.get("campus") and _labels(frame, plan["campus"]).nunique() != 2:
        raise FilterIssue("calculation_scope")
    if plan.get("skip_score"):
        frame = frame.dropna(subset=[measure])
        answer["skipped"] = answer["matched"] - len(frame)
        if frame.empty:
            raise FilterIssue("metric_incomplete")
    if kind == "dedup_sum":
        key = plan["key"]
        ids = _labels(frame, key)
        fields = [measure] + ([plan["group"]] if plan["group"] else [])
        if frame[fields].groupby(ids, observed=True).nunique(dropna=False).gt(1).any().any():
            raise FilterIssue("duplicate_conflict", column=key)
        frame = frame.loc[~ids.duplicated()]
        answer["duplicates"] = answer["matched"] - len(frame)
    if plan.get("skip"):
        frame = frame.dropna(subset=[measure, plan["other"]])
        answer["skipped"] = answer["matched"] - len(frame)
        if frame.empty:
            raise FilterIssue("metric_incomplete")
    if kind == "entity_analysis":
        labels = _labels(frame, plan["group"]) if plan["group"] else pd.Series("", index=frame.index)
        if plan["reduction"] != "events":
            _numbers(frame, measure)
            if "other" in plan:
                _numbers(frame, plan["other"])
        try:
            with localcontext() as context:
                context.prec = 64
                return _entity_analysis(frame, plan, labels, answer)
        except (DecimalException, OverflowError) as error:
            raise FilterIssue("metric_incomplete") from error
    left = _numbers(frame, measure)
    if plan.get("event_column"):
        events = _labels(frame, plan["event_column"]).str.lower()
        returns = events.isin(["return", "refund"])
        if (left[returns] > 0).any() or (left[events.isin(["sale", "purchase"])] < 0).any():
            raise FilterIssue("net_sign")
    group = plan["group"]
    labels = _labels(frame, group) if group else pd.Series("", index=frame.index)
    if kind in {"entity_mean", "entity_count"}:
        return _entity_totals(frame, plan, labels, answer)
    parts = None
    if "other" in plan:
        right = _numbers(frame, plan["other"])
        if (plan.get("capacity") or plan.get("nonnegative")) and (
                left.mod(1).ne(0).any() or right.mod(1).ne(0).any()):
            raise FilterIssue("business_units")
        if kind in {"rate", "unit_cost"}:
            if (left < 0).any() or (right < 0).any() or (kind == "rate" and (left > right).any()):
                raise FilterIssue("share_invalid")
            numerator = left.groupby(labels, observed=True).sum()
            denominator = right.groupby(labels, observed=True).sum()
            if not (denominator.gt(0) & denominator.lt(math.inf)).all():
                raise FilterIssue("business_denominator")
            scores = numerator / denominator * (100 if kind == "rate" else 1)
            parts = numerator, denominator
        elif kind in {"comparison_share", "comparison_count"}:
            if "portion" in plan:
                # Python integers avoid fixed-width overflow and preserve exact ties.
                part = Fraction(plan["portion"])
                a = frame[measure].map(lambda x: Decimal(str(x)))
                b = frame[plan["other"]].map(lambda x: Decimal(str(x)))
                if any(not (0 <= x <= y and y > 0 and x == int(x) and y == int(y)) for x, y in zip(a, b)):
                    raise FilterIssue("share_invalid")
                compare = _OPS[plan["compare"]]
                selected = pd.Series([compare(int(x) * part.denominator, int(y) * part.numerator)
                                      for x, y in zip(a, b)], index=frame.index)
            else:
                selected = _OPS[plan["compare"]](left, right)
            numerator = selected.groupby(labels, observed=True).sum()
            if kind == "comparison_share":
                denominator = selected.groupby(labels, observed=True).size()
                scores = numerator / denominator * 100
                parts = numerator, denominator
            else:
                scores = numerator
                answer["used"] = int(selected.sum())
        else:
            if plan.get("nonnegative") and ((right < 0).any() or (left < right).any()):
                raise FilterIssue("share_invalid")
            if plan.get("compare"):
                selected = _OPS[plan["compare"]](left, right)
                left, right, labels = left[selected], right[selected], labels[selected]
                if left.empty:
                    raise FilterIssue("filter_empty")
            values = left + right if kind == "add" else left - right
            scores = values.groupby(labels, observed=True).agg(plan["aggregate"])
    elif kind == "percentile":
        scores = left.groupby(labels, observed=True).quantile(plan["percentile"] / 100)
    elif kind == "dedup_sum":
        scores = left.groupby(labels, observed=True).sum()
    else:
        raise FilterIssue("calculation_scope")
    counts = scores if kind == "comparison_count" else labels.groupby(labels, observed=True).size()
    answer.setdefault("used", len(labels))
    return dict(answer, **_rank(plan, scores, counts, parts))
