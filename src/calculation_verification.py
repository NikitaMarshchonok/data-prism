"""Reconcile a bound calculation against source rows before releasing a direct answer.

Use positional records, Python collections and scalar arithmetic. Never call the
production reducers or their row filters. No intermediate records leave this module.
"""

from collections import defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction
from math import floor, fsum, isclose, isfinite, ulp
import operator
from statistics import median

import pandas as pd

from src.change_effect import as_times
from src.question_metrics import METRICS, ROW_METRICS, SHARES


class Disagreement(ValueError):
    """The candidate is inconsistent with its plan or its source data."""


def require(ok):
    if not ok:
        raise Disagreement()


def compare(actual, expected):
    """Counts, labels and keys are exact. Bound float tolerance well below a cent."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys())
        for key, value in expected.items():
            compare(actual[key], value)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected))
        for value, reference in zip(actual, expected):
            compare(value, reference)
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        require(type(actual) in (int, float) and isfinite(actual) and isfinite(expected))
        if isinstance(expected, int) or expected == 0:
            require(actual == expected)
        else:
            require(abs(actual - expected) <= min(1e-6, 16 * ulp(expected)))
    else:
        require(type(actual) is type(expected) and actual == expected)


_COMPARE = {">": operator.gt, ">=": operator.ge, "=": operator.eq, "<": operator.lt, "<=": operator.le}
_SIMPLE = {"sum": fsum, "mean": lambda xs: fsum(xs) / len(xs), "median": median, "max": max, "min": min}


def _number(raw):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if isfinite(value) else None


def _label(raw):
    require(not pd.isna(raw) and str(raw).strip())
    return str(raw).strip()


def _selection(frame, positions, conditions, *, strict=False):
    for rule in conditions:
        field, op = frame[rule["column"]], rule["op"]
        if op == "dates":
            field = as_times(field).dt.strftime("%Y-%m-%d")
        selected = []
        values = field.tolist()
        for i in positions:
            raw = values[i]
            if pd.isna(raw) or not str(raw).strip():
                require(not strict)
                continue
            if op == "dates":
                keep = rule["start"] <= raw <= rule["end"]
            elif op in ("in", "!="):
                keep = (str(raw).strip() in rule["values"]) == (op == "in")
            else:
                value = _number(raw)
                require(value is not None or not strict)
                keep = value is not None and _COMPARE[op](value, rule["value"])
            if keep:
                selected.append(i)
        positions = selected
    return positions


def _percentile(values, percentile):
    ordered = sorted(values)
    position = (len(ordered) - 1) * (percentile / 100)
    low = floor(position)
    weight = position - low
    if not weight:
        return ordered[low]
    return ordered[low] * (1 - weight) + ordered[low + 1] * weight


def _fraction(part, base, scale=100):
    require(base > 0 and isfinite(base))
    return dict(value=part / base * scale, numerator=part, denominator=base)


def _entities(plan, ids, left, right):
    """Each ID contributes once to the final population in a segment."""
    totals = {}
    reduction = plan.get("reduction")
    test = _COMPARE.get(plan.get("compare"))
    for i, key in enumerate(ids):
        a = Decimal(str(left[i]))
        b = Decimal(str(right[i])) if right else Decimal(plan.get("cutoff", 0))
        require(a.is_finite() and b.is_finite())
        x, y = totals.get(key, (0, 0))
        if reduction == "matches":
            totals[key] = x + int(test(a, b)), 0
        else:
            if reduction == "rate":
                require(0 <= a <= b and int(a) == a and int(b) == b)
            totals[key] = x + a, b if plan.get("budget_basis") == "entity" else y + b
    n = len(totals)
    amount = sum(x for x, _ in totals.values())
    if plan["kind"] == "entity_mean":
        return dict(entities=n, amount=float(amount), value=float(amount / n))
    threshold = Decimal(plan["threshold"])
    if plan["kind"] == "entity_count":
        return dict(entities=n, amount=float(amount), value=sum(test(x, threshold) for x, _ in totals.values()))
    if reduction == "matches":
        qualified = sum(x >= threshold for x, _ in totals.values())
        evidence = dict(matching_rows=amount)
    else:
        evidence = dict(left_total=float(amount), right_total=float(sum(y for _, y in totals.values())))
        if reduction == "difference":
            gaps = [x - y for x, y in totals.values() if test(x - y, threshold)]
            qualified = len(gaps)
            evidence["qualified_difference"] = float(sum(gaps))
        else:
            require(reduction == "rate" and all(y > 0 for _, y in totals.values()))
            qualified = sum(test(100 * x, threshold * y) for x, y in totals.values())
    evidence.update(entities=n, qualified=qualified)
    if plan["output"] == "share":
        evidence.update(_fraction(qualified, n))
    elif plan["output"] == "excess":
        evidence["value"] = evidence["qualified_difference"]
    else:
        require(plan["output"] == "count")
        evidence["value"] = qualified
    return evidence


def _business(plan, left, right, ids):
    kind = plan["kind"]
    if kind in {"entity_analysis", "entity_mean", "entity_count"}:
        return _entities(plan, ids, left, right)
    a, b = list(map(float, left)), list(map(float, right))
    require(all(map(isfinite, a)) and all(map(isfinite, b)))
    if kind in {"unit_cost", "rate"}:
        require(all(x >= 0 and y >= 0 and (kind != "rate" or x <= y) for x, y in zip(a, b)))
        return _fraction(fsum(a), fsum(b), 100 if kind == "rate" else 1)
    if kind == "dedup_sum":
        return dict(value=fsum(a))
    if kind == "percentile":
        return dict(value=_percentile(a, plan["percentile"]))
    if kind in {"comparison_count", "comparison_share"}:
        if "portion" in plan:
            threshold = Fraction(plan["portion"])
            hits = 0
            for raw, base in zip(left, right):
                x, y = Fraction(str(raw)), Fraction(str(base))
                require(x.denominator == y.denominator == 1 and 0 <= x <= y and y > 0)
                hits += _COMPARE[plan["compare"]](x / y, threshold)
        else:
            hits = sum(_COMPARE[plan["compare"]](x, y) for x, y in zip(a, b))
        return dict(value=hits, count=hits) if kind == "comparison_count" else _fraction(hits, len(a))
    combine = {"add": operator.add, "subtract": operator.sub}[kind]
    amounts = [combine(Decimal(str(x)), Decimal(str(y))) for x, y in zip(left, right)]
    aggregate = {"sum": sum, "mean": lambda xs: sum(xs) / len(xs), "median": median, "max": max, "min": min}
    return dict(value=float(aggregate[plan["aggregate"]](amounts)))


def _group_result(plan, left, right, ids, hits, overall):
    op = plan["operation"]
    if plan.get("reduction") == "events":
        counts = dict.fromkeys(ids, 0)
        metric = plan.get("event_metric")
        sums = defaultdict(Decimal)
        for i, (key, match) in enumerate(zip(ids, hits, strict=True)):
            counts[key] += int(match)
            if metric and match:
                amount = Decimal(str(left[i]).strip())
                require(amount.is_finite())
                sums[key] += amount
        check = _COMPARE[plan["compare"]]
        passing = [key for key, n in counts.items() if check(n, int(plan["threshold"]))]
        result = dict(entities=len(counts), matching_rows=sum(counts.values()))
        if metric:
            result.update(frequency_qualified=len(passing), matching_total=float(sum(sums.values())))
            require(metric["aggregation"] in {"mean", "sum"})
            threshold = Decimal(metric["threshold"])
            test = _COMPARE[metric["compare"]]
            passing = [key for key in passing if counts[key] and
                       test(sums[key], threshold * (counts[key] if metric["aggregation"] == "mean" else 1))]
        qualified = result["qualified"] = len(passing)
        if plan["output"] == "share":
            return dict(result, **_fraction(qualified, len(counts)))
        require(plan["output"] == "count")
        return dict(result, value=qualified)
    if op == "business":
        return _business(plan, left, right, ids)
    if op == "distinct":
        return dict(value=len(set(left)))
    if op == "count":
        return dict(value=sum(hits), count=sum(hits))
    if op == "percentile":
        return dict(value=_percentile(left, plan["percentile"]))
    if op in _SIMPLE:
        return dict(value=_SIMPLE[op](left))
    if op == "row_share":
        return _fraction(sum(hits), len(hits))
    if op == "row_distribution":
        return _fraction(sum(hits), overall)
    require(all(x >= 0 for x in left))
    if op == "group_share":
        return _fraction(fsum(left), overall)
    if op == "value_share":
        return _fraction(fsum(x for x, keep in zip(left, hits) if keep), fsum(left))
    right = list(map(float, right))
    require(op == "ratio_of_totals" and all(x <= y for x, y in zip(left, right)))
    return _fraction(fsum(left), fsum(right))


def _audience_reference(frame, plan):
    """Rebuild each history by position, independent of the vectorized masks."""
    histories = defaultdict(list)
    for i, key in enumerate(frame[plan["key"]]):
        histories[_label(key)].append(i)
    events = [_label(v) for v in frame[plan["event_field"]]]
    dates = as_times(frame[plan["date"]]).tolist() if plan.get("date") else None
    if dates:
        require(min(dates).date().isoformat() == plan["observed_from"])
        require(max(dates).date().isoformat() == plan["observed_to"])
    groups = defaultdict(list)
    outcome = plan["outcome"]
    for history in histories.values():
        if plan.get("event_id"):
            require(len({_label(frame[plan["event_id"]].iat[i]) for i in history}) == len(history))
        if plan.get("order_key"):
            orders = [_label(frame[plan["order_key"]].iat[i]) for i in history if events[i] == plan["target_event"]]
            require(len(set(orders)) == len(orders))
        if outcome == "spend":
            states = {_label(frame[plan["status"]].iat[i]) for i in history}
            require(len(states) == 1)
            if plan["active"] not in states:
                continue
        members, purchases = [], []
        for i in history:
            if outcome == "spend" and not plan["start"] <= dates[i].date().isoformat() <= plan["end"]:
                continue
            month = dates[i].strftime("%Y-%m") if dates else None
            if outcome == "conversion":
                if month == plan["entry_period"] and events[i] == plan["entry_event"]:
                    members.append(i)
            elif not plan.get("period") or month == plan["period"]:
                if plan["base"] == "all" or events[i] == plan["target_event"]:
                    members.append(i)
            if events[i] == plan["target_event"] and (not plan.get("period") or month == plan["period"]):
                purchases.append(i)
        if not members:
            continue
        label = ""
        if plan["group"]:
            labels = {_label(frame[plan["group"]].iat[i]) for i in members}
            require(len(labels) == 1)
            label = labels.pop()
        hits = len(purchases)
        if outcome == "return":
            seen, hits = set(), 0
            # Process tied returns before purchases. An equal timestamp proves no order.
            for i in sorted(history, key=lambda i: (dates[i], events[i] == plan["target_event"])):
                if events[i] not in {plan["returned"], plan["target_event"]}:
                    continue
                item = _label(frame[plan["item"]].iat[i]) if plan.get("item") else None
                if events[i] == plan["target_event"]:
                    seen.add(item)
                elif item in seen:
                    hits += 1
        if outcome == "spend":
            metric = plan["event_metric"]
            amount = sum(Decimal(str(frame[plan["measure"]].iat[i])) for i in purchases)
            passed = _COMPARE[metric["compare"]](amount, Decimal(metric["threshold"]))
        elif "minimum" in plan:
            require(outcome in {"conversion", "frequency"})
            require(isinstance(plan["minimum"], int) and plan["minimum"] > 0)
            passed = hits >= plan["minimum"]
        else:
            passed = hits >= (2 if outcome == "repeat" else 1)
        groups[label].append((len(history), hits, passed))
    require(groups)
    rows = []
    for label, records in sorted(groups.items()):
        counts, hits, passed = zip(*records)
        n, d = sum(passed), len(records)
        result = _fraction(n, d) if plan["output"] == "share" else dict(value=n)
        rows.append(dict(result, label=label, count=sum(counts), matching_rows=sum(hits), qualified=n, entities=d))
    rows.sort(key=lambda row: row["value"], reverse=True)
    return dict(plan, total=len(frame), matched=len(frame), used=sum(row["count"] for row in rows),
                group_count=len(rows), selected_count=len(rows), rows=rows[:10])


def _reference(frame, plan):
    if plan.get("kind") == "entity_audience":
        return _audience_reference(frame, plan)
    op, group = plan["operation"], plan["group"]
    business = op == "business"
    positions = _selection(frame, range(len(frame)), plan.get("filters", []))
    require(len(positions))
    meta = dict(plan, total=len(frame), matched=len(positions))
    selected = set(_selection(frame, positions, plan["predicate"], strict=True)) if plan.get("predicate") else None
    labels = frame[group].tolist() if group else None
    other = plan.get("other") or plan.get("denominator_column")
    right = frame[other].tolist() if other else None
    keys = frame[plan["key"]].tolist() if plan.get("key") else None
    exams = frame[plan["exam_id"]].tolist() if plan.get("exam_id") else None
    events = frame[plan["event_id"]].tolist() if plan.get("event_id") else None
    grain = frame[plan["grain"]].tolist() if plan.get("grain") else None
    if plan.get("class_id"):
        classes = frame[plan["class_id"]].tolist()
        days = as_times(frame[plan["class_date"]]).dt.date.tolist()
    left = None
    text_ids = False
    if op not in ROW_METRICS:
        column = frame[plan["measure"]]
        if plan.get("calendar_days"):
            column = as_times(column).dt.date
        elif op == "distinct":
            text_ids = not pd.api.types.is_numeric_dtype(column)
        left = column.tolist()
    if plan.get("skip_score") or plan.get("skip"):
        meta["skipped"] = 0
    if plan.get("kind") == "dedup_sum":
        meta["duplicates"] = 0
    groups = defaultdict(list)
    seen, unique = {}, set()
    for i in positions:
        raw = left[i] if left is not None else None
        label = labels[i] if group else ""
        if grain:
            key = _label(grain[i])
            require(key not in unique)
            unique.add(key)
        if business:
            if plan.get("class_id"):
                identity = (_label(classes[i]), days[i])
                require(pd.notna(days[i]) and identity not in unique)
                unique.add(identity)
            if "skipped" in meta and (pd.isna(raw) or (plan.get("skip") and pd.isna(right[i]))):
                meta["skipped"] += 1
                continue
            label = _label(label) if group else ""
            if events:
                event = (_label(keys[i]), _label(events[i]))
                require(event not in unique)
                unique.add(event)
            if exams:
                exam = (label, _label(keys[i]), _label(exams[i]))
                require(exam not in unique)
                unique.add(exam)
            if "duplicates" in meta or plan.get("budget_basis") == "entity":
                key = _label(keys[i])
                record = (label, raw if "duplicates" in meta else right[i])
                if key in seen:
                    require(seen[key] == record)
                    if "duplicates" in meta:
                        meta["duplicates"] += 1
                        continue
                seen[key] = record
            if plan["kind"] in {"add", "subtract"} and plan.get("compare"):
                if not _COMPARE[plan["compare"]](float(raw), float(right[i])):
                    continue
        else:
            if group and (pd.isna(label) or not str(label).strip()):
                require(op in _SIMPLE)
                continue
            if op in METRICS:
                groups[label]  # A group with no valid observations must not disappear.
            if op == "distinct":
                if pd.isna(raw) or not str(raw).strip():
                    continue
                left[i] = str(raw).strip() if text_ids else raw
            elif left is not None:
                left[i] = _number(raw)
                if left[i] is None:
                    require(op not in SHARES)
                    continue
        groups[label].append(i)
    require(groups and all(groups.values()))
    overall = None
    if op == "group_share":
        overall = fsum(left[i] for indices in groups.values() for i in indices)
    if op == "row_distribution":
        overall = len(positions)
    rows = []
    for label, indices in groups.items():
        evidence = _group_result(
            plan, [left[i] for i in indices] if left else [], [right[i] for i in indices] if right else [],
            [_label(keys[i]) for i in indices] if keys else [],
            [selected is None or i in selected for i in indices]
            if selected is not None or op in ROW_METRICS or plan.get("reduction") == "events" else [],
            overall)
        rows.append({"label": str(label), "count": len(indices), **evidence})
    if group and op in _SIMPLE:
        require(len(rows) >= 2 and max(r["count"] for r in rows) > 1)
    # Grouped arithmetic uses lexical tie order, other reducers retain first appearance.
    if business and not plan["kind"].startswith("entity_"):
        rows.sort(key=lambda row: row["label"])
    rows.sort(key=lambda row: row["value"], reverse=not plan.get("ascending"))
    n = min(len(rows), plan.get("limit") or len(rows))
    boundary = rows[n - 1]["value"]
    while n < len(rows) and isclose(rows[n]["value"], boundary, rel_tol=1e-14 if op in _SIMPLE else 0):
        n += 1
    used = sum(row["count"] for row in rows)
    if (plan.get("reduction") == "events" and "event_metric" not in plan and plan["output"] == "count" and not group
            and plan["compare"] == ">=" and plan["threshold"] == "1" and selected is not None):
        used = len(selected)
    return dict(meta, used=used, group_count=len(rows),
                selected_count=n, rows=rows[:min(n, 10)])


def verify_calculation(frame, plan, candidate):
    """Return normally only when the complete answer reconciles, including unseen group counts."""
    with localcontext() as context:
        context.prec = 64
        compare(candidate, _reference(frame, plan))
