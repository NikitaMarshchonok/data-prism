"""Within-segment changes in monthly revenue, split symmetrically in integer cents."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal, DecimalException
from fractions import Fraction

import pandas as pd

from src.column_semantics import commerce_count_kind


def _midpoint(pair):
    return Fraction(sum(pair), 2)


def _split(left_key, right_key, left, right, cents, scale):
    """For x*y, Δx times mean(y) plus Δy times mean(x) equals Δ(x*y).

    For a nested split, scale converts the parent's movement into money. Pass
    the parent's already allocated cents down so no cent is lost to rounding.
    """
    x0, x1 = left
    y0, y1 = right
    first = round((x1 - x0) * _midpoint(right) * scale)
    if y0 == y1:
        first = cents
    return [
        {"key": left_key, "before": float(x0), "after": float(x1), "impact_cents": first},
        {"key": right_key, "before": float(y0), "after": float(y1), "impact_cents": cents - first},
    ]


def _ratios(numerators, denominators):
    return tuple(Fraction(a, b) for a, b in zip(numerators, denominators))


def _factors(revenue, counts, issues):
    """Ratios are derived from period totals, never from an average of row ratios."""
    delta = revenue[1] - revenue[0]
    money = tuple(Fraction(value, 100) for value in revenue)
    orders, visits, units = (counts.get(k) for k in ("orders", "visits", "units"))
    if not orders:
        if units:
            return _split("units", "unit_revenue", units, _ratios(money, units), delta, 100)
        return []

    basket = _ratios(money, orders)
    result = _split("orders", "order_value", orders, basket, delta, 100)
    if visits:
        if any(o > v for o, v in zip(orders, visits)):
            issues.append("visits_below_orders")
        else:
            result[0]["components"] = _split(
                "visits", "conversion", visits, _ratios(orders, visits),
                result[0]["impact_cents"], _midpoint(basket) * 100)
    if units:
        result[1]["components"] = _split(
            "basket_size", "unit_revenue", _ratios(units, orders), _ratios(money, units),
            result[1]["impact_cents"], _midpoint(orders) * 100)
    return result


def _counts(values, keys):
    """A missing count invalidates that segment's factor, not its revenue."""
    totals, invalid = {}, set()
    for key, raw in zip(keys, values):
        try:
            value = Decimal(str(raw))
            if not value.is_finite() or not 0 <= value <= 2**52 or value != value.to_integral_value():
                invalid.add(key)
                continue
            totals[key] = totals.get(key, 0) + int(value)
        except (DecimalException, ValueError):
            invalid.add(key)
    return {key: count for key, count in totals.items() if key not in invalid and 0 < count <= 2**52}


def count_totals(frame, labels, months, roles, profiles):
    """Only complete additive counts or unique order rows can define a denominator."""
    candidates = {}
    for column in frame.columns:
        key = commerce_count_kind(column)
        unit = (profiles.get(column) or {}).get("unit")
        if key and roles.get(column) == "measure" and unit in (None, "count", "number"):
            candidates.setdefault(key, []).append(column)
    keys = list(zip(months, labels))
    sources, totals, issues = {}, {}, []
    for key, columns in candidates.items():
        if len(columns) > 1:
            issues.append("ambiguous_" + key)
            continue
        sources[key] = columns[0]
        totals[key] = _counts(frame[columns[0]], keys)

    # Count rows as orders only with an explicit, complete, unique order key.
    if "orders" not in candidates:
        ids = [c for c in frame.columns if roles.get(c) == "identifier"
               and str(c).casefold().replace("_", "").replace(" ", "") in {"orderid", "transactionid", "номерзаказа"}]
        if len(ids) == 1:
            codes = frame[ids[0]].astype("string").str.strip()
            if codes.notna().all() and codes.ne("").all() and codes.is_unique:
                sources["order_ids"] = ids[0]
                totals["orders"] = Counter(keys)
            else:
                issues.append("invalid_ids")
    return sources, totals, issues


def scenario_bases(month, amounts, totals):
    """Preserve integer source totals. An invalid segment cannot silently leave a pooled rate."""
    def base(segments):
        result = {"cents": sum(amounts[s] for s in segments)}
        for key, values in totals.items():
            counts = [values.get((month, s)) for s in segments]
            if all(counts) and sum(counts) <= 2**52:
                result[key] = sum(counts)
        if "visits" in result and ("orders" not in result or any(
                totals["orders"][month, s] > totals["visits"][month, s] for s in segments)):
            del result["visits"]
        if result["cents"] > 0 and ("orders" in result or "units" in result):
            return result

    return {"total": base(amounts), "segments": [
        dict(item, label=segment) for segment in amounts if (item := base([segment])) is not None
    ]}


def attach_factors(answer, frame, labels, months, sums, roles, profiles):
    """Use exactly the selected rows, segment labels and minor-unit totals of the parent comparison."""
    sources, totals, issues = count_totals(frame, labels, months, roles, profiles)
    current = next(reversed(sums))
    answer["scenario_bases"] = scenario_bases(current, sums[current], totals)
    answer["factor_sources"] = sources
    for row in answer["rows"]:
        segment = row["segment"]
        row["factors"] = []
        if row["absent_before"] or row["absent_after"]:
            row["factor_issues"] = ["absent"]
            continue
        revenue = tuple(period[segment] for period in sums.values())
        if min(revenue) < 0:
            row["factor_issues"] = ["negative_revenue"]
            continue
        reasons = issues.copy()
        counts = {}
        for key, values in totals.items():
            pair = tuple(values.get((month, segment)) for month in sums)
            if None in pair:
                reasons.append("invalid_" + key)
            else:
                counts[key] = pair
        row["factors"] = _factors(revenue, counts, reasons)
        if not row["factors"] and not reasons:
            reasons.append("need_counts")
        row["factor_issues"] = reasons
