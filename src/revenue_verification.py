"""Rebuild monthly money and count totals without the production decomposition."""

from collections import defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from math import ceil, prod

import pandas as pd

from src.calculation_verification import compare, require
from src.change_effect import as_times
from src.revenue_scenarios import parse_scenario


def _source_totals(frame, answer):
    current = answer["current"]
    months = {current, answer.get("prior", current)}
    dates = as_times(frame[answer["time"]]) if current else None
    if current:
        require(not dates.isna().any())
        periods = dates.dt.strftime("%Y-%m").tolist()
        days = defaultdict(set)
        for period, day in zip(periods, dates.dt.day):
            days[period].add(day)
        monthly = all(seen == {1} for seen in days.values()) or all(
            seen == {pd.Period(period, freq="M").days_in_month} for period, seen in days.items())
        if not monthly:
            for period in months:
                require(len(days[period]) == pd.Period(period, freq="M").days_in_month)
        if answer["operation"] == "revenue_scenario":
            latest = pd.Period(max(periods), freq="M")
            if not monthly and latest.days_in_month not in days[str(latest)]:
                latest -= 1
            compare(current, str(latest))
    else:
        require(not answer["time"])
        periods = [""] * len(frame)
    selected = [i for i, month in enumerate(periods) if month in months]
    compare(answer["used"], len(selected))
    labels = frame[answer["group"]].tolist() if answer["group"] else [""] * len(frame)
    names = [str(labels[i]).strip() if not pd.isna(labels[i]) else "" for i in selected]
    missing = "(missing)"
    known = set(names)
    while missing in known:
        missing = "(" + missing + ")"
    amounts = frame[answer["measure"]].tolist()
    sources = {key: frame[col].tolist() for key, col in answer["factor_sources"].items()}
    unique = set()
    magnitude = 0
    totals = defaultdict(dict)
    for i, label in zip(selected, names):
        base = totals[periods[i], label or (missing if answer["group"] else "")]
        cents = Decimal(str(amounts[i])) * 100
        require(cents.is_finite() and abs(cents - round(cents)) <= Decimal("0.000001"))
        magnitude += abs(round(cents))
        require(magnitude <= 2**52)
        base["cents"] = base.get("cents", 0) + round(cents)
        for key, column in sources.items():
            if key == "order_ids":
                identity = str(column[i]).strip()
                require(identity and not pd.isna(column[i]) and identity not in unique)
                unique.add(identity)
                base["orders"] = base.get("orders", 0) + 1
                continue
            try:
                value = Decimal(str(column[i]))
                valid = value.is_finite() and value >= 0 and value == int(value)
            except (InvalidOperation, ValueError):
                valid = False
            subtotal = base.get(key, 0)
            base[key] = subtotal + int(value) if valid and subtotal is not None else None
    for base in totals.values():
        for key in list(base):
            if key != "cents" and not (base[key] and 0 < base[key] <= 2**52):
                del base[key]
    require({period for period, _ in totals} == months)
    return totals, dates


def _baseline(parts):
    result = {"cents": sum(item["cents"] for item in parts)}
    for key in ("orders", "visits", "units"):
        if all(key in item for item in parts):
            count = sum(item[key] for item in parts)
            if count <= 2**52:
                result[key] = count
    if "orders" not in result or any(p.get("orders", 0) > p.get("visits", 0) for p in parts):
        result.pop("visits", None)
    if result["cents"] > 0 and ("orders" in result or "units" in result):
        return result


def _drivers(base):
    money = Fraction(base["cents"], 100)
    values = {key: Fraction(base[key]) for key in ("orders", "visits", "units") if key in base}
    if "orders" in values:
        values["order_value"] = money / values["orders"]
        if "visits" in values:
            values["conversion"] = values["orders"] / values["visits"]
        if "units" in values:
            values["basket_size"] = values["units"] / values["orders"]
    if "units" in values:
        values["unit_revenue"] = money / values["units"]
    return values


def _scenario(question, base, answer):
    plan = parse_scenario(question)
    compare(answer["plan"], plan)
    values = _drivers(base)
    if "conversion" in values:
        values["conversion"] *= 100
    multipliers, impacts = [], {}
    for key, (mode, raw) in plan.items():
        original = values[key]
        target = Fraction(raw)
        if mode == "by":
            target = original + original * target / 100
        elif mode == "goal":
            target = Fraction(ceil(100 * target / base["orders"]), 100)
        else:
            require(mode == "to")
        require(target >= 0 and (key != "conversion" or target <= 100))
        multipliers.append(target / original)
        impacts[key] = dict(value=float(target), delta=round(base["cents"] * target / original) - base["cents"])
    result = round(base["cents"] * prod(multipliers))
    compare(answer["scenario"], dict(cents=result, delta=result - base["cents"], impacts=impacts))


def _factor_pair(pair, keys, prior, current, delta, scale):
    # Average the two possible orders of substitution. The second factor absorbs
    # the cent remainder, except when unchanged and the whole movement belongs to the first.
    x, y = keys
    compare([entry["key"] for entry in pair], list(keys))
    for entry in pair:
        compare(entry["before"], float(prior[entry["key"]]))
        compare(entry["after"], float(current[entry["key"]]))
    change = (current[x] - prior[x]) * scale
    first = delta if prior[y] == current[y] else round((change * prior[y] + change * current[y]) / 2)
    compare(pair[0]["impact_cents"], first)
    compare(pair[1]["impact_cents"], delta - first)


def _factors(row, old, new):
    factors = row["factors"]
    if not old or not new or min(old["cents"], new["cents"]) < 0:
        require(not factors)
        return
    a, b = _drivers(old), _drivers(new)
    common = a.keys() & b.keys()
    if not common.intersection({"orders", "units"}):
        require(not factors)
        return
    keys = ("orders", "order_value") if "orders" in common else ("units", "unit_revenue")
    _factor_pair(factors, keys, a, b, new["cents"] - old["cents"], 100)
    nested = {}
    if "orders" in common:
        if "visits" in common and max(a["conversion"], b["conversion"]) <= 1:
            nested[0] = ("visits", "conversion")
        if "units" in common:
            nested[1] = ("basket_size", "unit_revenue")
    for i, factor in enumerate(factors):
        children = factor.get("components", [])
        if i in nested:
            other = keys[1 - i]
            _factor_pair(children, nested[i], a, b, factor["impact_cents"], 50 * (a[other] + b[other]))
        else:
            require(not children)


def verify_revenue(frame, question, answer):
    totals, dates = _source_totals(frame, answer)
    current = {name: item for (period, name), item in totals.items() if period == answer["current"]}
    baseline = _baseline(list(current.values()))
    segments = [dict(base, label=name) for name, part in current.items()
                if answer["group"] and (base := _baseline([part]))]
    compare(answer["scenario_bases"], dict(total=baseline, segments=segments))
    if answer["operation"] == "revenue_scenario":
        compare(answer["total"], len(frame))
        _scenario(question, baseline, answer)
        return
    require(answer["operation"] == "revenue_change" and answer["prior"] < answer["current"])
    prior = {name: item for (period, name), item in totals.items() if period == answer["prior"]}
    changes = {key: current.get(key, {}).get("cents", 0) - prior.get(key, {}).get("cents", 0)
               for key in prior.keys() | current.keys()}
    before = sum(item["cents"] for item in prior.values())
    after = sum(item["cents"] for item in current.values())
    losses = -sum(x for x in changes.values() if x < 0)
    gains = sum(x for x in changes.values() if x > 0)
    compare(answer["change"], (after - before) / 100)
    compare(answer["losses"], losses / 100)
    compare(answer["gains"], gains / 100)

    def check_amounts(item, a, b):
        compare(item["before"], a / 100)
        compare(item["after"], b / 100)
        compare(item["relative_change"], (b - a) / a if a > 0 and b >= 0 else None)

    check_amounts(answer, before, after)
    days = [pd.Period(answer[k], freq="M").days_in_month for k in ("prior", "current")]
    if days[0] != days[1] and dates.dt.normalize().nunique() > dates.dt.strftime("%Y-%m").nunique():
        compare(answer["daily"], [before / 100 / days[0], after / 100 / days[1]])
    else:
        require("daily" not in answer)
    compare([r["segment"] for r in answer["rows"]], sorted(changes, key=lambda k: (changes[k], k)))
    for row in answer["rows"]:
        name = row["segment"]
        old, new = prior.get(name, {}), current.get(name, {})
        check_amounts(row, old.get("cents", 0), new.get("cents", 0))
        compare(row["absent_before"], not old)
        compare(row["absent_after"], not new)
        compare(row["contribution"], changes[name] / 100)
        compare(row["loss_share"], -changes[name] / losses if changes[name] < 0 else None)
        _factors(row, old, new)
