"""Resolve thresholds on a sum or mean of events belonging to one ID."""

from decimal import Decimal
import re

from src.answer_filters import FilterIssue, _SYMBOL
from src.column_semantics import column_terms, currency_codes, is_rate_name, named_columns
from src.semantic_contract import infer_column_unit


NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
COMPARISON = (r"(?:more than|greater than|over|above|at least|at most|less than|below|under|"
              r"более|больше|свыше|выше|дороже|не менее|не более|меньше|>=|>|<=|<|=)")
_MONEY = rf"({COMPARISON}) (\$?)({NUMBER})( USD| dollars?| доллар(?:ов|а)?)?"
_AVERAGE = (r"averaging|with (?:an? )?(?:average|mean) (?:value|amount|ticket|check)(?: of)?|"
            r"со средним чеком|со средней суммой")
_TOTAL = (r"totalling|totaling|worth a combined|with (?:a )?(?:combined|total) (?:value|amount)(?: of)?|"
          r"на общую сумму")
_EVENT = r"order|purchase|payment|transaction|donation"
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def _metric(aggregation, fields, op, number, **options):
    symbol = {"более": ">", "свыше": ">", "дороже": ">"}.get(op.lower(), op.lower())
    return dict(aggregation=aggregation, fields=fields, compare=_SYMBOL.get(symbol, symbol),
                threshold=number.replace(",", ""), **options)


def _money(aggregation, fields, op, sign, number, suffix):
    return _metric(aggregation, fields, op, number, money=True, usd=bool(sign or suffix))


def record_metric(operation, field, op, sign, number, suffix):
    """A named column supplies the unit unless the request also specifies dollars."""
    mean = operation.lower() in {"average", "mean", "средним", "среднее"}
    dollars = bool(sign or suffix)
    return _metric("mean" if mean else "sum", [field], op, number, money=dollars, usd=dollars)


def _amounts(event):
    return [event + "Amount", event + "Value", "Amount"]


def _duration(prefixes, aggregation, op, number, unit):
    number = str(_WORDS.get(number.lower(), number))
    scale = unit.lower().rstrip("s") + "s"
    fields = [prefix + suffix for prefix in prefixes for suffix in ("Hours", "Minutes")]
    return _metric(aggregation, fields, op, number, physical=True, time_scale=scale)


def aggregate_tail(event, tail):
    """A frequency and an aggregate must concern exactly the same events."""
    if not tail:
        return None
    # Only remove a repeated noun when it names the event being counted.
    tail = re.sub(rf"\b(average|mean|total|combined) {re.escape(event)} (value|amount)\b",
                  r"\1 \2", tail, flags=re.I)
    tail = re.sub(r"^and (?=(?:an? )?(?:average|mean|total|combined) )", "with ", tail, flags=re.I)
    if match := re.fullmatch(rf"(?:(?:and|и) )?({_AVERAGE}|{_TOTAL}) {_MONEY}", tail, re.I):
        aggregation = "mean" if re.fullmatch(_AVERAGE, match[1], re.I) else "sum"
        return _money(aggregation, _amounts(event), *match.groups()[1:])
    if match := re.fullmatch(rf"(?:worth |of )?{_MONEY} (in total|combined|on average)", tail, re.I):
        aggregation = "mean" if match[5].lower() == "on average" else "sum"
        return _money(aggregation, _amounts(event), *match.groups()[:4])
    if match := re.fullmatch(rf"(?:lasting|weighing) ({COMPARISON}) ({NUMBER}) "
                             r"(minutes?|hours?|kg) (in total|combined|on average)", tail, re.I):
        aggregation = "mean" if match[4].lower() == "on average" else "sum"
        if tail.lower().startswith("weighing"):
            if match[3].lower() != "kg":
                return None
            return _metric(aggregation, [event + "Kg", event + "WeightKg"], match[1], match[2], physical=True)
        if match[3].lower() == "kg":
            return None
        return _duration(["Duration", event, event + "Duration"], aggregation, match[1], match[2], match[3])
    if match := re.fullmatch(rf"with (?:an? )?(average|total) ([\w-]+) ({COMPARISON}) ({NUMBER})", tail, re.I):
        return _metric("mean" if match[1].lower() == "average" else "sum", [match[2]], match[3], match[4])
    return None


def aggregate_request(body):
    """Recognize a complete entity condition without a separate frequency clause."""
    if match := re.fullmatch(rf"(?:with|had|whose) (?:an? )?(average|mean|total) ({_EVENT}) "
                             rf"(?:value|amount) (?:of |was |is )?{_MONEY}", body, re.I):
        event = match[2].lower()
        aggregation = "sum" if match[1].lower() == "total" else "mean"
        return event, _money(aggregation, _amounts(event), *match.groups()[2:])
    if match := re.fullmatch(rf"(?:(?:суммарно |в сумме )?потратили|spent) (?:in total |суммарно |в сумме )?{_MONEY}"
                             rf"(?: in total| суммарно| в сумме)?(?: (?:on|across) ({_EVENT})s)?", body, re.I):
        event = (match[5] or "record").lower()
        fields = _amounts(event) if event != "record" else ["Amount", "Spend", "OrderAmount", "OrderValue"]
        return event, _money("sum", fields, *match.groups()[:4])
    if match := re.fullmatch(rf"(?:gave|donated|contributed) {_MONEY} in total(?: before processing fees)?", body, re.I):
        return "record", _money("sum", _amounts("donation"), *match.groups())
    if match := re.fullmatch(rf"(?:delivered|shipped|received) ({COMPARISON}) ({NUMBER}) (kg|liters)"
                             r"(?: of ([\w-]+))? in total(?: across all (?:their )?(loads|shipments|deliveries))?",
                             body, re.I):
        noun = match[4] or {"loads": "Load", "shipments": "Shipment", "deliveries": "Delivery"}.get(
            (match[5] or "").lower(), "Weight" if match[3].lower() == "kg" else "Volume")
        return "record", _metric("sum", [noun + match[3]], match[1], match[2], physical=True)
    if match := re.fullmatch(rf"spent ({COMPARISON}) ({NUMBER}|{'|'.join(_WORDS)}) (hours?|minutes?)"
                             r"(?: training| in sessions)? in total", body, re.I):
        return "record", _duration(["Duration", "Training", "Session"], "sum", *match.groups())
    return None


def bind_aggregate(plan, frame, roles, units):
    """Keep the aggregate threshold out of the row predicate."""
    metric = plan["event_metric"]
    candidates = {c for name in metric.pop("fields") for c in named_columns(name, roles)}
    if len(candidates) != 1:
        raise FilterIssue("metric_column")
    field = candidates.pop()
    if (roles[field] != "measure" or is_rate_name(field)
            or column_terms(field) & {"avg", "average", "mean", "median", "percentile"}):
        raise FilterIssue("metric_column")
    unit = units.get(field) or infer_column_unit(frame, field, {"role": "measure", "is_numeric": True})
    if unit in {"ratio", "percent"}:
        raise FilterIssue("business_units")
    if metric.pop("money", False) and unit != "currency":
        raise FilterIssue("business_units")
    if metric.pop("physical", False) and unit != "number":
        raise FilterIssue("business_units")
    if unit == "currency" or currency_codes(field):
        plan.setdefault("money_fields", []).append(field)
        plan["usd"] = metric.pop("usd", False)
    if scale := metric.pop("time_scale", None):
        stored = "hours" if field.lower().endswith("hours") else "minutes"
        if scale != stored:
            if scale != "hours":
                raise FilterIssue("business_units")
            metric["threshold"] = str(Decimal(metric["threshold"]) * 60)
    plan["measure"] = field
