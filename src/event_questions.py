"""Parse event frequencies separately from the conditions on each event."""

import re

from src.answer_filters import FilterIssue, resolve_filters
from src.column_semantics import column_terms, currency_codes, named_columns
from src.event_aggregates import COMPARISON as _COMPARISON, NUMBER as _NUMBER
from src.event_aggregates import aggregate_request, aggregate_tail, bind_aggregate
from src.question_metrics import _event_filter
from src.semantic_contract import infer_column_unit


_REQUEST = re.compile(
    r"(?:(?P<count>how many|count|сколько)|(?:what )?(?:percentage|share|fraction|proportion) of|"
    r"(?:какая )?доля|(?:какой )?процент) (?:(?:unique|different|distinct|individual|разных|уникальных) )?"
    r"(?P<entity>[\w-]+) (?P<body>.+)", re.I)
_COUNTS = {"at least": ">=", "no fewer than": ">=", "at most": "<=", "no more than": "<=",
           "more than": ">", "fewer than": "<", "less than": "<", "exactly": "=",
           "не менее": ">=", "минимум": ">=", "как минимум": ">=", "более": ">",
           "ровно": "=", "не более": "<=", "меньше": "<"}
_NUMBERS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "две": 2, "два": 2, "двух": 2, "три": 3, "трех": 3, "трёх": 3}
_INTEGER = rf"(?:\d{{1,6}}|{'|'.join(_NUMBERS)})"
_FREQUENCY = re.compile(
    r"(?:(?:who )?(?:had|made|placed|ran|(?P<completed>completed)|delivered)|with|совершили|выполнили|с) "
    rf"(?:(?P<op>{'|'.join(_COUNTS)}) (?P<n>{_INTEGER}) |(?P<count>{_INTEGER}) or (?P<direction>more|fewer) |"
    r"(?P<single>an? |одну |один |(?=заказ |покупку )))"
    r"(?:(?P<status>failed|paid|cancelled|canceled|successful|refunded|completed) )?"
    r"(?P<event>trips?|orders?|purchases?|returns?|payments?|deliveries|delivery|loads?|transactions?|shipments?|"
    r"visits?|bookings?|sessions?|calls?|tickets?|incidents?|donations?|поездок|поездки|рейсов|заказов|заказа|"
    r"заказ|покупку|покупки|покупок)"
    r"(?: (?P<test>.+))?", re.I)
_PERIOD = re.compile(r" ((?:in|during|в|за) (?:[a-zа-яё]+ )?\d{4}(?:-\d{2}){0,2})$", re.I)
_GROUP = re.compile(r" (?:by|по) ([\w-]+)$", re.I)
_NOUN = {"companies": "company", "водителей": "driver", "водители": "driver", "поездок": "trip",
         "рейсов": "trip", "поездки": "trip", "заказов": "order", "заказа": "order", "заказ": "order",
         "покупку": "purchase", "покупки": "purchase", "покупок": "purchase", "deliveries": "delivery"}
# These fields supply evidence for a domain noun when there is no event key.
_CONTEXT = {"trip": ("Route", "TripType"), "order": ("OrderAmount", "OrderStatus", "OrderValue"),
            "payment": ("PaymentStatus", "PaymentAmount"), "load": ("LoadKg", "LoadWeightKg"),
            "delivery": ("DeliveryTime", "DeliveryMinutes"), "call": ("CallDuration", "CallMinutes"),
            "visit": ("VisitType", "VisitDate"), "booking": ("BookingDate",), "session": ("SessionMinutes",)}


def _singular(word):
    word = word.casefold()
    return _NOUN.get(word, word.removesuffix("s"))


def _event_condition(event, test):
    if not test:
        return {}
    if match := re.fullmatch(rf"(?:worth |of |на сумму )?({_COMPARISON}) (\$?)({_NUMBER})"
                             r"( USD| dollars?| доллар(?:ов|а)?)?(?: each)?", test, re.I):
        return dict(fields=[event + "Amount", event + "Value", "Amount"], op=match[1], number=match[3],
                    money=True, usd=bool(match[2] or match[4]))
    if match := re.fullmatch(
            rf"(?:delayed by|with (?:a )?delay of|с задержкой) ({_COMPARISON}) ({_NUMBER}) "
            r"(minutes?|hours?|seconds?|минут\w*)", test, re.I):
        unit = match[3].lower()
        scale = "minutes" if unit.startswith(("min", "мин")) else unit.rstrip("s") + "s"
        return dict(fields=["Delay" + scale, event + "Delay" + scale], op=match[1], number=match[2])
    if match := re.fullmatch(rf"(?:heavier than|weighing over) ({_NUMBER}) (?:kg|kilograms?)", test, re.I):
        return dict(fields=[event + "Kg", event + "WeightKg"], op=">", number=match[1])
    if match := re.fullmatch(rf"(?:lasting|that lasted) ({_COMPARISON}) ({_NUMBER}) (minutes?|hours?|seconds?)",
                             test, re.I):
        unit = match[3].lower().rstrip("s") + "s"
        return dict(fields=["Duration" + unit, event + unit, event + "Duration" + unit],
                    op=match[1], number=match[2])
    if match := re.fullmatch(r"(?:where|with|где) (.+)", test, re.I):
        return dict(expression=match[1])
    return None


def _action(body):
    """An action can encode a category, a threshold or both a population and a threshold."""
    if match := re.fullmatch(r"ran (?:an? )?([\w-]+) trip", body, re.I):
        return "trip", dict(fields=["Route", "TripType"], label=match[1]), ""
    if match := re.fullmatch(r"(?:used|supported|selected|chose) (?:the )?([\w-]+) "
                             r"(plan|campaign|tariff|service|channel)(?: at least once)?", body, re.I):
        return "record", dict(fields=[match[2]], label=match[1]), ""
    if match := re.fullmatch(rf"on (?:the )?([\w-]+) ([\w-]+) recorded ({_COMPARISON}) "
                             rf"({_NUMBER}) ([\w-]+) (liters|kwh|kg|minutes|hours) at least once", body, re.I):
        return ("record", dict(fields=[match[5] + match[6]], op=match[3], number=match[4]),
                f"where {match[2]} = {match[1]}")
    if match := re.fullmatch(r"(?:хотя бы раз )?посетили (клуб|филиал|магазин) ([\w-]+)", body, re.I):
        field = {"клуб": "Club", "филиал": "Branch", "магазин": "Store"}[match[1].lower()]
        return "record", dict(fields=[field], label=match[2]), ""
    return None


def parse_event(text):
    """Accept complete requests only. Keep the period outside the event predicate."""
    request = _REQUEST.fullmatch(text)
    if not request:
        return None
    body, entity = request["body"], request["entity"]
    group, scope = None, ""
    for _ in range(2):
        if not group and (part := _GROUP.search(body)):
            group, body = part[1], body[:part.start()]
        elif not scope and (part := _PERIOD.search(body)):
            scope, body = part[1], body[:part.start()]
        else:
            break
    metric = None
    if match := _FREQUENCY.fullmatch(body):
        event = _singular(match["event"])
        if match["single"] is not None and not match["test"] and not match["status"]:
            return None  # Leave plain actions to the distinct-count grammar.
        metric = aggregate_tail(event, match["test"])
        condition = {} if metric else _event_condition(event, match["test"])
        if condition is None or (match["completed"] and match["status"]):
            return None
        if status := match["completed"] or match["status"]:
            condition["status"] = status
        raw = (match["n"] or match["count"] or "1").lower()
        threshold = int(raw) if raw.isdecimal() else _NUMBERS[raw]
        comparison = _COUNTS.get((match["op"] or "").lower(), ">=")
        if (match["direction"] or "").lower() == "fewer":
            comparison = "<="
    elif aggregate := aggregate_request(body):
        event, metric = aggregate
        condition, comparison, threshold = {}, ">=", 1
    elif action := _action(body):
        event, condition, population = action
        scope = " ".join(x for x in (population, scope) if x)
        comparison, threshold = ">=", 1
    else:
        return None
    key = (dict(key=entity) if entity.lower().endswith(("id", "key")) else
           dict(entity=_NOUN.get(entity.lower(), entity.lower())))
    plan = dict(reduction="events", output="count" if request["count"] else "share", event=event,
                event_test=condition, compare=comparison, threshold=str(threshold), group=group,
                scope=scope, **key)
    if metric:
        plan["event_metric"] = metric
    return plan


def _choices(fields, roles):
    return {c for name in fields for c in named_columns(name, roles)}


def _event_type(plan, frame, roles):
    """Validate the event key and select its type in a mixed event log."""
    event = plan["event"]
    if event == "record" and "event_metric" not in plan:
        return []
    types = _choices(["EventType", "EventKind", "Event"], roles)
    transaction = event in {"purchase", "return"}
    if event == "record":
        metric = plan["event_metric"]
        monetary = metric.get("money") or any(
            column_terms(field) & {"amount", "revenue", "cost", "spend"} for field in metric["fields"])
        # A total over unspecified records cannot choose a subset of a mixed log.
        for field in types | _choices(["TransactionType", "Kind", "TransactionKind"], roles):
            values = frame[field].astype("string").str.strip()
            if values.isna().any() or values.eq("").any() or values.nunique() != 1:
                raise FilterIssue("event_column")
            if monetary and values.str.casefold().isin({"refund", "return", "возврат"}).any():
                raise FilterIssue("event_column")
        if monetary:
            keys = ["Transaction", "Order", "Purchase", "Donation", "Payment"]
        elif metric.get("time_scale"):
            keys = ["Session", "Visit"]
        else:
            keys = ["Load", "Shipment", "Delivery"]
    else:
        keys = [event, "transaction"] if transaction else [event]
        plural = "deliveries" if event == "delivery" else event + "s"
        if _choices([event + "Count", plural, "Total" + plural, "NumberOf" + plural], roles):
            raise FilterIssue("metric_grain")
    ids = _choices([key + suffix for key in keys for suffix in ("ID", "Key", "Number")], roles)
    specific_key = bool(ids)
    if not ids:
        ids = _choices(["EventID", "EventKey", "EventNumber"], roles)
    if not ids and event == "purchase":
        ids = _choices(["OrderID", "OrderKey", "OrderNumber"], roles)
    if ids:
        if len(ids) != 1 or roles[next(iter(ids))] != "identifier" or plan["key"] in ids:
            raise FilterIssue("metric_grain")
        plan["event_id"] = ids.pop()
    if event == "record":
        return []
    if transaction:
        return [_event_filter("sale" if event == "purchase" else "return", frame, roles)]
    if types:
        if len(types) != 1 or roles[next(iter(types))] != "category":
            raise FilterIssue("event_column")
        return resolve_filters(f"{types.pop()} = {event}", frame, roles, {})
    driver_delay = (event == "trip" and "driver" in column_terms(plan["key"])
                    and any("delay" in column_terms(c) for c in roles))
    if not (specific_key or driver_delay or _choices(_CONTEXT.get(event, ()), roles)
            or any(event in column_terms(c) for c in roles)):
        raise FilterIssue("metric_grain")
    return []


def bind_event(plan, frame, roles, units):
    """Resolve the event grain and the complete test against reviewed columns."""
    spec = plan.pop("event_test")
    types = _event_type(plan, frame, roles)
    if "fields" in spec:
        candidates = _choices(spec["fields"], roles)
        if len(candidates) != 1:
            raise FilterIssue("metric_column")
        field = candidates.pop()
        if "label" in spec:
            if roles[field] != "category":
                raise FilterIssue("metric_column")
            expression = f"{field} = {spec['label']}"
        else:
            if roles[field] != "measure":
                raise FilterIssue("metric_column")
            if spec.get("money"):
                plan["usd"] = spec["usd"]
            op = {"более": ">", "свыше": ">", "дороже": ">"}.get(spec["op"].lower(), spec["op"])
            expression = f"{field} {op} {spec['number'].replace(',', '')}"
    else:
        expression = spec.get("expression")
    tests = resolve_filters(expression, frame, roles, units) if expression else []
    if "status" in spec:
        fields = _choices([plan["event"] + "Status", "Status"], roles)
        if len(fields) != 1 or roles[next(iter(fields))] != "category":
            raise FilterIssue("metric_column")
        tests.extend(resolve_filters(f"{fields.pop()} = {spec['status']}", frame, roles, units))
    tests.extend(types)
    if any(rule["op"] == "dates" for rule in tests):
        raise FilterIssue("filter_date")
    for rule in tests:
        if rule["op"] in {"in", "!="}:
            continue
        column = rule["column"]
        unit = units.get(column) or infer_column_unit(frame, column, {"role": "measure", "is_numeric": True})
        if unit == "currency" or currency_codes(column):
            if spec.get("fields") and not spec.get("money"):
                raise FilterIssue("business_units")
            plan.setdefault("money_fields", []).append(column)
        elif spec.get("money"):
            raise FilterIssue("business_units")
    if tests:
        plan["predicate"] = tests
    plan.update(measure=tests[0]["column"] if tests else plan["key"], input_unit="count",
                unit="percent" if plan["output"] == "share" else "count")
    if "event_metric" in plan:
        bind_aggregate(plan, frame, roles, units)
