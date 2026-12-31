"""Bind an eligible set of IDs independently of the later qualifying events."""

import re

import pandas as pd

from src.answer_filters import FilterIssue, _MONTHS, _period
from src.change_effect import as_times
from src.column_semantics import named_columns
from src.event_aggregates import aggregate_request, bind_aggregate


_REQUEST = re.compile(
    r"(?:(?P<count>how many|count|сколько|число)|(?:what )?(?:share|percentage|percent|fraction|proportion) of|"
    r"(?:какая )?доля|(?:какой )?процент) (?:all |distinct |unique |всех )?"
    r"(?P<active>active |активных )?(?P<entity>customers|users|buyers|clients|клиентов|пользователей|покупателей|"
    r"listeners|слушателей|subscribers|leads|subjects|[\w-]+ID)"
    r",? (?P<body>.+)", re.I)
_MONTH = r"(?:[a-zа-яё]+(?: \d{4})?|\d{4}-\d{2})"
_BUY = r"(?:purchased|bought(?: something)?|made a purchase|совершил[аи]? покупку|купил[аи]?)"
_JOIN = r"(?:registered|signed up|joined|зарегистрировались|зарегистрированных)"
_COHORT = re.compile(
    rf"(?:(?:who|that|которые) )?(?P<start>{_JOIN}|{_BUY}) (?:in|during|в|за) (?P<first>{_MONTH}),? "
    rf"(?:and |и )?(?:then |later |затем )?{_BUY}(?P<again> again| снова)? "
    rf"(?:in|during|в|за) (?P<last>{_MONTH})", re.I)
_PAIR = re.compile(
    rf"(?:who had|with) (?:an? )?([\w-]+) event in ({_MONTH}),? "
    rf"(?:then )?had (?:an? )?([\w-]+) event in ({_MONTH})", re.I)
_ANCHORED_PAIR = re.compile(
    rf"with ([a-z]+) in ({_MONTH}) and a subsequent ([a-z]+) in ({_MONTH}) among \2 \1s", re.I)
_NUMBERS = {"one": 1, "two": 2, "three": 3, "два": 2, "две": 2, "двух": 2, "три": 3, "трех": 3, "трёх": 3}
_MINIMUM = rf"(?:at least|no fewer than|не менее|как минимум|минимум) (\d{{1,6}}|{'|'.join(_NUMBERS)})"
_ENTRY = re.compile(
    rf"(?:who |with |которые )?(started a trial|signed up|registered|зарегистрировались|зарегистрированных|"
    rf"начали пробный период) (?:in|в) ({_MONTH}),? (?:then |затем )?"
    rf"(?:(subscribed|made a purchase|bought something|оформили подписку|совершил[аи]? покупку)|"
    rf"(?:made|placed|совершил[аи]?) {_MINIMUM} (?:purchases|покупки|покупок)) (?:in|в) ({_MONTH})", re.I)
_EVENTS = re.compile(
    rf"(?:with|had|с) {_MINIMUM} (?:([\w-]+) events?|events? where (EventType|EventKind|Action|Event) = ([\w-]+))"
    rf"(?: (?:in|during|в|за) ({_MONTH}))?", re.I)
_SUBSCRIBED = re.compile(
    rf"(?:subscribed|оформили подписку) (?:at least twice|{_MINIMUM} (?:times?|раз|раза))"
    rf"(?: (?:in|during|в) ({_MONTH})| за весь период)?", re.I)
_REPEAT = re.compile(
    rf"(?:made (?:a )?repeat purchases?|purchased (?:again|more than once|at least twice)|"
    rf"bought (?:again|more than once)|совершил[аи]? повторную покупку|купил[аи]? повторно)"
    rf"(?: (?:in|during|в|за) ({_MONTH}))?", re.I)
_RETURN = re.compile(
    r"(?:first )?(?:bought|purchased) (?:a product|an item|something) and (?:then |later |subsequently )?"
    r"returned (?:it|the same (?:item|product))|(?:сначала )?купили товар,? (?:а |и )?(?:затем |потом )?вернули его", re.I)
_LABELS = {
    "purchase": {"sale", "sold", "purchase", "продажа", "покупка"},
    "registration": {"registration", "registered", "signup", "signedup", "регистрация"},
    "trial": {"trial", "trialstart", "trialstarted"},
    "subscription": {"subscribe", "subscription", "subscribed", "подписка"},
    "return": {"return", "returned", "возврат"},
}
_ENTITY = {"customers": "Customer", "клиентов": "Customer", "users": "User", "пользователей": "User",
           "clients": "Client", "buyers": "Buyer", "покупателей": "Buyer", "listeners": "Listener",
           "слушателей": "Listener", "subscribers": "Subscriber", "leads": "Lead", "subjects": "Subject"}


def parse_audience(text):
    # In a changing segment, "by ... of their ... " specifies the entry group.
    if m := re.fullmatch(rf"by (?:the )?([\w-]+) of their ({_MONTH}) ([a-z]+), "
                         rf"what (?:percentage|share|percent) of (?:those|these) (leads|customers|users|subjects) "
                         rf"(?:made|had) (?:an? )?([a-z]+) in ({_MONTH})", text, re.I):
        text = f"what percentage of {m[4]} with a {m[3]} event in {m[2]} had a {m[5]} event in {m[6]} by {m[1]}"
    if m := re.fullmatch(r"including trial-only users, (what (?:percent|percentage|share) of all "
                         r"(?:listeners|users|customers) subscribed .+)", text, re.I):
        result = parse_audience(m[1])
        if result and result.get("target_action") == "subscription" and not result.get("period"):
            return dict(result, include_trial=True)
        return None
    if match := re.fullmatch(rf"((?:какой )?процент|(?:какая )?доля) зарегистрировавшихся в ({_MONTH}) "
                             r"(клиентов|пользователей) (.+)", text, re.I):
        text = f"{match[1]} {match[3]} зарегистрировались в {match[2]} {match[4]}"
    front = re.fullmatch(r"(?:among|of) (?:the )?(.+), (what (?:percentage|share|fraction|percent)) (.+)", text, re.I)
    if front:
        text = f"{front[2]} of {front[1]} {front[3]}"
    text, *group = re.split(r" (?:by|по) (?=[\w-]+$)", text, flags=re.I)
    request = _REQUEST.fullmatch(text)
    if not request:
        return None
    body = request["body"]
    entity = _ENTITY.get(request["entity"].lower(), request["entity"])
    buyers = entity == "Buyer"
    plan = dict(entity=entity, group=group[0] if group else None, output="count" if request["count"] else "share",
                base="buyers" if buyers else "all")
    if request["active"]:
        tail = re.search(r" (?:in|over|during|за) (?:the )?(?:last|past|последние) "
                         r"(?:3|three|три) (?:months|месяца)$", body, re.I)
        if not tail:
            return None
        spend = re.sub(r"^потратил[а]? ", "потратили ", body[:tail.start()], flags=re.I)
        result = aggregate_request(spend)
        if (not re.match(r"(?:spent|потратили) ", spend, re.I) or not result
                or result[0] not in {"record", "purchase"} or not result[1].get("money")):
            return None
        return dict(plan, outcome="spend", event_metric=result[1])
    if match := _EVENTS.fullmatch(body):
        raw, event, field, literal, period = match.groups()
        target = event or literal
        if buyers and target.lower() != "purchase":
            return None
        return _frequency(plan, raw, period, target_name=target, requested_field=field)
    if not buyers and (match := _SUBSCRIBED.fullmatch(body)):
        return _frequency(plan, match[1] or "2", match[2], target_action="subscription")
    if not buyers and (match := _ENTRY.fullmatch(body)):
        start, first, action, raw, last = match.groups()
        trial = start.lower() in {"started a trial", "начали пробный период"}
        subscription = (action or "").lower() in {"subscribed", "оформили подписку"}
        if raw:
            minimum = _number(raw)
            if not minimum:
                return None
            plan["minimum"] = minimum
        return dict(plan, base="events" if trial else "registered", outcome="conversion",
                    entry_action="trial" if trial else "registration", entry_period=first, period=last,
                    target_action="subscription" if subscription else "purchase")
    if match := _REPEAT.fullmatch(body):
        return dict(plan, outcome="repeat", period=match[1])
    if match := _COHORT.fullmatch(body):
        if buyers:
            return None
        plan["base"] = "registered" if re.fullmatch(_JOIN, match["start"], re.I) else "buyers"
        if match["again"] and plan["base"] == "registered":
            return None
        return dict(plan, outcome="conversion", entry_period=match["first"], period=match["last"])
    if not buyers and (pair := _PAIR.fullmatch(body) or _ANCHORED_PAIR.fullmatch(body)):
        return dict(plan, base="events", outcome="conversion", entry_name=pair[1], entry_period=pair[2],
                    target_name=pair[3], period=pair[4])
    if re.fullmatch(r"with a purchase followed by a return for the same (?:ProductID|ItemID|SKU)", body, re.I):
        return dict(plan, outcome="return", same_item=True, requested_item=body.split()[-1])
    if _RETURN.fullmatch(body):
        return dict(plan, outcome="return", same_item=True)
    if re.fullmatch(r"(?:first )?(?:purchased|made a purchase) and (?:then|later) "
                    r"(?:made a return|returned something)", body, re.I):
        return dict(plan, outcome="return", same_item=False)
    return None


def _number(raw):
    return int(raw) if raw.isdecimal() else _NUMBERS[raw.lower()]


def _frequency(plan, raw, period, **options):
    minimum = _number(raw)
    if minimum:
        return dict(plan, outcome="frequency", minimum=minimum, period=period, **options)


def _one(roles, names, role, code="metric_column", optional=False):
    choices = {c for name in names for c in named_columns(name, roles)}
    if optional and not choices:
        return None
    if len(choices) != 1 or roles[next(iter(choices))] not in role:
        raise FilterIssue(code)
    return choices.pop()


def _label(values, action, literal=None):
    if literal:
        labels = [s for s in values if s.casefold() == literal.casefold()]
    else:
        labels = [s for s in values if re.sub(r"[\s_-]", "", s.casefold()) in _LABELS[action]]
    if len(labels) != 1:
        raise FilterIssue("event_column")
    return labels[0]


def _month(raw, dates, field):
    if raw.lower() in _MONTHS:
        years = dates.dt.year.unique()
        if len(years) != 1:
            raise FilterIssue("filter_date")
        raw = f"{raw} {years[0]}"
    elif " " in raw and raw.split()[0].lower() not in _MONTHS:
        raise FilterIssue("filter_date")
    first, last = _period(raw)
    if first > dates.max().date() or last < dates.min().date():
        raise FilterIssue("period_outside", column=field, first=str(dates.min().date()),
                          last=str(dates.max().date()), asked=[raw])
    return first.isoformat()[:7]


def bind_audience(plan, frame, roles, units):
    entity = plan.pop("entity")
    stems = [entity, "Customer"] if entity == "Buyer" else [entity]
    names = [entity] if entity.lower().endswith("id") else [
        stem + suffix for stem in stems for suffix in ("ID", "Key", "Number")]
    plan["key"] = _one(roles, names, {"identifier"})
    requested = plan.pop("requested_field", None)
    names = [requested] if requested else ["EventType", "Event", "EventKind", "TransactionType", "Kind", "Action"]
    field = plan["measure"] = _one(roles, names, {"category"}, "event_column")
    values = frame[field].dropna().astype(str).str.strip().unique()
    if plan.pop("include_trial", False):
        _label(values, "trial")
    target = plan.pop("target_action", "purchase")
    literal = plan.pop("target_name", None)
    plan["target_event"] = _label(values, target, literal)
    plan["event_field"] = field
    event_id = _one(roles, ["EventID", "TransactionID", "EventKey"], {"identifier"}, "metric_grain", optional=True)
    if event_id:
        if event_id == plan["key"]:
            raise FilterIssue("metric_grain")
        plan["event_id"] = event_id
    purchase = literal.casefold() == "purchase" if literal else target == "purchase"
    if purchase:
        order = _one(roles, ["OrderID", "OrderKey", "PurchaseID"], {"identifier"}, "metric_grain", optional=True)
        if order and order == plan["key"]:
            raise FilterIssue("metric_grain")
        if order:
            plan["order_key"] = order
    plan.update(input_unit="count", unit="percent" if plan["output"] == "share" else "count")
    outcome = plan["outcome"]
    if outcome == "return":
        plan["returned"] = _label(values, "return")
        if plan["same_item"]:
            requested = plan.pop("requested_item", None)
            fields = [requested] if requested else ["ProductID", "ItemID", "SKU"]
            plan["item"] = _one(roles, fields, {"identifier", "category"}, "audience_item")
    if outcome == "conversion":
        action = plan.pop("entry_action", "registration" if plan["base"] == "registered" else "purchase")
        plan["entry_event"] = _label(values, action, plan.pop("entry_name", None))
    if outcome in {"repeat", "frequency"} and not plan.get("period"):
        return
    date = plan["date"] = _one(roles, ["Date", "EventDate", "EventTime", "Timestamp", "TransactionDate",
                                      "OccurredAt", "EventTimestamp"], {"temporal"}, "filter_date")
    dates = as_times(frame[date])
    if dates.isna().any() or frame[date].astype(str).str.fullmatch(r"\d{4}(?:\.0)?").any():
        raise FilterIssue("filter_date")
    plan["observed_from"] = str(dates.min().date())
    plan["observed_to"] = str(dates.max().date())
    if outcome == "spend":
        plan["status"] = _one(roles, ["CustomerStatus", "UserStatus", "AccountStatus", "BuyerStatus"],
                              {"category"}, "audience_active")
        levels = frame[plan["status"]].dropna().astype(str).str.strip().unique()
        active = [s for s in levels if s.casefold() in {"active", "активный", "активен"}]
        if len(active) != 1:
            raise FilterIssue("audience_active")
        plan["active"] = active[0]
        end = dates.max().normalize()
        plan["start"] = str((end - pd.DateOffset(months=3) + pd.Timedelta(days=1)).date())
        plan["end"] = str(end.date())
        plan["event_metric"] = dict(plan["event_metric"])
        bind_aggregate(plan, frame, roles, units)
    elif plan.get("period"):
        plan["period"] = _month(plan["period"], dates, date)
        if outcome == "conversion":
            first = plan["entry_period"] = _month(plan["entry_period"], dates, date)
            if first >= plan["period"]:
                raise FilterIssue("audience_order")
