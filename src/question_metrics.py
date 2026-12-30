"""Counts, percentiles and shares with separate population and numerator conditions."""

import math
import re

import pandas as pd

from src.answer_filters import FilterIssue, filter_mask, filter_rows, resolve_filters, split_scope
from src.change_effect import as_times
from src.column_semantics import (
    business_columns, column_terms, compatible_scales, currency_codes, is_rate_name, named_columns,
)
from src.semantic_contract import infer_column_unit


ROW_METRICS = {"count", "row_share", "row_distribution"}
SHARES = {"row_share", "row_distribution", "value_share", "group_share", "ratio_of_totals"}
METRICS = SHARES | {"percentile", "distinct", "count"}
_PERCENTILE = re.compile(
    r"(?:p|percentile |перцентиль )(\d{1,3}(?:\.\d+)?) (?:of )?(.+)"
    r"|(\d{1,3}(?:\.\d+)?)(?:st|nd|rd|th|-й)? (?:percentile|перцентиль|процентиль) (?:of )?(.+)", re.I)
_COUNT = re.compile(r"(?:how many|count(?: of)?|number of|сколько|количество) (.+)", re.I)
_SHARE = re.compile(r"(?:(?:what )?(?:share|percent|percentage|proportion|fraction) of |"
                    r"(?:какая )?доля |(?:какой )?процент )(.+)", re.I)
_CONTRIBUTION = re.compile(
    r"(.+?) did ([\w-]+)(?: (\w+)s)? (?:bring in|generate|contribute)", re.I)
_ENTITIES = {
    "ticket": ("tickets", "заявок"), "shipment": ("shipments", "отправлений"),
    "invoice": ("invoices", "счетов"), "transaction": ("transactions", "транзакций"),
    "order": ("orders", "заказов"), "batch": ("batches", "партий"), "delivery": ("deliveries", "доставок"),
    "customer": ("customers", "клиентов"), "account": ("accounts", "аккаунтов"),
    "shopper": ("shoppers", "покупателей"), "buyer": ("buyers",), "client": ("clients",),
    "user": ("users", "пользователей"),
}
_ENTITY = {word: name for name, words in _ENTITIES.items() for word in (name, *words)}
_BUYERS = {"shopper", "buyer", "customer", "client"}
_ROWS = r"rows?|records?|строк|записей|" + "|".join(_ENTITY)
_RATIO = re.compile(r"(?:(?:overall )?[\w -]+ (?:percentage|percent|share): )?"
                    r"(?:total|sum of|сумма) (.+?) (?:divided by|/|делить на) (?:total|sum of|сумма) (.+)", re.I)
_DISTINCT = re.compile(r"(?:distinct|unique|different|уникальных|различных|разных) "
                       r"(?P<literal>values of |значений )?(?P<target>.+)", re.I)
_ASSIGNED = re.compile(
    r"(?:(?:distinct|unique|different) )?(\w+)s did ([\w-]+) ([\w-]+) "
    r"(?:touch|work on|handle|serve)( (?:during|in|where|with|on) .+)?", re.I)
_ACTION = re.compile(
    r"(?P<entity>[\w-]+) (?:who )?(?:(?P<sale>(?:bought|purchased)(?: something)?|made a purchase|"
    r"купили(?: что-то)?|совершили покупку)|(?P<return>returned something|made a return|сделали возврат))"
    r"(?P<scope> (?:at|in|during|on|from|where|в|за|где) .+)?", re.I)
_EVENTS = {
    "sale": {"sale", "purchase", "sold", "продажа", "покупка"},
    "return": {"return", "returned", "возврат"},
    "signup": {"signup", "registration", "registered", "регистрация"},
    "subscribe": {"subscribe", "subscription", "подписка"},
    "enroll": {"enrollment", "enrolment", "enrolled", "зачисление"},
}
_ACTIONS = {
    "signed up": "signup", "registered": "signup", "зарегистрировались": "signup",
    "subscribed": "subscribe", "оформили подписку": "subscribe",
    "enrolled": "enroll", "зачислены": "enroll",
    "made a purchase": "sale", "purchased": "sale", "совершили покупку": "sale",
}
_ACTORS = {
    "клиентов": "customer", "пользователей": "user", "слушателей": "listener",
    "участников": "participant", "студентов": "student", "подписчиков": "subscriber",
}
_ACTIVITY = re.compile(
    r"(?:(?:distinct|unique|different|разных|уникальных|различных) )?"
    rf"([\w-]+) (?:who )?({'|'.join(_ACTIONS)})(?: \(([\w-]+)\))?"
    r"(?: (?:through|at|in|via) each ([\w-]+))?"
    r"( (?:in|during|в|за) (?:[a-zа-яё]+ )?\d{4}(?:-\d{2}){0,2})?", re.I)
_EVENT_FIELDS = {"kind", "type", "event", "eventtype", "operation", "transactiontype", "transactionkind",
                 "action", "тип", "операция", "типоперации", "событие"}
_DURATION = re.compile(r"(?:took |lasted )?(longer than|shorter than|over|under|at least|at most|"
                       r"больше|меньше|дольше) (\d+(?:\.\d+)?) (minutes?|hours?|seconds?|минут\w*|час\w*|секунд\w*)", re.I)
_TIME_UNITS = {"minutes": {"minutes", "minute", "mins", "min", "минут", "мин"},
               "hours": {"hours", "hour", "hrs", "hr", "часов", "часы"},
               "seconds": {"seconds", "second", "sec", "секунд"}}


def _group(text):
    parts = re.split(r" (?:by|по(?! \d{4}\b)) ", text, maxsplit=1, flags=re.I)
    if len(parts) == 1:
        return text, None, ""
    group, scope = split_scope(parts[1])
    return parts[0], group, scope


def parse_metric(text):
    """Read a complete descriptive request. Leave column binding to the reviewed schema."""
    def plan(op, measure, scope="", **extra):
        result = dict(operation=op, measure=measure, group=group, limit=None, ascending=False, **extra)
        if scope or trailing:
            result["scope"] = " ".join(x for x in (scope, trailing) if x)
        return result

    share = _SHARE.fullmatch(text)
    count = _COUNT.fullmatch(re.sub(r"^distinct count of ", "count distinct ", text, flags=re.I))
    percentile = _PERCENTILE.fullmatch(text)
    ratio = _RATIO.fullmatch(share[1] if share else text)
    if ratio:
        tail, group, trailing = _group(ratio[2])
        denominator, scope = split_scope(tail)
        return plan("ratio_of_totals", ratio[1], scope, denominator_column=denominator,
                    invalid=not share and ":" not in text)
    quartile = re.fullmatch(r"(lower|upper|first|third) quartile of (.+)", text, re.I)
    if quartile or percentile:
        if quartile:
            level = 25 if quartile[1].lower() in {"lower", "first"} else 75
            rest = quartile[2]
        else:
            level, rest = percentile.groups()[:2] if percentile[1] else percentile.groups()[2:]
        rest, group, trailing = _group(rest)
        measure, scope = split_scope(rest)
        return plan("percentile", measure, scope, percentile=float(level))
    if not (count or share):
        return None
    body, group, trailing = _group((count or share)[1])
    if count and (activity := _ACTIVITY.fullmatch(body)):
        actor, action, label, segment, period = activity.groups()
        event = _ACTIONS[action.lower()]
        if (segment and group) or (period and trailing) or (label and label.casefold() not in _EVENTS[event]):
            return plan("distinct", actor, invalid=True)
        group = segment or group
        return plan("distinct", actor, (period or "").strip(), actor=True, event=event, label=label)
    if count and (handled := re.fullmatch(
            r"(?:different |distinct |unique )?([a-z]+s) did each ([\w-]+) (?:handle|process|receive)"
            r"( (?:in|during) (?:[a-z]+ )?\d{4}(?:-\d{2}){0,2})?", body, re.I)):
        if group:
            return plan("distinct", handled[1], invalid=True)
        group = handled[2]
        return plan("distinct", handled[1], (handled[3] or "").strip(), handled=True)
    if count and (assigned := _ASSIGNED.fullmatch(body)):
        entity, field, value, tail = assigned.groups()
        return plan("distinct", entity, f"where {field} = {value}{tail or ''}", assigned=True)
    if count and (distinct := _DISTINCT.fullmatch(body)):
        if not distinct["literal"] and (action := _ACTION.fullmatch(distinct["target"])):
            scope = (action["scope"] or "").strip()
            at_location = bool(re.match(r"at ", scope, re.I))
            if at_location:
                scope = "for " + scope[3:]
            return plan("distinct", action["entity"], scope, event="sale" if action["sale"] else "return",
                        at_location=at_location)
        body = re.sub(rf" had at least one (?:{_ROWS}) with ", " where ", distinct["target"], flags=re.I)
        name, scope = split_scope(body)
        name = re.sub(r" (?:are|were) there$", "", name, flags=re.I)
        literal = bool(distinct["literal"] or re.search(r" values$", name, re.I))
        name = re.sub(r" values$", "", name, flags=re.I)
        return plan("distinct", name, scope, literal=literal)
    rows = re.fullmatch(rf"({_ROWS})(?: (.+))?", body, re.I)
    if rows:
        rest = rows[2] or ""
        event = re.fullmatch(r"(?:(.+) )?(?:were|are) (sales|purchases|returns)", rest, re.I)
        if event:
            return plan("row_share" if share else "count", "rows", event[1] or "", entity=rows[1],
                        event="return" if event[2].lower() == "returns" else "sale")
        if share and group and not rest and not re.match(r"(?:where|with|где|с) ", trailing, re.I):
            return plan("row_distribution", "rows", entity=rows[1])
        parts = re.split(r"(?:^| )(?:had|have|with|where|где|с) ", rest, maxsplit=1, flags=re.I)
        if len(parts) == 2:
            scope, condition = parts
        else:
            scope, condition = "", rest
        if not condition and re.match(r"(?:where|with|где|с) ", trailing, re.I):
            condition, trailing = trailing, ""
        # A trailing calendar period limits the denominator too. Never silently
        # count out-of-period rows as failing the numerator test.
        date = re.search(r" (?:in|during|on|за|в) (?:\d{4}(?:-\d{2}){0,2}|[a-zа-яё]+ \d{4})$", condition, re.I)
        if date:
            scope = (scope + date[0]).strip()
            condition = condition[:date.start()]
        return plan("row_share" if share else "count", "rows", scope, condition=condition, entity=rows[1])
    if share:
        body = re.sub(r"^(?:our )?(?:total |all |общей |всей )?", "", body, flags=re.I)
        body = re.sub(r",? as a percentage$", "", body, flags=re.I)
        if contribution := _CONTRIBUTION.fullmatch(body):
            measure, scope = split_scope(contribution[1])
            return plan("value_share", measure, scope, condition=contribution[2], source_entity=contribution[3])
        parts = re.split(r" (?:came from|comes from|from|for|where|приходится на|от|для|где) ",
                         body, maxsplit=1, flags=re.I)
        if len(parts) == 2:
            measure, scope = split_scope(parts[0])
            condition, period = split_scope(parts[1])
            return plan("value_share", measure, " ".join(x for x in (scope, period) if x), condition=condition)
        if group:
            measure, scope = split_scope(body)
            return plan("group_share", measure, scope)
        return plan("value_share", body, invalid=True)
    # An unknown object in a count is not permission to report an association.
    return plan("count", "rows", invalid_count=True, object_phrase=body)


def _key(name):
    return re.sub(r"[\s_-]+", "", name.casefold())


def _field(name, roles, *, kind=None):
    matches = business_columns(name, roles)
    if len(matches) != 1 or (kind and roles[matches[0]] != kind):
        raise FilterIssue("metric_column")
    return matches[0]


def _predicate(text, frame, roles, units):
    """Resolve an implied duration only if exactly one measure names that time unit."""
    duration = _DURATION.fullmatch(text)
    if duration:
        op, number, suffix = duration.groups()
        names = _duration_terms(suffix)
        candidates = [c for c, role in roles.items() if role == "measure" and column_terms(c) & names]
        if len(candidates) != 1:
            raise FilterIssue("metric_column")
        op = {"longer than": ">", "shorter than": "<", "дольше": ">"}.get(op.casefold(), op)
        text = f"{candidates[0]} {op} {number}"
    # Explicit duration columns may carry the unit in the question instead of the header.
    suffix = re.fullmatch(r"([\w-]+) (.+ \d+(?:\.\d+)?) (minutes?|hours?|seconds?|минут\w*|час\w*|секунд\w*)",
                          text, re.I)
    if suffix:
        name, test, unit = suffix.groups()
        column = _field(name, roles, kind="measure")
        terms = column_terms(column)
        if not terms & (_duration_terms(unit) | {"duration", "downtime", "время", "простой"}):
            raise FilterIssue("filter_unit")
        if any(terms & labels and labels != _duration_terms(unit) for labels in _TIME_UNITS.values()):
            raise FilterIssue("filter_unit")
        text = f"{name} {test}"
    conditions = resolve_filters(text, frame, roles, units)
    if suffix:
        conditions[0]["time_unit"] = next(k for k, v in _TIME_UNITS.items() if v == _duration_terms(unit))
    return conditions


def _duration_terms(word):
    word = word.casefold()
    if word.startswith(("min", "мин")):
        return _TIME_UNITS["minutes"]
    if word.startswith(("hour", "час")):
        return _TIME_UNITS["hours"]
    return _TIME_UNITS["seconds"]


def _entity_id(entity, roles):
    def keys(names):
        return [c for c in roles if any(_key(c) in {n + "id", n + "key", n + "number"} for n in names)]

    exact = keys([entity])
    if exact or entity not in _BUYERS:
        return exact
    return keys(_BUYERS)


def _plural_id(noun, roles):
    """Only infer a regular plural when a single reviewed ID has no competing field."""
    if not re.fullmatch(r"[a-z]+s", noun, re.I) or business_columns(noun, roles):
        return None
    stems = _stems(noun)
    ids = [c for stem in stems for c in _entity_id(stem, roles)]
    if len(ids) == 1 and roles[ids[0]] == "identifier" and not any(business_columns(s, roles) for s in stems):
        return ids[0]
    return None


def _stems(noun):
    """Let the schema disambiguate e.g. companies, movies and classes."""
    noun = noun.casefold()
    stems = {noun.removesuffix("s")}
    if noun.endswith("sses"):
        stems.add(noun[:-2])
    if noun.endswith("ies"):
        stems.add(noun[:-3] + "y")
    return stems


def _actor_id(noun, roles):
    """Count people only through an unambiguous reviewed key, never the number of events."""
    word = noun.casefold()
    if word == "people":
        stems = {"person", "user", "customer", "client", "member"}
    elif word in _ACTORS or word in _ENTITY:
        stems = {_ACTORS.get(word) or _ENTITY[word]}
    elif re.fullmatch("[a-z]+s", word) and not business_columns(noun, roles):
        stems = _stems(word)
    else:
        raise FilterIssue("count_scope")
    candidates = {c for stem in stems for c in roles if _key(c) in {stem + "id", stem + "key", stem + "number"}}
    if len(candidates) != 1 or roles[next(iter(candidates))] != "identifier":
        raise FilterIssue("metric_column")
    return candidates.pop()


def _count_issue(phrase, roles, default="count_scope"):
    # A leading entity is useful for clarification only. Never drop the rest
    # of a predicate in order to execute an unconditional distinct count.
    key = _plural_id(phrase.partition(" ")[0], roles)
    return FilterIssue("count_scope", identifier=key) if key else FilterIssue(default)


def _event_filter(event, frame, roles, *, label=None):
    """Bind an action only to a unique event label. Never infer purchases from positive amounts."""
    matches = []
    allowed = {label.casefold()} if label else _EVENTS[event]
    for column, role in roles.items():
        if role != "category" or _key(column) not in _EVENT_FIELDS:
            continue
        for value in frame[column].dropna().astype(str).str.strip().unique():
            if value.casefold() in allowed:
                matches.append(dict(column=column, op="in", values=[value]))
    if len(matches) != 1:
        raise FilterIssue("event_column")
    return matches[0]


def _check_grain(entity, frame, roles):
    """A repeated business key or an aggregated count contradicts one event per row."""
    ids = _entity_id(entity, roles)
    if len(ids) == 1:
        keys = frame[ids[0]].astype("string").str.strip()
        if keys.isna().any() or keys.eq("").any() or keys.duplicated().any():
            raise FilterIssue("metric_grain")
        return
    counts = {entity + "count", *_ENTITIES[entity]}
    if (ids or entity in _BUYERS or entity in {"user", "account"}
            or any(_key(c) in counts and roles[c] == "measure" for c in roles)):
        raise FilterIssue("metric_grain")


def bind_metric(plan, frame, roles, units):
    op, measure = plan["operation"], plan["measure"]
    actor = plan.pop("actor", False)
    handled = plan.pop("handled", False)
    if plan.pop("invalid_count", False):
        phrase = plan.get("object_phrase", "")
        raise _count_issue(phrase, roles)
    if plan.pop("invalid", False) or plan.get("percentile", 0) > 100:
        raise FilterIssue("metric_scope")
    if plan["group"]:
        plan["group"] = _field(plan["group"], roles, kind="category")
    if op == "distinct":
        literal = plan.pop("literal", False)
        assigned = plan.pop("assigned", False)
        entity = None if literal else _ENTITY.get(measure.casefold())
        if assigned:
            entity = entity or measure.casefold()
        if not actor and plan.get("event") and entity not in _BUYERS | {"user", "account"}:
            raise FilterIssue("count_scope")
        if handled:
            # Count a named event in a log only with a reviewed event key.
            # An order or customer can span several different events.
            if any(_entity_id(s, roles) for s in _stems(measure)):
                plan["measure"] = _actor_id(measure, roles)
            elif measure.lower().endswith("ings") and not business_columns(measure, roles):
                plan["measure"] = _field("EventID", roles, kind="identifier")
                plan.setdefault("filters", []).append(_event_filter(None, frame, roles, label=measure[:-1]))
            else:
                raise FilterIssue("count_scope")
        elif actor:
            plan["measure"] = _actor_id(measure, roles)
        elif entity:
            ids = _entity_id(entity, roles)
            if len(ids) != 1 or (assigned and roles[ids[0]] != "identifier"):
                raise FilterIssue("metric_column")
            plan["measure"] = ids[0]
        elif not literal and measure.casefold() in {"dates", "days", "дат", "дней"} and not named_columns(measure, roles):
            dates = [c for c, role in roles.items() if role == "temporal"]
            if len(dates) != 1:
                raise FilterIssue("filter_date")
            plan.update(measure=dates[0], calendar_days=True)
        elif not literal and measure.casefold().endswith("s") and not named_columns(measure, roles):
            if key := _plural_id(measure, roles):
                plan["measure"] = key
            elif any(_entity_id(s, roles) for s in _stems(measure)):
                raise FilterIssue("metric_column")
            else:
                matches = {c for stem in _stems(measure) for c in business_columns(stem, roles)}
                if len(matches) != 1 or roles[next(iter(matches))] != "category":
                    raise FilterIssue("metric_column")
                plan["measure"] = matches.pop()
        elif not literal and " " in measure and not business_columns(measure, roles):
            raise _count_issue(measure, roles, default="metric_column")
        else:
            plan["measure"] = _field(measure, roles)
        if plan.pop("at_location", False):
            location = plan["filters"][0]
            if location["op"] != "in" or not column_terms(location["column"]) & {
                    "store", "shop", "branch", "location", "site", "outlet", "магазин", "филиал"}:
                raise FilterIssue()
    elif op in ROW_METRICS:
        entity = _ENTITY.get(plan["entity"].casefold())
        if entity:
            _check_grain(entity, frame, roles)
    else:
        source_units = []
        for key in ("measure", "denominator_column"):
            if key not in plan:
                continue
            name = plan[key]
            if op == "percentile" and not named_columns(name, roles):
                name = re.sub(r" per (?:observation|row|record)$", "", name, flags=re.I)
            count = op == "percentile" and re.fullmatch(r"(?:the )?number of (.+)", name, re.I)
            if count and not named_columns(name, roles):
                name = re.sub(r"^the ", "", name, flags=re.I)
                if not business_columns(name, roles):
                    name = count[1]
            column = plan[key] = _field(name, roles, kind="measure")
            unit = units.get(column) or infer_column_unit(frame, column, {"role": "measure", "is_numeric": True})
            if count and unit != "count":
                raise FilterIssue("business_units")
            if op in SHARES and (unit in {"ratio", "percent"} or is_rate_name(column)):
                raise FilterIssue("sum_rate")
            source_units.append(unit)
        if other := plan.get("denominator_column"):
            first = plan["measure"]
            if other == first:
                raise FilterIssue("metric_scope")
            if len(set(source_units)) > 1 or not compatible_scales(first, other):
                raise FilterIssue("business_units")
            if "currency" in source_units and len(currency_codes(first) | currency_codes(other)) > 1:
                raise FilterIssue("mixed_currency")
    # "Web bookings" needs evidence that the revenue rows are actually bookings.
    if entity := plan.pop("source_entity", None):
        key = _field(entity + "ID", roles, kind="identifier")
        ids = frame[key].astype("string").str.strip()
        if ids.isna().any() or ids.eq("").any():
            raise FilterIssue("metric_incomplete")
    condition = plan.pop("condition", "")
    event = plan.pop("event", None)
    if event:
        selection = _event_filter(event, frame, roles, label=plan.pop("label", None))
        if op == "distinct":
            plan.setdefault("filters", []).append(selection)
        else:
            plan["predicate"] = [selection]
    elif condition:
        plan["predicate"] = _predicate(condition, frame, roles, units)
        if op in SHARES and any(item["op"] == "dates" for item in plan["predicate"]):
            raise FilterIssue("metric_scope")
    elif op in {"value_share", "row_share"}:
        raise FilterIssue("metric_scope")
    if actor or handled:
        selected = filter_rows(frame, plan.get("filters", []))
        ids = selected[plan["measure"]].astype("string").str.strip()
        if ids.isna().any() or ids.eq("").any():
            raise FilterIssue("metric_incomplete")
    plan["operation_source"] = "explicit"


def _complete_numbers(series):
    values = pd.to_numeric(series, errors="coerce").astype(float)
    if not values.abs().lt(math.inf).all():
        raise FilterIssue("metric_incomplete")
    return values


def calculate_metric(frame, plan, total):
    """Use identical eligible rows for each part of a fraction, including grouped results."""
    operation, measure, group = plan["operation"], plan["measure"], plan["group"]
    frame = frame.reset_index(drop=True)
    if frame.empty:
        raise FilterIssue("filter_empty")
    if group and (frame[group].isna() | frame[group].astype(str).str.strip().eq("")).any():
        raise FilterIssue("metric_incomplete")
    if operation in ROW_METRICS or operation == "value_share":
        for condition in plan.get("predicate", []):
            series = frame[condition["column"]]
            if (series.isna() | series.astype(str).str.strip().eq("")).any():
                raise FilterIssue("metric_incomplete")
            if condition["op"] not in {"in", "!=", "dates"}:
                _complete_numbers(series)
        selected = filter_mask(frame, plan.get("predicate", []))
    if operation in ROW_METRICS:
        values = selected.astype(int)
    elif operation == "distinct":
        values = frame[measure]
        if plan.get("calendar_days"):
            try:
                values = as_times(values).dt.normalize()
            except (TypeError, AttributeError, ValueError) as error:
                raise FilterIssue("filter_date") from error
            if (frame[measure].notna() & values.isna()).any():
                raise FilterIssue("filter_date")
        elif not pd.api.types.is_numeric_dtype(values):
            values = values.astype("string").str.strip().replace("", pd.NA)
    elif operation == "percentile":
        values = pd.to_numeric(frame[measure], errors="coerce").astype(float)
        values = values.where(values.abs().lt(math.inf))
    else:
        values = _complete_numbers(frame[measure])
        if values.lt(0).any():
            raise FilterIssue("share_invalid")
    if operation == "ratio_of_totals":
        base = _complete_numbers(frame[plan["denominator_column"]])
        if (values > base).any():
            raise FilterIssue("share_invalid")
    elif operation == "value_share":
        base, values = values, values.where(selected, 0)

    # A scalar is one group. Compute over all groups before limiting the display.
    labels = frame[group] if group else pd.Series("", index=frame.index)
    groups = values.groupby(labels, sort=False, observed=True)
    counts = groups.count()
    if counts.eq(0).any():
        raise FilterIssue("metric_incomplete")
    if operation == "percentile":
        scores = groups.quantile(plan["percentile"] / 100, interpolation="linear")
    elif operation == "distinct":
        scores = groups.nunique()
    elif operation == "count":
        scores = counts = groups.sum()
    else:
        numerators = groups.sum()
        if operation == "row_share":
            denominators = counts
        elif operation in {"group_share", "row_distribution"}:
            denominators = pd.Series(values.sum(), index=counts.index)
        else:
            denominators = base.groupby(labels, sort=False, observed=True).sum()
        if not (denominators.gt(0) & denominators.lt(math.inf)).all():
            raise FilterIssue("share_invalid")
        scores = (numerators / denominators) * 100
    if not scores.abs().lt(math.inf).all():
        raise FilterIssue("metric_incomplete")
    rows = []
    for label, value in scores.sort_values(ascending=False, kind="stable").head(10).items():
        row = dict(label=str(label), count=int(counts.loc[label]), value=float(value))
        if operation in SHARES:
            row.update(numerator=float(numerators.loc[label]), denominator=float(denominators.loc[label]))
        rows.append(row)
    return dict(plan, total=total, matched=len(frame), used=int(counts.sum()),
                rows=rows, group_count=len(counts), selected_count=len(counts))
