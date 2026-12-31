"""Translate complete, bounded business questions into data-only calculation plans."""

from fractions import Fraction
import re

from src.answer_filters import split_scope
from src.audience_questions import parse_audience
from src.column_semantics import business_columns, named_columns
from src.event_aggregates import COMPARISON, NUMBER, record_metric
from src.event_questions import parse_event


_FIELD = r"[\w-]+"
_OP = r">=|<=|>|<|=|more than|greater than|above|over|at least|at most|less than|below|больше|выше|меньше|не менее"
_SYMBOL = {"more than": ">", "greater than": ">", "above": ">", "over": ">", "больше": ">", "выше": ">",
           "exceeds": ">", "exceeded": ">",
           "less than": "<", "below": "<", "меньше": "<", "at least": ">=", "не менее": ">=", "at most": "<="}
_ENTITY = {"shoppers": "Shopper", "buyers": "Buyer", "customers": "Customer", "clients": "Client",
           "trucks": "Truck", "грузовиков": "Truck",
           "accounts": "Account", "users": "User", "аккаунтов": "Account", "клиентов": "Customer",
           "покупателей": "Shopper", "пользователей": "User"}
_COUNT = re.compile(
    rf"(?:how many|count|сколько) (?:distinct |unique |уникальных )?({_FIELD}) "
    rf"(?:(?:with|where|whose|с) (?:total|summed|суммой) ({_FIELD})|"
    r"(?:суммарно )?(spent|generated|paid|принесли|потратили)) "
    rf"({_OP}) (\$?)(\d+(?:\.\d+)?)( dollars?| USD| доллар(?:ов|а)?)?"
    r"( net)?(?: across all (?:their )?receipts| in total(?: revenue)?| суммарно)?"
    r"((?: (?:in|for|where|during|за|где|в) [^?!]+?)?)"
    rf"(?:[?.] (?:count each|считай каждый) ({_FIELD}) (?:once|один раз))?", re.I)
_DEDUP = re.compile(r" (?:after |после )?(?:deduplication by|deduplicating by|deduplicate by|"
                    r"removing (?:repeat |duplicate )?copies of (?:the same )?|удаления дублей по)"
                    rf" *({_FIELD})$", re.I)
_COMPARE = re.compile(rf"({_FIELD}) *(>=|<=|>|<|=|exceeds|больше|меньше) *([^\W\d][\w-]*)", re.I)
_AGG = {"total": "sum", "sum": "sum", "сумма": "sum", "average": "mean", "mean": "mean",
        "среднее": "mean", "median": "median", "медиана": "median"}
_RANK = re.compile(
    rf"which ({_FIELD}) (?:has|had|collected|earned) (?:the )?"
    r"(lowest|highest|most|fewest|smaller|larger) (.+)", re.I)
_TOP = re.compile(rf"(?:(?:rank )?(?:the )?(one|two|three|\d+) ({_FIELD}) with the (most|fewest)"
                  rf"|(top|bottom) (\d+) ({_FIELD}) by) (.+)", re.I)


def _plan(kind, measure, **fields):
    return {"operation": "business", "kind": kind, "measure": measure, "group": None, "limit": None,
            "ascending": False, "operation_source": "explicit", **fields}


def _invalid():
    return _plan("invalid", "")


def _comparison(text):
    match = _COMPARE.fullmatch(text)
    if not match:
        return None
    left, op, right = match.groups()
    return left, ">" if op.lower() == "exceeds" else _SYMBOL.get(op.lower(), op), right


def _threshold(match):
    who, measure, verb, op, dollar, number, currency, net, scope, key = match.groups()
    entity = _ENTITY.get(who.lower())
    if not entity and not who.lower().endswith(("id", "key")):
        return _invalid()
    if verb:
        measure = "Revenue" if verb.lower() in {"generated", "принесли"} else "Amount"
    if key and key.casefold() != ((entity + "ID") if entity else who).casefold():
        return _invalid()
    if ((net and measure.casefold() != "amount")
            or ("in total revenue" in match[0].lower() and measure.casefold() != "revenue")):
        return _invalid()
    return _plan("entity_count", measure, key=key or (entity + "ID" if entity else who), usd=bool(currency or dollar),
                 implied=bool(verb),
                 compare=_SYMBOL.get(op.lower(), op), threshold=number, money=bool(verb or currency or dollar),
                 signed=bool(net), scope=scope.strip())


def _ratio(text, scope):
    """Use totals for both sides. A monetary cost per unit is not a percentage."""
    # The numerator must actually name a cost. Other bare fractions can
    # mean a rate, a multiple or a share and still need an explicit intent.
    totals = re.fullmatch(r"(?:total|sum(?: of)?|сумма) (costs?|spend|затрат) "
                          r"(?:/|divided by|делить на) (?:total|sum(?: of)?|сумма) "
                          r"([\w-]+(?: [\w-]+){0,2})", text, re.I)
    if totals:
        return _plan("unit_cost", totals[1], other=totals[2], scope=scope)
    explicit = re.fullmatch(rf"(?:unit cost|cost per unit|затраты на единицу) (?:of )?(?:total )?"
                            rf"({_FIELD}) (?:/|divided by|на) (?:total )?({_FIELD})", text, re.I)
    if explicit:
        return _plan("unit_cost", explicit[1], other=explicit[2], scope=scope)
    spread = re.fullmatch(r"(?:how much did we spend|cost) per ([a-z]+) "
                          r"(?:if we spread|using|based on) (?:all|total) (costs?|spend) "
                          r"(?:across|and|divided by) (?:all|the|total) \1s", text, re.I)
    if spread:
        return _plan("unit_cost", spread[2], other=spread[1] + "s", scope=scope)
    cost = re.fullmatch(rf"cost per ({_FIELD})", text, re.I)
    if cost:
        return _plan("unit_cost", "Spend", other=cost[1], plural=True, implied=True, scope=scope)
    if re.fullmatch(r"(?:overall |weighted )?(?:click[- ]through rate|ctr)", text, re.I):
        return _plan("rate", "Clicks", other="Impressions", scope=scope)
    overall = re.fullmatch(rf"overall ({_FIELD}) / ({_FIELD}) as a percentage", text, re.I)
    if overall:
        return _plan("rate", overall[1], other=overall[2], scope=scope, nonnegative=True)
    ratio = re.fullmatch(rf"(?:overall |weighted )?(?:rate|доля) (?:of )?(?:total )?({_FIELD}) "
                         rf"(?:/|over|к|divided by) (?:total )?({_FIELD})", text, re.I)
    if ratio:
        return _plan("rate", ratio[1], other=ratio[2], scope=scope)
    return None


def _expression(text, scope, skip):
    agg = re.fullmatch(r"(total|sum|average|mean|median|сумма|среднее|медиана) (?:of )?(.+)", text, re.I)
    if not agg:
        return None
    op = _AGG[agg[1].lower()]
    operand = rf"{_FIELD}(?: {_FIELD}){{0,3}}"
    pair = re.fullmatch(rf"({operand}) (\+|-|plus|minus|less|плюс|минус) ({operand})", agg[2], re.I)
    if pair:
        kind = "add" if pair[2].lower() in {"+", "plus", "плюс"} else "subtract"
        return _plan(kind, pair[1], other=pair[3], aggregate=op, skip=skip, scope=scope)
    entity = re.fullmatch(rf"(?:total |sum of )?({_FIELD}) per ({_FIELD})", agg[2], re.I)
    if op == "mean" and entity and entity[2].lower().endswith(("id", "key")):
        return _plan("entity_mean", entity[1], key=entity[2], scope=scope)
    return None


_POPULATION = re.compile(
    r"(?:(?P<count>count|how many|сколько|число|у скольких)|(?P<share>(?:what )?(?:percentage|percent|share|fraction) of|"
    r"(?:какая )?доля|(?:какой )?процент)) "
    r"(?:(?:distinct|unique|all|уникальных|всех) )?(?P<entity>[\w-]+) (?P<condition>.+)", re.I)
_BUDGET = re.compile(
    r"(?:(?:were |went |ended up )?over budget|exceeded (?:their |the )?budgets?|превысили бюджет)"
    r"(?: overall| after (?:offsetting|accounting for) savings(?: across all (?:departments|phases))?"
    r"| (?:once|when) savings(?: on some work)? offset overruns(?: on other work)?| с уч[её]том экономии)?"
    r"(?=$| (?:in|for|during|where|with|за|в|для|где) )", re.I)
_TOTALS = re.compile(
    rf"(?:with|where|whose|had|где|с) (?:total|сумма) ({_FIELD}) "
    rf"(?:({_OP}|exceeded|exceeds) (?:total|сумма) ({_FIELD})"
    rf"|(?:minus|-|минус) (?:total |сумма )?({_FIELD}) ({_OP}) (-?\d+(?:\.\d+)?))", re.I)
_POOLED = re.compile(
    rf"(?:with|where|had|с) (?:a |an )?(?:(?:overall |weighted )?(?:ctr|click[- ]through rate)"
    rf"|(?:rate of|долей) ({_FIELD}) / ({_FIELD})) ({_OP}) (\d{{1,3}}(?:\.\d+)?)%", re.I)
_MINIMUM = r"(?:at least|не менее) (\d{1,6}|one|two|three|four|five|двух|тр[её]х)"
_SUMMARY = re.compile(
    rf"(?:with|where|whose|had|с|где) (?:{_MINIMUM} (?:rows|records|строк|записей) (?:and|и) )?"
    rf"(?:an? )?(average|mean|sum|total|суммой|сумма|средним|среднее) (?:of )?({_FIELD}) "
    rf"({COMPARISON}) (\$?)({NUMBER})( USD| dollars?| доллар(?:ов|а)?)?(?=$| )", re.I)
_OVERALL = re.compile(
    rf"(?:with|where|had|с|где) (?:overall ({_FIELD}) / ({_FIELD})|"
    rf"sum (?:of )?({_FIELD}) (?:divided by|/) sum (?:of )?({_FIELD})|"
    rf"отношением суммы ({_FIELD}) к сумме ({_FIELD})) ({_OP}) (\d{{1,3}}(?:\.\d+)?)%", re.I)
_OCCUPANCY = re.compile(
    rf"(?:(?:with|had) overall occupancy|с общей загрузкой|загрузка за весь период|с загрузкой за весь период) "
    rf"({_OP}|превысила) (\d{{1,3}}(?:\.\d+)?)%", re.I)
_EVENTS = re.compile(
    rf"(?:with|had|с) {_MINIMUM} (?:rows?|records?|строк\w*) (?:where|with|где) "
    rf"({_FIELD}) ({_OP}) (\$?-?\d+(?:\.\d+)?|{_FIELD})", re.I)
_EXAMS = re.compile(rf"(?:passed|сдали) {_MINIMUM} (?:exams?|экзамен\w*)", re.I)
_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "двух": 2, "трёх": 3, "трех": 3}


def _entity_analysis(text):
    """Select the row or entity grain of the condition independently of the requested output."""
    campuses = re.match(r"across both campuses,? ", text, re.I)
    if campuses:
        text = text[campuses.end():]
    ignore = re.search(r"[?.] (?:ignore attempts without a grade|ignore missing scores)$", text, re.I)
    if ignore:
        text = text[:ignore.start()]
    base, group = _group(text)
    rank = re.fullmatch(r"which ([\w-]+) (?:has|had) the "
                        r"(most|fewest|(?:highest|lowest) (?:share|percentage) of) (.+)", base, re.I)
    if rank:
        if group:
            return None
        prefix = "share of " if rank[2].lower().endswith(" of") else "count "
        base, group = prefix + rank[3], rank[1]
    if re.fullmatch(r"total (?:budget )?overrun (?:for|across) (?:over-budget )?projects", base, re.I):
        output, entity, condition = "excess", "projects", "over budget"
    elif match := _POPULATION.fullmatch(base):
        output = "count" if match["count"] else "share"
        entity, condition = match["entity"], match["condition"]
    else:
        return None
    # Consume the complete test first. "where" inside a row test and
    # "for" in "accounting for savings" do not introduce scope filters.
    for pattern in (_EXAMS, _EVENTS, _BUDGET, _POOLED, _TOTALS, _OVERALL, _OCCUPANCY, _SUMMARY):
        if test := pattern.match(condition):
            break
    else:
        return None
    suffix = condition[test.end():]
    if suffix and not re.match(r" (?:in|for|on|during|where|with|from|between|за|в|для|где|с|при|между) ", suffix, re.I):
        return _invalid()
    scope = suffix.strip()
    if group:
        group, tail = split_scope(group)
        scope = " ".join(part for part in (scope, tail) if part)
    options = dict(output=output, group=group, scope=scope, limit=1 if rank else None,
                   ascending=bool(rank and rank[2].lower().startswith(("fewest", "lowest"))))
    if entity.lower().endswith(("id", "key")):
        options["key"] = entity
    else:
        options["entity"] = entity.lower()
    if pattern is _EXAMS:
        if entity.lower() not in {"students", "studentid", "студентов", "студенты"}:
            return _invalid()
        minimum, left, op, right = test[1], "Score", ">=", "PassMark"
        options.update(exams=True, skip_score=bool(ignore), both_campuses=bool(campuses))
    elif ignore or campuses:
        return _invalid()
    elif pattern is _EVENTS:
        minimum, left, op, right = test.groups()
        if right.startswith("$"):
            options.update(money=True, usd=True)
            right = right[1:]
    elif pattern is _SUMMARY:
        minimum, agg, field, op, dollar, number, currency = test.groups()
        # Preserve the older total-count contract, including net and deduplication checks.
        if (output == "count" and not minimum and _COUNT.fullmatch(base)
                and (entity.lower() in _ENTITY or "key" in options)):
            return None
        n = _minimum(minimum) if minimum else 1
        if not n:
            return _invalid()
        metric = record_metric(agg, field, op, dollar, number, currency)
        return _plan("entity_analysis", "", reduction="events", event="record", event_test={},
                     event_metric=metric, compare=">=", threshold=str(n), **options)
    elif pattern in (_POOLED, _OVERALL, _OCCUPANCY):
        if pattern is _POOLED:
            left, right, op, threshold = test.groups()
            left, right = left or "Clicks", right or "Impressions"
        elif pattern is _OCCUPANCY:
            op, threshold = test.groups()
            if op.lower() == "превысила":
                op = ">"
            left, right = "", ""
            options["occupancy"] = True
        else:
            left, right, op, threshold = [part for part in test.groups() if part is not None]
        if float(threshold) > 100:
            return _invalid()
        return _plan("entity_analysis", left, other=right, reduction="rate",
                     compare=_SYMBOL.get(op.lower(), op), threshold=threshold, **options)
    elif pattern is _BUDGET:
        return _plan("entity_analysis", "Cost", other="Budget", reduction="difference",
                     compare=">", threshold="0", implied_budget=True, money=True, **options)
    else:
        left, op, right, subtrahend, gap_op, threshold = test.groups()
        symbol = (op or gap_op).lower()
        return _plan("entity_analysis", left, other=right or subtrahend, reduction="difference",
                     compare=_SYMBOL.get(symbol, symbol), threshold=threshold or "0", **options)
    n = _minimum(minimum)
    if not n:
        return _invalid()
    options["cutoff" if re.fullmatch(r"-?\d+(?:\.\d+)?", right) else "other"] = right
    return _plan("entity_analysis", left, reduction="matches",
                 compare=_SYMBOL.get(op.lower(), op), threshold=str(n), **options)


def _minimum(value):
    return int(value) if value.isdecimal() else _NUMBERS[value.lower()]


def _row_fraction(text):
    """A comparison within each row, distinct from a pooled rate per ID."""
    body, group = _group(text)
    match = re.fullmatch(
        rf"(count|how many|percentage of|share of) (?:rows|records) where "
        rf"(?:({_FIELD} = {_FIELD}|{_FIELD}) and )?({_FIELD}) *(>=|<=|>|<|=) *"
        rf"(?:(0?\.[0-9]{{1,6}}|[0-9]{{1,3}}(?:\.[0-9]{{1,4}})?%)(?: *\* *| of )({_FIELD})"
        rf"|({_FIELD}) */ *(\d{{1,6}}))", body, re.I)
    if not match:
        return None
    request, scope, left, op, factor, right, divided, divisor = match.groups()
    if divisor:
        if not int(divisor):
            return _invalid()
        fraction = Fraction(1, int(divisor))
    else:
        fraction = Fraction(factor.rstrip("%")) / (100 if factor.endswith("%") else 1)
    if not 0 < fraction <= 1:
        return _invalid()
    kind = "comparison_share" if request.lower().endswith(" of") else "comparison_count"
    return _plan(kind, left, other=right or divided, compare=op, portion=str(fraction),
                 nonnegative=True, group=group, scope=f"where {scope}" if scope else "")


def parse_business(text, columns):
    """Consume all conditions. Never execute a prefix of an unsupported formula."""
    if len(text) > 700:
        return None
    policy = re.search(r" (using one budget per ID|using a budget per row|бюджет один на ID|бюджет на каждую строку)$",
                       text, re.I)
    if policy:
        plan = _entity_analysis(text[:policy.start()])
        if not plan or not plan.get("implied_budget"):
            return _invalid()
        plan["budget_basis"] = "entity" if policy[1].lower().endswith("id") else "row"
        return plan
    if fraction := _row_fraction(text):
        return fraction
    if audience := parse_audience(text):
        return _plan("entity_audience", "", **audience)
    if plan := _entity_analysis(text):
        return plan
    if event := parse_event(text):
        return _plan("entity_analysis", "", **event)
    if re.match(r"(?:how many|count|сколько) ", text, re.I):
        base, group = _group(text)
        if match := _COUNT.fullmatch(base):
            plan = _threshold(match)
            if group:
                group, extra = split_scope(group)
                plan.update(group=group, scope=" ".join(x for x in (plan.get("scope"), extra) if x))
            return plan

    # A named receipt is the aggregation key. Lines with the same key are additive.
    receipt = re.fullmatch(
        r"(?:average|mean) (net )?(receipt|order|invoice) (?:value|amount)(, including returns)?"
        rf"(?:[?.] (?:combine|group) (?:lines|rows) (?:with the same|by) ({_FIELD}))?", text, re.I)
    if receipt:
        key = receipt[2] + "ID"
        if receipt[4] and receipt[4].casefold() != key.casefold():
            return _invalid()
        return _plan("entity_mean", "Amount", key=key, money=True, implied=True, signed=bool(receipt[1] or receipt[3]))

    # Reject conflicting tail and percentile instructions.
    tail = re.fullmatch(rf"for ({_FIELD}) ({_FIELD}), what (weekly |daily )?({_FIELD}) was exceeded by "
                        r"(?:only )?(\d+)% of (?:rows|observations)\? use P(\d+)", text, re.I)
    if tail:
        if int(tail[5]) + int(tail[6]) != 100 or tail[2].lower() not in _ENTITY:
            return _invalid()
        return _plan("percentile", tail[4], percentile=int(tail[6]), scope="for " + tail[1],
                     entity=_ENTITY[tail[2].lower()], cadence=(tail[3] or "").strip().lower())

    passed = re.fullmatch(r"(?:сколько (?:единиц|изделий) прошли контроль(?: на заводе ([\w-]+))?|"
                          r"how many units passed inspection(?: at (?:plant )?([\w-]+))?)"
                          rf"[?.] (?:вычти|subtract) ({_FIELD}) (?:из|from) ({_FIELD})", text, re.I)
    if passed:
        plant = passed[1] or passed[2]
        return _plan("subtract", passed[4], other=passed[3], aggregate="sum", nonnegative=True,
                     scope=f"where Plant = {plant}" if plant else "")

    delay = re.fullmatch(r"(?:на сколько (часов|минут) в среднем опоздали (?:только )?просроченные отправления|"
                         r"average delay in (hours|minutes) for late shipments)"
                         rf"[?.] (?:сравни|compare) ({_FIELD}) (?:с|with) ({_FIELD})", text, re.I)
    if delay:
        unit = (delay[1] or delay[2]).lower()
        return _plan("subtract", delay[3], other=delay[4], aggregate="mean", compare=">",
                     duration="hours" if unit in {"часов", "hours"} else "minutes", grain="ShipmentID")

    seats = re.fullmatch(r"(?:what )?(?:percentage|share|percent) of (paid |licensed |total )?seats (?:were|are) active"
                         r"(?: overall)?(?:[?.] weight each (?:account-week|account|row) by (?:its )?(?:number of )?seats)?",
                         text, re.I)
    if seats:
        return _plan("rate", "ActiveSeats", other=(seats[1] or "") + "Seats", capacity=True)

    # An event proportion uses the matching population as its weight.
    event = re.fullmatch(
        r"(?:what )?(?:percentage|fraction|share|percent|proportion) of (?:all )?(\w+) "
        r"(?:(?:were|are) )?(dropped|rejected|delivered|resolved|cancelled|canceled|returned)"
        r"(?:(?:,? weighted by|[?.] weight (?:the )?(?:observations|rows) by) ([\w -]+?))?"
        r"(?: by ([\w-]+))?( (?:in|for|during|where|with) .+)?", text, re.I)
    if event:
        population, action, weight, group, scope = event.groups()
        denominators = business_columns(population, columns)
        numerators = {c for phrase in (action, f"{action} {population}", f"{population} {action}")
                      for c in named_columns(phrase, columns)}
        if (len(denominators) != 1 or len(numerators) != 1
                or (weight and business_columns(weight, columns) != denominators)):
            return _invalid()
        return _plan("rate", numerators.pop(), other=denominators[0], group=group, scope=(scope or "").strip())

    base, share_group = _group(text)
    share = re.fullmatch(r"(?:what )?(?:share|percentage|percent|доля) (?:of )?(rows|records|shipments|строк) "
                         r"(where|with|где|arrived after the promised time, i\.e\.) (.+)", base, re.I)
    if share:
        condition, scope = split_scope(share[3])
        pair = _comparison(condition)
        if pair and pair[2].lower() not in {"true", "false"} and pair[1] != "=":
            if share[2].lower().startswith("arrived") and pair[1] != ">":
                return _invalid()
            if share_group:
                share_group, extra = split_scope(share_group)
                scope = " ".join(x for x in (scope, extra) if x)
            return _plan("comparison_share", pair[0], group=share_group, other=pair[2], compare=pair[1], scope=scope,
                         grain="ShipmentID" if share[1].lower() == "shipments" else None)

    group, limit, ascending = None, None, False
    if rank := _RANK.fullmatch(text):
        group, limit, ascending, text = rank[1], 1, rank[2].lower() in {"lowest", "fewest", "smaller"}, rank[3]
    elif top := _TOP.fullmatch(text):
        group, text = top[2] or top[6], top[7]
        count = (top[1] or top[5]).lower()
        limit = int(count) if count.isdigit() else {"one": 1, "two": 2, "three": 3}[count]
        ascending = (top[3] or top[4]).lower() in {"fewest", "bottom"}

    def finish(plan):
        return dict(plan, group=group, limit=limit, ascending=ascending) if plan else None

    # A calendar field introduced by "by" is distinct from the grouping field.
    late = re.fullmatch(r"late (?:arrivals|shipments|deliveries)(?: (in [\w-]+(?: \d{4})?))?"
                        rf"(?: by ({_FIELD}))?[?.] late means (.+)", text, re.I)
    if late and group:
        pair = _comparison(late[3])
        if not pair or pair[1] != ">" or (late[2] and not late[1]):
            return _invalid()
        return finish(_plan("comparison_count", pair[0], other=pair[2], compare=pair[1], grain="ShipmentID",
                            scope=late[1] or "", date_field=late[2]))

    if dedup := _DEDUP.search(text):
        body = text[:dedup.start()]
        posted = re.search(r" (?:on|for) (posted|pending|settled|completed) (transfers|transactions|payments)$", body, re.I)
        if posted:
            if dedup[1].casefold() != posted[2][:-1].casefold() + "id":
                return _invalid()
            body, scope = body[:posted.start()], "where Status = " + posted[1]
        else:
            body, scope = split_scope(body)
        if not group:
            body, group = _group(body)
        metric = re.fullmatch(rf"(?:total |sum (?:of )?|сумма )?({_FIELD})", body, re.I)
        if not metric or (not group and body == metric[1]):
            return _invalid()
        if not re.match(r"(?:total|sum|сумма) ", body, re.I) and not rank:
            return _invalid()
        return finish(_plan("dedup_sum", metric[1], key=dedup[1], scope=scope))
    if re.search(r"\b(?:deduplication|deduplicating|deduplicate|removing (?:repeat |duplicate )?copies)\b", text, re.I):
        return _invalid()

    # Optional explanatory clauses must agree with the requested measure and unit.
    explanation = re.split(r"[?.] (?:use|divide|add) ", text, maxsplit=1, flags=re.I)
    body = explanation[0]
    skip = bool(re.search(r", skipping incomplete (?:rows|runs)$", body, re.I))
    if skip:
        body = body.rsplit(",", 1)[0]
    if group is None:
        body, group = _group(body)
    body, scope = split_scope(body)
    if group:
        group, extra = split_scope(group)
        scope = " ".join(x for x in (scope, extra) if x)
    if len(explanation) == 2:
        formula = explanation[1]
        duration = re.fullmatch(r"(total|average|median) total (?:run |processing )?time", body, re.I)
        addition = re.fullmatch(r"(\w+) and (\w+) (hours|minutes|seconds)(, skipping incomplete (?:rows|runs))?", formula, re.I)
        if duration and addition:
            unit = addition[3]
            return finish(_plan("add", addition[1] + " " + unit, other=addition[2] + " " + unit,
                                aggregate=_AGG[duration[1].lower()], skip=bool(addition[4]), scope=scope))
    ratio = _ratio(body, scope)
    if ratio:
        if skip or (len(explanation) == 1 and named_columns(body, columns)):
            return None
        if len(explanation) == 2:
            formula = re.fullmatch(r"(?:all|total) (\w+) (?:divided by|by|/) (?:all|total) (\w+)", explanation[1], re.I)
            if not formula or formula[1].lower() != ratio["measure"].lower() or (
                    formula[2].lower().removesuffix("s") != ratio["other"].lower().removesuffix("s")):
                return _invalid()
            ratio.update(measure=formula[1], other=formula[2], plural=False, implied=False)
        return finish(ratio)
    if len(explanation) == 2:
        return _invalid()
    if scope and (pair := _comparison(re.sub(r"^(where|где) ", "", scope, flags=re.I))) and pair[1] != "=":
        if body.lower() in {"count rows", "how many rows", "сколько строк", "count records"}:
            return finish(_plan("comparison_count", pair[0], other=pair[2], compare=pair[1]))
        plan = _expression(body, "", skip)
        if plan and (plan["measure"], plan.get("other")) == (pair[0], pair[2]):
            return finish(dict(plan, compare=pair[1]))
    if named_columns(body, columns):
        return None
    return finish(_expression(body, scope, skip))


def _group(text):
    parts = re.split(r" (?:(?<!divided )by|по(?! \d{4}\b)) ", text, maxsplit=1, flags=re.I)
    return (parts[0], parts[1]) if len(parts) == 2 else (text, None)
