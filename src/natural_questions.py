"""Bounded paraphrases for the descriptive question grammar."""

import re

from src.answer_filters import split_scope
from src.column_semantics import business_columns, is_count_name, measurement_scales, named_columns
from src.financial_questions import financial_request


_FIELD = r"[\w-]+(?: [\w-]+){0,4}"
_TAIL = r"((?: (?:in|during|for|where|with|by|at|за|в|для|по|где) .+)?)"
_EARN = r"bring in|generate|earn|collect|make"
_AMOUNT = re.compile(rf"how much ({_FIELD}) did (we|[\w-]+) (?:{_EARN}){_TAIL}", re.I)
_AMOUNT_RU = re.compile(rf"сколько ({_FIELD}?) (?:мы )?(?:получили|заработали){_TAIL}", re.I)
_VOLUME = re.compile(rf"how many ({_FIELD}) did we (?:handle|receive|process){_TAIL}", re.I)
_FRONT = re.compile(r"((?:in|for|at|during|за|для|в) [\w-]+(?: [\w-]+){0,2}), ([^?!]+)", re.I)
_GROUP = re.compile(r"(?:for each|for every|по каждому|по каждой) ([\w-]+), (.+)", re.I)
_EXTREME = re.compile(rf"(?:what (?:was|is) (?:the )?)?(longest|shortest) ({_FIELD})", re.I)
_PERIOD = r"((?: (?:in|during|в|за) (?:[a-zа-яё]+ )?\d{4}(?:-\d{2}){0,2})?)"
_EACH = re.compile(r" (?:at|in|on|across|through|from) (?:each|every) ([\w-]+)$", re.I)


def _derived(text, columns):
    """Keep both operands of explicit differences, sums and ratios of totals."""
    if m := re.fullmatch(r"what (?:percent|percentage|fraction) of (?:all )?([a-z]+) were ([a-z]+) "
                         r"(?:on|in|at|for) each ([\w-]+)[?.] give every ([a-z]+) equal weight", text, re.I):
        # Weight by the named population, never by records or by a different noun.
        if m[1].lower() in {m[4].lower() + "s", m[4].lower() + "es"}:
            return f"overall {m[2]} / {m[1]} as a percentage by {m[3]}"
    if m := re.fullmatch(r"how much ([\w-]+) (?:was left|remained) after (?:deducting|subtracting) "
                         r"([\w-]+(?: [\w-]+)?)", text, re.I):
        return f"total {m[1]} minus {m[2]}"
    if m := re.fullmatch(r"(?:how much|what) (?:was |is )?(?:left|remained) (?:of|from) "
                         r"(?:the )?(?:total )?([\w-]+) after (?:deducting |subtracting )?([\w-]+)", text, re.I):
        return f"total {m[1]} minus {m[2]}"
    if m := re.fullmatch(r"(?:what (?:was|is) )?(?:the )?(?:total )?([\w-]+) "
                         r"(?:net of|after deducting) ([\w-]+)", text, re.I):
        return f"total {m[1]} minus {m[2]}"
    if m := re.fullmatch(r"(?:сколько осталось от|остаток от) ([\w-]+) после вычета ([\w-]+)", text, re.I):
        return f"сумма {m[1]} минус {m[2]}"
    if m := re.fullmatch(r"(?:what (?:is|was) )?(?:the )?combined (?:total|sum) of "
                         r"([\w-]+) and ([\w-]+)", text, re.I):
        return f"total {m[1]} plus {m[2]}"
    if m := re.fullmatch(r"how much did (?:each|every) ([\w-]+) (?:earn|generate|bring in) "
                         r"from ([\w-]+) and ([\w-]+) (?:combined|together)", text, re.I):
        left, right = m[2] + " revenue", m[3] + " revenue"
        if business_columns(left, columns) and business_columns(right, columns):
            return f"total {left} plus {right} by {m[1]}"
    if m := re.fullmatch(r"(?:what (?:was|were|is|are) )?(?:the )?combined (revenue|costs?) "
                         r"from ([\w-]+) and ([\w-]+)", text, re.I):
        left, right = f"{m[2]} {m[1]}", f"{m[3]} {m[1]}"
        if business_columns(left, columns) and business_columns(right, columns):
            return f"total {left} plus {right}"
    if m := re.fullmatch(r"(?:what (?:percentage|percent|share) of (?:the )?total|какой процент от суммы) "
                         r"([\w-]+) (?:is|was|составляет) (?:the total|сумма) ([\w-]+)", text, re.I):
        return f"rate of {m[2]} / {m[1]}"
    return None


def _repeat(text):
    """A buyer denominator always requires a purchase. Observed customers need not buy."""
    if m := re.fullmatch(r"(?:what )?(percentage|share|fraction|percent) of (all customers|buyers) "
                         r"(?:made at least two purchases|purchased at least twice|bought at least twice|"
                         r"made a second purchase)(?: during the entire period)?", text, re.I):
        return f"what {m[1]} of {m[2]} made a repeat purchase"
    if m := re.fullmatch(r"among (?:customers who (?:bought (?:anything|something)|made a purchase)|buyers), "
                         r"what (percent|percentage|share) (?:came back for a second purchase|purchased again|"
                         r"bought at least twice)", text, re.I):
        return f"what {m[1]} of buyers made a repeat purchase"
    if m := re.fullmatch(r"(?:какой процент|какая доля) (всех клиентов|покупателей) "
                         r"(?:совершил[аи]?|сделал[аи]?) (?:не менее|как минимум|хотя бы) две покупки", text, re.I):
        return f"какой процент {m[1]} совершил повторную покупку"
    if m := re.fullmatch(r"how many (customers|users|clients) (?:bought|purchased) (a product|an item) "
                         r"and (?:then|later) returned that same (product|item)", text, re.I):
        return f"how many {m[1]} bought a product and then returned it"
    return None


def _aggregate(text, columns):
    """Capture the operation and all its arguments. Do not splice CSV headers into a question."""
    if m := re.fullmatch(rf"how much ({_FIELD}) did (?:each|every) ([\w-]+) (?:{_EARN})"
                         rf"( on average| in total| altogether)?{_PERIOD}", text, re.I):
        op = "average" if (m[3] or "").lower() == " on average" else "total"
        if business_columns(m[1], columns):
            return f"{op} {m[1]} by {m[2]}{m[4]}"
    if m := re.fullmatch(rf"сколько (выручки|дохода) (?:прин[её]с(?:ла|ло)?|дал[ао]?) "
                         rf"кажд(?:ый|ая|ое) ([\w-]+)( в среднем| в сумме)?{_PERIOD}", text, re.I):
        op = "average" if (m[3] or "").lower() == " в среднем" else "total"
        return f"{op} {m[1]} by {m[2]}{m[4]}"
    # A named volume is different from counting objects or qualifying events.
    volume = re.fullmatch(r"how many ([\w-]+) (?:came out of|were recorded in|were there in) "
                          r"(?:each|every) ([\w-]+) (?:in all|in total|altogether)", text, re.I)
    if volume and named_columns(volume[1], columns) and _single_row(volume[1].removesuffix("s"), columns):
        return f"total {volume[1]} by {volume[2]}"
    summed = re.fullmatch(r"(?:give me |show me )?(?:the )?number of ([\w-]+) "
                          r"(printed|processed|recorded|sold|delivered) (?:at|by|in) each ([\w-]+), "
                          r"summed over (?:records|orders|rows|jobs)", text, re.I)
    if summed:
        qualified = f"{summed[1]} {summed[2]}"
        if named_columns(qualified, columns):
            return f"total {qualified} by {summed[3]}"
        if summed[2].lower() == "recorded" and named_columns(summed[1], columns):
            return f"total {summed[1]} by {summed[3]}"

    if m := re.fullmatch(rf"how much ({_FIELD}) did (we|[\w-]+) (?:{_EARN}) "
                         rf"(?:from|on) ([\w-]+){_PERIOD}", text, re.I):
        subject = "" if m[2].lower() == "we" else f" for {m[2]}"
        if business_columns(m[1], columns) and not business_columns(m[3] + " " + m[1], columns):
            return f"total {m[1]}{subject} for {m[3]}{m[4]}"
    if m := re.fullmatch(rf"what did ([\w-]+) (?:earn|generate|bring in) in ([\w-]+) revenue{_PERIOD}", text, re.I):
        # A dedicated component and a category of general revenue can compete.
        if named_columns("revenue", columns) and not business_columns(m[2] + " revenue", columns):
            return f"total revenue for {m[1]} for {m[2]}{m[3]}"
    if m := re.fullmatch(rf"how much did ({_FIELD}) (?:at|in|from) ([\w-]+) (?:{_EARN}){_PERIOD}", text, re.I):
        measure = m[1]
        if measure.lower().endswith(" sales") and not named_columns(measure, columns):
            measure = measure[:-6] + " revenue"
        if named_columns(measure, columns) and measure.lower().endswith("revenue"):
            return f"total {measure} for {m[2]}{m[3]}"
    if m := re.fullmatch(rf"сколько (выручки|дохода) (?:прин[её]с(?:ла|ли|ло)?|дал[аои]?) "
                         rf"([\w-]+)(?: (?:в|из|для) ([\w-]+))?{_PERIOD}", text, re.I):
        second = f" for {m[3]}" if m[3] else ""
        return f"total {m[1]} for {m[2]}{second}{m[4]}"
    if m := re.fullmatch(rf"(?:сколько составил[аи]?|чему равн[аы]?) "
                         rf"(выручка|затраты|сумма) (?:в|для) ([\w-]+){_PERIOD}", text, re.I):
        return f"total {m[1]} for {m[2]}{m[3]}"
    if m := re.fullmatch(rf"сколько (выручки|затрат) (?:приходится|пришлось) на кажд(?:ый|ую) ([\w-]+)"
                         rf"{_PERIOD}", text, re.I):
        return f"total {m[1]} by {m[2]}{m[3]}"

    if m := re.fullmatch(rf"how (?:many|much) ({_FIELD}) (?:were|was) (?:there )?in the "
                         r"(largest|smallest|average) (row|record|assignment|job|batch|order)", text, re.I):
        if _single_row(m[3], columns) and business_columns(m[1], columns):
            op = {"largest": "maximum", "smallest": "minimum", "average": "average"}[m[2].lower()]
            return f"{op} {m[1]}"
    if m := re.fullmatch(rf"how much ({_FIELD}) did (?:the|an) average "
                         rf"(row|record|sailing|job|batch|order) (?:{_EARN})", text, re.I):
        if _single_row(m[2], columns) and business_columns(m[1], columns):
            return f"average {m[1]}"
    if m := re.fullmatch(rf"how much did ({_FIELD}) (?:{_EARN}) on average per (?:row|record)", text, re.I):
        if business_columns(m[1] + " revenue", columns):
            return f"average {m[1]} revenue"
    if m := re.fullmatch(rf"(?:what was|what is|what's) (?:the )?(median|average|total) "
                         rf"(cost|revenue|amount|profit) (?:at|from) ([\w-]+){_PERIOD}", text, re.I):
        return f"{m[1]} {m[2]} for {m[3]}{m[4]}"
    if m := re.fullmatch(rf"(?:how many|count the) (?:different|distinct|unique) ([\w-]+) "
                         rf"(?:appear|appeared|were recorded|are there|were there){_PERIOD}", text, re.I):
        return f"count distinct {m[1]}{m[2]}"
    return None


def _single_row(noun, columns):
    """Avoid treating a line as a whole order or job when a separate key is present."""
    return noun.lower() in {"row", "record"} or not any(
        named_columns(name, columns) for name in (
            noun, noun + "ID", noun + "Key", noun + "Number", noun + "Count", "LineID", "LineItemID"))


def _request(text, columns):
    """Recognize complete requests, retaining any following population or group."""
    if aggregate := financial_request(text, columns) or _repeat(text) or _derived(text, columns) or _aggregate(text, columns):
        return aggregate
    if match := _AMOUNT.fullmatch(text):
        measure, subject, tail = match.groups()
        location = "" if subject.casefold() == "we" else f" for {subject}"
        return f"total {measure}{location}{tail}"
    if match := _AMOUNT_RU.fullmatch(text):
        return f"total {match[1]}{match[2]}"
    if match := _VOLUME.fullmatch(text):
        names = business_columns(match[1], columns)
        if len(names) == 1 and (is_count_name(names[0]) or is_count_name(match[1])):
            return f"total {match[1]}{match[2]}"
    if match := _EXTREME.fullmatch(text):
        names = business_columns(match[2], columns)
        if len(names) == 1 and measurement_scales(names[0]) & {"ms", "seconds", "minutes", "hours", "days"}:
            op = "maximum" if match[1].lower() == "longest" else "minimum"
            return f"{op} {match[2]}"
    return text


def normalize_question(text, columns):
    """Reorder grammar elements before parsing. Leave validation to the normal binders."""
    if len(text) > 700:
        return text
    text = re.sub(r"^(?:назови|укажи|подскажи|(?:please )?(?:(?:could|can) you )?(?:tell|show) me) ",
                  "", text, flags=re.I)
    text = re.sub(r"((?:за|в) [а-яё]+ \d{4}) года\b", r"\1", text, flags=re.I)
    text = re.sub(r"^число (?=уникальных |различных |разных )", "количество ", text, flags=re.I)
    text = re.sub(r"^число строк (?=где |с )", "количество строк ", text, flags=re.I)
    text = re.sub(r"^((?:what )?(?:fraction|share|proportion) of .+?),? in percent$", r"\1", text, flags=re.I)
    group = front = ""
    if match := _GROUP.fullmatch(text):
        group, text = match.groups()
    elif match := _FRONT.fullmatch(text):
        front, text = match.groups()
    text = re.sub(r"^(?:what (?:was|is)|what's) our (?=total |median |average |mean |maximum |minimum )",
                  "", text, flags=re.I)
    if not group and (tail := re.search(r" (?:broken down by|for each|for every|grouped by) ([\w-]+)$", text, re.I)):
        group, text = tail[1], text[:tail.start()]
    if not group and (tail := _EACH.search(text)):
        # Only detach a new group suffix if the entire remaining request is understood.
        body = text[:tail.start()]
        if aggregate := _derived(body, columns) or _aggregate(body, columns):
            group, text = tail[1], aggregate
    text = _request(text, columns)
    text = re.sub(r"^(?:on )?how many (?:rows|records) (?:had|were|have) (?=.*\d)", "count rows where ",
                  text, flags=re.I)
    text = re.sub(r"^(how many|count) separate ", r"\1 distinct ", text, flags=re.I)
    text = re.sub(r"^(how many (?:unique|different|distinct) [\w-]+)(?: were there)? at (?!least |most )",
                  r"\1 for ", text, flags=re.I)
    text = re.sub(r"^(.*\b(?:percentile|перцентиль|процентиль|p\d+) (?:of )?[\w-]+) at (?!least |most )",
                  r"\1 for ", text, flags=re.I)
    text = re.sub(r"^(.+\b(?:percentile|перцентиль|процентиль) [\w-]+) (?:per row|на одну запись)(?= |$)",
                  r"\1", text, flags=re.I)
    if group:
        text += " by " + group
    if front:
        front = re.sub(r"^at ", "for ", front, flags=re.I)
        if re.match(r"(?:which |top |bottom )", text, re.I):
            # "on average" and "in total" belong to the ranking expression.
            return f"{text} {front}"
        # Keep the front condition ahead of any other predicates.
        body, rest = split_scope(text)
        text = " ".join(part for part in (body, front, rest) if part)
    return text
