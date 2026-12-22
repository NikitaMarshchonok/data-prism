"""Bounded paraphrases for the descriptive question grammar."""

import re

from src.answer_filters import split_scope
from src.column_semantics import business_columns, is_count_name, measurement_scales


_FIELD = r"[\w-]+(?: [\w-]+){0,4}"
_TAIL = r"((?: (?:in|during|for|where|with|by|at|за|в|для|по|где) .+)?)"
_EARN = r"bring in|generate|earn|collect|make"
_AMOUNT = re.compile(rf"how much ({_FIELD}) did (we|[\w-]+) (?:{_EARN}){_TAIL}", re.I)
_AMOUNT_RU = re.compile(rf"сколько ({_FIELD}?) (?:мы )?(?:получили|заработали){_TAIL}", re.I)
_VOLUME = re.compile(rf"how many ({_FIELD}) did we (?:handle|receive|process){_TAIL}", re.I)
_FRONT = re.compile(r"((?:in|for|at|during|за|для|в) [\w-]+(?: [\w-]+){0,2}), ([^?!]+)", re.I)
_GROUP = re.compile(r"(?:for each|for every|по каждому|по каждой) ([\w-]+), (.+)", re.I)
_EXTREME = re.compile(rf"(?:what (?:was|is) (?:the )?)?(longest|shortest) ({_FIELD})", re.I)


def _request(text, columns):
    """Recognize complete requests, retaining any following population or group."""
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
    group = front = ""
    if match := _GROUP.fullmatch(text):
        group, text = match.groups()
    elif match := _FRONT.fullmatch(text):
        front, text = match.groups()
    text = re.sub(r"^(?:what (?:was|is)|what's) our (?=total |median |average |mean |maximum |minimum )",
                  "", text, flags=re.I)
    if not group and (tail := re.search(r" (?:broken down by|for each|for every|grouped by) ([\w-]+)$", text, re.I)):
        group, text = tail[1], text[:tail.start()]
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
