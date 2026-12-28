"""Task router v1: from a question and a data profile to one catalog task.

A data scientist first decides what is being asked (a forecast, an A/B
readout, the effect of a change...) and then checks that the data can answer
it.  The router does the same with explicit rules, not a language model:

1. A task the user picked from a list wins (``source: explicit``).
2. Otherwise the question is matched against cue words for each task, in
   English and Russian (``source: question``).  An empty question asks for an
   overview (``source: default``).
3. The data profile then decides the variant (one series or many) and whether
   the data fits: a forecast needs calendar dates, an A/B readout needs a
   split, a change effect needs a date or an on/off column, a prediction needs
   a target column.

Statuses: ``routed``; ``needs_clarification`` (the question or the data leaves
something open, with the questions to ask); ``not_supported_by_data`` (the
data cannot answer this task, with what is missing and what it can answer);
``unknown_task``.  The router never runs an engine.  Its evaluation set is
``task_router_cases``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from src.column_semantics import column_terms, named_columns
from src.core.catalog import AVAILABILITY, TASKS, passports_for
from src.core.domain_pack import target_for_question
from src.answer_checks import asks_for_cause
from src.direct_answers import parse_calculation
from src.revenue_scenarios import is_scenario

ROUTE_CONTRACT = "task-route-v1"
STATUSES = ("routed", "needs_clarification", "not_supported_by_data", "unknown_task")

# Older confirmed-workflow names of the same tasks (vibedash.task_capabilities).
WORKFLOW_TASKS = {"describe": "descriptive_analysis", "forecast_series": "daily_forecast"}


def _cues(*patterns: str) -> "re.Pattern[str]":
    return re.compile("|".join(f"(?:{pattern})" for pattern in patterns), re.IGNORECASE)


_HORIZON = _cues(
    r"\bnext\s+(?:\d+\s+)?(?:day|days|week|weeks|month|months|quarter|quarters|year|years|period|periods|runs?|\d+)",
    r"\btomorrow\b", r"\bcoming\s+(?:days|weeks|months|quarters|years)", r"\bin\s+the\s+next\b", r"\bahead\b(?!\s+(?:of|on|in|at|by)\b)", r"\boutlook\b", r"\b\d+[\s-]+(?:day|week|month)\s+(?:outlook|forecast|horizon)",
    r"\bhorizon\b", r"\brest\s+of\s+the\s+(?:week|month|quarter|year)", r"\bwhat\s+will\s+.+\s+be\b",
    r"\bзавтра", r"\b[нв]а?\s+следующ", r"\bвперёд\b|\bвперед\b", r"\bближайш", r"\bчерез\s+(?:\d+|две|три|неделю|месяц|год|квартал)",
    r"\bна\s+\d+\s+(?:дн|недел|месяц)", r"\bна\s+(?:день|неделю|месяц|квартал|год)\b", r"\bкакой\s+будет",
    r"\bсколько\s+(?:будет|продаст|продадут|получим)",
)
CUES = {
    "forecast": _cues(r"\bforecast", r"\bproject(?:ion|ed)?\b", r"\bпрогноз", r"\bспрогноз"),
    "predict": _cues(
        r"\bpredict", r"\bclassif", r"\bwhich\s+\w+(?:\s+\w+)?\s+will\b", r"\bwho\s+will\b",
        r"^\s*will\s+.+\b(?:default|churn|buy|leave|convert|cancel|return|pay|survive)\b",
        r"\bprobability\b", r"\bchance\b", r"\brisk\b", r"\bscore\s+(?:every|each|all)\b", r"\blikel(?:y|ihood)\b", r"\bmodel\b", r"\bin\s+advance\b",
        r"\bпредска", r"\bклассифиц", r"\bкто\b", r"\bвероятност", r"\bмодел", r"\bзаранее\b",
        r"\bкакие\s+клиенты\s+(?:уйдут|отпишутся|перестанут)\b",
    ),
    "experiment": _cues(
        r"\ba\s*/\s*b\b", r"\bab[\s_-]?test", r"split[\s-]?test", r"\bexperiment", r"\bvariant", r"\bversion\s+\w\b",
        r"\bcontrol\b", r"\btreatment\b", r"\bplacebo\b", r"\barm\b", r"\bwon\b", r"\bwin\b", r"\bwinner\b",
        r"\boutperform", r"\b[ab]\s+(?:better|worse|beat)", r"\bthan\s+[ab]\b",
        r"а\s*/\s*б", r"\bаб[\s-]?тест", r"\bсплит", r"\bэксперимент", r"\bвариант", r"\bверсия\s+\w\b",
        r"\bкакая\s+версия", r"\bконтрольн", r"\bтестов\w*\s+групп", r"\bплацебо", r"\bпобедил",
    ),
    "change_effect": _cues(
        r"\bwork(?:ed|s)?\b", r"\beffect\b", r"\bimpact", r"\bimprov", r"\blift", r"\bincreas", r"\braise", r"\blower",
        r"\breduc", r"\bboost", r"\bgo(?:ne)?\s+(?:up|down)", r"\bwent\s+(?:up|down)", r"\bmade?\s+a\s+difference", r"\bhappened\s+to", r"\bafter\s+the\b", r"\bсработ", r"\bэффект", r"\bвлия", r"\bпомогл|\bпомогает", r"\bулучш", r"\bувелич",
        r"\bподня", r"\bповыс", r"\bсниз", r"\bуменьш", r"\bдал[аио]?\b",
    ),
    "drivers": _cues(
        r"\bwhy\b", r"\b(?:drove|drives?|driven|driving)\b", r"\bdrivers?\s+(?:of|behind)\b",
        r"\b(?:key|main|primary|revenue|sales|cost|growth)\s+drivers?\b",
        r"\bcaused?\b", r"\bexplain", r"\breason", r"\bbehind\b", r"\bresponsible\s+for", r"\baccount\s+for", r"\bcontribut",
        r"\bпочему", r"\bиз-за\s+чего", r"\bпричин", r"\bобъясни",
        r"\bвклад\w*\b.*\b(?:паден|снижен|изменен|рост)", r"\b(?:паден|снижен|изменен|рост)\w*\b.*\bвклад",
        r"\b(?:break\s*down|разложи|разбери)\b.*\b(?:drop|decline|fall|паден|снижен)",
        r"\brevenue\s+(?:drop|decline|decrease|change)\s+by\b", r"\b(?:падение|снижение)\s+выручки\s+по\b",
        r"\bза\s+сч[её]т\s+чего\b", r"\b(?:decompose|split)\b.*\brevenue\b.*\b(?:change|drop|decline)\b",
    ),
    "group_gaps": _cues(
        r"\balways\b", r"\bconsistent", r"\bgap\b", r"\bstable\b", r"\bpersist", r"\boutsell", r"\bahead\s+of\b", r"\bevery\s+(?:day|week|month|quarter|year|period)\b", r"\bвсегда",
        r"\bпостоянно", r"\bстабильн", r"\bразрыв",
    ),
    "anomalies": _cues(
        r"\bunusual", r"\banomal", r"\babnormal", r"\boutlier", r"\bstrange", r"\bodd\b", r"\bfraud", r"\bsuspicious",
        r"\bflag\b", r"\bweird", r"\bcluster", r"\bgroup\s+(?:\w+\s+)?\w+\s+into\b", r"\bkinds?\s+of", r"\bsegment",
        r"\btypes?\s+of\s+(?:customers|clients|users|people|patients|players)",
        r"\bаномал", r"\bвыброс", r"\bстранн", r"\bподозрит", r"\bкластер", r"\bсегмент", r"\bтипы\s+клиент",
        r"\bкакие\s+бывают",
    ),
    "data_readiness": _cues(
        r"\bquality\b", r"\bmissing\b", r"\bduplicat", r"\bclean", r"\bgood\s+enough", r"\bready\b", r"\berrors?\s+in",
        r"\btrust\b", r"\bcheck\s+(?:the\s+|my\s+|this\s+)?(?:data|file|table)", r"\bempty\s+(?:values|cells)", r"\bnulls?\b",
        r"\bкачеств", r"\bпропуск", r"\bдубл", r"\bготов", r"\bошибк\w*\s+в\s+данных", r"\bпуст\w*\s+знач", r"\bдовер",
    ),
    "trends": _cues(
        r"\btrend", r"\bgrow(?:s|ing|n)?\b", r"\bover\s+time\b", r"\bover\s+the\s+season", r"\bseasonal",
        r"\bseasonality", r"\bchange\s+over\b", r"\blater\b", r"\bdeclin", r"\bfalling\b", r"\brising\b",
        r"\bchanging\b", r"\bevolv", r"\bтренд", r"\bраст", r"\bсо\s+временем", r"\bсезонн", r"\bдинамик",
        r"\bпадают|\bснижаются", r"\bменя(?:ют|ет)ся",
        # "how did revenue change in 2024", "как изменилась выручка": the path of a measure over time.
        r"\bhow\s+(?:did|does|has|have)\s+(?:\w+\s+){1,4}?chang", r"\bкак\s+(?:\w+\s+)?измени",
    ),
    "associations": _cues(
        r"\brelat", r"\bcorrelat", r"\bdepend", r"\bdiffer", r"\bcompare", r"\bassociat", r"\btied\s+to",
        r"\blink(?:ed)?\b", r"\bconnected\b", r"\baffect", r"\b(?:older|younger|men|women|male|female)\b", r"\bсвязан", r"\bсвязь", r"\bкорреляц", r"\bзавис", r"\bотлича",
        r"\bразниц", r"\bсравни",
        # "do smokers come more often", "do pro users have more orders": a comparison between groups.
        r"\b(?:more|less)\s+often\b", r"\bhave\s+(?:more|fewer|less)\b", r"\bчаще\b", r"\bреже\b",
        # "which channel has the highest revenue", "какой склад отгружает больше заказов": groups ranked by a measure.
        r"\b(?:which|what)\s+\w+\s+(?:\w+\s+)?(?:has|have|had|gets?|brings?|makes?|scores?|generates?|sells?|ships?|earns?)"
        r"\s+(?:the\s+)?(?:highest|lowest|most|least|best|worst|biggest|largest|smallest|more|fewer|less|higher|lower"
        r"|\w{3,}est)\b",
        # "does open surgery work better", "is plan A better than plan B": a comparison of groups.
        r"\bworks?\s+better\b", r"\bbetter\s+than\b", r"\bработает\s+лучше\b",
        r"\bкак(?:ой|ая|ое|ие)\s+\w+\s+(?:\w+\s+)?(?:больше|меньше|выше|ниже|лучше|хуже)\b",

        # "что влияет на выручку": what a measure goes with (as "what affects revenue").
        r"\bчто\s+влияет\b", r"\bот\s+чего\s+завис",
    ),
    "describe": _cues(
        r"\boverview\b", r"\bsummar", r"\bdescribe\b", r"\bexplore\b", r"\bwhat\s+(?:is|'s)\s+in\b",
        r"\btell\s+me\s+about\b", r"\bkey\s+(?:numbers|figures|metrics)", r"\bmain\s+(?:numbers|figures)", r"\bhighlights\b", r"\bсводк",
        r"\bобзор", r"\bкратко", r"\bопиши", r"\bчто\s+в\s+(?:этих|данных|файле|таблиц)", r"\bрасскажи\s+о",
        r"\bосновн\w*\s+(?:цифр|показател|метрик)",
    ),
}
# Nouns that name a change, so that "did X increase Y" is about the effect of X.
_CHANGE_NOUNS = _cues(
    r"\bpromo", r"\bcampaign", r"\blaunch", r"\bpolicy", r"\blaw\b", r"\bprice\s+change", r"\bredesign",
    r"\bdiscount", r"\bintroduc", r"\bprogram", r"\bnew\s+\w+", r"\bакци", r"\bкампани", r"\bзапуск|\bзапустил",
    r"\bполитик", r"\bзакон", r"\bизменени\w*\s+цен", r"\bскидк", r"\bвнедр", r"\bпрограмм", r"\bнов\w+\s+\w+",
)
# "after", "since" before a date the question names: "did X drop after 1898", «выросла ли выручка после 1 марта».
_AFTER_DATE = _cues(
    r"\bafter\b", r"\bsince\b", r"\bfollowing\b", r"\bпосле\b", r"\bс\s+момента\b", r"\bначиная\s+с",
    r"(?:^|\s)со?\s+(?:\d|янв|фев|мар|апр|ма[яй]|июн|июл|авг|сен|окт|ноя|дек)",
)
# Tasks that answer the main question; two of them in one question need a choice.
HEADLINE = ("forecast", "predict", "experiment", "change_effect", "drivers")
_SECOND_REQUEST = _cues(
    r"\b(?:and|then|и|затем)\s+(?:also\s+)?(?:forecast|predict|explain|why|"
    r"спрогнозируй|предскажи|объясни|почему)\b",
)
_COUNT_REQUEST = _cues(r"\bhow\s+many\b", r"\bсколько\b")
SECONDARY = ("group_gaps", "anomalies", "data_readiness", "trends", "associations", "describe")
_INTENT_TASK = {"drivers": "change_drivers"}
TIME_TASKS = {"trends", "change_drivers", "group_gaps", "forecast_series", "forecast_panel", "change_effect"}


def _usable(profile: Mapping[str, Any]) -> Dict[str, str]:
    return {item["shape"]: item["confidence"] for item in profile.get("shapes") or []}


def _words(question: str) -> List[Tuple[int, str]]:
    return [(match.start(), match.group(0).lower()) for match in re.finditer(r"\w+", question)]


def _same_stem(word: str, term: str) -> bool:
    """'survive' and 'survived', 'churn' and 'churned': one word with a short ending added."""
    shorter, longer = sorted((word, term), key=len)
    return len(shorter) >= 5 and longer.startswith(shorter) and len(longer) - len(shorter) <= 2


def _target_from_question(question: str, profile: Mapping[str, Any], after: int) -> Optional[str]:
    """The column the question asks to predict: a whole name beats a part of a name, then the first after the cue."""
    words = _words(question)
    best: Optional[Tuple[Tuple[int, int], str]] = None
    for column, role in (profile.get("roles") or {}).items():
        if role in {"identifier", "temporal"}:
            continue
        name = column.lower()
        terms = {term for term in column_terms(column) if len(term) >= 3}
        for position, word in words:
            forms = {word, word[:-1] if word.endswith("s") else word, word[:-2] if word.endswith("es") else word}
            full = name in forms
            if not (full or forms & terms or any(_same_stem(word, term) for term in terms)):
                continue
            rank = (0 if full else 1, position if position >= after else 10_000 + position)
            if best is None or rank < best[0]:
                best = (rank, column)
    return best[1] if best else None


def _intents(question: str, profile: Mapping[str, Any]) -> Dict[str, List[str]]:
    found = {name: [match.group(0).strip() for match in pattern.finditer(question)] for name, pattern in CUES.items()}
    found = {name: cues for name, cues in found.items() if cues}
    # A question that names a date and asks about what came after it is about the change on that date, whatever
    # verb it uses ("drop", "rise", "change"), unless it asks for a forecast, a prediction or a test readout.
    change = profile.get("change") or {}
    after = _AFTER_DATE.search(question)
    # “с ... по ...” bounds the rows of a total, not an intervention date.
    if after and re.search(r"\bс \d{4}(?:-\d{2}){0,2} (?:по|до) \d{4}\b", question, re.I):
        if (parse_calculation(question) or {}).get("scope"):
            after = None
    if change.get("source") == "question" and after and not any(name in found for name in ("forecast", "predict", "experiment")):
        found.setdefault("change_effect", []).append(f"{after.group(0).strip()} {change.get('date')}")
    horizon = [match.group(0).strip() for match in _HORIZON.finditer(question)]
    if horizon:
        found.setdefault("forecast", []).extend(horizon)
    # "Predict next month's revenue" is a forecast when the data has dates.
    if "forecast" in found and "predict" in found and horizon and (profile.get("time") or {}).get("kind") == "date":
        found.pop("predict")
    elif "forecast" in found and "predict" in found and not horizon:
        found.pop("forecast")
    elif "forecast" in found and "predict" in found:
        found.pop("predict")
    # An effect verb is about a change only when a change is named or present in the data.
    if "change_effect" in found and not (_CHANGE_NOUNS.search(question) or profile.get("change")):
        found.pop("change_effect")
    # A comparison of trial arms is a readout of the experiment, not of a dated change.
    if "experiment" in found and "change_effect" in found and not profile.get("change"):
        found.pop("change_effect")
    if "change_effect" in found and "experiment" in found and profile.get("change") and not profile.get("experiment"):
        found.pop("experiment")
    # "Did the new checkout increase purchases?" on a table split into control and test groups, with no dated
    # change: a readout of that split.
    if "change_effect" in found and not profile.get("change") and profile.get("experiment") \
            and not (profile.get("experiment") or {}).get("ran_at_different_times"):
        found.pop("change_effect")
        found.setdefault("experiment", []).append("control and test groups in the data")
    # "Why did sales drop" explains a change; it does not ask whether there is a trend or an effect.
    if "drivers" in found:
        found.pop("trends", None)
        # Comparing months ("по сравнению с 2025-01") supplies a baseline,
        # not a second request to evaluate an intervention.
        month_comparison = re.search(r"\b(?:по сравнению с|с[о]?\s+[\w-]+(?:\s+\d{4})?\s+по)\b", question, re.I)
        if not change or (change.get("source") == "question" and not _CHANGE_NOUNS.search(question)
                          and (not after or month_comparison)):
            found.pop("change_effect", None)
    # "Does ad spend cause revenue to grow?", «из-за тренировок растут результаты?»: a yes/no question about a
    # cause is answered with the link between the two (and its limit), not with the latest change or a trend.
    if asks_for_cause(question) and "experiment" not in found and not profile.get("change"):
        for name in ("drivers", "trends", "change_effect"):
            found.pop(name, None)
        found.setdefault("associations", []).append("a question about a cause")
    return found


def _engines(task: str) -> List[Dict[str, Any]]:
    return [{"name": passport.name, "title": passport.title, "availability": passport.availability,
             "where": AVAILABILITY[passport.availability]} for passport in passports_for(task=task)]


def _fit(task: str, profile: Mapping[str, Any], target: Optional[str]) -> Tuple[str, List[str], List[str]]:
    """Whether the data can answer the task: (status, reasons, questions)."""
    time = profile.get("time")
    shapes = _usable(profile)
    if task == "change_effect" and not profile.get("change"):
        # Without a date or an on/off column there is nothing to compare; ask, whatever the table's shape.
        return "needs_clarification", ["The question does not say when the change started, and no on/off column marks it."], [
            "When did the change start (a date)?", "Or which column marks the rows after the change?"]
    if task in TIME_TASKS:
        if time is None:
            return "not_supported_by_data", ["This task needs a date column; the table has no time axis."], []
        if time.get("kind") != "date":
            return "not_supported_by_data", [
                f"Time in '{time['column']}' is a number, not a calendar date; this engine works with dates only."], []
    if task == "experiment":
        experiment = profile.get("experiment")
        if not experiment:
            return "not_supported_by_data", ["No column splits the rows into control and treatment groups."], []
        if experiment.get("ran_at_different_times"):
            return "not_supported_by_data", [
                f"The groups in '{experiment['column']}' ran at different times: compare them as a dated change, "
                "not as a randomized test."], []
    if task == "change_effect" and not profile.get("change"):
        return "needs_clarification", ["The question does not say when the change started, and no on/off column marks it."], [
            "When did the change start (a date)?", "Or which column marks the rows after the change?"]
    if task == "forecast_panel" and "panel" not in shapes:
        return "not_supported_by_data", ["Forecasting many series needs one row per unit and period."], []
    if task == "predict" and target is None:
        return "needs_clarification", ["Prediction needs a target column, and none is confirmed or named."], [
            "Which column should be predicted?"]
    allowed = {shape for passport in passports_for(task=task) for shape in passport.data_shapes}
    levels = [shapes[shape] for shape in allowed if shape in shapes]
    if task in {"describe", "data_readiness"} or any(level in {"high", "medium"} for level in levels):
        return "routed", [], []
    if levels:
        return "routed", ["The data fits this task only weakly; read the result with care."], []
    return "not_supported_by_data", [f"This task needs data shaped as {', '.join(sorted(allowed))}."], []


def route_task(profile: Mapping[str, Any], question: str = "", *, task: Optional[str] = None,
               domain: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Choose one catalog task for the question and check the data can answer it.

    ``domain`` is the recognised domain pack (``src.core.domain_pack``): its words find the outcome a
    question names in the field's language ("which customers will churn?" -> the churn column).
    """
    question = str(question or "").strip()
    result: Dict[str, Any] = {
        "contract": ROUTE_CONTRACT, "status": "routed", "task": None, "source": None, "cues": {},
        "engines": [], "target": profile.get("target"), "target_source": "confirmed" if profile.get("target") else None,
        "reasons": [], "questions": [], "alternatives": [], "workflow_task": None,
    }
    intents: Dict[str, List[str]] = {}
    if task is not None:
        if task not in TASKS:
            return result | {"status": "unknown_task", "source": "explicit",
                             "reasons": [f"'{task}' is not a task this product offers."],
                             "alternatives": list(profile.get("tasks") or [])}
        chosen, result["source"] = task, "explicit"
    elif not question:
        chosen, result["source"] = "describe", "default"
        result["reasons"].append("No question was asked: an overview of the data.")
    elif is_scenario(question):
        chosen, result["source"] = "describe", "question"
        result["revenue_scenario"] = True
    else:
        calculation = parse_calculation(question, columns=profile.get("roles") or {})
        cue_text = question
        if calculation:
            # "Count distinct DriverID" and "Median Forecast by Variant" name fields.
            # Keep separate requests and future horizons outside those fields visible.
            for key in ("measure", "group", "denominator_column"):
                field = calculation.get(key)
                if field and named_columns(field, profile.get("roles") or {}):
                    cue_text = re.sub(rf"(?<!\w){re.escape(field)}(?!\w)", "FIELD", cue_text, count=1, flags=re.I)
        intents = _intents(cue_text, profile)
        result["cues"] = intents
        headline = [name for name in HEADLINE if name in intents]
        if headline and not calculation and (second := _SECOND_REQUEST.search(question)):
            # A complete first request can be hidden by a trailing forecast or explanation.
            # Inspect the prefix only to request clarification. Never execute it alone.
            first = parse_calculation(question[:second.start()].rstrip(" ,"), columns=profile.get("roles") or {})
            if first and (first.get("operation") or first.get("limit")):
                headline.insert(0, "describe")
                result["includes_calculation"] = True
        # A full calculation still needs its operands and filters validated. A word
        # like "control" or "model" in that request cannot authorize a different task.
        if headline and calculation and (calculation.get("operation") or calculation.get("limit")
                                         or named_columns(calculation["measure"], profile.get("roles") or {})):
            # "Team = Tomorrow" is a filter. The filter parser must resolve it in full.
            predicate = any("=" in calculation.get(key, "") for key in ("scope", "condition"))
            if _SECOND_REQUEST.search(cue_text):
                headline.insert(0, "describe")
                result["includes_calculation"] = True
            elif predicate or not _HORIZON.search(cue_text):
                headline = []
        elif not calculation and (count := _COUNT_REQUEST.search(question)) and not _HORIZON.search(question):
            # An unsupported preamble may carry important scope. Do not strip
            # it and count everything, or let "different" request a correlation.
            prefix = question[:count.start()]
            if not any(CUES[name].search(prefix) for name in HEADLINE):
                return result | {"status": "needs_clarification", "source": "question",
                                 "unresolved_count": True, "reasons": ["The count scope is unclear."],
                                 "questions": ["What should be counted and under which conditions?"]}
        if len(headline) > 1:
            return result | {"status": "needs_clarification", "source": "question",
                             "reasons": ["The question asks for several things: " + ", ".join(headline) + "."],
                             "questions": ["Which should come first?"],
                             "alternatives": [_INTENT_TASK.get(name, name) for name in headline]}
        named = headline or [name for name in SECONDARY if name in intents]
        if not headline and calculation:
            result["calculation"] = calculation
            named = ["describe"]
        if not named:
            result.update(task="describe", source="question", status="needs_clarification",
                          reasons=["The question does not name a task the router knows; showing an overview."],
                          questions=["What decision should the analysis support?",
                                     "Do you need a forecast, the effect of a change, an A/B test readout, "
                                     "a prediction per row, or an overview?"],
                          engines=_engines("describe"), workflow_task=WORKFLOW_TASKS["describe"],
                          alternatives=[item for item in profile.get("tasks") or [] if item != "describe"])
            return result
        chosen, result["source"] = _INTENT_TASK.get(named[0], named[0]), "question"
    if chosen == "forecast":
        shapes = _usable(profile)
        many = shapes.get("panel") in {"high", "medium"}
        chosen = "forecast_panel" if many else "forecast_series"
        result["reasons"].append("Many series (one per unit): one model for all of them." if many else
                                 "One series over time.")
    if chosen == "predict" and result["target"] is None and question:
        cue = CUES["predict"].search(question)
        target = _target_from_question(question, profile, cue.start() if cue else 0)
        if target is not None:
            result.update(target=target, target_source="question")
            result["reasons"].append(f"The question names '{target}' as the outcome; confirm it as the target.")
        elif domain:
            found = target_for_question(domain, question)
            if found is not None:
                result.update(target=found[0], target_source="question")
                result["reasons"].append(f"The question asks about {found[1]}, which '{found[0]}' records in this "
                                         "data; confirm it as the target.")
    status, reasons, questions = _fit(chosen, profile, result["target"] if chosen == "predict" else None)
    result.update(task=chosen, status=status, engines=_engines(chosen), workflow_task=WORKFLOW_TASKS.get(chosen))
    result["reasons"].extend(reasons)
    result["questions"].extend(questions)
    result["alternatives"] = [item for item in profile.get("tasks") or [] if item != chosen]
    return result


def safe_route_task(profile: Mapping[str, Any], question: str = "", **options: Any) -> Dict[str, Any]:
    """``route_task`` for the dashboard: a failure gives an error route, not a broken upload."""
    try:
        return route_task(profile, question, **options)
    except Exception as error:  # noqa: BLE001 - the dashboard must still render
        return {"contract": ROUTE_CONTRACT, "status": "needs_clarification", "task": None, "source": None,
                "cues": {}, "engines": [], "target": None, "target_source": None,
                "reasons": [f"The task router failed: {type(error).__name__}: {error}"], "questions": [],
                "alternatives": [], "workflow_task": None, "error": True}


assert set(STATUSES) >= {"routed"} and set(WORKFLOW_TASKS) <= set(TASKS)
