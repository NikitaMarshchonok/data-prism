"""Before answering, check that the question fits the data: ask or stop instead of answering another question.

A careful analyst does not answer "why did profit fall?" with a finding about ad spend because the
table has no profit column, and does not answer "how did revenue change in 2019?" with an overview
of 2024.  This module compares the words of the question with the table and with the task router's
decision, and returns what has to happen first:

* ``ask``: the question is unclear and the answer depends on what the person meant: a measure the
  table does not have (``unknown_measure``), one word that fits several columns
  (``ambiguous_measure``), group names the table does not have (``unknown_group``), several tasks
  in one question (``several_tasks``), no task the product knows (``unclear_task``), a change with no
  date (``missing_change_date``), a prediction with no outcome (``missing_target``);
* ``stop``: the table cannot answer: the period asked about is not in it (``period_outside``), the
  task needs data of another shape (``task_not_supported``), the named measure is an identifier
  (``identifier_measure``).

Each item carries ``options``: the person's question rewritten with a column of the table (or a
question the product can answer), so the page can offer them as buttons.  Nothing here reads more
than column names, roles, the time span and the category values; no rows leave the function.

The check is deliberately narrow: it fires only on question shapes it recognises ("why did X fall",
"what drives X", "which Y has the most X", "compare A and B", a year), so a question it does not
parse is left to the router instead of being blocked.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import pandas as pd

from src.answer_filters import FilterIssue, resolve_filters
from src.business_calculations import bind_business
from src.column_semantics import business_columns, is_rate_name
from src.direct_answers import default_operation
from src.financial_questions import bind_financial
from src.question_metrics import METRICS, bind_metric

CONTRACT = "question-check-v1"
ASK_CODES = ("unknown_measure", "ambiguous_measure", "unknown_group", "several_tasks", "unclear_task",
             "missing_change_date", "missing_target", "missing_measure", "group_column", "calculation_scope",
             "ambiguous_operation", "rate_operation", "filter_unclear", "filter_ambiguous", "filter_date", "filter_unit",
             "metric_column", "metric_scope", "metric_grain", "column_role", "confirm_column",
             "event_column", "count_scope", "budget_grain", "audience_item", "audience_order",
             "audience_active", "audience_segment", "finance_source", "finance_scope", "payment_status", "invoice_status")
STOP_CODES = ("period_outside", "task_not_supported", "identifier_measure", "sum_rate", "filter_empty",
              "share_invalid", "metric_incomplete", "business_units", "duplicate_conflict",
              "net_sign", "business_denominator", "mixed_currency")
MAX_OPTIONS = 6

_RU = re.compile(r"[а-яё]", re.IGNORECASE)
_WORD = r"[\w'’-]+"

# Words that end the phrase naming a measure ("revenue for the next 30 days", "прибыль в марте").
_END_EN = {"for", "in", "on", "over", "by", "across", "between", "at", "during", "last", "this", "next", "from",
           "to", "and", "or", "after", "before", "since", "than", "when", "with", "among", "within",
           "compared", "versus", "vs", "if", "is", "are", "was", "were", "will", "would", "be", "so", "much",
           "fall", "fell", "drop", "dropped", "rise", "rose", "grow", "grew", "increase", "decrease", "decline",
           "change", "go", "went", "jump", "jumped", "spike", "dip", "dipped", "shrink", "shrank", "stay",
           "become", "became", "get", "got", "look", "down", "up", "slow", "slowed", "fall?", "improve",
           "improved", "trending", "increasing", "decreasing", "rising", "falling", "growing", "declining",
           "changing", "changed", "increased", "decreased", "declined", "grown", "fallen", "dropping"}
_END_RU = {"в", "во", "за", "по", "после", "до", "с", "со", "у", "и", "или", "при", "между", "среди", "чем",
           "когда", "если", "от", "к", "на", "это", "этот", "эта", "так", "сильно", "резко"}
# Words that never name a measure on their own.
_FILLER = {"the", "a", "an", "our", "my", "your", "their", "its", "this", "that", "these", "those", "it", "they",
           "we", "us", "them", "things", "thing", "data", "numbers", "figures", "metrics", "metric", "kpi", "kpis",
           "everything", "something", "anything", "what", "which", "who", "overall", "total", "average", "mean",
           "trend", "trends", "situation", "result", "results", "value", "values", "number", "level", "levels",
           "rate", "rates", "of", "all", "each", "every", "most", "more", "less", "best", "worst", "own", "main",
           "наш", "наша", "наше", "наши", "мой", "моя", "это", "всё", "все", "данные", "цифры", "показатель",
           "показатели", "уровень", "значение", "общий", "общая", "средний", "средняя", "всего"}
# Russian word stems and the English words a column name would use for them.
_RU_WORDS: Dict[str, Tuple[str, ...]] = {
    "тариф": ("plan", "tier"), "стран": ("country",), "город": ("city",), "категори": ("category",),
    "прибыл": ("profit", "margin"), "выручк": ("revenue", "sales"), "продаж": ("sales", "revenue"),
    "доход": ("income", "revenue"), "расход": ("cost", "costs", "expense", "expenses", "spend"),
    "затрат": ("cost", "costs", "expense", "spend"), "стоимост": ("cost", "price", "value"), "цен": ("price",),
    "заказ": ("orders", "order"), "клиент": ("customers", "customer", "clients"), "покупател": ("customers", "buyers"),
    "пользовател": ("users", "user"), "отток": ("churn", "churned"), "конверс": ("conversion",),
    "доставк": ("delivery", "shipping"), "зарплат": ("salary", "wage", "pay"), "оценк": ("score", "grade", "rating"),
    "балл": ("score", "points"), "результат": ("result", "score", "points"), "трениров": ("training", "sessions"),
    "посещаем": ("attendance",), "давлени": ("pressure",), "ожидан": ("wait", "waiting"),
    "трафик": ("traffic", "visits", "sessions"), "визит": ("visits",), "посещени": ("visits",),
    "реклам": ("ad", "ads", "advertising", "marketing"), "бюджет": ("budget", "spend"),
    "удовлетвор": ("satisfaction",), "возврат": ("returns", "refunds"), "количеств": ("quantity", "count"),
    "вес": ("weight",), "расстояни": ("distance",), "топлив": ("fuel",), "водител": ("driver",),
    "склад": ("warehouse", "depot"), "магазин": ("store", "shop"), "регион": ("region",), "канал": ("channel",),
    "посыл": ("parcels", "packages"), "дефект": ("defects",), "линии": ("line",), "линия": ("line",),
    "товар": ("product", "item"), "открыт": ("opens", "opened"), "покупк": ("purchases", "purchased"),
    "гол": ("goals",), "очк": ("points",), "температур": ("temperature",), "время": ("time", "duration"),
    "госпитализ": ("admissions",), "поступлен": ("admissions",), "смен": ("shift",), "возраст": ("age",),
}

# "why did X fall", "what drives X", "which Y has the most X", "forecast X", ...
_BEFORE_VERB = (
    re.compile(rf"\bwhy\s+(?:did|does|do|is|are|was|were|has|have|had)\s+(?P<x>(?:{_WORD}\s+){{0,3}}?{_WORD})\s+"
               r"(?:fall|fell|drop|dropp?ed|rise|rose|grow|grew|increase|decrease|decline|change|go|went|jump|"
               r"spike|dip|shrink|shrank|stay|become|became|get|got|look|slow|improve|been|be|so)\b", re.I),
    re.compile(rf"\b(?:is|are)\s+(?:the\s+)?(?P<x>(?:{_WORD}\s+){{0,3}}?{_WORD})\s+"
               r"(?:trending|increasing|decreasing|rising|falling|growing|declining|changing)\b", re.I),
    re.compile(rf"\bhow\s+(?:much|many)\s+(?:did|does|has|have|will)\s+(?:the\s+)?(?P<x>(?:{_WORD}\s+){{0,3}}?{_WORD})"
               r"\s+(?:change|grow|grew|fall|fell|drop|rise|rose|increase|decrease|decline|go)\b", re.I),
    re.compile(rf"\bпочему\s+(?P<x>(?:{_WORD}\s+){{0,3}}?{_WORD})\s+(?:упал\w*|вырос\w*|снизил\w*|сократил\w*|"
               r"увеличил\w*|уменьшил\w*|изменил\w*|раст[уё]т|растут|пада\w+)", re.I),
)
_AFTER = (
    re.compile(r"\bwhat\s+(?:drives|drove|affects|affected|influences|influenced|impacts|impacted|explains|explained|"
               r"determines|causes|caused|(?:is|are)\s+(?:driving|behind|affecting|causing))\s+(?:the\s+)?(?P<rest>.+)",
               re.I),
    re.compile(r"\b(?:does|do|did|can|could|will)\s+.{1,40}?\b(?:affect|influence|impact|cause|drive|change|improve)"
               r"\s+(?:the\s+)?(?P<rest>.+)", re.I),
    re.compile(r"\b(?:forecast|project)\s+(?:the\s+)?(?:(?:next|coming)\s+\w+(?:'s|’s)?\s+|future\s+|monthly\s+|"
               r"weekly\s+|daily\s+)?(?P<rest>.+)", re.I),
    re.compile(r"\b(?:average|mean|median)\s+(?:of\s+)?(?:the\s+)?(?P<rest>.+)", re.I),
    re.compile(rf"\b(?:which|what)\s+{_WORD}\s+(?:\w+\s+)?(?:has|have|had|gets?|brings?|makes?|scores?|generates?|"
               r"sells?|ships?|earns?)\s+(?:the\s+)?(?:highest|lowest|most|least|best|worst|biggest|largest|"
               r"smallest|more|fewer|less|higher|lower|better|worse)\s+(?P<rest>.+)", re.I),
    re.compile(r"\bпочему\s+(?:у\s+нас\s+)?(?:так\s+)?(?:упал\w*|вырос\w*|снизил\w*|сократил\w*|увеличил\w*|"
               r"уменьшил\w*|изменил\w*|раст[уё]т|растут|пада\w+)\s+(?P<rest>.+)", re.I),
    re.compile(r"\b(?:что\s+влияет\s+на|от\s+чего\s+завис\w+|что\s+определяет|влия\w+\s+на)\s+(?P<rest>.+)", re.I),
    re.compile(r"\bс?прогноз\w*\s+(?P<rest>.+)", re.I),
    re.compile(r"\bсредн\w+\s+(?P<rest>.+)", re.I),
    re.compile(rf"\bкак(?:ой|ая|ое|ие|ого|их)\s+{_WORD}\s+(?:{_WORD}\s+)?(?:больше|меньше|выше|ниже|лучше|хуже)"
               r"(?:\s+всего)?\s+(?P<rest>.+)", re.I),
)
_GROUPS = (
    re.compile(rf"\bcompare\b.*?\b(?:in|for|between|of|at)\s+(?P<a>{_WORD})\s+(?:and|vs\.?|versus|or|with|to)\s+"
               rf"(?P<b>{_WORD})", re.I),
    re.compile(rf"(?P<a>{_WORD})\s+(?:vs\.?|versus)\s+(?P<b>{_WORD})", re.I),
    re.compile(rf"\bсравни\w*\b.*?\b(?:в|для|между|у)\s+(?P<a>{_WORD})\s+(?:и|или|с)\s+(?P<b>{_WORD})", re.I),
)
_YEAR = re.compile(r"(?<!\d)(19[5-9]\d|20[0-9]\d)(?!\d)")

TASK_QUESTIONS = {
    "en": {"forecast_series": "Forecast {m}", "forecast_panel": "Forecast {m}", "change_drivers": "Why did {m} change?",
           "predict": "Predict {m}", "experiment": "Did the test change {m}?", "associations": "What is {m} linked to?",
           "trends": "Is {m} trending over time?", "group_gaps": "Is the gap in {m} between groups stable?",
           "anomalies": "Find unusual rows", "data_readiness": "Check the data quality",
           "describe": "Give me an overview of this data", "change_effect": "Did {m} change after the change?"},
    "ru": {"forecast_series": "Спрогнозируй {m}", "forecast_panel": "Спрогнозируй {m}",
           "change_drivers": "Почему изменился показатель {m}?", "predict": "Предскажи {m}",
           "experiment": "Изменил ли тест показатель {m}?", "associations": "С чем связан показатель {m}?",
           "trends": "Как меняется {m} со временем?", "group_gaps": "Стабилен ли разрыв в {m} между группами?",
           "anomalies": "Найди необычные строки", "data_readiness": "Проверь качество данных",
           "describe": "Сделай обзор данных", "change_effect": "Изменился ли {m} после изменения?"},
}
COMPARE_QUESTION = {"en": "Compare {m} across {g}", "ru": "Сравни {m} по {g}"}
JUDGED_QUESTION = {"en": "{q}, judged by {m}?", "ru": "{q}, если судить по {m}?"}
# "does open surgery work better", "лучше, чем": a comparison that needs to know what "better" is measured by.
_BETTER = re.compile(r"\b(?:works?|worked|performs?|performed|does|do|did)\s+better\b|\bbetter\s+than\b"
                     r"|\b(?:работает|работают|работал\w*|сработал\w*)\s+лучше\b|\bлучше\s*,?\s*чем\b", re.IGNORECASE)


def language_of(question: str) -> str:
    return "ru" if _RU.search(question or "") else "en"


def _tokens(text: str) -> List[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(text))
    return [token for token in re.split(r"[^0-9a-zа-яё]+", spaced.lower()) if token]


def _same_stem(word: str, other: str) -> bool:
    """One word with another ending: score/scores, churn/churned, survival/survived, conversion/converted."""
    if word == other:
        return True
    shorter, longer = sorted((word, other), key=len)
    if len(shorter) >= 4 and longer.startswith(shorter) and len(longer) - len(shorter) <= 3:
        return True
    common = 0
    for left, right in zip(word, other):
        if left != right:
            break
        common += 1
    return common >= 5 and common >= 0.6 * len(shorter)


def same_stem(word: str, other: str) -> bool:
    return _same_stem(word, other)


def word_variants(word: str) -> Set[str]:
    return _variants(word)


def column_words(column: str) -> List[str]:
    return _column_tokens(column)


def _pack_synonyms() -> List[Set[str]]:
    try:
        from src.core.domain_pack import PACKS
    except Exception:  # noqa: BLE001 - synonyms are a help, not a requirement
        return []
    groups = []
    for pack in PACKS.values():
        for metric in pack.metrics:
            names = {str(name).lower().rstrip("*") for name in metric.names}
            groups.append({name for name in names if name and not _RU.search(name)} | {metric.id.lower()})
    return groups


_SYNONYMS = _pack_synonyms()


def _variants(token: str) -> Set[str]:
    """The word and the column-name words that mean it (Russian stems, the domain packs' names)."""
    found = {token}
    if _RU.search(token):
        for stem, words in _RU_WORDS.items():
            if token.startswith(stem):
                found.update(words)
    for group in _SYNONYMS:
        if any(_same_stem(token, name) or token == name for name in group if "_" not in name):
            found.update(group)
    return found


def _phrase(text: str) -> List[str]:
    """The first words of ``text`` up to a word that ends a measure name."""
    words: List[str] = []
    for raw in re.findall(_WORD + r"|[?.!,;:]", text):
        word = raw.lower()
        if word in "?.!,;:" or word in _END_EN or (word in _END_RU and words):
            break
        if word in _END_RU:
            continue
        words.append(word)
        if len(words) == 4:
            break
    return words


def measure_phrases(question: str) -> List[Tuple[str, List[str]]]:
    """Each phrase the question uses for a measure, as written and as words."""
    found: List[Tuple[str, List[str]]] = []
    for pattern in _BEFORE_VERB:
        for match in pattern.finditer(question):
            words = [word.lower() for word in re.findall(_WORD, match.group("x"))]
            if words:
                found.append((match.group("x"), words))
    for pattern in _AFTER:
        for match in pattern.finditer(question):
            rest = match.group("rest")
            if re.match(r"\s*(?:which|who|whether|if|what|how|какие|кто|ли)\b", rest, re.I):
                continue
            words = _phrase(rest)
            if words:
                written = re.match(r"\s*" + r"\W+".join(re.escape(word) for word in words), rest, re.I)
                found.append((written.group(0).strip() if written else " ".join(words), words))
    unique: List[Tuple[str, List[str]]] = []
    for written, words in found:
        if all(written.lower() != seen.lower() for seen, _ in unique):
            unique.append((written, words))
    return unique


def _column_tokens(column: str) -> List[str]:
    return _tokens(column)


def match_columns(words: Sequence[str], columns: Sequence[str]) -> Dict[str, int]:
    """How many of the phrase's words each column's name matches (by stem, Russian word or synonym)."""
    content = [word for word in words if word not in _FILLER and not word.isdigit()]
    joined = "_".join(content)
    exact = [column for column in columns if column.lower() in {joined, " ".join(content)} or
             "_".join(_column_tokens(column)) == joined]
    if exact:
        return {column: len(content) + 1 for column in exact}
    scores: Dict[str, int] = {}
    for column in columns:
        names = _column_tokens(column)
        whole = column.lower()
        hits = 0
        for word in content:
            variants = _variants(word)
            if whole in variants or any(_same_stem(variant, name) for variant in variants for name in names
                                        if len(variant) >= 2 and len(name) >= 2):
                hits += 1
        if hits:
            scores[column] = hits
    return scores


def _category_values(frame: pd.DataFrame, roles: Mapping[str, str], limit: int = 200) -> Set[str]:
    values: Set[str] = set()
    for column in frame.columns:
        if roles.get(str(column)) not in {"category", "identifier"} or pd.api.types.is_numeric_dtype(frame[column]):
            continue
        uniques = frame[column].dropna().astype(str).str.strip().str.lower().unique()
        if len(uniques) <= limit:
            values.update(uniques)
    return values


def _is_value(word: str, values: Set[str]) -> bool:
    return any(word == value or _same_stem(word, value) or word in _tokens(value) for value in values)


def _rewrite(question: str, written: str, column: str) -> str:
    return re.sub(re.escape(written), column, question, count=1, flags=re.I)


def _item(code: str, values: Optional[Mapping[str, Any]] = None, options: Iterable[Mapping[str, str]] = ()) -> Dict[str, Any]:
    return {"code": code, "kind": "stop" if code in STOP_CODES else "ask", "values": dict(values or {}),
            "options": list(options)[:MAX_OPTIONS]}


def _measure_items(question: str, frame: pd.DataFrame, roles: Mapping[str, str], values: Set[str]) -> List[Dict[str, Any]]:
    columns = [str(column) for column in frame.columns]
    measures = [column for column in columns if roles.get(column) == "measure"]
    items: List[Dict[str, Any]] = []
    for written, words in measure_phrases(question):
        content = [word for word in words if word not in _FILLER and not word.isdigit()]
        if not content or all(_is_value(word, values) for word in content):
            continue
        scores = match_columns(words, columns)
        # An identifier counts only when the phrase names it whole ("average customer_id"), not when one word
        # of it is shared ("employee satisfaction" is not about employee_id).
        whole = [column for column, score in scores.items()
                 if roles.get(column) == "identifier" and score >= len(content)]
        usable = {column: score for column, score in scores.items() if roles.get(column) not in {"temporal", "identifier"}}
        rewrite = lambda column: {"label": column, "question": _rewrite(question, written, column)}  # noqa: E731
        if whole and (not usable or max(usable.values()) < scores[whole[0]]):
            items.append(_item("identifier_measure", {"phrase": written, "column": whole[0]}, map(rewrite, measures)))
            continue
        if not usable:
            items.append(_item("unknown_measure", {"phrase": written}, map(rewrite, measures)))
            continue
        best = max(usable.values())
        top = [column for column, score in usable.items() if score == best]
        if len(top) > 1:
            items.append(_item("ambiguous_measure", {"phrase": written, "columns": top}, map(rewrite, top)))
        elif roles.get(top[0]) == "measure":
            # Exploratory questions can use synonyms, but a component needs approval
            # here too (e.g. "What drives profit?" with only ProfitMargin).
            candidates, resolved = calculation_columns(written, columns)
            if not resolved and top[0] in candidates:
                items.append(_item("confirm_column", {"phrase": written, "column": top[0]}, [rewrite(top[0])]))
    return items


def _group_items(question: str, frame: pd.DataFrame, roles: Mapping[str, str], values: Set[str],
                 measure: Optional[str], language: str) -> List[Dict[str, Any]]:
    columns = [str(column) for column in frame.columns]
    column_words = {token for column in columns for token in _column_tokens(column)}
    for pattern in _GROUPS:
        match = pattern.search(question)
        if not match:
            continue
        names = [match.group("a"), match.group("b")]
        words = [name.lower() for name in names]
        if any(len(word) < 2 or word.isdigit() or word in _FILLER for word in words):
            continue
        if any(word in column_words or any(_same_stem(word, token) for token in column_words) for word in words):
            continue
        if any(_is_value(word, values) for word in words):
            continue
        groups = [column for column in columns if roles.get(column) == "category"
                  and 2 <= frame[column].nunique(dropna=True) <= 20]
        target = measure or ("показатели" if language == "ru" else "the numbers")
        options = [{"label": column, "question": COMPARE_QUESTION[language].format(m=target, g=column)} for column in groups]
        return [_item("unknown_group", {"groups": names}, options)]
    return []


def _better_items(question: str, frame: pd.DataFrame, roles: Mapping[str, str], words: Sequence[str],
                  task: Optional[str], language: str) -> List[Dict[str, Any]]:
    """"Does open surgery work better?" with no outcome named: better by which column?"""
    if task == "experiment" or not _BETTER.search(question):
        return []  # an experiment readout already knows its metric
    candidates = [str(column) for column in frame.columns
                  if roles.get(str(column)) not in {"identifier", "temporal"}
                  and (roles.get(str(column)) == "measure" or frame[column].nunique(dropna=True) == 2)]
    named = [column for column in candidates
             if any(_same_stem(variant, token) for word in words for variant in _variants(word)
                    for token in _column_tokens(column))]
    if any(roles.get(column) == "measure" for column in named) or len(named) >= 2:
        return []  # the outcome is named
    options = [column for column in candidates if column not in named]
    if not options:
        return []
    base = question.strip().rstrip("?").rstrip()
    return [_item("missing_measure", {}, [{"label": column, "question": JUDGED_QUESTION[language].format(q=base, m=column)}
                                          for column in options])]


def _years(time: Optional[Mapping[str, Any]]) -> Optional[Tuple[int, int]]:
    if not time:
        return None
    try:
        if time.get("kind") == "date":
            return int(str(time["first"])[:4]), int(str(time["last"])[:4])
        first, last = float(time["first"]), float(time["last"])
        if 1800 <= first <= 2200 and 1800 <= last <= 2200:
            return int(first), int(last)
    except (KeyError, TypeError, ValueError):
        return None
    return None


def _period_items(question: str, profile: Mapping[str, Any]) -> List[Dict[str, Any]]:
    asked = sorted({int(year) for year in _YEAR.findall(question)})
    span = _years(profile.get("time"))
    if not asked or span is None:
        return []
    first, last = span
    if all(year < first or year > last for year in asked):
        time = profile.get("time") or {}
        return [_item("period_outside", {"asked": asked, "first": str(time.get("first")), "last": str(time.get("last")),
                                          "column": time.get("column")})]
    return []


def _binary_columns(frame: pd.DataFrame, roles: Mapping[str, str]) -> List[str]:
    found = []
    for column in frame.columns:
        if roles.get(str(column)) in {"identifier", "temporal"}:
            continue
        if frame[column].nunique(dropna=True) == 2:
            found.append(str(column))
    return found


def _route_items(route: Mapping[str, Any], profile: Mapping[str, Any], frame: pd.DataFrame, roles: Mapping[str, str],
                 measure: Optional[str], language: str) -> List[Dict[str, Any]]:
    status, task = route.get("status"), route.get("task")
    templates = TASK_QUESTIONS[language]
    focus = measure or next((column for column, role in roles.items() if role == "measure"), "")

    def ask_for(name: str, column: str = "") -> Dict[str, str]:
        name = "forecast_series" if name == "forecast" else name
        return {"label": name, "question": templates.get(name, templates["describe"]).format(m=column or focus)}

    if status == "needs_clarification":
        reasons = " ".join(str(reason) for reason in route.get("reasons") or [])
        if "several things" in reasons:
            # Generic task templates would replace the requested calculation
            # with an overview and could drop its filters.
            if route.get("includes_calculation"):
                return [_item("several_tasks", {"tasks": list(route.get("alternatives") or [])})]
            return [_item("several_tasks", {"tasks": list(route.get("alternatives") or [])},
                          [ask_for(name) for name in route.get("alternatives") or []])]
        if task == "change_effect":
            return [_item("missing_change_date", {"measure": focus})]
        if task == "predict":
            return [_item("missing_target", {}, [ask_for("predict", column) for column in _binary_columns(frame, roles)])]
        tasks = [name for name in profile.get("tasks") or [] if name not in {"describe", "data_readiness", "anomalies"}]
        return [_item("unclear_task", {}, [ask_for("describe")] + [ask_for(name) for name in tasks[:3]])]
    if status == "not_supported_by_data" and task:
        reasons = [str(reason) for reason in route.get("reasons") or []]
        return [_item("task_not_supported", {"task": task, "reason": reasons[0] if reasons else ""},
                      [ask_for(name) for name in (profile.get("tasks") or [])[:3]])]
    return []


_CALCULATION_WORDS = {
    **_RU_WORDS,
    "выручк": ("revenue",), "прибыл": ("profit",), "продаж": ("sales",), "доход": ("income",),
    "бюджет": ("budget",), "трафик": ("traffic",), "стоимост": ("cost",), "возврат": ("returns",),
}
_FINANCIAL_NOUNS = {
    "доход": ("", "а", "у", "ом", "е", "ы", "ов", "ам", "ами", "ах"),
    "прибыл": ("ь", "и", "ью", "ей", "ям", "ями", "ях"),
    "выручк": ("а", "и", "у", "ой", "е"),
    "продаж": ("", "а", "и", "е", "у", "ей", "ам", "ами", "ах"),
    "цен": ("а", "ы", "е", "у", "ой", "", "ам", "ами", "ах"),
}


def _calculation_terms(word: str) -> Set[str]:
    """Keep broad discovery synonyms out of arithmetic (profit and margin can differ)."""
    if not _RU.search(word):
        return {word, word.removesuffix("s")} if len(word) > 3 else {word}
    for stem, aliases in _CALCULATION_WORDS.items():
        if word.startswith(stem):
            # A derivative such as доходность (yield) is not a form of доход (income).
            if stem in _FINANCIAL_NOUNS and word[len(stem):] not in _FINANCIAL_NOUNS[stem]:
                return {word}
            return {word, *aliases}
    return {word}


def calculation_columns(phrase: str, columns: Sequence[str]) -> Tuple[List[str], bool]:
    """Return candidates and whether a single match can be used without confirmation."""
    exact = business_columns(phrase, columns)
    if exact:
        return exact, True
    words = _tokens(phrase)
    if not words or re.search(r"[^\w\s-]", phrase):
        return [], False
    variants = [_calculation_terms(word) for word in words]
    whole, partial = [], []
    for column in columns:
        if re.search(r"[^\w\s-]", column):
            continue
        tokens = [_calculation_terms(token) for token in _tokens(column)]
        if len(tokens) == len(words) and all(a & b for a, b in zip(variants, tokens)):
            whole.append(column)
        elif all(any(options & token for token in tokens) for options in variants):
            partial.append(column)
    if whole:
        return whole, True
    # Allow a single reporting cadence for revenue. Gross, net and other qualifiers need confirmation.
    periodic = (len(partial) == 1 and len(words) == 1 and "revenue" in variants[0]
                and re.fullmatch(r"(monthly|annual|daily|weekly) revenue", " ".join(_tokens(partial[0]))) is not None)
    return partial, periodic


def _replace_field(question: str, phrase: str, replacement: str) -> str:
    """Do not replace Sales inside SalesTeam or a repeated mention in a later condition."""
    return re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", lambda _: replacement, question, count=1)


def _operation_question(question: str, request: Mapping[str, Any], measure: str,
                        rate: bool, russian: bool) -> Dict[str, Any]:
    """Insert an explicit operation without dropping the ranking, direction or group."""
    choices = ["среднее", "медиана"] if russian else ["average", "median"]
    if not rate:
        choices.insert(0, "сумма" if russian else "total")
    phrase = request["measure"]
    options = [{"label": label, "question": _replace_field(question, phrase, f"{label} {measure}")}
               for label in choices]
    return _item("rate_operation" if rate else "ambiguous_operation", {"column": measure}, options)


def _resolve_calculation(question: str, request: Mapping[str, Any], roles: Mapping[str, str], frame: pd.DataFrame,
                         result: Dict[str, Any], units: Mapping[str, str]) -> List[Dict[str, Any]]:
    plan = dict(request)
    question = " ".join(question.split())
    if plan["limit"] is not None and not 1 <= plan["limit"] <= 10:
        return [_item("calculation_scope")]
    try:
        bind_financial(plan, frame, roles, units)
        if plan["operation"] == "business":
            bind_business(plan, frame, roles, units)
            result["calculation"] = plan
            return []
        if scope := plan.pop("scope", ""):
            plan["filters"] = resolve_filters(scope, frame, roles, units)
        if plan["operation"] in METRICS:
            bind_metric(plan, frame, roles, units)
            result["calculation"] = plan
            return []
    except FilterIssue as issue:
        return [_item(issue.code, issue.values)]
    for key, role in (("measure", "measure"), ("group", "category")):
        phrase = plan[key]
        if phrase is None:
            continue
        if not phrase or re.search(r"[<>=!≥≤]", phrase):
            return [_item("calculation_scope")]
        columns = [name for name, kind in roles.items() if kind == role]
        matches, usable = calculation_columns(phrase, list(roles))
        if len(matches) == 1 and usable:
            column = matches[0]
            if key == "measure" and roles[column] == "identifier":
                return [_item("identifier_measure", {"column": column})]
            if roles[column] != role:
                return [_item("column_role", {"column": column, "role": role})]
            plan[key] = column
            continue
        if not matches and re.search(r"\b(?:in|for|during|since|after|before|last|where|and|or|за|в|после|до|и|или|\d+)\b",
                                     phrase, re.I):
            return [_item("calculation_scope")]
        choices = [name for name in matches if roles[name] == role] if matches else columns
        options = [{"label": name, "question": _replace_field(question, phrase, name)}
                   for name in choices[:MAX_OPTIONS]]
        if not usable and matches and len(choices) == 1:
            return [_item("confirm_column", {"phrase": phrase, "column": choices[0]}, options)]
        code = "ambiguous_measure" if matches else "unknown_measure"
        if key == "group":
            code = "group_column"
        return [_item(code, {"phrase": phrase, "columns": matches}, options)]
    measure = plan["measure"]
    unit = units.get(measure)
    rate = unit in {"ratio", "percent"} or is_rate_name(measure)
    if rate and plan["operation"] == "sum":
        return [_item("sum_rate")]
    plan["operation_source"] = "explicit" if plan["operation"] else "inferred"
    plan["operation"] = plan["operation"] or default_operation(measure, unit)
    if plan["operation"] is None:
        return [_operation_question(question, request, measure, rate, result["language"] == "ru")]
    result["calculation"] = plan
    return []


def check_question(question: str, frame: pd.DataFrame, profile: Mapping[str, Any],
                   route: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """``answer`` when the question fits the table, else what to ask or why to stop (see the module notes)."""
    question = str(question or "").strip()
    language = language_of(question)
    result: Dict[str, Any] = {"contract": CONTRACT, "status": "answer", "language": language, "codes": [], "items": []}
    if not question or frame is None or frame.empty:
        return result
    roles = {str(column): str(role) for column, role in (profile.get("roles") or {}).items()}
    if (route or {}).get("unresolved_count"):
        return _checked(result, [_item("count_scope")])
    if (route or {}).get("calculation"):
        # A four-digit threshold is not a year. Calendar filters check the chosen date column.
        items = _resolve_calculation(question, route["calculation"], roles, frame, result, profile.get("units") or {})
        return _checked(result, items)
    items = _period_items(question, profile)
    values = _category_values(frame, roles)
    measure_items = _measure_items(question, frame, roles, values)
    items += measure_items
    words = [word for word in _tokens(question) if word not in _FILLER]
    mentioned = [column for column in (str(c) for c in frame.columns) if roles.get(column) == "measure"
                 and any(_same_stem(variant, token) for word in words for variant in _variants(word)
                         for token in _column_tokens(column))]
    measure = mentioned[0] if mentioned else None
    items += _group_items(question, frame, roles, values, measure, language)
    if not measure_items:
        # A question about a measure the table lacks is asked about once, not again as an unclear task.
        better = _better_items(question, frame, roles, words, (route or {}).get("task"), language)
        items += better or _route_items(route or {}, profile, frame, roles, measure, language)
    return _checked(result, items)


def _checked(result: Dict[str, Any], items: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not items:
        return result
    if any(item["kind"] == "stop" for item in items):
        items = [item for item in items if item["kind"] == "stop"]  # nothing to choose when the data cannot answer
    result["items"] = items
    result["codes"] = [item["code"] for item in items]
    result["status"] = "stop" if any(item["kind"] == "stop" for item in items) else "ask"
    return result


def safe_check_question(question: str, frame: pd.DataFrame, profile: Mapping[str, Any],
                        route: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Keep the upload available, but withhold an answer if the question check fails."""
    try:
        return check_question(question, frame, profile, route)
    except Exception as error:  # noqa: BLE001 - the dashboard must still render
        if question and question.strip():
            code = "calculation_scope" if (route or {}).get("calculation") else "unclear_task"
            return _checked({"contract": CONTRACT, "language": language_of(question)}, [_item(code)])
        return {"contract": CONTRACT, "status": "answer", "language": language_of(question), "codes": [], "items": [],
                "error": f"{type(error).__name__}: {error}"}
