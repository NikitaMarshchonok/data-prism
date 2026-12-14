"""The question check (``src.question_check``) for the pages: run it on an upload and write its messages.

The check itself returns codes and values; this module turns them into plain sentences in English
or Russian, for the data check on the landing page (before the run) and for the gate at the top of
the report (after it).  The person's own question, rewritten with a column of the table, is offered
as each option, so answering the question is one click.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from src.core.domain_pack import safe_apply_domain
from src.question_check import CONTRACT, safe_check_question

from .data_profile import safe_profile_data
from .task_router import safe_route_task
from . import two_level_report_ru as _ru

MESSAGES = {
    "unknown_measure": ("The data has no column for “{phrase}”. Which column means it?",
                        "В данных нет столбца для «{phrase}». Какой столбец это означает?"),
    "ambiguous_measure": ("“{phrase}” could mean {columns}. Which one?",
                          "«{phrase}» может означать {columns}. Какой из них?"),
    "unknown_group": ("The data has no groups called {groups}. Which column holds the groups to compare?",
                      "В данных нет групп {groups}. В каком столбце группы для сравнения?"),
    "several_tasks": ("The question asks for several things at once. Which should come first?",
                      "В вопросе сразу несколько задач. С какой начать?"),
    "unclear_task": ("It is not clear what result you need. Pick one, or rewrite the question.",
                     "Непонятно, какой результат нужен. Выберите вариант или переформулируйте вопрос."),
    "missing_change_date": ("When did the change start? Add the date to the question, for example “after 2024-03-01”.",
                            "Когда началось изменение? Добавьте дату в вопрос, например «после 2024-03-01»."),
    "missing_target": ("Which column should be predicted?", "Какой столбец нужно предсказать?"),
    "period_outside": ("The data covers {first} to {last}; it has nothing for {asked}.",
                       "Данные охватывают период с {first} по {last}; за {asked} в них ничего нет."),
    "task_not_supported": ("This data cannot answer that kind of question. {reason}",
                           "Эти данные не подходят для такой задачи ({task})."),
    "identifier_measure": ("“{column}” is an identifier, a label for each row, not a measure: its average or "
                           "change means nothing. Which measure did you mean?",
                           "«{column}» — это идентификатор, то есть метка строки, а не показатель: его среднее или "
                           "изменение ничего не значат. Какой показатель вы имели в виду?"),
}
TITLES = {
    "ask": ("Before answering: one question", "Перед ответом нужно уточнить"),
    "stop": ("This data cannot answer the question", "Эти данные не отвечают на этот вопрос"),
}
NOT_THE_ANSWER = ("What follows is an overview of the data, not an answer to your question.",
                  "Ниже обзор данных, а не ответ на ваш вопрос.")


def _names(values: List[str], language: str) -> str:
    quoted = [f"«{value}»" if language == "ru" else f"“{value}”" for value in values]
    joiner = " или " if language == "ru" else " or "
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + joiner + quoted[-1]


def message(item: Mapping[str, Any], language: str = "en") -> str:
    """One item of the check as a sentence."""
    russian = language == "ru"
    code = str(item.get("code"))
    template = MESSAGES.get(code, ("Check the question.", "Проверьте вопрос."))[1 if russian else 0]
    values = dict(item.get("values") or {})
    if code == "ambiguous_measure":
        values["columns"] = _names([str(value) for value in values.get("columns") or []], language)
    if code == "unknown_group":
        values["groups"] = _names([str(value) for value in values.get("groups") or []], language)
    if code == "period_outside":
        values["asked"] = ", ".join(str(year) for year in values.get("asked") or [])
    if code == "task_not_supported" and russian:
        values["task"] = _ru.TASK_WORDS.get(str(values.get("task")), (str(values.get("task")),))[0]
    try:
        return template.format(**values)
    except (KeyError, IndexError, ValueError):
        return template.split("{")[0].strip()


def describe(check: Optional[Mapping[str, Any]], language: str = "en") -> Dict[str, Any]:
    """The check with its sentences, a title and a headline, ready for a page or JSON."""
    check = dict(check or {})
    status = check.get("status") or "answer"
    russian = language == "ru"
    items = [{**item, "message": message(item, language)} for item in check.get("items") or []
             if isinstance(item, Mapping)]
    out = {"contract": check.get("contract", CONTRACT), "status": status, "codes": list(check.get("codes") or []),
           "items": items, "language": language}
    if status in TITLES:
        out["title"] = TITLES[status][1 if russian else 0]
        out["headline"] = items[0]["message"] if items else out["title"]
        out["not_the_answer"] = NOT_THE_ANSWER[1 if russian else 0]
    return out


def check_upload(frame: pd.DataFrame, question: str, *, profile: Optional[Mapping[str, Any]] = None,
                 route: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The check for a table that has not been analysed yet (the data check before the run)."""
    question = str(question or "").strip()
    if not question or frame is None or frame.empty:
        return {"contract": CONTRACT, "status": "answer", "codes": [], "items": []}
    if profile is None:
        profile = safe_profile_data(frame, prompt=question)
    if route is None:
        route = safe_route_task(profile, question, domain=safe_apply_domain(frame, profile, question))
    return safe_check_question(question, frame, profile, route)
