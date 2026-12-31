"""The question check (``src.question_check``) for the pages: run it on an upload and write its messages.

The check itself returns codes and values; this module turns them into plain sentences in English
or Russian, for the data check on the landing page (before the run) and for the gate at the top of
the report (after it).  The person's own question, rewritten with a column of the table, is offered
as each option, so answering the question is one click.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from src.answer_filters import FilterIssue, filter_rows
from src.column_semantics import conflicting_currencies, currency_columns, measure_hint
from src.core.domain_pack import safe_apply_domain
from src.question_check import CONTRACT, safe_check_question
from src.question_metrics import METRICS, ROW_METRICS
from src.revenue_verification import verify_revenue

from .data_profile import safe_profile_data
from .direct_answers import add_calculation, verify_before_release
from .revenue_change import revenue_change, revenue_scenario
from .task_router import safe_route_task
from . import two_level_report_ru as _ru

MESSAGES = {
    "calculation_mismatch": ("The calculation did not match a separate check of the source rows. The result has been withheld. Review the filters, units and row meaning.",
                             "При повторном расчёте по исходным строкам получился другой результат. Ответ скрыт. Проверьте фильтры, единицы измерения и смысл строки."),
    "verification_unavailable": ("The calculation could not be checked against the source rows. The result has been withheld.",
                                 "Не удалось перепроверить расчёт по исходным строкам. Ответ скрыт."),
    "budget_grain": ("Does each row have its own budget? “{budget}” repeats within “{key}”. "
                     "If the amounts add up, ask “Count {key} with total {cost} > total {budget}”. "
                     "Otherwise provide one row per project with its total cost and budget.",
                     "У каждой строки свой бюджет? «{budget}» повторяется внутри «{key}». "
                     "Если суммы можно складывать, спросите «Сколько {key} где сумма {cost} > сумма {budget}». "
                     "Иначе укажите итоговые расходы и бюджет в одной строке на проект."),
    "business_units": ("Check the units of both inputs. Use compatible quantities and original amounts or counts.",
                       "Проверьте единицы измерения. Нужны совместимые величины и исходные суммы или количества."),
    "duplicate_conflict": ("Rows with the same “{column}” disagree on the value or group. Resolve these conflicts first.",
                           "Строки с одинаковым «{column}» различаются по сумме или группе. Уточните верные данные."),
    "net_sign": ("Net amounts need signed entries. Record sales as positive and returns as negative amounts.",
                 "Для расчёта итоговой суммы укажите продажи со знаком плюс, а возвраты со знаком минус."),
    "business_denominator": ("Each group needs a positive denominator. Check the totals before comparing groups.",
                             "В каждой группе нужен положительный знаменатель. Проверьте суммы до сравнения групп."),
    "column_role": ("“{column}” is present. Review its role before using it as a {role}.",
                    "Столбец «{column}» найден. Проверьте его роль для расчёта ({role})."),
    "finance_source": ("Which column records {concept}? Confirm only if the amounts have that meaning.",
                       "Какой столбец отражает показатель «{concept}»? Подтвердите только при совпадении смысла."),
    "finance_scope": ("These amounts use different rows or dates. Ask for each total separately or select a common scope.",
                      "Суммы относятся к разным строкам или датам. Уточните общие условия или запросите суммы отдельно."),
    "invoice_status": ("Which invoice statuses represent issued invoices? Check drafts and cancellations.",
                       "Какие статусы соответствуют выставленным счетам? Проверьте черновики и отмены."),
    "payment_status": ("Which payment statuses mean money was received? Check pending, partial and reversed payments.",
                       "Какие статусы подтверждают поступление денег? Проверьте частичные оплаты и возвраты."),
    "confirm_column": ("“{column}” may differ from “{phrase}”. Confirm the exact column.",
                       "«{column}» и «{phrase}» могут иметь разный смысл. Подтвердите точный столбец."),
    "count_scope": ("Specify what to count and which conditions to apply. For example, “Count distinct CustomerID where Status = Paid”.",
                    "Укажите, что считать и по каким условиям. Например, «Сколько уникальных CustomerID где Status = Paid?»"),
    "audience_item": ("Provide one product or item key shared by the purchase and return.",
                      "Укажите общий идентификатор товара в покупке и возврате."),
    "audience_order": ("Choose a follow-up month after the entry month.",
                       "Выберите месяц проверки после месяца вступления в группу."),
    "audience_active": ("Provide a consistent customer status per ID with an explicit Active label.",
                        "Укажите единый статус клиента для каждого ID с явной отметкой активности."),
    "audience_segment": ("An ID belongs to several entry groups. Choose one stable entry segment per ID.",
                         "Один ID попал в несколько исходных групп. Укажите одну группу для каждого ID."),
    "event_column": ("Name the event field and value explicitly, for example “where Event = Purchase”.",
                     "Укажите столбец события и значение, например «где Event = Purchase»."),
    "metric_grain": ("One entity may have several rows. Ask for distinct IDs or explicitly count rows.",
                     "Одному объекту могут соответствовать несколько строк. Укажите подсчёт уникальных ID или строк."),
    "metric_column": ("Name a single matching column for each calculation. Use an ID for distinct entities.",
                      "Назовите точные столбцы для расчёта. Для подсчёта уникальных объектов укажите идентификатор."),
    "metric_scope": ("Specify a percentile from 0 to 100, or name the part and the full population for a share.",
                     "Укажите процентиль от 0 до 100 или задайте часть и общую выборку для расчёта доли."),
    "metric_incomplete": ("A required column has missing or invalid values. Check the selected rows.",
                          "В нужном столбце есть пропуски или некорректные значения. Проверьте выбранные строки."),
    "share_invalid": ("A share needs a positive total and nonnegative parts that fit within it.",
                      "Для доли нужен положительный итог и неотрицательные части в его пределах."),
    "ambiguous_operation": ("How should we compare “{column}” across groups? Choose a total, average or median.",
                            "Как сравнить «{column}» по группам? Выберите сумму, среднее или медиану."),
    "rate_operation": ("An overall rate needs the underlying counts. For “{column}”, you can also compare "
                       "the average or median of the individual rows.",
                       "Для общей доли нужны исходные количества. По «{column}» можно также сравнить "
                       "среднее или медиану отдельных строк."),
    "scenario_scope": ("Specify a change such as “What if traffic increases by 15%?” or “What if conversion reaches 10%?” Use the segment selector in the results.",
                       "Укажите изменение, например «Что если трафик вырастет на 15%?» или «Что если конверсия вырастет до 10%?» Сегмент можно выбрать в отчёте."),
    "scenario_missing": ("This scenario needs positive revenue and complete counts. Use Orders for average order value, Visits and Orders for conversion, and UnitsSold for revenue per unit.",
                         "Для сценария нужна положительная выручка и полные данные. Для среднего чека добавьте Orders, для конверсии — Visits и Orders, для выручки за единицу — UnitsSold."),
    "scenario_overlap": ("Change a total or its components separately. For example, change orders or change traffic and conversion.",
                         "Меняйте показатель или его составляющие отдельно. Например, выберите заказы либо трафик и конверсию."),
    "scenario_range": ("Use nonnegative values, conversion up to 100% and a positive revenue target. Check the amount and scale.",
                       "Укажите неотрицательные значения, конверсию до 100% и положительную цель по выручке. Проверьте сумму и масштаб."),
    "revenue_scope": ("Ask for one breakdown and one or two calendar months, e.g. “Why did revenue fall by region in 2025-02 vs 2025-01?” Apply any row filters before upload.",
                      "Укажите одну группировку и один или два месяца. Например, «Почему упала выручка по регионам в 2025-02 по сравнению с 2025-01?» Отфильтруйте строки до загрузки."),
    "revenue_metric": ("Select a numeric revenue amount. A rate or a unit count cannot be added as revenue.",
                       "Укажите числовой столбец выручки в деньгах. Проценты и количество товаров для этого не подходят."),
    "revenue_dates": ("Select a date column with valid dates for both months.",
                      "Укажите столбец с корректными датами за оба месяца."),
    "revenue_coverage": ("Missing or incomplete month {month}. Supply monthly totals or data covering every calendar day.",
                         "Нет полных данных за {month}. Загрузите месячные итоги или данные за каждый календарный день."),
    "revenue_groups": ("Choose a category with at most {limit} segments across the two months.",
                       "Выберите категорию, в которой за два месяца не более {limit} сегментов."),
    "revenue_no_group": ("Add a segment column or mark a column as a category to break down revenue.",
                         "Добавьте столбец сегмента или отметьте столбец как категорию для разбивки выручки."),
    "revenue_amounts": ("Check “{column}” for missing or invalid amounts. Use amounts with at most two decimal places.",
                        "Проверьте пропуски и ошибки в столбце «{column}». Укажите суммы с точностью до сотых."),
    "cutoff_required": ("Choose a decision date for this prediction. Review the history and confirm what was known then.",
                        "Укажите дату решения для прогноза. Проверьте историю и подтвердите, что было известно к этой дате."),
    "group_column": ("Which column should be used to group the rows for “{phrase}”?",
                     "В каком столбце указаны группы для «{phrase}»?"),
    "filter_unclear": ("I could not match every condition. Use a single matching category and column names, "
                       "for example “Total Revenue where Plan = Pro and Seats >= 12 in March 2025”.",
                       "Не удалось однозначно определить все условия. Укажите столбцы и точные значения, "
                       "например «Сумма Revenue где Plan = Pro и Seats >= 12 за март 2025»."),
    "filter_ambiguous": ("More than one label matches in {columns}. Specify the column and exact label.",
                         "Найдено несколько совпадений в {columns}. Укажите столбец и точное значение."),
    "filter_date": ("Choose one date column with valid dates, for example “where OrderDate = 2025-02”.",
                    "Укажите один столбец с датами, например «где OrderDate = 2025-02»."),
    "filter_unit": ("Use a percentage such as 5% for rates and a plain number for amounts and counts.",
                    "Для долей укажите процент, например 5%, для сумм и количеств — число."),
    "filter_empty": ("No rows match all conditions. Check the period, categories and thresholds.",
                     "Нет строк, подходящих под все условия. Проверьте период, категории и пороги."),
    "calculation_scope": ("Choose one measure and one optional grouping column. "
                          "For a ranking, choose between 1 and 10 groups.",
                          "Выберите один показатель и, при необходимости, один столбец группировки. "
                          "Для рейтинга выберите от 1 до 10 групп."),
    "calculation_unavailable": ("Check the numeric values and grouping column. A comparison needs at least two "
                                "groups with data and a grouping key that repeats.",
                                "Проверьте числовые значения и столбец группировки. Для сравнения нужны хотя бы две "
                                "группы с данными и повторяющиеся значения в столбце группировки."),
    "partial_table": ("This calculation needs the full table. Only {used} of {total} rows were analyzed.",
                      "Для расчёта нужна вся таблица. Обработано строк {used} из {total}."),
    "mixed_currency": ("Convert amounts to one currency before comparing or adding them.",
                       "Приведите суммы к одной валюте перед сравнением или сложением."),
    "sum_rate": ("Adding percentages can be misleading. Ask for the average per row or provide the underlying counts.",
                 "Сумма процентов может ввести в заблуждение. Запросите среднее по строкам или загрузите исходные количества."),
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
    "missing_measure": ("Better by what? Pick the column that says how well it went.",
                        "Лучше по какому показателю? Выберите столбец, по которому судить."),
    "period_outside": ("The data covers {first} to {last}; it has nothing for {asked}.",
                       "Данные охватывают период с {first} по {last}; за {asked} в них ничего нет."),
    "task_not_supported": ("This data cannot answer that kind of question. {reason}",
                           "Эти данные не подходят для такой задачи ({task})."),
    "identifier_measure": ("“{column}” is an identifier, a label for each row, not a measure: its average or "
                           "change means nothing. Which measure did you mean?",
                           "«{column}» — это идентификатор, то есть метка строки, а не показатель: его среднее или "
                           "изменение ничего не значат. Какой показатель вы имели в виду?"),
    "measure_missing": ("“{column}” is empty in {share} of rows ({present} of {rows} filled): too little to answer from.",
                        "«{column}» пуст в {share} строк (заполнено {present} из {rows}): этого мало для ответа."),
    "measure_constant": ("“{column}” has the same value ({value}) in every row: nothing in it can differ or change.",
                         "У «{column}» во всех строках одно значение ({value}): в нём нечему различаться или меняться."),
    "target_one_class": ("“{column}” has one value only ({value}): there is nothing to predict.",
                         "У «{column}» только одно значение ({value}): предсказывать нечего."),
    "target_leak": ("{columns} tells “{target}” almost perfectly on its own (AUC {auc}): it is most likely recorded "
                    "after the outcome. The model below learned without it; check that column before using any model.",
                    "{columns} почти безошибочно указывает на «{target}» сам по себе (AUC {auc}): скорее всего, он "
                    "записан уже после исхода. Модель ниже обучена без него; проверьте этот столбец, прежде чем "
                    "использовать модель."),
    "influential_point": ("One row makes this link: with row {row} (“{x}” = {x_value}, “{y}” = {y_value}) r = {r_all}, "
                          "without it r = {r_rest}. Check that row before trusting the link.",
                          "Эту связь создаёт одна строка: со строкой {row} («{x}» = {x_value}, «{y}» = {y_value}) "
                          "r = {r_all}, без неё r = {r_rest}. Проверьте эту строку, прежде чем доверять связи."),
    "mixed_scale": ("“{measure}” in “{high}” is about {ratio} times “{low}”: probably other units (cents, thousands), "
                    "not a real difference. Bring the values to one unit before comparing.",
                    "«{measure}» в группе «{high}» примерно в {ratio} раз больше, чем в «{low}»: вероятно, это другие "
                    "единицы (центы, тысячи), а не реальная разница. Приведите значения к одной единице, прежде чем "
                    "сравнивать."),
    "third_factor": ("Overall, “{factor}” = {high} goes with {direction} “{outcome}”, but compared within the same "
                     "“{stratum}” it is the other way: “{stratum}” explains the overall gap (Simpson's paradox). "
                     "Compare within “{stratum}”.",
                     "В целом при «{factor}» = {high} показатель «{outcome}» {direction}, но при сравнении внутри "
                     "одинаковых «{stratum}» наоборот: общий разрыв объясняет «{stratum}» (парадокс Симпсона). "
                     "Сравнивайте внутри «{stratum}»."),
    "causal_question": ("This data was observed, not assigned at random: it shows a link, not a cause. Other "
                        "differences between the rows can explain it.",
                        "Эти данные наблюдались, а не назначались случайно: они показывают связь, а не причину. Её "
                        "могут объяснять другие различия между строками."),
}
TITLES = {
    "ask": ("Before answering: one question", "Перед ответом нужно уточнить"),
    "stop": ("This data cannot answer the question", "Эти данные не отвечают на этот вопрос"),
    "limit": ("Read this answer with its limit", "Читайте ответ с учётом ограничения"),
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
    if code == "count_scope" and values.get("identifier"):
        template = ("Считать уникальные значения «{identifier}»? Укажите условия отбора строк "
                    "и сколько таких строк нужно для каждого идентификатора." if russian else
                    "Should I count distinct “{identifier}” values? Specify which rows qualify "
                    "and how many qualifying rows each ID needs.")
    if code == "column_role" and russian:
        values["role"] = "показатель" if values.get("role") == "measure" else "категория"
    if code in {"ambiguous_measure", "filter_ambiguous"}:
        values["columns"] = _names([str(value) for value in values.get("columns") or []], language)
    if code == "unknown_group":
        values["groups"] = _names([str(value) for value in values.get("groups") or []], language)
    if code == "period_outside":
        values["asked"] = ", ".join(str(year) for year in values.get("asked") or [])
    if code == "measure_missing":
        values["share"] = f"{float(values.get('share') or 0):.0%}"
    if code == "target_leak":
        values["columns"] = _names([str(value) for value in values.get("columns") or []], language).replace(
            " или ", " и ").replace(" or ", " and ")
    if code == "third_factor":
        lower = float(values.get("overall") or 0) < 0
        values["direction"] = ("ниже" if lower else "выше") if russian else ("a lower" if lower else "a higher")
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
    if check.get("rechecked") and check.get("direct_answer") and status in {"answer", "limit"}:
        out["rechecked"] = True
    if status in TITLES:
        out["title"] = TITLES[status][1 if russian else 0]
        out["headline"] = items[0]["message"] if items else out["title"]
        out["not_the_answer"] = NOT_THE_ANSWER[1 if russian else 0]
    if status == "limit":
        replacing = [item for item in items if item.get("replace")]
        out["headline"] = replacing[0]["message"] if replacing else ""
        out["notes"] = [item["message"] for item in items if not item.get("replace") or item is not replacing[0]]
        out.pop("not_the_answer", None)
    return out


def check_upload(frame: pd.DataFrame, question: str, *, profile: Optional[Mapping[str, Any]] = None,
                 route: Optional[Mapping[str, Any]] = None,
                 domain=None, profiles=None,
                 table_assembly: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The check for a table that has not been analysed yet (the data check before the run)."""
    question = str(question or "").strip()
    if not question or frame is None or frame.empty:
        return {"contract": CONTRACT, "status": "answer", "codes": [], "items": []}
    if profile is None:
        profile = safe_profile_data(frame, prompt=question)
    if domain is None:
        domain = safe_apply_domain(frame, profile, question)
    if route is None:
        route = safe_route_task(profile, question, domain=domain)
    if route.get("revenue_scenario") or route.get("task") == "change_drivers":
        compute = revenue_scenario if route.get("revenue_scenario") else revenue_change
        result = compute(frame, question, profile, domain, profiles)
        if result is not None:
            if "direct_answer" in result:
                verify_before_release(result, verify_revenue, frame, question, result["direct_answer"])
            return result
    if route.get("calculation") and profiles:
        profile = dict(profile, units={str(k): v.get("unit") for k, v in profiles.items()})
    check = safe_check_question(question, frame, profile, route)
    if route.get("calculation") and check["status"] != "answer":
        return check  # A loosely mentioned column cannot replace the original clarification.
    plan = check.get("calculation")
    if plan and plan["operation"] == "business":
        add_calculation(check, frame, profiles, domain)
        if check["status"] != "answer":
            check.pop("calculation", None)
        return check
    if plan and plan.get("filters"):
        try:
            frame = filter_rows(frame, plan["filters"])
            if frame.empty:
                raise FilterIssue("filter_empty")
        except FilterIssue as issue:
            kind = "stop" if issue.code in {"period_outside", "filter_empty"} else "ask"
            check.pop("calculation")
            return dict(check, status=kind, codes=[issue.code],
                        items=[dict(code=issue.code, kind=kind, values=issue.values, options=[])])
    if plan and plan["operation"] not in ROW_METRICS and plan["operation"] != "distinct":
        measure = plan["measure"]
        unit = (profile.get("units") or {}).get(measure) or measure_hint(measure)
        if unit == "currency" and conflicting_currencies(
            frame, currency_columns(frame.columns), measure, plan.get("denominator_column"),
        ):
            check.pop("calculation")
            return dict(check, status="stop", codes=["mixed_currency"],
                        items=[dict(code="mixed_currency", kind="stop", values={}, options=[])])
    if table_assembly is not None and route.get("task") == "predict" and not table_assembly.get("snapshot"):
        return dict(check, status="ask", codes=["cutoff_required"],
                    items=[{"code": "cutoff_required", "kind": "ask", "options": []}])
    try:
        # An empty or constant measure is known before the run too: say it instead of asking about wording.
        from .answer_gate import combine, named_columns
        from src.answer_checks import measure_items
        roles = {str(column): str(role) for column, role in (profile.get("roles") or {}).items()}
        if plan and (plan["operation"] in ROW_METRICS or plan["operation"] == "distinct"):
            return check
        columns = [plan["measure"]] if plan else named_columns(frame, question, roles)
        issues = measure_items(frame, columns)
        if plan and (not plan["group"] or plan["operation"] in METRICS):
            # Constant measures still define totals, percentiles and shares.
            issues = [item for item in issues if item["code"] != "measure_constant"]
        return combine(check, issues)
    except Exception:  # noqa: BLE001 - the question check stands on its own
        return check
