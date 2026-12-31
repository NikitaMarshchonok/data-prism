"""Display a descriptive answer in either language from the same stored numbers."""

from copy import deepcopy

from src.calculation_verification import Disagreement, verify_calculation
from src.core.contract import Check, Finding
from src.answer_filters import FilterIssue
from src.column_semantics import currency_columns
from src.direct_answers import calculate
from src.question_metrics import ROW_METRICS, SHARES
from src.semantic_contract import infer_column_unit


_LABELS = {
    "count": ("Matching rows", "Подходящих строк"),
    "distinct": ("Distinct values of", "Уникальных значений"),
    "row_share": ("Share of matching rows", "Доля подходящих строк"),
    "row_distribution": ("Share of all rows", "Доля всех строк"),
    "group_share": ("Share of total", "Доля от суммы"),
    "value_share": ("Share of total", "Доля от суммы"),
    "ratio_of_totals": ("Ratio of totals", "Отношение сумм"),
    "sum": ("Total", "Сумма"),
    "mean": ("Average", "Среднее"),
    "median": ("Median", "Медиана"),
    "min": ("Minimum", "Минимум"),
    "max": ("Maximum", "Максимум"),
}


def verify_before_release(gate, verifier, *args):
    """Fail closed without exposing the result, source values or internal errors."""
    try:
        verifier(*args)
    except Exception as error:
        code = "calculation_mismatch" if isinstance(error, Disagreement) else "verification_unavailable"
        gate.pop("direct_answer", None)
        gate.pop("calculation", None)
        gate.pop("rechecked", None)
        gate.update(status="stop", codes=[code], items=[dict(code=code, kind="stop", values={})])
        return False
    gate["rechecked"] = True
    return True


def add_calculation(gate, frame, profiles, domain):
    """Attach only a validated result. An unresolved request must never fall back to an unrelated finding."""
    if gate["status"] != "answer" or gate.get("direct_answer"):
        return
    plan = gate.get("calculation")
    code = "calculation_unavailable"
    if plan:
        measure = plan["measure"]
        op = plan["operation"]
        unit = "count"
        measured = op not in ROW_METRICS and op != "distinct"
        if op == "business":
            unit = plan["input_unit"]
        elif measured:
            profile = profiles[measure]
            unit = profile.get("unit") or infer_column_unit(frame, measure, profile)
        money = unit == "currency" or any(metric["column"] in {measure, plan.get("denominator_column")}
                                         and metric["kind"] == "money" for metric in domain.get("metrics", []))
        mixed = any(check["id"] == "mixed_currency" and check["status"] == "failed"
                    for check in domain.get("checks", []))
        # The upload gate and business calculator validate the selected rows.
        # A whole-table warning can still apply outside that population.
        if mixed and unit == "currency" and plan.get("filters") and currency_columns(frame.columns):
            mixed = False
        if mixed and money and measured:
            code = "mixed_currency"
        elif unit in {"ratio", "percent"} and plan["operation"] == "sum":
            code = "sum_rate"
        else:
            try:
                direct = calculate(frame, deepcopy(plan))
            except FilterIssue as issue:
                status = "ask" if issue.code == "budget_grain" else "stop"
                gate.update(status=status, codes=[issue.code],
                            items=[dict(code=issue.code, kind=status, values=issue.values)])
                return
            if direct:
                if not verify_before_release(gate, verify_calculation, frame, plan, direct):
                    return
                gate["direct_answer"] = direct if op == "business" else dict(direct, unit="percent" if op in SHARES else unit)
                return
    gate.update(status="stop", codes=[code], items=[{"code": code, "kind": "stop"}])


def _number(value: float, russian: bool, unit: str) -> str:
    if unit == "ratio":
        value *= 100
    text = f"{value:,.2f}".removesuffix(".00")
    if value and abs(value) < 0.01:
        text = f"{value:.6g}"
    if unit in {"ratio", "percent"}:
        text += "%"
    return text.replace(",", " ").replace(".", ",") if russian else text


_FACTORS = {
    "orders": ("Orders", "Заказы"),
    "order_value": ("Average order value", "Средний чек"),
    "visits": ("Traffic", "Трафик"),
    "conversion": ("Conversion (orders per visit)", "Конверсия в заказ"),
    "basket_size": ("Units per order", "Товаров в заказе"),
    "units": ("Units sold", "Продано единиц"),
    "unit_revenue": ("Revenue per unit", "Выручка на единицу"),
}
_FACTOR_NOTES = {
    "absent": ("This segment has rows in only one month.", "По этому сегменту есть строки только за один месяц."),
    "negative_revenue": ("Net revenue is negative in a month. Check refunds first.",
                         "За один из месяцев выручка отрицательная. Проверьте возвраты."),
    "invalid_ids": ("Order IDs are missing or repeated. Supply order counts.",
                    "Есть пропуски или повторы номеров заказов. Укажите число заказов."),
    "visits_below_orders": ("Orders exceed visits. Check the definition of a visit.",
                            "Заказов больше, чем визитов. Проверьте определение визита."),
    "need_counts": ("Add order counts, unique order IDs or units sold to split this change.",
                    "Для расчёта добавьте число заказов, уникальные номера заказов или количество проданных единиц."),
}


def _factor_note(code, russian):
    if code in _FACTOR_NOTES:
        return _FACTOR_NOTES[code][russian]
    issue, key = code.split("_", 1)
    label = _FACTORS[key][russian]
    if issue == "ambiguous":
        return (f"Для «{label}» оставьте один столбец с количеством." if russian else
                f"Keep one count column for “{label}”.")
    return (f"«{label}» требует целых неотрицательных значений и положительного итога за каждый месяц."
            if russian else f"“{label}” needs complete nonnegative whole counts and a positive total in each month.")


def _impact(factor, russian):
    cents = factor["impact_cents"]
    return ("+" if cents > 0 else "") + _number(cents / 100, russian, "currency")


def _factor_view(factor, russian):
    key = factor["key"]
    unit = "ratio" if key == "conversion" else "number"
    cents = factor["impact_cents"]
    return {
        "name": _FACTORS[key][russian], "before": _number(factor["before"], russian, unit),
        "after": _number(factor["after"], russian, unit), "impact": _impact(factor, russian),
        "direction": "loss" if cents < 0 else "gain" if cents > 0 else "flat",
        "components": [_factor_view(item, russian) for item in factor.get("components", [])],
    }


def _change_wording(answer, russian):
    def amount(value):
        return _number(value, russian, "currency")

    before, after = amount(answer["before"]), amount(answer["after"])
    net = answer["change"]
    delta = ("+" if net > 0 else "") + amount(net)
    if answer["relative_change"] is not None:
        delta += f" ({_number(answer['relative_change'], russian, 'ratio')})"
    metric, prior, current = answer["measure"], answer["prior"], answer["current"]
    losses, gains = amount(answer["losses"]), amount(answer["gains"])
    if russian:
        headline = f"«{metric}» за {prior} и {current} — с {before} до {after}. Изменение {delta}."
        detail = f"Сумма потерь по сегментам — {losses}. Сумма прироста — {gains}."
    else:
        movement = "fell" if net < 0 else "rose" if net > 0 else "went"
        headline = f"“{metric}” {movement} from {before} in {prior} to {after} in {current}. Net change {delta}."
        detail = f"Declining segments lost {losses} in total. Growing segments added {gains}."
    if net:
        row = answer["rows"][0 if net < 0 else -1]
        value = amount(abs(row["contribution"]))
        if russian:
            direction = "снижение" if net < 0 else "рост"
            detail += f" Наибольшее {direction} в сегменте «{row['segment']}» — {value}."
        else:
            direction = "decline" if net < 0 else "gain"
            detail += f" “{row['segment']}” had the largest {direction} at {value}."
        if row["loss_share"] is not None:
            share = _number(row["loss_share"], russian, "ratio")
            detail += (f" Это {share} всех потерь." if russian else f" That accounts for {share} of all losses.")
        for factor in row.get("factors", []):
            label = _FACTORS[factor["key"]][russian]
            value = _impact(factor, russian)
            detail += f" {label} — {value}." if russian else f" {label} contributed {value}."
    if answer.get("daily"):
        first, second = map(amount, answer["daily"])
        detail += (f" В среднем за календарный день — {first} и {second} соответственно." if russian else
                   f" Revenue per calendar day went from {first} to {second}.")
    return headline, detail


def change_table(answer, language):
    """Presentation only. All numeric values come from the reviewed monthly breakdown."""
    russian = language == "ru"

    def cells(row, delta):
        share = row.get("loss_share")
        relative = row["relative_change"]
        return {
            "name": row.get("segment"), "before": _number(row["before"], russian, "currency"),
            "after": _number(row["after"], russian, "currency"),
            "absent_before": row.get("absent_before"), "absent_after": row.get("absent_after"),
            "delta": ("+" if delta > 0 else "") + _number(delta, russian, "currency"),
            "direction": "loss" if delta < 0 else "gain" if delta > 0 else "flat",
            "percent": _number(relative, russian, "ratio") if relative is not None else "—",
            "loss_share": _number(share, russian, "ratio") if share is not None else "—",
            "factors": [_factor_view(f, russian) for f in row.get("factors", [])],
            "note": " ".join(_factor_note(code, russian) for code in row.get("factor_issues", [])),
        }

    sources = answer.get("factor_sources", {})
    rows = [cells(row, row["contribution"]) for row in answer["rows"]]
    return {"group": answer["group"], "prior": answer["prior"], "current": answer["current"],
            "time": answer["time"], "total": cells(answer, answer["change"]),
            "rows": rows, "sources": list(sources.values()), "order_ids": sources.get("order_ids"),
            "uses_orders": "orders" in sources or "order_ids" in sources,
            "uses_visits": "visits" in sources, "uses_units": "units" in sources,
            "show_factors": any(row["factors"] for row in rows),
            "notes": list(dict.fromkeys(row["note"] for row in rows if row["note"]))}


def scenario_view(answer, language):
    """Expose aggregate counts and the original assumptions only, never uploaded rows."""
    bases = answer.get("scenario_bases")
    if not bases or not (bases["total"] or bases["segments"]):
        return None
    return {"bases": bases, "plan": answer.get("plan", {}), "month": answer["current"],
            "group": answer["group"], "measure": answer["measure"], "language": language,
            "names": {key: pair[language == "ru"] for key, pair in _FACTORS.items()}}


def _scenario_wording(answer, russian):
    def money(cents):
        return _number(cents / 100, russian, "currency")

    result = answer["scenario"]
    period = answer["current"] or ("все строки" if russian else "all rows")
    amount = money(result["cents"])
    current = money(answer["scenario_bases"]["total"]["cents"])
    delta = ("+" if result["delta"] > 0 else "") + money(result["delta"])
    head = (f"Сценарий по данным за {period} — выручка с {current} до {amount}. Изменение {delta}."
            if russian else f"Revenue for {period} would move from {current} to {amount}. Change {delta}.")
    notes = []
    for key, (mode, raw) in answer["plan"].items():
        item = result["impacts"][key]
        label = _FACTORS[key][russian]
        unit = "percent" if key == "conversion" else "number"
        value = _number(item["value"], russian, unit)
        if mode == "goal":
            target = _number(float(raw), russian, "currency")
            head = (f"Для выручки {target} нужен средний чек не ниже {value}." if russian else
                    f"To reach {target} in revenue the minimum average order value is {value}.")
            notes.append(f"При числе заказов за {period} выручка составит {amount} ({delta})." if russian else
                         f"At the order count for {period} revenue would be {amount} ({delta}).")
        else:
            change = ("+" if item["delta"] > 0 else "") + money(item["delta"])
            assumption = f" ({_number(float(raw), russian, 'percent')})" if mode == "by" else ""
            notes.append(f"{label} {value}{assumption} — отдельно {change}." if russian else
                         f"{label} {value}{assumption} alone would change revenue by {change}.")
    return head, " ".join(notes)


def _conditions(filters, ru):
    parts = []
    for condition in filters:
        column, op = condition["column"], condition["op"]
        if op == "dates":
            start, end = condition["start"], condition["end"]
            interval = start if start == end else (f"с {start} по {end}" if ru else f"{start} through {end}")
            parts.append(f"{column} {interval}")
        elif op in {"in", "!="}:
            values = (" или " if ru else " or ").join(f"“{v}”" for v in condition["values"])
            parts.append(f"{column} {'=' if op == 'in' else '≠'} {values}")
        else:
            unit = condition.get("time_unit", "")
            if ru:
                unit = {"minutes": "мин", "seconds": "с", "hours": "ч"}.get(unit, "")
            parts.append(f"{column} {op} {condition['label']} {unit}".rstrip())
    return " · ".join(parts)


def filter_note(answer, language):
    """Display the resolved predicates and population beside the first number."""
    if not answer or not answer.get("filters"):
        return ""
    ru = language == "ru"
    conditions = _conditions(answer["filters"], ru)
    matched, total = answer["matched"], answer["total"]
    if ru:
        return (f"{conditions}. Под условия подходят {matched} из {total} строк. "
                "Фильтры относятся только к этому ответу.")
    return (f"{conditions}. {matched} of {total} rows matched. "
            "These filters apply only to this answer.")


def _entity_wording(answer, ru, key, left, right, note):
    op, threshold = answer["compare"], answer["threshold"]
    right = right or answer.get("cutoff", "")
    if answer.get("skipped"):
        note += (f" Пропущено строк без оценки — {answer['skipped']}." if ru else
                 f" Excluded {answer['skipped']} rows without scores.")
    if answer["group"]:
        note += " Расчёт выполнен отдельно для каждой группы." if ru else " Evaluated each group separately."
    note += "\n"
    if answer["reduction"] == "events":
        event = answer["event"]
        comparison = {">=": "at least", "<=": "at most", "=": "exactly", ">": "more than", "<": "fewer than"}
        plural = "deliveries" if event == "delivery" else event + "s"
        test = (f"число событий {op} {threshold}" if ru else
                f"{comparison[op]} {threshold} {event if threshold == '1' else plural}")
        if answer.get("event_id"):
            field = answer["event_id"]
            note += (f" Для каждого {key} проверена уникальность «{field}»." if ru else
                     f" Checked that “{field}” is unique within each {key}.")
        else:
            note += (" Каждая строка считается одним событием." if ru else
                     f" Assumed one {event} per row.")
        note += (f" Для каждого {key} подсчитаны подходящие события, включая нулевые результаты." if ru else
                 f" Counted matches for each {key} in scope, including IDs with zero matches.")
        if metric := answer.get("event_metric"):
            mean = metric["aggregation"] == "mean"
            name = ("среднее" if mean else "сумма") if ru else ("average" if mean else "total")
            unit = "$" if answer.get("usd") else ""
            quantity = f"{name} {left} {metric['compare']} {unit}{metric['threshold']}"
            if event == "record" and threshold == "1":
                test = quantity
            else:
                test += (" и " if ru else " and ") + quantity
            note += (f" Для каждого {key} по подходящим строкам вычисляем {name} для {left}." if ru else
                     f" Calculated the {name} of {left} separately for each {key} using only matching rows.")
            if event != "record":
                note += (" Без подходящих событий объект не проходит проверку." if ru else
                         " IDs with no matching events cannot pass the value check.")
            if mean:
                note += (" Среднее сравнивалось без округления." if ru else " Compared the unrounded average.")
    elif answer["reduction"] == "rate":
        test = f"Σ{left} / Σ{right} {op} {threshold}%"
        note += (f" Для каждого {key} сумма {left} разделена на сумму {right}. Порог применён к каждой доле."
                 if ru else f" Divided total {left} by total {right} for each {key}, then tested each rate.")
    elif answer["reduction"] == "difference":
        test = f"Σ{left} − Σ{right} {op} {threshold}"
        if answer.get("budget_basis") == "entity":
            note += (f" Для каждого {key} сумма {left} сравнена с единственным значением {right}."
                     if ru else f" Compared total {left} with one {right} per {key}.")
        else:
            note += (f" По каждому {key} сложены все значения {left} и {right}, затем проверена разность сумм."
                     if ru else f" Summed {left} and {right} for each {key} before testing the difference.")
        if answer.get("implied_budget") and answer.get("budget_basis") != "entity":
            note += (" Каждая строка добавляет свою часть бюджета." if ru else
                     " Each row contributes its own budget amount.")
    else:
        unit = "$" if answer.get("usd") else ""
        condition = f"{left} {op} {unit}{right}"
        test = (f"не менее {threshold} строк с {condition}" if ru else
                f"at least {threshold} rows with {condition}")
        note += (f" Для каждой строки проверено условие {condition}. Затем совпадения подсчитаны по {key}."
                 if ru else f" Tested {condition} on each row, then counted matches per {key}.")

    note += "\n"
    for row in answer["rows"]:
        if row["label"]:
            note += f" “{row['label']}”"
        n, eligible = row["qualified"], row["entities"]
        note += (f" Условие выполнено для {n} из {eligible}." if ru else
                 f" {n} of {eligible} distinct {key} values qualified.")
        if "matching_rows" in row:
            hits = int(row["matching_rows"])
            note += f" Подходящих строк — {hits}." if ru else f" {hits} rows matched."
            if "frequency_qualified" in row and (answer["event"] != "record" or threshold != "1"):
                n = int(row["frequency_qualified"])
                note += (f" Условие по числу событий выполнили {n}." if ru else
                         f" {n} met the frequency condition before the value check.")
        else:
            a, b = (_number(row[k], ru, answer["input_unit"]) for k in ("left_total", "right_total"))
            note += (f" Сумма {left} — {a}. Сумма {right} — {b}." if ru else
                     f" Totals across all entities were {a} for {left} and {b} for {right}.")
            if "qualified_difference" in row:
                delta = _number(row["qualified_difference"], ru, answer["input_unit"])
                note += (f" Разность для прошедших отбор — {delta}." if ru else
                         f" The combined difference for qualifying entities was {delta}.")
    if answer["output"] == "excess":
        return ("Общий перерасход" if ru else "Total overrun"), f"({left} − {right})", note
    if answer.get("implied_budget") and answer["key"].lower().replace("_", "") == "projectid":
        if answer["output"] == "share":
            return ("Доля проектов" if ru else "Share of projects"), ("с перерасходом" if ru else "over budget"), note
        return ("Проектов" if ru else "Number of projects"), ("с перерасходом" if ru else "over budget"), note
    if answer.get("exams") and not ru:
        label = "Share of students" if answer["output"] == "share" else "Students"
        return label, f"who passed at least {threshold} " + ("exam" if threshold == "1" else "exams"), note
    if answer["output"] == "share":
        label = "Доля" if ru else "Share of"
    else:
        label = "Количество" if ru else "Count of"
    if answer["reduction"] == "events" and not ru:
        return label, f"{key} with {test}", note
    return label, f"{key} ({test})", note


def _audience_wording(answer, ru, key):
    """Name the population and the outcome separately in the visible result."""
    outcome, base = answer["outcome"], answer["base"]
    audience = ("покупателей" if ru else "buyers") if base == "buyers" else (
        "всех объектов в данных" if ru else "all observed IDs")
    period = answer.get("period")
    if outcome == "conversion":
        first = answer["entry_period"]
        audience = f"{answer['entry_event']} ({first})"
        condition = f"{answer['target_event']} ({period})"
        if minimum := answer.get("minimum"):
            event = answer["target_event"]
            condition = (f"минимум {minimum} событий «{event}» ({period})" if ru else
                         f"at least {minimum} “{event}” event{'s' if minimum != 1 else ''} ({period})")
    elif outcome in {"repeat", "frequency"}:
        if outcome == "frequency":
            minimum = answer["minimum"]
            condition = (f"минимум {minimum} событий «{answer['target_event']}»" if ru else
                         f"at least {minimum} “{answer['target_event']}” event" + ("s" if minimum != 1 else ""))
        else:
            condition = "минимум две покупки" if ru else "at least two purchases"
        if period:
            audience += f" ({period})"
    elif outcome == "return":
        condition = ("возврат после покупки" if ru else "return after purchase")
        if answer.get("item"):
            condition += (" того же товара" if ru else " of the same item") + f" ({answer['item']})"
    else:
        test = answer["event_metric"]
        audience = ("активных покупателей" if ru else "active buyers") if base == "buyers" else (
            "активных клиентов" if ru else "active customers")
        amount = ("$" if answer.get("usd") else "") + test["threshold"]
        condition = ("сумма покупок" if ru else "purchase total") + f" {test['compare']} {amount}"
        condition += f" ({answer['start']} – {answer['end']})"
    label = ("Доля" if ru else "Share of") if answer["output"] == "share" else ("Количество" if ru else "Count of")
    note = (f"Каждый {key} учтён один раз по событиям из {answer['event_field']}. " if ru else
            f"Each eligible {key} counts once. Used observed events in {answer['event_field']}. ")
    if answer.get("date"):
        span = f"{answer['date']} ({answer['observed_from']} – {answer['observed_to']})"
        note += (f"Даты в таблице — {span}. Полнота журнала не подтверждена. " if ru else
                 f"Observed dates in {span}. The log may have gaps. ")
    if outcome == "spend":
        note += (f"Статус по {answer['status']}. Три месяца до последней даты в таблице включительно. " if ru else
                 f"Used {answer['status']} and the three months ending on the latest observed date. ")
    if outcome == "return":
        note += ("Совпадающие отметки времени не доказывают порядок. " if ru else
                 "Only strictly later returns count. Tied timestamps do not establish order. ")
    if answer.get("group"):
        note += ("Группа определяется при отборе аудитории. " if ru else "Groups use the entry segment. ")
    if not answer.get("event_id"):
        note += ("Каждая строка считается отдельным событием. " if ru else "Assumed one event per row. ")
    for row in answer["rows"]:
        if row["label"]:
            note += f" {row['label']} — "
        n, d = row["qualified"], row["entities"]
        note += f"Условие выполнили {n} из {d}. " if ru else f"{n} of {d} qualified. "
    return label, f"{audience} ({key}) — {condition}", note.strip()


def _business_wording(answer, ru):
    """Explain the order of operations from the same aggregates as the answer."""
    kind = answer["kind"]
    def quote(field):
        return f"«{answer[field]}»" if ru else f"“{answer[field]}”"

    metric = quote("measure")
    key = quote("key") if answer.get("key") else ""
    other = quote("other") if answer.get("other") else ""
    used, matched = answer["used"], answer["matched"]
    note = f"Учтено строк {used} из {matched}." if ru else f"Used {used} of {matched} rows in scope."
    if kind == "entity_audience":
        return _audience_wording(answer, ru, key)
    if kind == "entity_analysis":
        return _entity_wording(answer, ru, key, metric, other, note)
    if kind in {"entity_mean", "entity_count"}:
        note += (f" Сначала сложены значения {metric} по каждому {key}." if ru else
                 f" Summed {metric} separately for each {key}.")
        for row in answer["rows"]:
            n = row["entities"]
            amount = _number(row["amount"], ru, answer["input_unit"])
            if row["label"]:
                note += f" “{row['label']}”"
            if kind == "entity_mean":
                note += f" {amount} ÷ {n}."
            else:
                note += (f" Проверено уникальных {key} — {n}." if ru else f" Tested {n} distinct {key} values.")
        if answer.get("signed"):
            note += " Возвраты учтены со знаком минус." if ru else " Negative entries reduce the total."
        if kind == "entity_mean":
            return ("Средняя сумма по" if ru else "Average total per"), key, note
        test = f"{answer['compare']} {answer['threshold']}"
        note += (f" Условие {test} применено к суммам." if ru else f" Applied {test} to each total.")
        return ("Количество" if ru else "Count of"), f"{key} {'с суммой' if ru else 'with total'} {metric} {test}", note
    if kind == "dedup_sum":
        removed = answer["duplicates"]
        note += (f" Исключено повторов по {key} до суммирования — {removed}." if ru else
                 f" Removed {removed} duplicate rows by {key} before summing.")
        return _LABELS["sum"][ru], metric, note
    if kind == "percentile":
        return f"P{answer['percentile']}", metric, note
    if kind in {"comparison_count", "comparison_share"}:
        label = _LABELS["count" if kind == "comparison_count" else "row_share"][ru]
        if "portion" in answer:
            other = f"{answer['portion']} × {other}"
            note += (" Сравнение выполнено для каждой строки." if ru else " Compared counts within each row.")
        return label, f"({metric} {answer['compare']} {other})", note
    if kind in {"rate", "unit_cost"}:
        label = ("Доля от итога" if ru else "Overall rate") if kind == "rate" else (
            "Затраты на единицу" if ru else "Cost per unit")
        if answer.get("assume_paid"):
            note += (" Все места считаются оплаченными." if ru else " Assumes all seats are paid.")
        note += (" Деление выполнено после суммирования." if ru else " Divided the totals after summing both columns.")
        return label, f"({metric} / {other})", note
    if answer.get("compare"):
        note += f" {metric} {answer['compare']} {other}."
    if answer.get("skipped"):
        n = answer["skipped"]
        note += f" Пропущено неполных строк — {n}." if ru else f" Skipped {n} incomplete rows."
    note += (" Сначала вычислено значение для каждой строки." if ru else " Calculated each row before aggregation.")
    return _LABELS[answer["aggregate"]][ru], f"({metric} {'+' if kind == 'add' else '−'} {other})", note


def wording(answer: dict, language: str = "en") -> tuple[str, str]:
    russian = language == "ru"
    if answer["operation"] == "revenue_scenario":
        return _scenario_wording(answer, russian)
    if answer["operation"] == "revenue_change":
        return _change_wording(answer, russian)
    start, end = ("«", "»") if russian else ("“", "”")
    metric = f"{start}{answer['measure']}{end}"
    op = answer["operation"]
    if op == "business":
        label, metric, explanation = _business_wording(answer, russian)
    elif answer.get("calendar_days"):
        label = "Уникальных дней в" if russian else "Distinct days in"
    elif op == "percentile":
        label = f"P{answer['percentile']:g}"
    else:
        label = _LABELS[op][int(russian)]
    if op in ROW_METRICS:
        metric = ""
    if op == "ratio_of_totals":
        metric += f" / {start}{answer['denominator_column']}{end}"
    if answer.get("predicate"):
        metric += " (" + _conditions(answer["predicate"], russian) + ")"
    title = f"{label} {metric.strip()}".strip()
    rows = answer["rows"]
    numbers = [_number(row["value"], russian, answer["unit"]) for row in rows]
    used, total = answer["used"], answer.get("matched", answer["total"])
    coverage = f"Учтено строк {used} из {total}." if russian else f"Based on {used} of {total} rows."
    if op == "business":
        coverage = explanation
    elif op == "count":
        coverage = (f"Подходят {used} из {total} строк." if russian else
                    f"{used} of {total} rows met all conditions.")
    elif used < total:
        coverage += (" Строки без подходящего значения пропущены." if russian else
                     " Rows without a usable value were excluded.")
    if op in ROW_METRICS:
        coverage += (" Каждая строка считается одним наблюдением." if russian else
                     " Each row counts as one observation.")
    if concept := answer.get("financial_concept"):
        field = answer["measure"]
        if answer.get("confirmed_finance"):
            coverage += f" You confirmed “{field}” as {concept}."
        elif concept != "revenue":
            coverage += f" Used “{field}” for {concept}."
    if observation := answer.get("observation"):
        if observation == "delivery":
            coverage += (" Все указанные единицы считаются доставленными." if russian else
                         " Assumes all reported units were delivered.")
        else:
            coverage += (" Одна строка принята за одно наблюдение." if russian else
                         f" Assumes one {observation} per row.")
    if op == "percentile":
        coverage += (" Между соседними значениями применена линейная интерполяция." if russian else
                     " Uses linear interpolation between adjacent sorted values.")
    if op in SHARES or (op == "business" and "numerator" in rows[0]):
        fractions = []
        for row in rows:
            prefix = f"{start}{row['label']}{end} " if answer["group"] else ""
            fractions.append(prefix + " / ".join(_number(row[k], russian, "number")
                                                  for k in ("numerator", "denominator")))
        prefix = (" Расчёт — " if russian else " Calculation — ") if op == "business" else (
            " Часть и итог — " if russian else " Part and total — ")
        coverage += prefix + ", ".join(fractions) + "."
    if not answer["group"]:
        return f"{title} — {numbers[0]}.", coverage

    group = f"{start}{answer['group']}{end}"
    order = ("по возрастанию", "lowest first") if answer["ascending"] else ("по убыванию", "highest first")
    if answer["limit"] == 1:
        names = ", ".join(f"{start}{row['label']}{end}" for row in rows)
        extreme = ("минимум", "lowest") if answer["ascending"] else ("максимум", "highest")
        if russian:
            headline = f"{label} {metric} по {group}, {extreme[0]} у {names} — {numbers[0]}."
        else:
            headline = f"{names} had the {extreme[1]} {label.lower()} {metric} at {numbers[0]}."
    else:
        listing = [f"{start}{row['label']}{end} ({number})" for row, number in zip(rows, numbers)]
        heading = (f"{title} по {group}, {order[0]}" if russian else
                   f"{title} by {group}, {order[1]}")
        headline = f"{heading} — {', '.join(listing)}."
    details = ", ".join(f"{start}{row['label']}{end} ({row['count']})" for row in rows)
    group_count = answer["group_count"]
    coverage += (f" Всего групп {group_count}. Число строк по группам — {details}." if russian else
                 f" Compared {group_count} groups. Row counts by {group} — {details}.")
    if answer["selected_count"] > len(rows):
        coverage += (" Показаны первые 10 групп." if russian else " Only the first 10 groups are shown.")
    return headline, coverage


def direct_finding(answer: dict) -> Finding:
    headline, details = wording(answer)
    if answer["operation"] == "revenue_scenario":
        return Finding(
            engine="insights", task="describe", kind="direct_answer", verdict="observed", evidence="exact",
            status="answered", subject=(answer["measure"], *answer["factor_sources"].values()),
            headline=headline, source="question_check.direct_answer.scenario",
            checks=(Check("Scenario assumptions", "passed", details),
                    Check("Rows in scope", "passed", str(answer["used"]))),
            limitations=("Conditional calculation only. Other independent factors stay fixed.",),
        )
    if answer["operation"] == "revenue_change":
        return Finding(
            engine="drivers", task="change_drivers", kind="direct_answer", verdict="observed", evidence="exact",
            status="answered", subject=(answer["measure"], answer["group"], answer["time"]),
            headline=headline, source="question_check.direct_answer",
            checks=(Check("Segment contributions", "passed", details),
                    Check("Rows in the two months", "passed", str(answer["used"]))),
            limitations=("Segment changes locate the difference. They do not establish its cause.",),
        )
    columns = (answer["measure"], answer["group"]) if answer["group"] else (answer["measure"],)
    if answer["operation"] == "business":
        columns = tuple(answer[k] for k in ("measure", "other", "key", "group", "grain") if answer.get(k))
    omitted = answer["used"] < answer.get("matched", answer["total"])
    status = "warning" if omitted and answer["operation"] != "count" else "passed"
    if answer["operation"] == "business":
        status = "warning" if answer.get("skipped") else "passed"
    checks = [Check("Rows used", status, details)]
    if answer.get("filters"):
        checks.insert(0, Check("Filters", "passed", filter_note(answer, "en")))
    return Finding(
        engine="insights", task="describe", kind="direct_answer", verdict="observed", evidence="exact",
        status="answered", subject=columns, headline=headline, source="question_check.direct_answer",
        checks=tuple(checks),
    )
