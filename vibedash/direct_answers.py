"""Display a descriptive answer in either language from the same stored numbers."""

from src.core.contract import Check, Finding
from src.answer_filters import FilterIssue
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


def add_calculation(gate, frame, profiles, domain):
    """Attach only a validated result. An unresolved request must never fall back to an unrelated finding."""
    if gate["status"] != "answer":
        return
    plan = gate.get("calculation")
    code = "calculation_unavailable"
    if plan:
        measure = plan["measure"]
        op = plan["operation"]
        unit = "count"
        measured = op not in ROW_METRICS and op != "distinct"
        if measured:
            profile = profiles[measure]
            unit = profile.get("unit") or infer_column_unit(frame, measure, profile)
        money = unit == "currency" or any(metric["column"] in {measure, plan.get("denominator_column")}
                                         and metric["kind"] == "money" for metric in domain.get("metrics", []))
        mixed = any(check["id"] == "mixed_currency" and check["status"] == "failed"
                    for check in domain.get("checks", []))
        if mixed and money and measured:
            code = "mixed_currency"
        elif unit in {"ratio", "percent"} and plan["operation"] == "sum":
            code = "sum_rate"
        else:
            try:
                direct = calculate(frame, plan)
            except FilterIssue as issue:
                gate.update(status="stop", codes=[issue.code],
                            items=[dict(code=issue.code, kind="stop", values=issue.values)])
                return
            if direct:
                gate["direct_answer"] = dict(direct, unit="percent" if op in SHARES else unit)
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


def wording(answer: dict, language: str = "en") -> tuple[str, str]:
    russian = language == "ru"
    if answer["operation"] == "revenue_scenario":
        return _scenario_wording(answer, russian)
    if answer["operation"] == "revenue_change":
        return _change_wording(answer, russian)
    start, end = ("«", "»") if russian else ("“", "”")
    metric = f"{start}{answer['measure']}{end}"
    op = answer["operation"]
    if answer.get("calendar_days"):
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
    if op == "count":
        coverage = (f"Подходят {used} из {total} строк." if russian else
                    f"{used} of {total} rows met all conditions.")
    elif used < total:
        coverage += (" Строки без подходящего значения пропущены." if russian else
                     " Rows without a usable value were excluded.")
    if op in ROW_METRICS:
        coverage += (" Каждая строка считается одним наблюдением." if russian else
                     " Each row counts as one observation.")
    if op == "percentile":
        coverage += (" Между соседними значениями применена линейная интерполяция." if russian else
                     " Uses linear interpolation between adjacent sorted values.")
    if op in SHARES:
        fractions = []
        for row in rows:
            prefix = f"{start}{row['label']}{end} " if answer["group"] else ""
            fractions.append(prefix + " / ".join(_number(row[k], russian, "number")
                                                  for k in ("numerator", "denominator")))
        coverage += (" Часть и итог — " if russian else " Part and total — ") + ", ".join(fractions) + "."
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
    omitted = answer["used"] < answer.get("matched", answer["total"])
    status = "warning" if omitted and answer["operation"] != "count" else "passed"
    checks = [Check("Rows used", status, details)]
    if answer.get("filters"):
        checks.insert(0, Check("Filters", "passed", filter_note(answer, "en")))
    return Finding(
        engine="insights", task="describe", kind="direct_answer", verdict="observed", evidence="exact",
        status="answered", subject=columns, headline=headline, source="question_check.direct_answer",
        checks=tuple(checks),
    )
