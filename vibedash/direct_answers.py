"""Display a descriptive answer in either language from the same stored numbers."""

from src.core.contract import Check, Finding
from src.direct_answers import calculate
from src.semantic_contract import infer_column_unit


_LABELS = {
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
        profile = profiles[measure]
        unit = profile.get("unit") or infer_column_unit(frame, measure, profile)
        money = unit == "currency" or any(metric["column"] == measure and metric["kind"] == "money"
                                         for metric in domain.get("metrics", []))
        mixed = any(check["id"] == "mixed_currency" and check["status"] == "failed"
                    for check in domain.get("checks", []))
        if mixed and money:
            code = "mixed_currency"
        elif unit in {"ratio", "percent"} and plan["operation"] == "sum":
            code = "sum_rate"
        elif direct := calculate(frame, plan):
            gate["direct_answer"] = dict(direct, unit=unit)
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


def wording(answer: dict, language: str = "en") -> tuple[str, str]:
    russian = language == "ru"
    start, end = ("«", "»") if russian else ("“", "”")
    metric = f"{start}{answer['measure']}{end}"
    label = _LABELS[answer["operation"]][int(russian)]
    rows = answer["rows"]
    numbers = [_number(row["value"], russian, answer["unit"]) for row in rows]
    used, total = answer["used"], answer["total"]
    coverage = f"Учтено строк {used} из {total}." if russian else f"Based on {used} of {total} rows."
    if used < total:
        coverage += (" Строки без группы или числового значения пропущены." if russian else
                     " Rows without a group or a numeric value were excluded.")
    if not answer["group"]:
        return f"{label} {metric} — {numbers[0]}.", coverage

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
        heading = (f"{label} {metric} по {group}, {order[0]}" if russian else
                   f"{label} {metric} by {group}, {order[1]}")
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
    columns = (answer["measure"], answer["group"]) if answer["group"] else (answer["measure"],)
    return Finding(
        engine="insights", task="describe", kind="direct_answer", verdict="observed", evidence="exact",
        status="answered", subject=columns, headline=headline, source="question_check.direct_answer",
        checks=(Check("Rows used", "warning" if answer["used"] < answer["total"] else "passed", details),),
    )
