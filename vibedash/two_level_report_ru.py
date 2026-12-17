"""The plain level of the report in Russian (:mod:`vibedash.two_level_report` in English).

The Russian texts are written from the same finding fields as the English ones (verdict,
evidence level, effect, subject) and pass the same kinds of checks, with Russian word lists:
no statistical jargon, every number traceable to the finding, no words of cause without a design
that supports a cause, no words of certainty, and the direction of the headline matches the verdict.

Engine sentences are English, so the Russian level never quotes them; a finding whose Russian text
fails a check shows the engine sentence, marked as technical, as in English.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

from src.core.contract import Effect, Finding

CERTAINTY = {
    "strong": ("Надёжно", "Данные собраны так, что могут ответить на этот вопрос, и результат выдерживает проверки."),
    "moderate": ("Вероятно", "Результат выдерживает проверку на случайность, но данные собирались не для этого вопроса."),
    "weak": ("Ранний сигнал", "Это ещё может быть случайностью; считайте это зацепкой для проверки."),
    "exact": ("Подсчитано", "Посчитано прямо по вашим данным, без оценок."),
    "none": ("Ничего не найдено", "Здесь ничего не выделяется на фоне обычных колебаний."),
}
NOT_ANSWERED = ("Нет ответа", "Здесь не на что опереться.")

# Title of each task, and its three plural forms (1, 2-4, 5+) for "we also checked ...".
TASK_WORDS = {
    "data_readiness": ("Проверка качества данных", ("проверку данных", "проверки данных", "проверок данных")),
    "describe": ("Обзор данных", ("факт", "факта", "фактов")),
    "associations": ("Связи между столбцами", ("связь между столбцами", "связи между столбцами",
                                                "связей между столбцами")),
    "trends": ("Тренды во времени", ("закономерность во времени", "закономерности во времени",
                                     "закономерностей во времени")),
    "change_drivers": ("Последнее изменение", ("недавнее изменение", "недавних изменения", "недавних изменений")),
    "group_gaps": ("Разрывы между сегментами", ("разрыв между сегментами", "разрыва между сегментами",
                                                "разрывов между сегментами")),
    "change_effect": ("Эффект изменения", ("эффект изменения", "эффекта изменения", "эффектов изменения")),
    "experiment": ("A/B-тест", ("метрику A/B-теста", "метрики A/B-теста", "метрик A/B-теста")),
    "anomalies": ("Необычные строки", ("поиск необычных строк", "поиска необычных строк", "поисков необычных строк")),
    "forecast_series": ("Прогноз", ("прогноз", "прогноза", "прогнозов")),
    "forecast_panel": ("Прогноз для каждого ряда", ("прогноз", "прогноза", "прогнозов")),
    "predict": ("Предсказание", ("предсказание", "предсказания", "предсказаний")),
}
_OTHER_ITEMS = ("проверку", "проверки", "проверок")

_UNANSWERED = {
    "not_applicable": ("невозможно с этими данными", "В ваших данных нет того, что для этого нужно."),
    "insufficient_data": ("пока мало данных", "Слишком мало строк или периодов, чтобы что-то сказать."),
    "withheld": ("намеренно не проверялось",
                 "Строки недостаточно независимы для честной проверки, поэтому любой результат мог бы ввести в "
                 "заблуждение."),
    "blocked": ("ждёт исправления или выбора", "Прежде чем это запустить, нужно что-то исправить или выбрать."),
    "error": ("не удалось выполнить", "Эта часть анализа не выполнилась; остальной отчёт не затронут."),
}

ACTIONS = {
    "association": "Считайте это зацепкой: проверьте запланированным изменением, прежде чем действовать.",
    "detected": "Попросите человека, который знает данные, посмотреть на эти случаи.",
    "increase": "Выясните, что изменилось в этот период.",
    "decrease": "Выясните, что изменилось в этот период.",
    "better": "Используйте это и продолжайте сравнивать с фактическими результатами.",
    "worse": "Оставьте то, что есть.",
    "mixed": "Взвесьте выигрыш и потерю, прежде чем решать.",
    "keep_collecting": "Соберите больше данных, прежде чем решать.",
    "invalid_design": "Исправьте способ сбора данных, прежде чем читать любой результат.",
    "no_reliable_difference": "По этому пункту действий не требуется.",
}

GOOD = "Это хорошо для бизнеса."
BAD = "Это требует внимания."

# ----------------------------------------------------------------- checks

JARGON = [re.compile(pattern, re.IGNORECASE) for pattern in (
    r"p-значени\w*", r"\bp\s*[-=<>]", r"\br\s*=", r"доверительн\w*", r"\bинтервал\w*", r"\bДИ\b", r"значим\w*",
    r"гипотез\w*", r"регресси\w*", r"корреляц\w*", r"коэффициент\w*", r"дисперси\w*", r"квантил\w*",
    r"бутстр[эе]п\w*", r"калибр\w*", r"стандартн\w* ошибк\w*", r"стратиф\w*", r"z-оценк\w*", r"базов\w* лини\w*",
    r"отложенн\w* выборк\w*", r"\bвыборк\w*", r"\bпризнак\w*", r"\bфолд\w*", r"статистическ\w*", r"перестановочн\w*",
    r"логистическ\w*", r"градиентн\w*", r"величин\w* эффект\w*", r"размер\w* эффект\w*", r"нулев\w* гипотез\w*",
    r"\bmae\b", r"\brmse\b", r"\bmase\b", r"\bauc\b", r"\bfdr\b", r"\bsrm\b", r"\bci\b",
)]
CAUSAL = re.compile(r"\b(вызвал\w*|вызыва\w*|вызван\w*|из-за|привел\w*|привёл|привод\w*|благодаря|по причине"
                    r"|является причиной|повлиял\w*|влия\w*|в результате)", re.IGNORECASE)
OVERCLAIM = re.compile(r"\b(доказ\w*|точно|определённо|определенно|наверняка|гарантир\w*|несомненно|бесспорно)\b",
                       re.IGNORECASE)
NEGATION = re.compile(r"\b(не|нет|никогда|без|ни|нельзя)\b", re.IGNORECASE)
UP = re.compile(r"\b(вырос\w*|растёт|растет|растут|рост\w*|выше|больше|увеличил\w*|повысил\w*|поднял\w*)\b",
                re.IGNORECASE)
DOWN = re.compile(r"\b(снизил\w*|снижа\w*|сниж\w*|упал\w*|пада\w*|ниже|меньше|уменьшил\w*|опустил\w*)\b",
                  re.IGNORECASE)
BETTER = re.compile(r"\b(лучше|точнее|выигрыва\w*|обгоня\w*)\b", re.IGNORECASE)
WORSE = re.compile(r"\b(хуже|проигрыва\w*|менее точн\w*)\b", re.IGNORECASE)
NO_EFFECT = re.compile(r"(нет надёжн\w*|нет явн\w*|нет устойчив\w*|нет необычн\w*|в обычных пределах"
                       r"|в пределах обычн\w*|ни одна модель|не лучше|не надёжнее|слишком рано)", re.IGNORECASE)
NAME = re.compile(r"«[^»]*»|“[^”]*”")


def normalize_numbers(text: str) -> str:
    """Russian number spelling (1 234,5) as the English one (1,234.5), for the number check."""
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    return re.sub(r"(?<=\d)[   ](?=\d{3}(?!\d))", ",", text)


# --------------------------------------------------------------- wording

MAX_NAME_LENGTH = 60


def quote(value) -> str:
    text = " ".join(str(value).split())
    if len(text) > MAX_NAME_LENGTH:
        text = text[: MAX_NAME_LENGTH - 1].rstrip() + "…"
    return f"«{text}»"


def names(columns: Sequence[str]) -> str:
    quoted = [quote(column) for column in columns]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " и " + quoted[-1]


def form(count: int, forms: Sequence[str]) -> str:
    """The Russian plural form of ``forms`` (1, 2-4, 5+) for ``count``."""
    count = abs(int(count))
    if count % 10 == 1 and count % 100 != 11:
        return forms[0]
    if 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14:
        return forms[1]
    return forms[2]


def _subject(finding: Finding, index: int = 0, fallback: str = "этот показатель") -> str:
    return quote(finding.subject[index]) if len(finding.subject) > index else fallback


def percent(value: Optional[float], signed: bool = False) -> str:
    number = abs(value or 0.0) * 100
    text = f"{number:.0f}%" if number >= 10 else f"{number:.1f}%".replace(".", ",")
    if signed and value:
        text = ("+" if value > 0 else "-") + text
    return text


def amount(value: Optional[float], signed: bool = False) -> str:
    number = abs(value or 0.0)
    if number >= 100:
        text = f"{number:,.0f}".replace(",", " ")
    else:
        text = (f"{number:.1f}" if number >= 10 else f"{number:.2f}").replace(".", ",")
    if signed and value:
        text = ("+" if value > 0 else "-") + text
    return text


def _range(effect: Optional[Effect], spell: Callable[..., str]) -> Optional[str]:
    if effect is None or effect.low is None:
        return None
    return f"от {spell(effect.low, signed=True)} до {spell(effect.high, signed=True)}"


_SIZE = {"negligible": "очень маленькая", "small": "небольшая", "medium": "средняя", "large": "большая"}
_LINK = {"negligible": "очень слабая", "small": "слабая", "medium": "умеренная", "large": "сильная"}
_PER = {"day": "в день", "week": "в неделю", "month": "в месяц", "quarter": "в квартал", "year": "в год"}


def _readiness(finding: Finding) -> Tuple[str, str]:
    if finding.engine == "privacy":
        found = any(not check.name.startswith("rows that can point") for check in finding.checks)
        if found:
            return "В таблице найдены персональные данные.", ""
        return "Некоторые строки могут указать на одного человека через сочетание столбцов.", ""
    if finding.engine == "domain_checks":
        if finding.verdict == "passed":
            return "Проверки отрасли пройдены.", ""
        return ("Проверка отрасли требует внимания.",
                "Какая именно и что с ней делать, написано в разделе для экспертов.")
    if finding.verdict == "passed":
        return ("Данные прошли проверки качества.",
                "Ничто в размере, столбцах, пропусках или повторах не мешает анализу.")
    warnings = sum(check.status == "warning" for check in finding.checks)
    if finding.verdict == "passed_with_warnings" and warnings:
        return (f"Данные можно использовать, но стоит проверить {warnings} "
                f"{form(warnings, ('пункт', 'пункта', 'пунктов'))}.",
                "Ни один из них не останавливает анализ, но каждый может исказить результат, если его не учесть. "
                "Пункты перечислены в разделе для экспертов.")
    return "Данные можно использовать, но есть пункты для проверки.", "Ни один из них не останавливает анализ."


def _describe(finding: Finding) -> Tuple[str, str]:
    if finding.kind == "distribution":
        where = f" в {_subject(finding)}" if finding.subject else ""
        return (f"Некоторые значения{where} сильно отстоят от остальных.",
                "Это могут быть реальные крайние значения или ошибки ввода; сверьте несколько с источником.")
    if finding.kind == "relationship":
        return ("Два столбца меняются вместе.", "Это показывает, что они меняются вместе, а не что один меняет другой.")
    return "Факт о ваших данных, который стоит знать.", "Числа приведены в разделе для экспертов."


_CHANCE = "Различия между группами в пределах того, что даёт случайность."
_GROUPS = "Это разница между группами, а не знак того, что дело в самой группе."


def _associations(finding: Finding) -> Tuple[str, str]:
    first, second = _subject(finding, 0), _subject(finding, 1, "другому столбцу")
    effect = finding.effect
    size = effect.magnitude if effect is not None else None
    verdict, kind = finding.verdict, finding.kind
    if verdict == "observed":
        return (f"{first} и {second} связаны формулой.",
                "Один считается из другого, поэтому их связь ничего не говорит о поведении.")
    if kind == "correlation":
        if verdict == "no_reliable_difference":
            return (f"Нет надёжной связи между {first} и {second}.",
                    "Любая закономерность между ними в пределах того, что даёт случайность.")
        direction = "выше" if effect is not None and effect.estimate > 0 else "ниже"
        strength = f"Связь {_LINK[size]}. " if size in _LINK else ""
        return (f"{first} и {second} меняются вместе: когда {first} выше, {second} обычно {direction}.",
                strength + "Это показывает, что они меняются вместе, а не что одно меняет другое.")
    if kind == "rate-comparison":
        if verdict == "no_reliable_difference":
            return f"Нет надёжной разницы в том, как часто встречается {first}, по {second}.", _CHANCE
        return (f"Частота {first} различается по {second}.",
                (f"Разница {_SIZE[size]}. " if size in _SIZE else "") + _GROUPS)
    if verdict == "no_reliable_difference":
        return f"Нет надёжной разницы в {first} по {second}.", _CHANCE
    return (f"{first} различается по {second}.", (f"Разница {_SIZE[size]}. " if size in _SIZE else "") + _GROUPS)


def _trends(finding: Finding) -> Tuple[str, str]:
    name, effect, kind = _subject(finding), finding.effect, finding.kind
    up = finding.verdict == "increase"
    if finding.verdict == "no_reliable_difference":
        drift = effect.estimate if effect is not None else None
        if drift and any(check.name == "values independent of their neighbours"
                                                for check in finding.checks):
            return (f"Нет явного тренда в {name}, хотя к концу периода показатель примерно на {percent(abs(drift))} "
                    f"{'выше' if drift > 0 else 'ниже'}, чем в начале.",
                    "Каждое значение подолгу держится близко к предыдущим, поэтому медленный дрейф такого размера "
                    "бывает и случайно; больше лет данных покажут точнее.")
        return f"Нет явного тренда в {name}.", "Подъёмы и спады за период в пределах обычных колебаний."
    if kind == "seasonality":
        return (f"Показатель {name} следует регулярному циклу.",
                "Он поднимается и опускается по повторяющемуся графику; оценивая изменение, сравнивайте "
                "сопоставимое (тот же день или месяц).")
    size = percent(effect.estimate) if effect is not None else None
    if kind == "trend":
        span = _range(effect, percent)
        return (f"Показатель {name} {'растёт' if up else 'снижается'}" + (f": примерно на {size} за период."
                                                                         if size else "."),
                (f"С учётом обычных колебаний изменение, вероятно, {span}. " if span else "")
                + "Прошлый тренд — это не прогноз.")
    if kind == "latest_period":
        return (f"Последний период {name} на {size} {'выше' if up else 'ниже'} недавнего среднего.",
                "Это сильнее его обычных колебаний.")
    if kind == "level_shift":
        return (f"Показатель {name} перешёл на {'более высокий' if up else 'более низкий'} уровень: примерно на "
                f"{size} {'выше' if up else 'ниже'} прежнего.",
                "Скачок слишком велик для обычных колебаний: примерно тогда что-то изменилось.")
    return f"Показатель {name} {'вырос' if up else 'снизился'}.", ""


def _drivers(finding: Finding) -> Tuple[str, str]:
    name, effect = _subject(finding), finding.effect
    if finding.verdict == "no_reliable_difference":
        change = f" ({percent(effect.estimate, signed=True)})" if effect is not None else ""
        return (f"Последнее изменение {name}{change} в обычных пределах.",
                "Такие изменения бывают в большинстве периодов.")
    up = finding.verdict == "increase"
    size = f" на {percent(effect.estimate)}" if effect is not None else ""
    return (f"Показатель {name} {'вырос' if up else 'снизился'}{size} в последнем периоде, сильнее, чем обычно.",
            "Недавно что-то изменилось; в разделе для экспертов видно, откуда пришло изменение.")


def _gaps(finding: Finding) -> Tuple[str, str]:
    measure, column = _subject(finding, 0), _subject(finding, 1, "")
    of_column = f" {column}" if column else ""
    if finding.verdict == "no_reliable_difference":
        return (f"Нет устойчивого разрыва в {measure} между сегментами{of_column}.",
                "Сегменты меняются местами от периода к периоду.")
    effect = finding.effect
    match = re.search(r"per (\w+): (.+) minus (.+)$", effect.label) if effect is not None else None
    if match is None:
        return (f"Один из сегментов{of_column} стабильно впереди по {measure}.",
                "Разрыв держится период за периодом; это не объясняет почему.")
    grain, high, low = match.groups()
    return (f"{measure} стабильно выше в {quote(high)}, чем в {quote(low)}.",
            f"Примерно на {amount(effect.estimate)} {_PER.get(grain, 'за период')}, период за периодом. "
            "Это не объясняет почему.")


def _moved_before(finding: Finding) -> Optional[str]:
    """За сколько периодов до даты изменения ряд уже сдвинулся (если движок это нашёл)."""
    for check in finding.checks:
        if check.name == "no move before the change date" and check.status == "failed":
            match = re.search(r"(\d+) period", check.detail or "")
            return match.group(1) if match else "несколько"
    return None


def _change_effect(finding: Finding) -> Tuple[str, str]:
    name, effect, verdict = _subject(finding), finding.effect, finding.verdict
    if verdict == "invalid_design":
        return (f"Эффект изменения на {name} нельзя честно измерить.",
                "Объекты с изменением и без него расходились ещё до изменения.")
    span = _range(effect, amount)
    moved = _moved_before(finding)
    if verdict == "no_reliable_difference" and moved:
        return (f"Показатель {name} сдвинулся ещё до изменения, поэтому изменение этот сдвиг не объясняет.",
                f"Сдвиг случился примерно за {moved} период(а) до даты изменения. Проверьте эту дату или то, что "
                "происходило во время сдвига.")
    if verdict == "no_reliable_difference":
        return (f"Нет надёжного эффекта изменения на {name}.",
                f"Данные согласуются с любым значением {span}." if span else
                "Данные не позволяют отличить эффект от обычных колебаний.")
    up = verdict == "increase"
    size = f" примерно на {amount(effect.estimate)}" if effect is not None else ""
    if finding.evidence == "strong":
        meaning = ("Сравнение идёт с объектами без изменения, поэтому, скорее всего, этот сдвиг вызвало именно "
                   "изменение.")
    else:
        meaning = "Это сравнение «до» и «после»; всё, что менялось одновременно, тоже входит в результат."
    return (f"После изменения показатель {name} {'вырос' if up else 'снизился'}{size}.",
            (f"Вероятный размер — {span}. " if span else "") + meaning)


def _experiment(finding: Finding) -> Tuple[str, str]:
    name, effect, verdict = _subject(finding), finding.effect, finding.verdict
    match = re.search(r", (.+) vs (.+)$", effect.label) if effect is not None else None
    variant, control = (quote(match.group(1)), quote(match.group(2))) if match else ("«новая версия»",
                                                                                     "«контроль»")
    span = _range(effect, percent)
    if verdict == "invalid_design":
        return ("Разбиение A/B-теста выглядит сломанным, поэтому результату пока нельзя доверять.",
                "Размеры групп не такие, как планировалось; сначала исправьте распределение пользователей.")
    if verdict == "keep_collecting":
        return (f"Слишком рано сравнивать {variant} и {control} по {name}.",
                "Разница пока может быть случайной; продолжайте тест.")
    if verdict == "no_reliable_difference":
        return (f"Нет надёжной разницы между {variant} и {control} по {name}.",
                f"Истинная разница может быть где угодно {span}." if span else
                "Разница в пределах того, что даёт случайность.")
    direction = ("выше" if effect.estimate > 0 else "ниже") if effect is not None else ""
    size = f": примерно на {percent(effect.estimate)} {direction}" if effect is not None else ""
    randomised = "Пользователи распределены случайно, поэтому разница вызвана изменением."
    likely = f" Вероятный размер — {span}." if span else ""
    if verdict == "better":
        return f"{variant} лучше, чем {control}, по {name}{size}.", randomised + likely
    if verdict == "worse":
        return f"{variant} хуже, чем {control}, по {name}{size}.", randomised + likely
    return (f"{variant} улучшает {name}, но ухудшает другую метрику.",
            "Выигрыш сопровождается потерей в другом месте; в разделе для экспертов названа пострадавшая метрика.")


def _anomalies(finding: Finding) -> Tuple[str, str]:
    clusters = finding.kind == "clusters"
    if finding.verdict == "no_reliable_difference":
        return (("В строках нет устойчивых естественных групп." if clusters else
                 "Нет необычных строк, которые бы выделялись."), "")
    if clusters:
        return "Строки делятся на несколько естественных групп.", "Группы — отправная точка для изучения, не более."
    return "Некоторые строки выглядят необычно, на них стоит посмотреть.", "Необычное — не значит ошибочное."


def _forecast(finding: Finding) -> Tuple[str, str]:
    name, effect, verdict = _subject(finding, 0, "показателя"), finding.effect, finding.verdict
    plan = "Планируйте по диапазону, а не по одному числу."
    if verdict == "observed" and finding.task == "forecast_series":
        return f"Прогноз {name} с вероятным диапазоном.", plan
    if verdict == "observed":
        return f"Прогноз {name} для каждого ряда с вероятным диапазоном.", plan
    if finding.task == "forecast_series":
        if verdict == "better":
            size = f": ошибки примерно на {percent(effect.estimate)} меньше" if effect is not None else ""
            return (f"Прогноз оказался точнее простого правила на прошлых днях, которых он не видел{size}.",
                    "Его проверили только на одном отрезке прошлых дней, поэтому считайте это ранним сигналом.")
        if verdict == "worse":
            return ("Прогноз менее точен, чем простое правило, например повторение последних значений.",
                    "Планируйте по простому правилу.")
        return ("Прогноз не лучше простого правила, например повторения последних значений.",
                "Планируйте по простому правилу.")
    smaller = (f"Его ошибки примерно на {percent(1 - effect.estimate)} меньше на типичном ряду."
               if effect is not None and effect.estimate < 1 else "")
    if verdict == "better":
        return f"Одна общая модель прогнозирует {name} лучше, чем лучшее простое правило.", smaller
    if verdict == "worse":
        return (f"Одна общая модель прогнозирует {name} хуже, чем лучшее простое правило.",
                "Оставьте простое правило.")
    if verdict == "mixed":
        return ("Одна общая модель лучше для большинства рядов, но не по каждой мере ошибки.",
                "Прежде чем переходить, посмотрите на ряды, где она проигрывает.")
    return (f"Одна общая модель не надёжнее лучшего простого правила для {name}.", "Оставьте более простой метод.")


def _predict(finding: Finding) -> Tuple[str, str]:
    name, effect = _subject(finding, 0, "результат"), finding.effect
    if finding.verdict == "no_reliable_difference":
        return (f"Ни одна модель не предсказывает {name} лучше простой догадки.",
                "На строках, которых модели не видели, ни одна не справилась надёжно лучше, чем угадывание "
                "обычного значения.")
    if effect is not None and effect.scale == "relative":
        headline = (f"Модель предсказывает {name} лучше простой догадки: ошибки примерно на {percent(effect.estimate)} "
                    "меньше на строках, которых она не видела.")
        if effect.low is None:
            return headline, "Её проверили так, как она будет использоваться: на строках, которых она не видела при обучении."
        low = "почти нуля" if effect.low <= 0.005 else percent(effect.low)
        return headline, (f"Её проверили на строках, которых она не видела при обучении; на других таких строках "
                          f"выигрыш, скорее всего, от {low} до {percent(effect.high)}.")
    return (f"Модель предсказывает {name} лучше простой догадки.",
            "Её проверили на строках, которых она не видела при обучении.")


RENDERERS: Dict[str, Callable[[Finding], Tuple[str, str]]] = {
    "data_readiness": _readiness, "describe": _describe, "associations": _associations, "trends": _trends,
    "change_drivers": _drivers, "group_gaps": _gaps, "change_effect": _change_effect, "experiment": _experiment,
    "anomalies": _anomalies, "forecast_series": _forecast, "forecast_panel": _forecast, "predict": _predict,
}

_CAVEATS = {
    "association": "Связь между столбцами — не рычаг: изменение одного может не сдвинуть другой.",
    "detected": "Это кандидаты для просмотра, а не подтверждённые проблемы.",
}


def caveat(finding: Finding) -> str:
    if finding.verdict in _CAVEATS:
        return _CAVEATS[finding.verdict]
    if finding.task == "predict" and finding.verdict == "better":
        return "Хорошая точность модели не показывает, что именно менять."
    if finding.task == "change_effect" and finding.verdict in {"increase", "decrease"} and finding.evidence != "strong":
        return "Без объектов, которых изменение не коснулось, сюда примешиваются другие изменения того же времени."
    return ""


def unanswered(finding: Finding) -> Tuple[str, str]:
    phrase = TASK_WORDS.get(finding.task, ("Эта часть",))[0]
    state, meaning = _UNANSWERED[finding.status]
    return f"{phrase}: {state}.", meaning


def action(finding: Finding) -> str:
    if finding.engine == "privacy":
        parts = []
        if finding.action.startswith("Nothing to do"):
            parts.append("Для анализа ничего делать не нужно: одно и то же значение везде получило один код, "
                         "поэтому подсчёты и повторы работают.")
        elif finding.action.startswith("Remove or replace"):
            parts.append("Удалите или замените эти столбцы, прежде чем делиться данными или результатами.")
        if "coarsen" in finding.action:
            parts.append("Прежде чем делиться строками, огрубите эти столбцы: возраст — группами лет, почтовый "
                         "индекс — только первой частью.")
        return " ".join(parts)
    return ACTIONS.get(finding.verdict, "")


# ----------------------------------------------------------------- report texts

def items(counts: Mapping[str, int]) -> str:
    parts = [f"{count} {form(count, TASK_WORDS.get(task, ('', _OTHER_ITEMS))[1])}" for task, count in counts.items()]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " и " + parts[-1]


def quiet_text(counts: Mapping[str, int]) -> str:
    return f"Мы также проверили {items(counts)}: ничего не выделяется на фоне обычных колебаний." if counts else ""


def overview_headline(highlights: int) -> str:
    if highlights == 0:
        return "В этих данных ничего не выделяется на фоне обычных колебаний."
    if highlights == 1:
        return "В этих данных выделяется один результат."
    return f"В этих данных выделяются {('два', 'три', 'четыре')[min(highlights, 4) - 2]} результата."


def no_answer(task: str) -> str:
    return f"{TASK_WORDS.get(task, ('Этот вопрос',))[0]}: нет результата."


def check_first(headline: str) -> str:
    return f"Сначала проверьте данные: {headline}"


def scope_note(asked: Sequence[str], missing: Sequence[str], groups: Sequence[str], numbers: Sequence[str]) -> str:
    """Russian :func:`vibedash.two_level_report._scope_note` once the columns are known."""
    if not missing:
        return (f"В вопросе {'назван' if len(groups) == 1 else 'названы'} {names(groups)}, но ни один результат "
                f"здесь не сравнивает "
                f"{'группы этого столбца' if len(groups) == 1 else 'группы этих столбцов'} (столбец со слишком "
                f"многими группами или слишком малым числом строк в группе не сравнивается); ответ ниже — про "
                f"{names(asked)} и другие столбцы.")
    one = len(missing) == 1
    if len(missing) == len(asked):
        text = (f"Вопрос касается {names(missing)}, но у этой проверки нет результата по "
                f"{'этому столбцу' if one else 'этим столбцам'}; ответ ниже — про другие столбцы.")
    else:
        text = f"У этой проверки нет результата по {names(missing)}."
    if numbers:
        alone = len(numbers) == 1
        text += (f" {names(numbers)} {'содержит' if alone else 'содержат'} числа, но "
                 f"{'прочитан' if alone else 'прочитаны'} как категория; отметьте "
                 f"{'его' if alone else 'их'} как показатель на шаге проверки данных, чтобы "
                 f"{'его' if alone else 'их'} проанализировать.")
    return text
