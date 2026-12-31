"""Shared, data-aware column roles for every Data Prism analytical engine.

The contract deliberately separates storage dtype from analytical meaning.
Integer category codes are categories, sequential row keys are identifiers,
and parseable dates are temporal fields even when pandas stores them as text.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype


ColumnProfile = Dict[str, Any]
ColumnProfiles = Dict[Any, ColumnProfile]

_CURRENCY_TERMS = {
    "amount", "cost", "expense", "income", "margin", "price", "profit",
    "revenue", "sales", "spend", "fee", "fees",
    "costs", "expenses", "commission", "commissions", "payout", "payouts",
    "royalty", "royalties", "budget", "salary", "wages", "earnings",
    "выручка", "продажи", "сумма", "цена", "доход", "прибыль", "расходы", "затраты",
    "выплата", "выплаты", "комиссия", "бюджет", "стоимость",
}
_MONEY_NAMES = {
    "reserve", "claim_reserve", "loss_reserve", "cash_reserve", "резерв",
    "mrr", "arr", "arpu", "aov", "gmv", "order_value", "average_order_value",
    "avg_order_value", "average_check", "avg_check", "средний_чек", "monthly_charges",
    "hourly_rate", "daily_rate", "room_rate", "cogs", "cost_of_goods_sold",
    "gross_merchandise_value", "average_revenue_per_user", "billings", "top_line",
}
_PERCENT_POINTS = {"percentage", "percent", "pct", "процент", "процентов"}
_PERCENT_TERMS = _PERCENT_POINTS | {"rate", "ratio", "share", "доля"}
_RATE_NAMES = {"conversion", "retention", "конверсия", "удержание", "ctr"}
_CURRENCIES = {"cad": "CA$", "aud": "A$", "usd": "$", "eur": "€", "gbp": "£", "rub": "₽"}
_SCALES = {
    "ms": {"ms", "milliseconds", "millisecond", "мс"},
    "seconds": {"seconds", "second", "sec", "секунд"},
    "minutes": {"minutes", "minute", "mins", "минут"},
    "hours": {"hours", "hour", "hrs", "часов"},
    "days": {"days", "дней"},
    "nights": {"nights", "ночей", "ночи"},
    "wh": {"wh", "втч"}, "kwh": {"kwh", "квтч"}, "mwh": {"mwh", "мвтч"},
    "kw": {"kw", "квт"}, "mw": {"mw", "мвт"},
    "kg": {"kg", "кг", "kilograms"}, "g": {"grams"},
    "km": {"km", "км", "kilometers", "kilometres"}, "m": {"meters", "metres"},
}
_SCALE_BY_TERM = {alias: scale for scale, aliases in _SCALES.items() for alias in aliases}
_ADDITIVE_TERMS = {
    "amount", "cnt", "count", "expense", "income", "quantity", "revenue",
    "sales", "spend", "total", "units", "volume",
}
_MEASURE_TERMS = _CURRENCY_TERMS | _PERCENT_TERMS | _ADDITIVE_TERMS | {
    "age", "atemp", "distance", "duration", "hum", "humidity", "score",
    "feature", "measurement", "metric", "speed", "temp", "temperature",
    "value", "weight", "windspeed", "rating", "x", "y", "points", "баллы", "балл",
}
_TEMPORAL_TERMS = {
    "date", "datetime", "day", "month", "quarter", "time", "timestamp",
    "week", "year", "дата", "день", "месяц", "неделя", "квартал", "год", "время", "период",
}
_IDENTIFIER_TERMS = {"guid", "id", "identifier", "key", "uuid"}
# Numbers that label things rather than measure them: postal and statistical codes, book and
# product numbers.  "code" counts only as the last word ("Major_code", not "lines_of_code").
_CODE_TERMS = {"zip", "zipcode", "postcode", "postal", "fips", "isbn", "isbn10", "isbn13", "ean", "upc", "sku",
               "oktmo", "okato", "okved", "inn"}
_CATEGORY_TERMS = {
    "category", "channel", "class", "cohort", "country", "group", "holiday",
    "mnth", "plan", "region", "season", "segment", "status", "type",
    "weekday", "weathersit", "workingday", "yr",
}


def column_terms(column: Any) -> set[str]:
    """Return normalized name tokens, including camel-case boundaries."""
    name = re.sub(r"([a-zа-яё0-9])([A-ZА-ЯЁ])", r"\1 \2", str(column))
    # Keep kWh intact in both "target_kWh" and "TargetKWh".
    name = re.sub(r"(?<![a-zA-Z0-9])([km]) W(h?)(?![a-z])", r"\1W\2", name)
    return {
        token
        for token in re.split(r"[^a-zA-Z0-9а-яА-ЯёЁ]+", name.lower())
        if token
    }


_COMMERCE_COUNTS = {
    "orders": {"orders", "order_count", "number_of_orders", "total_orders", "transactions", "purchases",
               "заказы", "заказов", "количество_заказов", "число_заказов", "покупки", "чеки"},
    "visits": {"visits", "sessions", "traffic", "visit_count", "session_count", "total_visits", "total_sessions",
               "визиты", "визитов", "сессии", "трафик", "посещения", "количество_визитов"},
    "units": {"units", "units_sold", "quantity", "qty", "items_sold", "quantity_sold", "items",
              "количество", "продано_единиц", "единицы", "количество_товаров"},
}


def _normalized_name(column: Any) -> str:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(column))
    return re.sub(r"[\s_-]+", "_", spaced.strip().lower())


def named_columns(phrase: str, columns: Iterable[str]) -> list[str]:
    """Resolve the spelling across the entire schema before considering a column's role."""
    names = list(columns)
    literal = [c for c in names if c.strip().casefold() == phrase.strip().casefold()]
    if literal:
        return literal
    key = _normalized_name(phrase).replace("_", "")
    return [c for c in names if key and _normalized_name(c).replace("_", "") == key]


# Whole concepts only. Qualifiers such as net, gross, paid and monthly matter.
_CONCEPTS = (
    ("revenue", "sales revenue", "top line", "выручка", "выручку", "выручки"),
    ("gross revenue", "gross sales revenue", "валовая выручка", "валовой выручки"),
    ("net revenue", "net sales revenue", "чистая выручка", "чистой выручки"),
    ("gross profit", "валовая прибыль", "валовой прибыли"),
    ("net profit", "чистая прибыль", "чистой прибыли"),
    ("operating profit", "операционная прибыль", "операционной прибыли"),
    ("recognized revenue", "revenue recognized", "recognised revenue", "revenue recognised",
     "признанная выручка", "признанной выручки", "признанную выручку"),
    ("billings", "amount billed", "billed amount", "invoiced amount", "amount invoiced", "invoice amount",
     "invoice total", "billed revenue", "invoiced revenue", "total invoiced",
     "сумма выставленных счетов", "выставленных счетов", "выставленные счета", "сумма счета", "сумма счёта"),
    ("payments received", "payment received", "payment amount", "amount paid", "paid amount", "cash collected",
     "collected amount", "amount collected", "cash received", "amount received", "received amount",
     "actual payments", "customer payments", "received payments", "оплаченная сумма", "сумма оплаты",
     "cash collections", "payments collected", "поступления", "фактические поступления", "фактических поступлений",
     "фактические платежи", "фактических платежей", "полученных платежей", "полученные платежи", "оплаты"),
    ("cost of goods sold", "cogs", "себестоимость продаж", "себестоимости продаж"),
    ("gross merchandise value", "gmv"),
    ("average revenue per user", "arpu", "средняя выручка на пользователя"),
    ("cost", "costs", "затраты", "затрат"),
    ("calls", "call volume", "number of calls", "call count", "звонков", "звонки"),
    ("orders", "order count", "number of orders", "заказы", "заказов"),
    ("visits", "visit count", "number of visits", "визиты", "визитов"),
    ("units sold", "quantity sold", "items sold", "продано единиц"),
    ("average order value", "avg order value", "aov", "средний чек"),
    ("monthly recurring revenue", "mrr", "ежемесячная регулярная выручка", "ежемесячной регулярной выручки"),
    ("annual recurring revenue", "arr", "годовая регулярная выручка", "годовой регулярной выручки"),
    ("words", "word count", "number of words", "слов", "количество слов"),
    ("guests", "guest count", "number of guests", "гостей", "количество гостей"),
    ("images", "image count", "number of images", "изображений", "количество изображений"),
    ("distance km", "distance kilometers", "distance kilometres", "distance in kilometers",
     "distance in kilometres", "distance in km", "kilometres", "kilometers", "расстояние в км"),
    ("branch", "филиал", "филиала", "филиале", "филиалу", "филиалам"),
    ("district", "район", "района", "районе", "району", "районам"),
    ("crew", "бригада", "бригады", "бригадам"),
    ("channel", "канал", "каналу", "каналам"),
    ("region", "регион", "региона", "региону", "регионам"),
    ("latency ms", "latency milliseconds", "latency in milliseconds", "задержки в миллисекундах"),
    ("screen minutes", "screening in minutes", "screening minutes"),
)


def _concept_key(phrase):
    return _normalized_name(phrase).replace("_", "")


_ALIASES = {_concept_key(term): group[0] for group in _CONCEPTS for term in group}


def _business_key(phrase: str):
    """Preserve the entire component and denomination when matching a KPI."""
    name = _normalized_name(phrase)
    base, _, suffix = name.rpartition("_")
    currency = ""
    if base and suffix in _CURRENCIES:
        name, currency = base, suffix
    concept = _ALIASES.get(_concept_key(name))
    if concept:
        return concept, currency
    # Only inflect the component of a named measure. Never drop a modifier
    # or treat a bare component, a rate or an ID as a monetary field.
    component = re.fullmatch(r"([a-z]{3,})_(revenue|costs?)", name)
    if component:
        noun, metric = component.groups()
        if noun.endswith("s") and not noun.endswith(("ss", "us", "is")) and noun != "sales":
            noun = noun[:-1]
        return f"{noun} {metric.removesuffix('s')}", currency
    return None


def financial_concept(phrase):
    """Identify whole monetary concepts, keeping qualified amounts separate."""
    key = _business_key(phrase)
    if key and key[0] in {"revenue", "recognized revenue", "billings", "payments received"}:
        return key
    return None


def business_columns(phrase: str, columns: Iterable[str]) -> list[str]:
    """Keep exact names ahead of synonyms and return all competing candidates."""
    columns = list(columns)
    exact = named_columns(phrase, columns)
    if exact:
        return exact
    key = _business_key(phrase)
    if key:
        return [column for column in columns if _business_key(column) == key]
    duration = re.fullmatch(r"(.+) in (ms|milliseconds?|seconds?|minutes?|hours?)", phrase, re.I)
    if duration:
        scale = measurement_scales(duration[2])
        return [c for c in columns if scale and measurement_scales(c) == scale
                and _concept_key(duration[1]) == _concept_key(_normalized_name(c).rsplit("_", 1)[0])]
    return []


def is_capacity_name(column: Any) -> bool:
    """Capacities are measurable counts, but may repeat across snapshots."""
    return _normalized_name(column) in {
        "seats", "paid_seats", "licensed_seats", "active_seats", "available_seats", "total_seats",
        "sold_seats", "booked_seats", "cabins", "booked_cabins", "occupied_seats",
        "beds", "total_beds", "available_beds", "occupied_beds", "rooms", "total_rooms", "available_rooms", "occupied_rooms",
    }


def commerce_count_kind(column: Any) -> Optional[str]:
    """Whole names only. For example, orders per visit is not an order count."""
    name = _normalized_name(column)
    return next((kind for kind, names in _COMMERCE_COUNTS.items() if name in names), None)


# Event counts can be nearly uniform, even when they take very few distinct values.
# Keep this separate from commerce_count_kind: shipments need not be orders.
_EVENT_COUNTS = {
    "parcels", "packages", "shipments", "deliveries", "tickets", "requests", "calls",
    "produced", "defects", "failures", "incidents", "errors", "repairs", "complaints", "returns", "inspected", "rejected",
    "clicks", "impressions", "signups", "registrations", "admissions", "goals", "cnt", "count",
    "words", "guests", "images", "слов", "гостей", "изображений", "attendance", "places", "matches", "wins", "batches",
    "leased_units", "units_leased", "seats_sold", "cabins_booked", "available_cabins", "total_cabins",
    "available_places", "available_units",
    "посылки", "посылок", "отправления", "доставки", "заявки", "заявок", "обращения",
    "дефекты", "дефектов", "поломки", "ошибки", "инциденты", "клики", "показы",
}

_ACTION_COUNTS = {"boarded", "printed", "sold", "shipped", "delivered", "dropped", "продано"}


def explicit_percent(column: Any) -> bool:
    return bool(column_terms(column) & _PERCENT_POINTS) or "%" in str(column)


def is_rate_name(column: Any) -> bool:
    name = _normalized_name(column)
    if name in _MONEY_NAMES or name == "exchange_rate":
        return False
    return (bool(column_terms(column) & _PERCENT_TERMS) or "%" in str(column)
            or name in _RATE_NAMES)


def is_count_name(column: Any) -> bool:
    """Recognize event totals and explicit count names without matching a related field."""
    name = _normalized_name(column)
    event = name.removeprefix("total_")
    if commerce_count_kind(column) or event in _EVENT_COUNTS or event in _ACTION_COUNTS:
        return True
    if event in {"copies_sold", "tickets_sold", "passengers_boarded", "copies_printed",
                 "sales_units", "sales_quantity", "sales_qty", "room_nights", "nights", "ночей", "ночи"}:
        return True
    noun, _, action = event.partition("_")
    if noun in _EVENT_COUNTS and action in {
        "shipped", "received", "delivered", "processed", "resolved", "opened", "closed", "detected",
    }:
        return True
    if not (name.endswith(("_count", "_cnt", "_qty")) or name.startswith(("number_of_", "количество_"))):
        return False
    return not (is_rate_name(column) or column_terms(column) & {
        "per", "mean", "average", "avg", "median", "flag", "code", "id", "index", "rank",
    })


def currency_codes(column: Any) -> set[str]:
    """Explicit denominations only. Never assume that a generic amount is USD."""
    name = re.sub(r"([A-Z]{3})(?=[A-Z][a-z])", r"\1 ", str(column))
    codes = column_terms(name) & _CURRENCIES.keys()
    name = name.upper()
    for code, symbol in _CURRENCIES.items():  # Remove CA$ and A$ before looking for a bare $.
        if symbol in name:
            codes.add(code)
            name = name.replace(symbol, "")
    return codes


def currency_columns(columns: Iterable[Any]) -> list[Any]:
    return [c for c in columns if column_terms(c) & {"currency", "валюта"} or _normalized_name(c) == "код_валюты"]


def row_currency(frame: pd.DataFrame, columns: Iterable[Any]) -> Optional[str]:
    """None for no currency field, empty string for conflicting or missing labels."""
    codes = set()
    for column in columns:
        labels = frame[column].astype("string").str.strip().str.lower().unique()
        if len(labels) != 1 or pd.isna(labels[0]) or not labels[0]:
            return ""
        codes.update(currency_codes(labels[0]) or {labels[0]})
    if not codes:
        return None
    return next(iter(codes)) if len(codes) == 1 else ""


def currency_prefix(column: Any, denomination: Optional[str] = None) -> str:
    """Only known symbols reach the dashboard. Preserve its default for unlabeled amounts."""
    codes = currency_codes(column)
    if denomination is not None:
        codes.add(denomination)
    if not codes:
        return "$"
    if len(codes) != 1:
        return ""
    code = next(iter(codes))
    return _CURRENCIES.get(code, code.upper() + " " if re.fullmatch("[a-z]{3}", code) else "")


def conflicting_currencies(frame: pd.DataFrame, columns: Iterable[Any], *amounts: Any) -> bool:
    """Compare the operands with the denominations on the selected rows."""
    code = row_currency(frame, columns)
    if code == "":
        return True
    codes = set().union(*(currency_codes(name) for name in amounts))
    if code is not None:
        codes.add(code)
    return len(codes) > 1


def measurement_scales(column: Any) -> set[str]:
    """Physical labels provide compatibility checks within the generic number unit."""
    return {_SCALE_BY_TERM[word] for word in column_terms(column) if word in _SCALE_BY_TERM}


def is_additive_quantity(column: str) -> bool:
    """A physical unit alone is insufficient. Speed, latency and targets can carry units too."""
    return len(measurement_scales(column)) == 1 and bool(re.fullmatch(
        r"distance(?:km|meters|metres)|(?:distance)?(?:kilometers|kilometres)|weight(?:kg|grams|kilograms)|"
        r"energy(?:wh|kwh|mwh)|(?:duration|patrol)(?:ms|seconds|minutes|hours)", _concept_key(column)))


def compatible_scales(first: Any, second: Any) -> bool:
    scales = measurement_scales(first)
    return len(scales) <= 1 and scales == measurement_scales(second)


def measure_hint(column: Any) -> Optional[str]:
    """One header interpretation for profiling, unit proposals and display."""
    name = _normalized_name(column)
    terms = column_terms(column)
    if is_rate_name(column):
        return "rate"
    if is_count_name(column) or is_capacity_name(column):
        return "count"
    if measurement_scales(column) and "per" not in terms and "/" not in str(column):
        return "number"
    if name == "exchange_rate":
        return "number"
    if terms & _CURRENCY_TERMS or name in _MONEY_NAMES or currency_codes(column) or financial_concept(column):
        return "currency"
    if (terms & {"cnt", "count", "quantity", "records", "units", "volume"}
            and not terms & {"per", "average", "avg", "mean", "median"}):
        return "count"
    if terms & _MEASURE_TERMS or name in {"pass_mark", "passing_mark", "passmark", "cutoff", "порог"}:
        return "number"
    return None


def is_temporal_name(column: Any) -> bool:
    return bool(column_terms(column) & _TEMPORAL_TERMS)


_YEAR_RANGE = (1800, 2100)
# Written dates ("1749-01", "1620-05-01") are unambiguous, so they may be older than a bare
# number read as a year; pandas cannot hold dates before 1678.
_DATE_YEAR_RANGE = (1678, 2100)
_CLOCK_ONLY = re.compile(r"^\s*\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*(?:[ap]\.?m\.?)?\s*$", re.IGNORECASE)


def _named_values_are_time(series: pd.Series, numeric_values: Optional[pd.Series], is_integer_like: bool) -> bool:
    """Whether a column whose *name* suggests time really holds calendar points.

    Names such as ``day``, ``month`` or ``time`` also label weekday names
    (Thur, Fri), meal times (Lunch, Dinner), durations ("15 min") or the
    month of the year as 1-12.  Those are categories or measures, not a time
    axis: treating them as one makes every later step look for a history
    that is not there.  A named column is a time axis only when its values
    are calendar years or parse as dates in a plausible range.
    """
    if numeric_values is not None:
        if not is_integer_like or numeric_values.empty:
            return False
        low, high = _YEAR_RANGE
        return bool(numeric_values.between(low, high).all())
    sample = series.dropna().astype(str).head(200)
    if sample.empty or sample.str.match(_CLOCK_ONLY).mean() >= 0.5:
        return False
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce")
    if parsed.notna().mean() < 0.9:
        return False
    years = parsed.dropna().dt.year
    return bool(years.between(*_DATE_YEAR_RANGE).all())


def is_code_name(column: Any) -> bool:
    """Names of numeric codes: ``Postal Code``, ``fips``, ``isbn13``, ``Major_code``."""
    terms = column_terms(column)
    words = re.split(r"[^a-z0-9а-яё]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(column)).lower().strip())
    words = [word for word in words if word]
    return bool(terms & _CODE_TERMS) or bool(words and words[-1] == "code" and "of" not in words)


def is_count_like(values: Optional[pd.Series], unique_count: int) -> bool:
    """Whole numbers from zero that pile up at the low end: counts of events, not codes of groups.

    Counts (incidents, goals, pregnancies, defects) have few distinct values, so the low-cardinality
    rule would read them as categories; their right-skewed shape tells them apart from codes.
    """
    if values is None or values.empty or unique_count < 6:
        return False
    numbers = values.astype(float)
    low, high = float(numbers.min()), float(numbers.max())
    if low < 0 or high <= low:
        return False
    skew = numbers.skew()
    if not np.isfinite(skew):
        return False
    # A thin upper tail (few rows in the top quarter of the range) marks Poisson-like counts even when
    # their skew is mild (defects around 6 a shift); codes of groups spread over their whole range.
    thin_tail = float((numbers > low + 0.75 * (high - low)).mean()) <= 0.10
    return bool(skew >= 0.75 or (skew >= 0.2 and thin_tail))


_POSITION_NAMES = frozenset({"index", "rank", "ranking", "recordid", "rk", "rowid", "rowindex", "rownumber"})


def is_position_name(column: Any) -> bool:
    """A row's place in a list ("rank", "index"): an identifier only when it holds numbers."""
    return re.sub(r"[^a-z0-9]+", "", str(column).lower()) in _POSITION_NAMES


def is_identifier_name(column: Any) -> bool:
    """Recognize names that identify rows or entities rather than measures."""
    terms = column_terms(column)
    return (
        is_position_name(column)
        or bool(terms & (_IDENTIFIER_TERMS - {"id", "key"}))
        or "id" in terms
        or ("key" in terms and str(column).lower().rstrip().endswith("key"))
    )


def profile_dataframe_columns(
    dataframe: Optional[pd.DataFrame],
    columns: Optional[Iterable[Any]] = None,
) -> ColumnProfiles:
    """Build bounded aggregate profiles and assign one analytical role."""
    if dataframe is None:
        return {}

    selected = list(dataframe.columns if columns is None else columns)
    profiles: ColumnProfiles = {}
    for column in selected:
        if column not in dataframe.columns:
            continue
        series = dataframe[column]
        non_missing_count = int(series.notna().sum())
        unique_count = int(series.nunique(dropna=True))
        # True/False flags are two-level categories, not numbers.
        is_numeric = (
            bool(is_numeric_dtype(series.dtype))
            and not bool(pd.api.types.is_complex_dtype(series.dtype))
            and not bool(pd.api.types.is_bool_dtype(series.dtype))
        )
        is_temporal = bool(is_datetime64_any_dtype(series.dtype))
        if not is_temporal and not is_numeric and non_missing_count:
            sample = series.dropna().astype(str).head(200)
            date_like = sample.str.match(
                r"^\s*(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|"
                r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4})(?:[T\s].*)?\s*$"
                r"|^\s*\d{4}-\d{2}\s*$"  # 1949-01: a month
            )
            if not sample.empty and date_like.mean() >= 0.9:
                parsed = pd.to_datetime(sample, errors="coerce")
                is_temporal = bool(parsed.notna().mean() >= 0.9)

        numeric_values = (
            pd.to_numeric(series.dropna(), errors="coerce") if is_numeric else None
        )
        is_integer_like = bool(
            is_numeric
            and numeric_values is not None
            and not numeric_values.empty
            and ((numeric_values - numeric_values.round()).abs() <= 1e-9).all()
        )
        is_monotonic_unique = bool(
            is_integer_like
            and non_missing_count >= 3
            and unique_count == non_missing_count
            and (
                numeric_values.is_monotonic_increasing
                or numeric_values.is_monotonic_decreasing
            )
        )
        is_sequential_identifier = bool(
            is_monotonic_unique
            and numeric_values.diff().dropna().abs().eq(1).all()
            # Row numbers start at 0 or 1, or run long; 15 heights from 58 to 72 inches are a measure.
            and (float(numeric_values.min()) in (0.0, 1.0) or unique_count >= 50)
        )
        low_cardinality_integer = bool(
            is_integer_like
            and unique_count > 1
            and non_missing_count > 0
            # a short table where most values differ (20 months of passenger counts) holds a measure
            and unique_count <= 0.5 * non_missing_count
            and (
                unique_count <= 20
                or (unique_count <= 50 and unique_count / non_missing_count <= 0.02)
            )
        )
        terms = column_terms(column)
        name = _normalized_name(column)
        named_time = False
        if not is_temporal and is_temporal_name(column) and non_missing_count:
            named_time = _named_values_are_time(series, numeric_values, is_integer_like)
            is_temporal = named_time and not is_numeric

        if is_temporal or named_time:
            role = "temporal"
        elif is_identifier_name(column) and not (is_position_name(column) and not is_numeric):
            # A "rank" of Prof / AssocProf / AsstProf is a category, not a place in a list.
            role = "identifier"
        elif is_numeric and is_code_name(column):
            role = "identifier" if unique_count > 50 else "category"
        elif is_numeric and (
            name.endswith(("_flag", "_status", "_type", "_category", "_group", "_region"))
            or (is_integer_like and (name in _ACTION_COUNTS or name.startswith(("is_", "has_")))
                and numeric_values.isin([0, 1]).all())
        ):
            role = "category"
        elif is_numeric and measure_hint(column):
            role = "measure"
        elif terms & _CATEGORY_TERMS:
            role = "category"
        elif is_sequential_identifier:
            role = "identifier"
        elif is_numeric and low_cardinality_integer and not is_count_like(numeric_values, unique_count):
            role = "category"
        elif is_numeric:
            role = "measure"
        else:
            role = "category"

        finite_count = 0
        if is_numeric:
            numeric_series = pd.to_numeric(series, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            finite_count = int(numeric_series.notna().sum())
        profiles[column] = {
            "role": role,
            "is_numeric": is_numeric,
            "is_temporal": is_temporal,
            "is_integer_like": is_integer_like,
            "is_monotonic_unique": is_monotonic_unique,
            "is_sequential_identifier": is_sequential_identifier,
            "non_missing_count": non_missing_count,
            "finite_count": finite_count,
            "unique_count": unique_count,
            "unique_ratio": unique_count / non_missing_count if non_missing_count else 0.0,
        }
    _mark_category_codes(dataframe, profiles)
    return profiles


def _agreement(pairs: pd.DataFrame, key: Any, value: Any) -> float:
    """Share of rows whose ``value`` is the most common one for their ``key`` (1.0 = a strict mapping)."""
    modal = pairs.groupby(key)[value].agg(lambda values: values.value_counts().index[0])
    return float((pairs[value].to_numpy() == pairs[key].map(modal).to_numpy()).mean())


def _mark_category_codes(dataframe: pd.DataFrame, profiles: ColumnProfiles) -> None:
    """A whole-number column that matches a text column one to one is that column's code.

    ``state_fp`` next to ``state``: averaging such numbers means nothing, so they become a category
    (few values) or an identifier (many), not a measure.  Real exports have a few typos, so 98% of
    rows agreeing both ways is enough.
    """
    # Only text columns whose values repeat: a name unique to every row (airline, college major) matches
    # every column of distinct numbers one to one, codes and real measures alike.
    texts = [column for column, profile in profiles.items()
             if profile["role"] == "category" and not profile["is_numeric"] and profile["unique_count"] >= 3
             and profile["unique_count"] <= 0.5 * profile["non_missing_count"]]
    if not texts:
        return
    sample = dataframe.head(20_000)
    for column, profile in profiles.items():
        if profile["role"] != "measure" or not profile["is_integer_like"] or profile["unique_count"] < 3:
            continue
        if measure_hint(column):
            continue
        for text in texts:
            if profiles[text]["unique_count"] != profile["unique_count"]:
                continue
            pairs = sample[[column, text]].dropna()
            if pairs.empty:
                continue
            if _agreement(pairs, column, text) >= 0.98 and _agreement(pairs, text, column) >= 0.98:
                profile["role"] = "identifier" if profile["unique_count"] > 50 else "category"
                profile["code_of"] = str(text)
                break


def column_role(
    column: Any,
    profiles: Mapping[Any, Mapping[str, Any]],
) -> Optional[str]:
    role = profiles.get(column, {}).get("role")
    return str(role) if role in {"measure", "category", "temporal", "identifier"} else None


def columns_for_role(
    dataframe: pd.DataFrame,
    role: str,
    *,
    profiles: Optional[Mapping[Any, Mapping[str, Any]]] = None,
    require_variation: bool = False,
) -> list[Any]:
    if role not in {"measure", "category", "temporal", "identifier"}:
        raise ValueError(f"Unsupported analytical role: {role}")
    resolved = profiles or profile_dataframe_columns(dataframe)
    columns = []
    for column in dataframe.columns:
        profile = resolved.get(column, {})
        if profile.get("role") != role:
            continue
        if require_variation and int(profile.get("unique_count", 0)) < 2:
            continue
        columns.append(column)
    return columns
