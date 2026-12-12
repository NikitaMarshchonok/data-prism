"""Find the column whose values repeat the same player, patient or store.

Rows of one entity are usually more alike than rows of different entities.
Tests that treat such rows as independent report far too many discoveries,
so the statistical engine needs to know the entity before it tests anything.

A column is a candidate when its values repeat (at least 1.5 rows per value
on average) and it is

* marked as an identifier, or named like an entity (player, patient, store,
  customer, ...), or
* a text-like category with more distinct values than the engine would ever
  compare as segments, or
* a category with enough values that holds exactly one row per value and
  time point (countries or stores in a yearly or daily panel).

Columns named after the calendar (day, month, week, ...) are never
entities: twelve month names repeat, but they label time, not units.
Candidates with too few values to estimate between-entity variation give way
to one that has enough (a two-league column does not hide the team column).

Candidates that are nested in a coarser candidate (players inside teams)
give way to the coarser one when it still has enough entities, because
clustering at the coarser level is valid for both.  Detection is a
heuristic; the chosen column and the reason are reported so that a reader
can check it, and ``analysis_context["entity_column"]`` overrides it.
"""

from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from src.column_semantics import column_terms, is_temporal_name


MIN_ROWS_PER_ENTITY = 1.5
MAX_SEGMENT_LEVELS = 12
ENTITY_TERMS = frozenset({
    "account", "athlete", "branch", "car", "client", "clinic", "company", "customer",
    "device", "driver", "employee", "farm", "firm", "hospital", "household", "location",
    "machine", "member", "outlet", "participant", "patient", "person", "plant", "player",
    "respondent", "school", "sensor", "shop", "site", "station", "store", "student",
    "subject", "supplier", "teacher", "user", "vehicle", "vendor", "volunteer", "ward",
    "игрок", "спортсмен", "пациент", "клиент", "покупатель", "магазин", "филиал",
    "ученик", "студент", "школа", "датчик", "станция", "участник", "пользователь",
    "сотрудник", "больница", "устройство", "респондент", "поставщик",
})


def detect_entity_column(
    dataframe: pd.DataFrame,
    column_profiles: Mapping[Any, Mapping[str, Any]],
    analysis_context: Optional[Mapping[str, Any]] = None,
    *,
    min_entities: int = 1,
) -> Optional[Dict[str, Any]]:
    """Return the entity design, or ``None`` when no column repeats entities."""
    if dataframe is None or dataframe.empty:
        return None
    context = dict(analysis_context or {})
    requested = context.get("entity_column")
    candidates: List[Dict[str, Any]] = []
    for column in dataframe.columns:
        profile = column_profiles.get(column) or {}
        candidate = _candidate(dataframe, column, profile, requested=str(column) == str(requested))
        if candidate is not None:
            candidates.append(candidate)
    known = {item["column"] for item in candidates}
    time_column = _time_column(dataframe, column_profiles)
    if time_column is not None:
        for column in dataframe.columns:
            if column in known or column == time_column:
                continue
            candidate = _panel_unit(dataframe, column, column_profiles.get(column) or {}, time_column)
            if candidate is not None and candidate["entity_count"] >= min_entities:
                candidates.append(candidate)
    if not candidates:
        return None
    if requested is not None:
        chosen = next((item for item in candidates if item["reason"] == "requested"), None)
        if chosen is not None:
            return _design(dataframe, chosen, candidates)

    enough = [item for item in candidates if item["entity_count"] >= min_entities]
    pool = enough or candidates
    pool.sort(key=lambda item: (_REASON_RANK[item["reason"]], item["entity_count"], str(item["column"])))
    chosen = pool[0]
    # Prefer a coarser entity that every chosen entity belongs to, as long as
    # there are still enough of them to estimate between-entity variation.
    for other in sorted(candidates, key=lambda item: item["entity_count"]):
        if other is chosen or other["entity_count"] >= chosen["entity_count"]:
            continue
        if other["entity_count"] >= min_entities and _nested(dataframe, chosen["column"], other["column"]):
            chosen = dict(other, nested_from=str(chosen["column"]))
            break
    return _design(dataframe, chosen, candidates)


_REASON_RANK = {"requested": 0, "identifier": 1, "named": 2, "repeated_labels": 3, "panel_unit": 4}
PANEL_SINGLE_ROW_SHARE = 0.95


def _time_column(dataframe: pd.DataFrame, column_profiles: Mapping[Any, Mapping[str, Any]]) -> Any:
    """The confirmed time axis, else the first column holding dates, else the first temporal column."""
    temporal = [
        column for column in dataframe.columns
        if (column_profiles.get(column) or {}).get("role") == "temporal"
    ]
    if not temporal:
        return None
    return min(
        temporal,
        key=lambda column: (
            (column_profiles.get(column) or {}).get("is_time") is not True,
            not (column_profiles.get(column) or {}).get("is_temporal"),
            list(dataframe.columns).index(column),
        ),
    )


def _panel_unit(
    dataframe: pd.DataFrame,
    column: Any,
    profile: Mapping[str, Any],
    time_column: Any,
) -> Optional[Dict[str, Any]]:
    """A category observed once per time point next to its other values: the unit of a panel.

    Whole-number codes (state 1-39) count too: a measure never takes the same
    value at most time points while also never repeating within one.
    """
    role = profile.get("role")
    series = dataframe[column]
    numeric_code = role == "measure" and pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series) and _integer_like(series)
    if (role not in {"category", "identifier"} and not numeric_code) or is_temporal_name(column):
        return None
    if pd.api.types.is_float_dtype(series) and not _integer_like(series):
        return None
    pairs = pd.DataFrame({"unit": series, "time": dataframe[time_column]}).dropna()
    if len(pairs) < max(2, 0.5 * len(dataframe)):
        return None
    entity_count = int(pairs["unit"].nunique())
    time_count = int(pairs["time"].nunique())
    if entity_count < 2 or time_count < 3 or len(pairs) / entity_count < MIN_ROWS_PER_ENTITY:
        return None
    cell = pairs.groupby(["unit", "time"], sort=False)["unit"].transform("size")
    if float((cell == 1).mean()) < PANEL_SINGLE_ROW_SHARE:
        return None
    units_per_time = pairs.groupby("time", sort=False)["unit"].nunique()
    times_per_unit = pairs.groupby("unit", sort=False)["time"].nunique()
    if float(units_per_time.mean()) < 2 or float(times_per_unit.median()) < 0.5 * time_count:
        return None
    return {
        "column": column,
        "reason": "panel_unit",
        "entity_count": entity_count,
        "rows_with_entity": int(len(pairs)),
    }


_FLAG_VALUES = frozenset({
    "yes", "no", "y", "n", "true", "false", "t", "f", "0", "1", "0.0", "1.0", "да", "нет",
})


def _is_flag(series: pd.Series) -> bool:
    """True when a column only says yes or no (Yes/No, True/False, 0/1)."""
    values = {str(value).strip().lower() for value in series.dropna().unique()}
    return len(values) == 2 and values <= _FLAG_VALUES


def _candidate(
    dataframe: pd.DataFrame,
    column: Any,
    profile: Mapping[str, Any],
    *,
    requested: bool,
) -> Optional[Dict[str, Any]]:
    role = profile.get("role")
    if role == "temporal" or (is_temporal_name(column) and role != "identifier" and not requested):
        return None
    series = dataframe[column]
    present = int(series.notna().sum())
    if present < 2 or present < 0.5 * len(series):
        return None
    if pd.api.types.is_float_dtype(series) and not _integer_like(series):
        return None
    entity_count = int(series.nunique(dropna=True))
    if entity_count < 2 or present / entity_count < MIN_ROWS_PER_ENTITY:
        return None
    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    # "patients" holding numbers is a count of patients; an id column is named "patient" or "patient_id".
    named = _named_like_entity(column) and not (numeric and _plural_entity_name(column))
    if requested:
        reason = "requested"
    elif role == "identifier":
        reason = "identifier"
    elif named and not _is_flag(series) and (role == "category" or (numeric and _integer_like(series))):
        # A yes/no column ("student": Yes/No) says whether a row is one, not which one it is.
        reason = "named"
    elif role == "category" and not numeric and entity_count > MAX_SEGMENT_LEVELS:
        reason = "repeated_labels"
    else:
        return None
    return {
        "column": column,
        "reason": reason,
        "entity_count": entity_count,
        "rows_with_entity": present,
    }


# Words that may follow an entity name without changing what the column is
# ("player_id", "Store name"). Any other word turns it into an attribute or a
# measure of the entity ("CustomerCount", "Customer type", "store_revenue").
_IDENTITY_WORDS = frozenset({"code", "id", "key", "label", "name", "no", "nr", "num", "number", "имя", "код", "номер"})


def _named_like_entity(column: Any) -> bool:
    terms = column_terms(column)
    singular = {term[:-1] if term[:-1] in ENTITY_TERMS else term for term in terms if term.endswith("s") and len(term) > 3}
    normalized = {term for term in terms if not (term.endswith("s") and len(term) > 3)} | singular
    entity_words = normalized & ENTITY_TERMS
    return bool(entity_words) and not (normalized - ENTITY_TERMS - _IDENTITY_WORDS)


def _plural_entity_name(column: Any) -> bool:
    """An entity noun only in the plural ("patients", "num_patients"): a count, not an id."""
    terms = column_terms(column)
    plural = {term for term in terms if term.endswith("s") and term[:-1] in ENTITY_TERMS}
    return bool(plural) and not (terms & ENTITY_TERMS)


def _integer_like(series: pd.Series) -> bool:
    values = pd.to_numeric(series.dropna(), errors="coerce")
    if values.empty or values.isna().any():
        return False
    finite = values[np.isfinite(values)]
    return len(finite) == len(values) and bool(((finite - finite.round()).abs() <= 1e-9).all())


def _nested(dataframe: pd.DataFrame, finer: Any, coarser: Any) -> bool:
    """Every value of ``finer`` belongs to exactly one value of ``coarser``."""
    pairs = dataframe[[finer, coarser]].dropna()
    if pairs.empty:
        return False
    return bool(pairs.groupby(finer, sort=False)[coarser].nunique().max() == 1)


def _design(dataframe: pd.DataFrame, chosen: Mapping[str, Any], candidates: List[Mapping[str, Any]]) -> Dict[str, Any]:
    column = chosen["column"]
    counts = dataframe[column].value_counts(dropna=True)
    missing = int(dataframe[column].isna().sum())
    return {
        "entity_column": str(column),
        "column": column,
        "reason": chosen["reason"],
        "nested_from": chosen.get("nested_from"),
        "entity_count": int(len(counts)),
        "rows": int(len(dataframe)),
        "rows_without_entity": missing,
        "median_rows_per_entity": float(counts.median()),
        "max_rows_per_entity": int(counts.max()),
        "single_row_entities": int((counts == 1).sum()),
        "other_repeating_columns": [
            str(item["column"]) for item in candidates if item["column"] != column
        ][:5],
    }


def entity_labels(dataframe: pd.DataFrame, design: Optional[Mapping[str, Any]]) -> Optional[pd.Series]:
    """Integer entity code per row; a row without a label stands alone."""
    if not design:
        return None
    codes, _ = pd.factorize(dataframe[design["column"]], sort=False)
    codes = np.asarray(codes, dtype=np.int64).copy()
    missing = codes < 0
    if missing.any():
        codes[missing] = codes.max(initial=-1) + 1 + np.arange(int(missing.sum()))
    return pd.Series(codes, index=dataframe.index)


# --------------------------------------------------------------------------
# Entities observed over time
# --------------------------------------------------------------------------

PANEL_GRAINS = ("exact", "day", "week", "month", "quarter", "year")
_PANEL_FREQUENCY = {"day": "D", "week": "W-SUN", "month": "M", "quarter": "Q", "year": "Y"}
MIN_ENTITIES_PER_PERIOD = 3
MIN_COVERED_SHARE = 0.9
MAX_PANEL_PERIODS = 2_000


def panel_periods(
    dataframe: pd.DataFrame,
    time_column: Any,
    entities: pd.Series,
) -> Optional[Dict[str, Any]]:
    """Choose the finest period in which entities are observed together.

    Period fixed effects remove shocks that every entity shares at the same
    time.  They only work when a period holds several entities, so the grain
    moves from the exact time stamp to day, week, month, quarter and year
    until at least 90% of dated rows sit in periods with three or more
    entities.  ``None`` means entities are never observed side by side.
    Rows without a usable time get a period of their own, which removes
    them from period-adjusted tests instead of guessing their period.
    """
    raw = dataframe[time_column]
    if pd.api.types.is_numeric_dtype(raw) and not pd.api.types.is_bool_dtype(raw):
        if not _integer_like(raw):
            return None
        candidates = [("exact", raw.where(raw.notna()))]
        present = raw.notna().to_numpy()
    else:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            times = pd.to_datetime(raw, errors="coerce")
        if getattr(times.dt, "tz", None) is not None:
            times = times.dt.tz_convert("UTC").dt.tz_localize(None)
        present = times.notna().to_numpy()
        candidates = [("exact", times)] + [
            (grain, times.dt.to_period(_PANEL_FREQUENCY[grain])) for grain in PANEL_GRAINS[1:]
        ]
    if present.sum() < max(2, 0.5 * len(dataframe)):
        return None
    owners = np.asarray(entities)
    for grain, labels in candidates:
        codes, uniques = pd.factorize(labels, sort=True)
        codes = np.asarray(codes, dtype=np.int64)
        period_count = int(len(uniques))
        if period_count > MAX_PANEL_PERIODS:
            continue
        frame = pd.DataFrame({"period": codes[present], "entity": owners[present]})
        entities_per_period = frame.groupby("period")["entity"].nunique()
        covered = float(frame["period"].map(entities_per_period).ge(MIN_ENTITIES_PER_PERIOD).mean())
        if covered < MIN_COVERED_SHARE:
            continue
        codes = codes.copy()
        missing = codes < 0
        if missing.any():
            codes[missing] = period_count + np.arange(int(missing.sum()))
        return {
            "codes": pd.Series(codes, index=dataframe.index),
            "time_column": str(time_column),
            "grain": grain,
            "periods": period_count,
            "covered_share": round(covered, 4),
            "rows_without_time": int((~present).sum()),
            "median_entities_per_period": float(entities_per_period.median()),
        }
    return None
