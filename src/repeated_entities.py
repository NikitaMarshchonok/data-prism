"""Find the column whose values repeat the same player, patient or store.

Rows of one entity are usually more alike than rows of different entities.
Tests that treat such rows as independent report far too many discoveries,
so the statistical engine needs to know the entity before it tests anything.

A column is a candidate when its values repeat (at least 1.5 rows per value
on average) and it is

* marked as an identifier, or named like an entity (player, patient, store,
  customer, ...), or
* a text-like category with more distinct values than the engine would ever
  compare as segments.

Candidates that are nested in a coarser candidate (players inside teams)
give way to the coarser one when it still has enough entities, because
clustering at the coarser level is valid for both.  Detection is a
heuristic; the chosen column and the reason are reported so that a reader
can check it, and ``analysis_context["entity_column"]`` overrides it.
"""

from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from src.column_semantics import column_terms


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
    if not candidates:
        return None
    if requested is not None:
        chosen = next((item for item in candidates if item["reason"] == "requested"), None)
        if chosen is not None:
            return _design(dataframe, chosen, candidates)

    candidates.sort(key=lambda item: (_REASON_RANK[item["reason"]], item["entity_count"], str(item["column"])))
    chosen = candidates[0]
    # Prefer a coarser entity that every chosen entity belongs to, as long as
    # there are still enough of them to estimate between-entity variation.
    for other in sorted(candidates, key=lambda item: item["entity_count"]):
        if other is chosen or other["entity_count"] >= chosen["entity_count"]:
            continue
        if other["entity_count"] >= min_entities and _nested(dataframe, chosen["column"], other["column"]):
            chosen = dict(other, nested_from=str(chosen["column"]))
            break
    return _design(dataframe, chosen, candidates)


_REASON_RANK = {"requested": 0, "identifier": 1, "named": 2, "repeated_labels": 3}


def _candidate(
    dataframe: pd.DataFrame,
    column: Any,
    profile: Mapping[str, Any],
    *,
    requested: bool,
) -> Optional[Dict[str, Any]]:
    role = profile.get("role")
    if role == "temporal":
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
    named = _named_like_entity(column)
    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    if requested:
        reason = "requested"
    elif role == "identifier":
        reason = "identifier"
    elif named and (role == "category" or (numeric and _integer_like(series))):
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


def _named_like_entity(column: Any) -> bool:
    terms = column_terms(column)
    singular = {term[:-1] for term in terms if term.endswith("s") and len(term) > 3}
    return bool((terms | singular) & ENTITY_TERMS)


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
