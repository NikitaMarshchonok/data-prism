"""Several related tables -> one analysis table at the level the question is about.

A data scientist rarely gets one table: customers in one file, their orders in
another.  This module finds how the files are linked (a key column in one table
whose values are the unique key of another), chooses what one row of the
analysis table means (the "grain"), and builds that table:

* columns of tables the base table points to are looked up (many rows -> one);
* rows of tables that point to the base table are summarized per base row
  (number of rows, total and average of each measure, days since the last one).

Nothing is guessed silently: every link, its match rate and every derived
column is listed in the report, and a link is taken from the values only when
the keys are text codes (integer ids 1..N of two different tables overlap by
construction, so they are linked by name only).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import PurePath
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import pandas as pd

from src.analysis_context import column_aliases, prompt_contains_alias
from src.column_semantics import column_terms, is_identifier_name, is_temporal_name
from src.forecasting import validate_forecast_date

CONTRACT = "table-assembly-v1"
MAX_TABLES = 5
# A link named like a key ("customer_id" -> customers.id) needs half of the child's keys in the parent.
MIN_NAMED_COVERAGE = 0.5
# A link found from the values alone needs nearly all of them, and enough different ones.
MIN_VALUE_COVERAGE = 0.98
MIN_VALUE_DISTINCT = 20
# A lookup or summary that matches fewer base rows than this is reported as a caution.
LOW_MATCH_SHARE = 0.9
MAX_SUMMARIZED_MEASURES = 8
MAX_LOOKUP_DEPTH = 2
_GENERIC_KEYS = frozenset({"id", "key", "code", "no", "num", "number", "uid", "uuid", "ref"})


class TableRelationError(ValueError):
    """The files cannot be combined into one table; ``code`` names the reason for translated messages."""

    def __init__(self, code: str, message: str, **values: Any):
        super().__init__(message)
        self.code = code
        self.values = values


@dataclass(frozen=True)
class Relation:
    """``child.child_columns`` hold values of the unique key ``parent.parent_columns``."""

    child: str
    child_columns: Tuple[str, ...]
    parent: str
    parent_columns: Tuple[str, ...]
    coverage: float
    one_to_one: bool
    matched_by: str  # "name", "values" or "names" (a key of several columns, linked by equal names)

    @property
    def child_column(self) -> str:
        return " + ".join(self.child_columns)

    @property
    def parent_column(self) -> str:
        return " + ".join(self.parent_columns)

    @property
    def link(self) -> str:
        return f"{self.child}.{self.child_column} = {self.parent}.{self.parent_column}"

    def as_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.update(child_columns=list(self.child_columns), parent_columns=list(self.parent_columns), link=self.link)
        return data


@dataclass
class Assembly:
    frame: pd.DataFrame
    report: Dict[str, Any]


def table_names(filenames: Iterable[str]) -> List[str]:
    """Short, distinct table names from file names ("Customers 2024.xlsx" -> "customers_2024")."""
    names: List[str] = []
    for filename in filenames:
        stem = re.sub(r"[^0-9a-zA-Zа-яА-ЯёЁ]+", "_", PurePath(str(filename)).stem).strip("_").lower() or "table"
        name, number = stem, 2
        while name in names:
            name, number = f"{stem}_{number}", number + 1
        names.append(name)
    return names


def _norm(name: Any) -> str:
    return re.sub(r"[^0-9a-zа-яё]+", "", str(name).lower())


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "ches", "shes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def _table_stems(table: str) -> set:
    words = [word for word in re.split(r"[^0-9a-zа-яё]+", table.lower()) if word and not word.isdigit()]
    if not words:
        return set()
    last = words[-1]
    return {_norm(last), _norm(_singular(last)), _norm("".join(words)), _norm(_singular("".join(words)))}


_KEY_TERMS = frozenset({"id", "key", "code", "ref", "uuid", "guid", "identifier", "number", "no"})


def _key_like_name(column: Any) -> bool:
    return is_identifier_name(column) or bool(column_terms(column) & _KEY_TERMS)


def _named_link(child_column: Any, parent_column: Any, parent: str) -> bool:
    """Whether the names say ``child_column`` refers to ``parent.parent_column``."""
    child, key = _norm(child_column), _norm(parent_column)
    if not child or not key:
        return False
    stems = _table_stems(parent)
    if child == key:
        # "id" in two tables names two different things; "customer_id" in both names one.
        return key not in _GENERIC_KEYS
    if key in _GENERIC_KEYS:
        return any(child in (stem + key, stem) for stem in stems)
    # parent "customer_id" <- child "customer"; parent "customer" <- child "customer_id"
    return any(child == key + suffix or key == child + suffix for suffix in _GENERIC_KEYS)


def key_values(series: pd.Series) -> Optional[pd.Series]:
    """Values as comparable text keys, or None when the column cannot be a key (decimals, dates, flags)."""
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return None
    if pd.api.types.is_numeric_dtype(series):
        present = series.dropna()
        if present.empty or not (present == present.round()).all():
            return None
        return series.map(lambda value: None if pd.isna(value) else str(int(value)))
    return series.map(lambda value: None if pd.isna(value) else (str(value).strip() or None))


# Row numbers written by the tool that saved the file: unique in every table, so they link nothing.
_ROW_NUMBER_NAMES = frozenset({"rownames", "rowname", "unnamed0", "index", "rowid", "rownumber", "row", "n"})


def _row_number_column(column: Any) -> bool:
    return _norm(column) in _ROW_NUMBER_NAMES


def composite_keys(frame: pd.DataFrame, columns: Iterable[Any]) -> Optional[pd.Series]:
    """One text key per row from one or several key columns; empty when any part is empty."""
    parts = []
    for column in columns:
        keys = key_values(frame[column])
        if keys is None:
            return None
        parts.append(keys)
    if len(parts) == 1:
        return parts[0]
    joined = pd.concat(parts, axis=1)
    complete = joined.notna().all(axis=1)
    return joined.astype(object).where(joined.notna(), "").agg("\x1f".join, axis=1).where(complete, None)


def _unique_key(column: Any, series: pd.Series) -> Optional[pd.Series]:
    if _row_number_column(column):
        return None
    keys = key_values(series)
    if keys is None:
        return None
    present = keys.dropna()
    if len(present) < 2 or len(present) < 0.95 * len(keys) or present.duplicated().any():
        return None
    return keys


def find_relations(tables: Mapping[str, pd.DataFrame]) -> List[Relation]:
    """Every link child.column -> parent.unique key, at most one per pair of tables (the best one)."""
    unique_keys: Dict[Tuple[str, Any], pd.Series] = {}
    for name, frame in tables.items():
        for column in frame.columns:
            keys = _unique_key(column, frame[column])
            if keys is not None:
                unique_keys[(name, column)] = keys
    best: Dict[frozenset, Relation] = {}
    for (parent, parent_column), parent_keys in unique_keys.items():
        known = set(parent_keys.dropna())
        for child, frame in tables.items():
            if child == parent:
                continue
            for child_column in frame.columns:
                if _row_number_column(child_column):
                    continue
                named = _named_link(child_column, parent_column, parent)
                text_keys = not pd.api.types.is_numeric_dtype(frame[child_column])
                if not named and not (text_keys and _key_like_name(child_column) and _key_like_name(parent_column)):
                    continue
                child_keys = key_values(frame[child_column])
                if child_keys is None:
                    continue
                present = child_keys.dropna()
                if len(present) < 2 or len(present) < 0.5 * len(child_keys):
                    continue
                coverage = float(present.isin(known).mean())
                if named:
                    if coverage < MIN_NAMED_COVERAGE:
                        continue
                elif coverage < MIN_VALUE_COVERAGE or present.nunique() < MIN_VALUE_DISTINCT:
                    continue
                relation = Relation(
                    child=child, child_columns=(str(child_column),), parent=parent, parent_columns=(str(parent_column),),
                    coverage=round(coverage, 4), one_to_one=not present.duplicated().any(),
                    matched_by="name" if named else "values",
                )
                pair = frozenset((child, parent))
                current = best.get(pair)
                if current is None or _rank(relation, tables) > _rank(current, tables):
                    best[pair] = relation
    names = list(tables)
    for parent, child in ((a, b) for a in names for b in names if a != b):
        if frozenset((child, parent)) not in best:
            relation = _composite_relation(child, tables[child], parent, tables[parent])
            if relation is not None:
                best[frozenset((child, parent))] = relation
    return sorted(best.values(), key=lambda item: (item.child, item.parent))


MAX_KEY_PARTS = 3
MAX_SHARED_KEY_COLUMNS = 8


def _composite_relation(child: str, child_frame: pd.DataFrame, parent: str, parent_frame: pd.DataFrame) -> Optional[Relation]:
    """A key of 2-3 columns with the same names in both tables (year + team, date + store)."""
    shared = [
        column for column in parent_frame.columns
        if column in child_frame.columns and not _row_number_column(column)
        and key_values(parent_frame[column]) is not None and key_values(child_frame[column]) is not None
    ][:MAX_SHARED_KEY_COLUMNS]
    for size in range(2, MAX_KEY_PARTS + 1):
        found = []
        for columns in combinations(shared, size):
            parent_keys = composite_keys(parent_frame, columns)
            present = parent_keys.dropna()
            if len(present) < 2 or len(present) < 0.95 * len(parent_keys) or present.duplicated().any():
                continue
            child_keys = composite_keys(child_frame, columns).dropna()
            if len(child_keys) < 2:
                continue
            coverage = float(child_keys.isin(set(present)).mean())
            if coverage >= MIN_NAMED_COVERAGE:
                found.append((coverage, columns, not child_keys.duplicated().any()))
        if found:
            coverage, columns, one_to_one = max(found, key=lambda item: item[0])
            names = tuple(str(column) for column in columns)
            return Relation(child=child, child_columns=names, parent=parent, parent_columns=names,
                            coverage=round(coverage, 4), one_to_one=one_to_one, matched_by="names")
    return None


def _rank(relation: Relation, tables: Mapping[str, pd.DataFrame]) -> Tuple:
    # Prefer a link by name, then many rows -> one, then the larger table as the child, then coverage.
    return (
        relation.matched_by == "name",
        not relation.one_to_one,
        len(tables[relation.child]) >= len(tables[relation.parent]),
        relation.coverage,
    )


_WORD = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)
_PER = re.compile(
    r"(?:\bper|\beach|\bevery|\bwhich|на\s+(?:одного|каждого)?|кажд(?:ый|ого|ому|ая|ую)|как(?:ие|ой|ая|их))\s+([a-zа-яё]+)",
    re.IGNORECASE,
)


def _mention_position(question: str, column: Any) -> Optional[int]:
    """Where the question first names the column: its name, or a word it starts with ("churn" -> "churned")."""
    positions = []
    for alias in column_aliases(str(column)):
        if prompt_contains_alias(question, alias):
            match = re.search(re.escape(alias), question, flags=re.IGNORECASE)
            if match:
                positions.append(match.start())
    name = _norm(column)
    for match in _WORD.finditer(question):
        word = match.group(0).lower()
        if len(word) >= 4 and name.startswith(word) and len(name) - len(word) <= 3:
            positions.append(match.start())
    return min(positions) if positions else None


def _unit_table(question: str, tables: Iterable[str]) -> Optional[str]:
    """A table named as the unit of the question: "per customer", "which customers", "каждого клиента"."""
    for match in _PER.finditer(question):
        word = _norm(_singular(match.group(1).lower()))
        for table in tables:
            if word and word in {_norm(_singular(stem)) for stem in _table_stems(table)}:
                return table
    return None


def choose_base(
    tables: Mapping[str, pd.DataFrame],
    relations: List[Relation],
    *,
    grain: Optional[str] = None,
    question: str = "",
) -> Tuple[str, str]:
    """The table whose rows become the analysis rows, and why."""
    if grain:
        if grain not in tables:
            raise TableRelationError("unknown_table", f"There is no table named “{grain}”.", table=grain)
        return grain, "requested"
    unit = _unit_table(question, tables) if question else None
    if unit is not None:
        return unit, "question"
    keys = {(item.child, column) for item in relations for column in item.child_columns} | {
        (item.parent, column) for item in relations for column in item.parent_columns}
    owners: Dict[str, List[str]] = {}
    for name, frame in tables.items():
        for column in frame.columns:
            if (name, str(column)) not in keys:
                owners.setdefault(_norm(column), []).append(name)
    named: List[Tuple[int, str]] = []
    for name, frame in tables.items():
        for column in frame.columns:
            if (name, str(column)) in keys or len(owners.get(_norm(column), [])) != 1:
                continue
            position = _mention_position(question, column) if question else None
            if position is not None:
                named.append((position, name))
    if named:
        return min(named)[1], "question"
    referenced = {item.parent for item in relations if not item.one_to_one}
    facts = [name for name in tables if name not in referenced and any(item.child == name for item in relations)]
    pool = facts or list(tables)
    return max(pool, key=lambda name: (len(tables[name]), -list(tables).index(name))), "fact_table"


def _measure_columns(frame: pd.DataFrame, skip: set) -> List[str]:
    measures = []
    for column in frame.columns:
        series = frame[column]
        if (str(column) in skip or is_identifier_name(column) or _row_number_column(column)
                or pd.api.types.is_bool_dtype(series)):
            continue
        if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > 2:
            measures.append(str(column))
    return measures[:MAX_SUMMARIZED_MEASURES]


def _date_column(frame: pd.DataFrame, skip: set, *, typed_only: bool = False) -> Optional[str]:
    for column in frame.columns:
        if str(column) not in skip and pd.api.types.is_datetime64_any_dtype(frame[column]):
            return str(column)
    if typed_only:
        return None
    for column in frame.columns:
        if str(column) in skip or not is_temporal_name(column) or pd.api.types.is_numeric_dtype(frame[column]):
            continue
        parsed = pd.to_datetime(frame[column], errors="coerce")
        if parsed.notna().mean() >= 0.9:
            return str(column)
    return None


def _free_name(name: str, taken: set) -> str:
    candidate, number = name, 2
    while candidate in taken:
        candidate, number = f"{name} ({number})", number + 1
    taken.add(candidate)
    return candidate


def _history_before(tables: Mapping[str, pd.DataFrame], base: Optional[str], cutoff: str):
    """Restrict joined histories before inferring keys, multiplicity or measures."""
    try:
        boundary = pd.Timestamp(validate_forecast_date(cutoff), tz="UTC")
    except ValueError as error:
        raise TableRelationError("invalid_cutoff", "Use a valid ISO decision date.") from error
    if base not in tables:
        raise TableRelationError("cutoff_base", "Choose the prediction table first.")

    selected = {}
    history = []
    for name, frame in tables.items():
        keep = pd.Series(True, index=frame.index)
        dates = {}
        for column, values in frame.items():
            # Accept precise calendar dates only. Numbers such as Unix timestamps
            # must not silently turn into nanoseconds since 1970.
            named = (column_terms(column) & {"date", "datetime", "timestamp", "time", "дата", "время"}
                     or str(column).lower().endswith("_at"))
            timestamp = pd.api.types.is_datetime64_any_dtype(values)
            if not timestamp:
                if pd.api.types.is_numeric_dtype(values) and not named:
                    continue
                text = values.astype("string").str.strip()
                iso = text.str.match(r"^\d{4}-\d\d-\d\d(?:$|[ T])", na=False)
                if not named and not text.str.match(
                    r"^(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})(?:$|[ T])", na=False
                ).any():
                    continue
                values = text.where(iso)
            parsed = pd.to_datetime(values, format="ISO8601", errors="coerce", utc=True)
            if parsed.isna().any():
                raise TableRelationError("invalid_history_date", "Incomplete or invalid date column.",
                                         table=name, column=str(column))
            dates[str(column)] = parsed
            keep &= parsed.lt(boundary)

        if name == base and not keep.all():
            raise TableRelationError("late_base", "The prediction table contains later dates.", table=name)
        current = frame.loc[keep].copy()
        for column, parsed in dates.items():
            current[column] = parsed.loc[keep]
        selected[name] = current
        history.append({"table": name, "columns": list(dates), "used": len(current),
                        "excluded": len(frame) - len(current)})
    return selected, {"before": cutoff, "timezone": "UTC", "tables": history}


def assemble(
    tables: Mapping[str, pd.DataFrame],
    *,
    grain: Optional[str] = None,
    question: str = "",
    cutoff: Optional[str] = None,
) -> Assembly:
    """Combine related tables into one table at the chosen grain, with a full account of how."""
    tables = {str(name): frame for name, frame in tables.items()}
    if len(tables) < 2:
        raise TableRelationError("too_few", "Combining needs at least two tables.")
    if len(tables) > MAX_TABLES:
        raise TableRelationError("too_many", f"Upload at most {MAX_TABLES} related files at once.", limit=MAX_TABLES)
    snapshot = None
    if cutoff is not None:
        tables, snapshot = _history_before(tables, grain, cutoff)
    relations = find_relations(tables)
    if not relations:
        if snapshot:
            raise TableRelationError("no_history", "No related history before the decision date.")
        raise TableRelationError(
            "no_key",
            "The files share no key column. Give the linking column the same name in both files "
            "(for example “customer_id”), or upload one file.",
        )
    base, reason = choose_base(tables, relations, grain=grain, question=question)
    frame = tables[base].copy()
    taken = {str(column) for column in frame.columns}
    warnings: List[str] = []
    lookups: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    used = {base}

    # Many rows -> one: columns of the tables the base points to (and those they point to).
    frontier = [(base, 0)]
    # Where each column of a looked-up table now lives in the analysis table (it may be renamed).
    placed: Dict[Tuple[str, str], str] = {(base, str(column)): str(column) for column in frame.columns}
    while frontier:
        table, depth = frontier.pop(0)
        if depth >= MAX_LOOKUP_DEPTH:
            continue
        for relation in relations:
            if relation.child != table or relation.parent in used:
                continue
            parent = tables[relation.parent]
            in_frame = [placed.get((table, column)) for column in relation.child_columns]
            if any(column is None for column in in_frame):
                continue
            child_keys = composite_keys(frame, in_frame)
            parent_keys = composite_keys(parent, relation.parent_columns)
            if child_keys is None or parent_keys is None:
                continue
            lookup = parent.drop(columns=list(relation.parent_columns))
            lookup.index = parent_keys
            added = []
            for column in lookup.columns:
                name = _free_name(str(column) if str(column) not in taken else f"{relation.parent} {column}", taken)
                frame[name] = child_keys.map(lookup[column]).to_numpy()
                added.append(name)
                placed[(relation.parent, str(column))] = name
            matched = float(child_keys.isin(set(parent_keys.dropna())).mean()) if len(frame) else 0.0
            lookups.append({
                "table": relation.parent,
                "on": relation.link,
                "columns": added,
                "matched_share": round(matched, 4),
            })
            if matched < LOW_MATCH_SHARE:
                warnings.append({
                    "code": "low_match", "table": relation.parent, "share": round(matched, 4),
                    "text": f"Only {matched:.0%} of the rows found a match in “{relation.parent}”; "
                            "the rest have empty values for its columns.",
                })
            used.add(relation.parent)
            frontier.append((relation.parent, depth + 1))

    # One -> many: rows of the tables that point to the base, summarized per base row.
    for relation in relations:
        if relation.parent != base or relation.child in used:
            continue
        child = tables[relation.child]
        base_keys = composite_keys(frame, relation.parent_columns)
        child_keys = composite_keys(child, relation.child_columns)
        if base_keys is None or child_keys is None:
            continue
        if relation.one_to_one:
            lookup = child.drop(columns=list(relation.child_columns))
            lookup = lookup[child_keys.notna().to_numpy()]
            lookup.index = child_keys.dropna()
            added = []
            for column in lookup.columns:
                name = _free_name(str(column) if str(column) not in taken else f"{relation.child} {column}", taken)
                frame[name] = base_keys.map(lookup[column]).to_numpy()
                added.append(name)
            lookups.append({
                "table": relation.child,
                "on": relation.link,
                "columns": added,
                "matched_share": round(float(base_keys.isin(set(child_keys.dropna())).mean()), 4),
            })
            used.add(relation.child)
            continue
        skip = {column for item in relations if item.child == relation.child for column in item.child_columns}
        groups = child.groupby(child_keys.to_numpy(), dropna=True)
        columns: List[Dict[str, str]] = []
        # Plain names a question can use: "orders", "total amount", "average amount".
        count_name = _free_name(relation.child if relation.child not in taken else f"{relation.child} count", taken)
        frame[count_name] = base_keys.map(groups.size()).fillna(0).astype(int).to_numpy()
        columns.append({"name": count_name, "meaning": f"number of “{relation.child}” rows"})
        for measure in _measure_columns(child, skip):
            values = pd.to_numeric(child[measure], errors="coerce")
            totals = values.groupby(child_keys.to_numpy(), dropna=True)
            total = f"total {measure}"
            total_name = _free_name(total if total not in taken else f"total {relation.child} {measure}", taken)
            # No orders contribute zero. Orders with unknown amounts have an unknown total.
            amounts = base_keys.map(totals.sum(min_count=1))
            frame[total_name] = amounts.mask(frame[count_name].eq(0).to_numpy(), 0).to_numpy()
            columns.append({"name": total_name, "meaning": f"sum of “{measure}”"})
            mean = f"average {measure}"
            mean_name = _free_name(mean if mean not in taken else f"average {relation.child} {measure}", taken)
            frame[mean_name] = base_keys.map(totals.mean()).to_numpy()
            columns.append({"name": mean_name, "meaning": f"average of “{measure}”"})
        date = _date_column(child, skip, typed_only=bool(snapshot))
        if date is not None:
            dates = pd.to_datetime(child[date], errors="coerce")
            reference = pd.Timestamp(cutoff, tz="UTC") if snapshot else dates.max()
            last = dates.groupby(child_keys.to_numpy(), dropna=True).max()
            recency_name = _free_name(f"days since last {_singular(relation.child)}", taken)
            frame[recency_name] = base_keys.map((reference - last).dt.days).to_numpy()
            columns.append({"name": recency_name, "meaning": f"days from the last “{date}” to {reference.date()}"})
            if not snapshot:
                warnings.append({
                    "code": "leak", "table": relation.child, "date": str(reference.date()),
                    "text": f"The summaries of “{relation.child}” use all its rows up to {reference.date()}. If the "
                            "outcome you predict happened earlier, rows after it leak the answer: keep only rows "
                            "before the decision date.",
                })
        orphans = int((~child_keys.dropna().isin(set(base_keys.dropna()))).sum())
        summaries.append({
            "table": relation.child,
            "on": relation.link,
            "columns": columns,
            "rows_without_match": orphans,
        })
        if orphans:
            warnings.append({
                "code": "orphans", "table": relation.child, "count": orphans, "base": base,
                "text": f"{orphans} rows of “{relation.child}” point to no row of “{base}” and are not counted.",
            })
        used.add(relation.child)

    unconnected = [name for name in tables if name not in used]
    if snapshot and len(used) == 1:
        raise TableRelationError("no_history", "No related history before the decision date.")
    if unconnected:
        warnings.append({
            "code": "unconnected", "tables": unconnected,
            "text": "Not linked to the analysis rows and left out: " + ", ".join(f"“{name}”" for name in unconnected) + ".",
        })
    report = {
        "contract": CONTRACT,
        "tables": [{"name": name, "rows": int(len(item)), "columns": int(item.shape[1])} for name, item in tables.items()],
        "relations": [item.as_dict() for item in relations],
        "base": base,
        "base_reason": reason,
        "rows": int(len(frame)),
        "lookups": lookups,
        "summaries": summaries,
        "unconnected": unconnected,
        "warnings": warnings,
    }
    if snapshot:
        report["snapshot"] = snapshot
    return Assembly(frame=frame.reset_index(drop=True), report=report)
