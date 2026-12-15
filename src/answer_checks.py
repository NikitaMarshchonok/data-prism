"""Before an answer is shown: does the data behind it hold up, and which limit must stand next to it?

``src.question_check`` asks whether the question fits the table.  This module looks at the data
behind the answer, the way a careful analyst does before saying a result out loud:

stop (no answer):
* ``measure_missing``: most values of the measure the question names are empty;
* ``measure_constant``: the measure never changes, so nothing can explain or differ in it;
* ``target_one_class``: the outcome to predict has one value only.

limit (an answer, and its limit next to it); ``replace`` means the limit is the headline, because
the plain answer would mislead without it:
* ``target_leak`` (replace): a column predicts the outcome almost perfectly on its own, so it is
  most likely recorded after the outcome; the prediction is rerun without it;
* ``influential_point`` (replace): one row makes the link; with and without it the result differs;
* ``mixed_scale`` (replace): one group's values are dozens of times the others', as if written in
  other units (cents, thousands);
* ``third_factor`` (replace): a third column reverses the comparison: overall one way, compared
  within the groups of the third column the other way (Simpson's paradox); only for an overall gap of at least
  two standard errors;
* ``causal_question`` (note): the question asks for a cause, the data is observational, so the
  answer is a link, not a cause.

Every function returns plain values (column names, numbers); the texts are written by
``vibedash.question_gate``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

MISSING_STOP = 0.70
LEAK_AUC = 0.98
LEAK_MIN_ROWS = 40
INFLUENCE_DELTA = 0.3
INFLUENCE_MIN_ROWS = 8
SCALE_RATIO = 50.0
# Unit slips move a whole group by a conversion factor (cents, grams, thousands, seconds, bytes).
UNIT_FACTORS = (60.0, 100.0, 1000.0, 1024.0, 3600.0, 10000.0, 86400.0, 1e6)
UNIT_FACTOR_TOLERANCE = 1.25
SCALE_MIN_ROWS = 5
STRATUM_MIN_ROWS = 10
MAX_STRATUM_LEVELS = 10
REPLACING = frozenset({"target_leak", "influential_point", "mixed_scale", "third_factor"})

# "does X cause Y", "because of", "из-за", "приводит к": a question about a cause.
_CAUSAL = re.compile(
    r"\bcaus(?:e|es|ed|ing)\b|\bbecause\s+of\b|\blead(?:s)?\s+to\b|\bresult(?:s)?\s+in\b|\bmakes?\s+\w+\s+(?:grow|rise|fall)|"
    r"\bиз-за\b|\bвызыва\w*|\bприводит\s+к|\bприводят\s+к|\bвследствие\b|\bблагодаря\b|\bпричин\w*",
    re.IGNORECASE,
)
_WHY = re.compile(r"\bwhy\b|\bпочему\b|\bwhat\s+caused\b|\bиз-за\s+чего\b", re.IGNORECASE)


def item(code: str, **values: Any) -> Dict[str, Any]:
    kind = "stop" if code in {"measure_missing", "measure_constant", "target_one_class"} else "limit"
    return {"code": code, "kind": kind, "replace": code in REPLACING, "values": values, "options": []}


def asks_for_cause(question: str) -> bool:
    """A yes/no question about a cause ("does X cause Y", "из-за X растёт Y"), not "why did X change"."""
    return bool(_CAUSAL.search(question or "")) and not _WHY.search(question or "")


# ------------------------------------------------------------------ the measure itself

def measure_items(frame: pd.DataFrame, columns: Iterable[str]) -> List[Dict[str, Any]]:
    """Stops for a named measure that is mostly empty or never changes."""
    found: List[Dict[str, Any]] = []
    for column in columns:
        if column not in frame.columns:
            continue
        series = frame[column]
        rows = len(series)
        missing = float(series.isna().mean()) if rows else 0.0
        if rows and missing >= MISSING_STOP:
            found.append(item("measure_missing", column=column, share=round(missing, 3),
                              present=int(series.notna().sum()), rows=rows))
            continue
        if series.dropna().nunique() == 1:
            found.append(item("measure_constant", column=column, value=_plain(series.dropna().iloc[0])))
    return found


def _plain(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value if isinstance(value, (int, float, str)) else str(value)


# ------------------------------------------------------------------ prediction

def _auc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve of one column for a yes/no outcome, by ranks (ties share ranks)."""
    ranks = pd.Series(score).rank().to_numpy()
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return 0.5
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def leak_columns(frame: pd.DataFrame, target: str, roles: Mapping[str, str]) -> List[Dict[str, Any]]:
    """Columns that tell a yes/no outcome almost perfectly on their own (AUC >= 0.98).

    Real drivers of an outcome are rarely that clean; a column that is (almost) always empty or zero
    for one class and filled for the other is usually written after the outcome happened
    (a cancellation reason, days in collections).
    """
    if target not in frame.columns:
        return []
    outcome = frame[target]
    present = outcome.notna()
    if present.sum() < LEAK_MIN_ROWS or outcome[present].nunique() != 2:
        return []
    levels = sorted(outcome[present].unique(), key=str)
    positive = (outcome[present] == levels[-1]).to_numpy()
    found = []
    for column in frame.columns:
        if column == target or roles.get(str(column)) in {"identifier", "temporal"}:
            continue
        series = frame.loc[present, column]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            values = series.astype(float).fillna(series.astype(float).median() if series.notna().any() else 0.0)
            score = values.to_numpy()
        else:
            # A category: the share of the positive class in each value, as a score.
            text = series.astype(str).where(series.notna(), "<empty>")
            if text.nunique() > 50:
                continue
            score = text.map(pd.Series(positive, index=text.index).groupby(text).mean()).to_numpy()
        auc = _auc(score, positive)
        strength = max(auc, 1 - auc)
        if strength >= LEAK_AUC:
            found.append({"column": str(column), "auc": round(strength, 3)})
    return found


def target_items(frame: pd.DataFrame, target: Optional[str]) -> List[Dict[str, Any]]:
    if not target or target not in frame.columns:
        return []
    values = frame[target].dropna()
    if len(values) and values.nunique() == 1:
        return [item("target_one_class", column=target, value=_plain(values.iloc[0]))]
    return []


# ------------------------------------------------------------------ a link between two measures

def influence_item(frame: pd.DataFrame, x: str, y: str) -> Optional[Dict[str, Any]]:
    """One row that makes a correlation: r with all rows and without the most influential one."""
    if x not in frame.columns or y not in frame.columns:
        return None
    pair = frame[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pair) < INFLUENCE_MIN_ROWS or pair[x].nunique() < 3 or pair[y].nunique() < 3:
        return None
    with np.errstate(all="ignore"):
        r_all = float(pair[x].corr(pair[y]))
        if not np.isfinite(r_all):
            return None
        # Cook's distance of a straight line through the points.
        X = np.column_stack([np.ones(len(pair)), pair[x].to_numpy(float)])
        values = pair[y].to_numpy(float)
        beta, *_ = np.linalg.lstsq(X, values, rcond=None)
        residual = values - X @ beta
        hat = np.einsum("ij,jk,ik->i", X, np.linalg.pinv(X.T @ X), X)
        mse = float(residual @ residual) / max(len(pair) - 2, 1)
        if mse <= 0:
            return None
        cook = residual ** 2 / (2 * mse) * hat / np.clip((1 - hat) ** 2, 1e-12, None)
        # A far point that sits near the line it pulls has a small residual: look at the most leveraged rows too.
        suspects = set(np.argsort(-np.nan_to_num(cook))[:5]) | set(np.argsort(-hat)[:5])
        deltas = {}
        for position in suspects:
            rest = pair.drop(pair.index[position])
            r = float(rest[x].corr(rest[y]))
            if np.isfinite(r):
                deltas[int(position)] = r
    if not deltas:
        return None
    position = max(deltas, key=lambda index: abs(r_all - deltas[index]))
    r_rest = deltas[position]
    # Either the link itself moves, or a near-perfect link ("tied by a formula") is near-perfect only with that row:
    # without it ten times more of the variation is left unexplained.
    unexplained_all, unexplained_rest = 1 - r_all ** 2, 1 - r_rest ** 2
    formula_by_one_row = unexplained_rest >= 0.02 and unexplained_rest >= 10 * max(unexplained_all, 1e-12)
    if abs(r_all - r_rest) >= INFLUENCE_DELTA or (abs(r_all) >= 0.3 and np.sign(r_all) != np.sign(r_rest)) \
            or formula_by_one_row:
        row = pair.index[position]
        return item("influential_point", x=x, y=y, row=int(row) + 1 if isinstance(row, (int, np.integer)) else str(row),
                    r_all=round(r_all, 2), r_rest=round(r_rest, 2),
                    x_value=_plain(pair.loc[row, x]), y_value=_plain(pair.loc[row, y]))
    return None


# ------------------------------------------------------------------ a measure compared across groups

def scale_item(frame: pd.DataFrame, measure: str, group: str) -> Optional[Dict[str, Any]]:
    """One group's values dozens of times the others': probably other units, not a real difference."""
    if measure not in frame.columns or group not in frame.columns:
        return None
    values = pd.to_numeric(frame[measure], errors="coerce")
    table = pd.DataFrame({"g": frame[group], "v": values}).dropna()
    sizes = table.groupby("g")["v"].size()
    table = table[table["g"].isin(sizes[sizes >= SCALE_MIN_ROWS].index)]
    if table["g"].nunique() < 2 or (table["v"] <= 0).mean() > 0.05:
        return None
    medians = table.groupby("g")["v"].median()
    medians = medians[medians > 0]
    if len(medians) < 2:
        return None
    high, low = medians.idxmax(), medians.idxmin()
    ratio = float(medians[high] / medians[low])
    if ratio < SCALE_RATIO:
        return None
    # A real gap (planets found by imaging orbit thousands of times longer) is any size; a unit slip is
    # close to a conversion factor.
    if not any(1 / UNIT_FACTOR_TOLERANCE <= ratio / factor <= UNIT_FACTOR_TOLERANCE for factor in UNIT_FACTORS):
        return None
    # Other units leave the shape alone: the spread relative to the level is alike in both groups.
    spread = table.groupby("g")["v"].agg(lambda part: float(part.std(ddof=0) / part.median()) if part.median() else np.nan)
    if not (np.isfinite(spread[high]) and np.isfinite(spread[low])) or \
            max(spread[high], spread[low]) > 3 * max(min(spread[high], spread[low]), 1e-9):
        return None
    return item("mixed_scale", measure=measure, group=group, high=str(high), low=str(low), ratio=round(ratio))


# ------------------------------------------------------------------ a third column that reverses the comparison

def _difference(table: pd.DataFrame) -> Optional[float]:
    means = table.groupby("factor")["outcome"].mean()
    return None if len(means) != 2 else float(means.iloc[1] - means.iloc[0])


def _standard_error(table: pd.DataFrame) -> float:
    groups = [part["outcome"] for _, part in table.groupby("factor")]
    return float(np.sqrt(sum(part.var(ddof=1) / len(part) for part in groups if len(part) > 1)))


def third_factor_item(frame: pd.DataFrame, outcome: str, factor: str,
                      candidates: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Overall the two groups of ``factor`` differ one way; compared within the levels of another column, the other way."""
    if outcome not in frame.columns or factor not in frame.columns:
        return None
    base = frame[[outcome, factor]].copy()
    base.columns = ["outcome", "factor"]
    base["outcome"] = pd.to_numeric(base["outcome"], errors="coerce")
    if base["factor"].nunique(dropna=True) != 2 or base["outcome"].nunique(dropna=True) < 2:
        return None
    levels = sorted(base["factor"].dropna().unique(), key=str)
    base["factor"] = base["factor"].map({levels[0]: 0, levels[1]: 1})
    overall = _difference(base.dropna())
    if overall is None or overall == 0 or abs(overall) < 2 * _standard_error(base.dropna()):
        return None  # an overall gap that is only noise has nothing for a third column to explain
    for column in candidates:
        if column in {outcome, factor} or column not in frame.columns:
            continue
        strata = frame[column]
        if not 2 <= strata.nunique(dropna=True) <= MAX_STRATUM_LEVELS:
            continue
        table = base.assign(stratum=strata).dropna()
        within, weights = [], []
        for _, part in table.groupby("stratum"):
            counts = part["factor"].value_counts()
            if len(counts) < 2 or counts.min() < STRATUM_MIN_ROWS:
                continue
            difference = _difference(part)
            if difference is not None:
                within.append(difference)
                weights.append(len(part))
        if len(within) < 2:
            continue
        # The comparison adjusted for the column (the size-weighted gap within its levels) points the other way.
        pooled = float(np.average(within, weights=weights))
        if np.sign(pooled) == -np.sign(overall) and abs(pooled) >= 0.1 * abs(overall):
            return item("third_factor", outcome=outcome, factor=factor, stratum=str(column),
                        high=str(levels[1]), low=str(levels[0]),
                        overall=round(overall, 3), within=round(pooled, 3))
    return None


def causal_item(question: str, task: Optional[str]) -> Optional[Dict[str, Any]]:
    if task not in {"experiment"} and asks_for_cause(question):
        return item("causal_question")
    return None
