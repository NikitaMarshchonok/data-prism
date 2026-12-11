"""Test relationships in one dated series without assuming independent rows.

A daily table of revenue, visitors and promotion days is the most common
business file, and its rows are not independent: neighbouring days resemble
each other, and trends, the yearly season and the weekly rhythm move many
columns together.  Ordinary Pearson or Welch tests on such rows report far
too many discoveries (two unrelated growing series correlate strongly).

This module prepares a design that tolerates that dependence:

1. The time axis is cut into contiguous windows (weeks, months, quarters or
   years).  One fixed effect per window removes everything slow that the
   columns share: level shifts, long trends, the season.
2. Inside a window, a smooth global trend (cubic in time), the yearly
   season (month of year, or three yearly harmonics) and the day of week
   enter as nuisance columns, so a relationship has to hold between days
   of the same window that are comparable on these patterns.
3. Uncertainty is clustered by window: rows of one window may be
   correlated in any way, and windows are treated as approximately
   independent.  With a fixed number of long contiguous windows this is
   valid for weakly dependent series (Bester, Conley and Hansen, 2011); CR2
   errors with Bell-McCaffrey degrees of freedom keep it honest with as few
   as eight windows.

The window grain is the coarsest one that still yields at least twelve
windows holding four or more time points; eight windows are the minimum.
Shorter histories are not tested.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


MIN_WINDOWS = 8
TARGET_WINDOWS = 12
MIN_POINTS_PER_WINDOW = 4
MIN_COVERED_SHARE = 0.9
_FREQUENCY = {"day": "D", "week": "W-SUN", "month": "M", "quarter": "Q", "year": "Y"}
# Window grains worth trying for each time resolution, finest first.
_GRAINS = {
    "sub-daily": ("day", "week", "month", "quarter", "year"),
    "daily": ("week", "month", "quarter", "year"),
    "weekly": ("month", "quarter", "year"),
    "monthly": ("year",),
    "quarterly": ("year",),
}
_TREND_DEGREE = 3
_YEARLY_HARMONICS = 3


def series_windows(dataframe: pd.DataFrame, time_column: Any) -> Optional[Dict[str, Any]]:
    """Return the window design for a dated table, or ``None`` if the history is too short."""
    records = record_windows(dataframe, time_column)
    if records is not None:
        return records
    times = _times(dataframe[time_column])
    if times is None:
        return None
    present = times.notna().to_numpy()
    if present.sum() < max(2, 0.5 * len(dataframe)):
        return None
    dated = times[present]
    resolution = _resolution(dated)
    if resolution is None:
        return None
    chosen = None
    for grain in reversed(_GRAINS[resolution]):
        labels = dated.dt.to_period(_FREQUENCY[grain])
        codes, uniques = pd.factorize(labels, sort=True)
        points = pd.Series(dated.to_numpy()).groupby(codes).nunique()
        usable = points[points >= MIN_POINTS_PER_WINDOW]
        covered = float(np.isin(codes, usable.index.to_numpy()).mean())
        if covered < MIN_COVERED_SHARE:
            continue
        candidate = (grain, codes, len(uniques), len(usable), float(usable.median()) if len(usable) else 0.0)
        if len(usable) >= TARGET_WINDOWS:
            chosen = candidate
            break
        if len(usable) >= MIN_WINDOWS and chosen is None:
            chosen = candidate
    if chosen is None:
        return None
    grain, codes, window_count, usable_count, median_points = chosen
    full = np.full(len(dataframe), -1, dtype=np.int64)
    full[present] = codes
    nuisance, patterns = _nuisance(dated, resolution, grain, codes)
    matrix = np.zeros((len(dataframe), nuisance.shape[1]))
    matrix[present] = nuisance
    matrix = pd.DataFrame(matrix, index=dataframe.index)
    points = times.dt.floor("D") if resolution == "sub-daily" else times
    return {
        "codes": pd.Series(full, index=dataframe.index),
        "points": points,
        "time_column": str(time_column),
        "resolution": resolution,
        "grain": grain,
        "windows": int(window_count),
        "usable_windows": int(usable_count),
        "median_points_per_window": median_points,
        "rows_without_time": int((~present).sum()),
        "nuisance": matrix,
        "patterns": patterns,
    }


MIN_RECORDS_PER_YEAR = 10


def record_windows(dataframe: pd.DataFrame, time_column: Any) -> Optional[Dict[str, Any]]:
    """Window design for records that carry a year: planets by discovery year, films by release year.

    Such rows are not one series: each year holds many separate records.  Rows are compared within the
    same year (one fixed effect per year absorbs everything that changes between years) and uncertainty
    is clustered by year.  Used only when a typical year holds at least ``MIN_RECORDS_PER_YEAR`` rows and
    no text column repeats the same units every year (that is a panel, handled by entity clustering).
    """
    years = _years(dataframe[time_column])
    if years is None:
        return None
    present = years.notna().to_numpy()
    if present.sum() < 0.9 * len(dataframe):
        return None
    counts = years[present].value_counts()
    usable = counts[counts >= MIN_POINTS_PER_WINDOW]
    covered = float(usable.sum()) / float(present.sum())
    if len(usable) < MIN_WINDOWS or covered < MIN_COVERED_SHARE or float(counts.median()) < MIN_RECORDS_PER_YEAR:
        return None
    for column in dataframe.columns:
        values = dataframe[column]
        if column == time_column or pd.api.types.is_numeric_dtype(values) or values.nunique() < 2:
            continue
        pairs = pd.DataFrame({"unit": values, "year": years}).dropna()
        once = float((~pairs.duplicated(["unit", "year"], keep=False)).mean()) if len(pairs) else 0.0
        spread = float(pairs.groupby("unit")["year"].nunique().mean() / max(1, pairs["year"].nunique()))
        if once >= 0.9 and spread >= 0.5:
            return None  # the same units every year: a panel, not separate records
    codes, uniques = pd.factorize(years[present], sort=True)
    full = np.full(len(dataframe), -1, dtype=np.int64)
    full[present] = codes
    return {
        "codes": pd.Series(full, index=dataframe.index),
        # Every row is its own point: records of one year are not "side by side on the same date".
        "points": pd.Series(np.arange(len(dataframe)), index=dataframe.index),
        "time_column": str(time_column),
        "resolution": "yearly records",
        "grain": "year",
        "windows": int(len(uniques)),
        "usable_windows": int(len(usable)),
        "median_points_per_window": float(usable.median()),
        "rows_without_time": int((~present).sum()),
        "nuisance": pd.DataFrame(np.zeros((len(dataframe), 0)), index=dataframe.index),
        "patterns": [],
    }


def _years(raw: pd.Series) -> Optional[pd.Series]:
    """Calendar years of a column of whole-number years or of dates a year or more apart, else None."""
    if pd.api.types.is_numeric_dtype(raw) and not pd.api.types.is_bool_dtype(raw):
        numbers = pd.to_numeric(raw, errors="coerce")
        filled = numbers.dropna()
        if filled.empty or not ((filled % 1) == 0).all() or not filled.between(1800, 2100).all():
            return None
        return numbers
    times = _times(raw)
    if times is None or times.notna().sum() < 2:
        return None
    if series_shortfall(pd.DataFrame({"t": raw}), "t") != "coarse":
        return None
    return times.dt.year.astype("float").where(times.notna())


def series_shortfall(dataframe: pd.DataFrame, time_column: Any) -> str:
    """Why a dated table has no window design: ``"coarse"`` time points or a ``"short"`` history.

    One row per year (or a bare year number) can never put several points
    in one window, however long the history is; a daily or monthly table
    simply needs more of it.
    """
    times = _times(dataframe[time_column])
    if times is None:
        return "coarse"
    dated = times.dropna()
    distinct = np.sort(dated.unique())
    if len(distinct) >= 2:
        gaps = np.diff(distinct).astype("timedelta64[s]").astype(float) / 86_400.0
        if float(np.median(gaps)) > 120:
            return "coarse"
    return "short"


def window_inputs(design: Dict[str, Any], index: pd.Index) -> tuple:
    """Rows of ``index`` that have a window, their window codes and raw nuisance columns."""
    codes = design["codes"].loc[index].to_numpy()
    mask = codes >= 0
    nuisance = design["nuisance"].loc[index].to_numpy(dtype=float)[mask]
    return mask, codes[mask], nuisance


def demean(values: np.ndarray, windows: np.ndarray) -> np.ndarray:
    """Subtract each window's mean (column by column for a matrix)."""
    values = np.asarray(values, dtype=float)
    sizes = np.bincount(windows).astype(float)
    sizes[sizes == 0] = 1.0
    if values.ndim == 1:
        return values - (np.bincount(windows, weights=values) / sizes)[windows]
    if values.shape[1] == 0:
        return values
    return np.column_stack([demean(values[:, column], windows) for column in range(values.shape[1])])


def full_rank(nuisance: np.ndarray, windows: np.ndarray) -> np.ndarray:
    """Keep the nuisance columns that add a new direction once window means are removed."""
    if nuisance.shape[1] == 0:
        return nuisance
    centred = demean(nuisance, windows)
    scale = np.sqrt((centred ** 2).mean(axis=0))
    chosen: List[int] = []
    basis = np.zeros((len(centred), 0))
    for column in range(centred.shape[1]):
        if scale[column] <= 1e-9:
            continue
        vector = centred[:, column] / scale[column]
        if basis.shape[1]:
            vector = vector - basis @ (basis.T @ vector)
        norm = float(np.linalg.norm(vector))
        if norm > 1e-6 * np.sqrt(len(vector)):
            chosen.append(column)
            basis = np.column_stack([basis, vector / norm])
    return nuisance[:, chosen]


def residualize(values: np.ndarray, windows: np.ndarray, nuisance: np.ndarray) -> np.ndarray:
    """Remove window means and the nuisance patterns (least squares within windows)."""
    centred = demean(values, windows)
    if nuisance.shape[1] == 0:
        return centred
    columns = demean(nuisance, windows)
    coefficients, *_ = np.linalg.lstsq(columns, centred, rcond=None)
    return centred - columns @ coefficients


def contrast_levels(labels: np.ndarray, windows: np.ndarray, levels: List[Any], minimum: int) -> List[Any]:
    """Levels seen in at least ``minimum`` windows that also hold another of ``levels``.

    Only those windows compare a level with the others; a level that only
    appears in windows of its own is indistinguishable from those windows.
    """
    frame = pd.DataFrame({"label": labels, "window": windows})
    frame = frame[frame["label"].isin(levels)]
    mixed = frame.groupby("window")["label"].nunique()
    mixed = set(mixed[mixed >= 2].index)
    inside = frame[frame["window"].isin(mixed)]
    counts = inside.groupby("label")["window"].nunique()
    return [level for level in levels if int(counts.get(level, 0)) >= minimum]


def _times(raw: pd.Series) -> Optional[pd.Series]:
    if pd.api.types.is_numeric_dtype(raw) and not pd.api.types.is_bool_dtype(raw):
        # Integer years or seasons: too coarse to hold several points per window.
        return None
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        times = pd.to_datetime(raw, errors="coerce")
    if getattr(times.dt, "tz", None) is not None:
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)
    return times


def _resolution(times: pd.Series) -> Optional[str]:
    distinct = np.sort(times.unique())
    if len(distinct) < MIN_WINDOWS * MIN_POINTS_PER_WINDOW:
        return None
    gaps = np.diff(distinct).astype("timedelta64[s]").astype(float) / 86_400.0
    gap = float(np.median(gaps))
    if gap < 0.75:
        return "sub-daily"
    if gap <= 1.5:
        return "daily"
    if gap <= 10:
        return "weekly"
    if gap <= 45:
        return "monthly"
    if gap <= 120:
        return "quarterly"
    return None


def _nuisance(times: pd.Series, resolution: str, grain: str, windows: np.ndarray) -> tuple:
    columns: List[np.ndarray] = []
    patterns: List[str] = []
    elapsed = (times - times.min()).dt.total_seconds().to_numpy() / 86_400.0
    span = float(elapsed.max()) if len(elapsed) else 0.0
    scaled = 2.0 * elapsed / span - 1.0 if span > 0 else np.zeros(len(elapsed))
    for degree in range(1, _TREND_DEGREE + 1):
        columns.append(scaled ** degree)
    patterns.append("trend")
    if span >= 300:
        if resolution in {"monthly", "quarterly"}:
            month = times.dt.month.to_numpy()
            for value in range(2, 13):
                columns.append((month == value).astype(float))
        else:
            fraction = (times.dt.day_of_year.to_numpy() - 1) / 365.25
            for harmonic in range(1, _YEARLY_HARMONICS + 1):
                columns.append(np.sin(2 * np.pi * harmonic * fraction))
                columns.append(np.cos(2 * np.pi * harmonic * fraction))
        patterns.append("yearly season")
    if resolution in {"sub-daily", "daily"} and grain != "day":
        weekday = times.dt.day_of_week.to_numpy()
        if len(np.unique(weekday)) > 1:
            for value in range(1, 7):
                columns.append((weekday == value).astype(float))
            patterns.append("day of week")
    matrix = np.column_stack(columns) if columns else np.zeros((len(times), 0))
    return matrix, patterns
