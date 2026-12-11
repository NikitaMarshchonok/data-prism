"""Forecast every series of an uploaded table: the dashboard side of ``forecast_panel``.

The task router sends questions such as "what will each store sell in the next
8 weeks?" here when the data profile found a panel (one row per unit and
period).  This module turns the table into series, reads the measure and the
horizon from the question, and calls ``src.panel_forecast_intervals``, which
chooses between the simple methods and the global model on rolling windows,
checks the choice on the last window and adds conformal intervals.

It never guesses silently: without a named measure among several it asks
which one; units with missing periods or that stopped early are left out and
counted; a horizon too long for the history is refused with the longest one
that fits.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.change_effect import as_times
from src.column_semantics import column_terms
from src.panel_forecast import BASELINES
from src.panel_forecast_intervals import LEVELS, forecast_panel_with_intervals

REPORT_CONTRACT = "panel-forecast-v1"
#: Steps per season and default horizon for each time step the profiler names.
SEASONS = {"minute": 60, "hourly": 24, "daily": 7, "weekly": 52, "monthly": 12, "quarterly": 4, "yearly": 1}
DEFAULT_HORIZONS = {"minute": 60, "hourly": 24, "daily": 14, "weekly": 8, "monthly": 6, "quarterly": 4, "yearly": 2}
STEP_DAYS = {"minute": 1 / 1440, "hourly": 1 / 24, "daily": 1.0, "weekly": 7.0, "monthly": 30.4375,
             "quarterly": 91.3125, "yearly": 365.25}
MAX_UNITS = 1000
MAX_ROWS = 100_000  # training windows of the global model in the dashboard
WINDOWS = (4, 3, 2)
#: One series: overlapping windows (stride 1).  The check calibrates on the windows that end before the
#: last one starts: at least 4 for the 80% interval, 19 or more for the 95% one (ceil((n + 1) * 0.95) <= n).
SINGLE_CALIBRATION = 48
MIN_SINGLE_CALIBRATION = 4
SINGLE_UNIT = "__series__"

_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "twelve": 12, "a": 1, "an": 1, "один": 1, "одну": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4,
    "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "двенадцать": 12,
}
_UNITS = (  # (pattern, days)
    (r"hours?|час(?:а|ов)?", 1 / 24), (r"days?|дн(?:я|ей)?|день|сутки|суток", 1.0),
    (r"weeks?|недел[юиья]?|недель", 7.0), (r"months?|месяц(?:а|ев)?", 30.4375),
    (r"quarters?|квартал(?:а|ов)?", 91.3125), (r"years?|год(?:а)?|лет", 365.25),
)
_AMOUNT = r"(\d{1,3}|" + "|".join(sorted(_NUMBERS, key=len, reverse=True)) + r")"


def parse_horizon(question: str, resolution: str) -> Optional[Tuple[int, str]]:
    """Steps ahead the question asks for, and the words that said it ("next 8 weeks", "на месяц вперёд")."""
    text = str(question or "").lower()
    step = STEP_DAYS.get(resolution)
    if step is None:
        return None
    for pattern, days in _UNITS:
        match = re.search(rf"\b{_AMOUNT}[\s-]*(?:{pattern})\b", text)
        if match:
            amount = int(match[1]) if match[1].isdigit() else _NUMBERS[match[1]]
        else:
            match = re.search(rf"\b(?:next|coming|following|на|в\s+следующ\w*|на\s+следующ\w*|через)\s+(?:{pattern})\b", text)
            if not match:
                match = re.search(rf"\bnext\s+(?:{pattern})\b|\b(?:{pattern})\s+(?:ahead|вперёд|вперед)\b", text)
            amount = 1 if match else 0
        if amount:
            return max(1, int(round(amount * days / step))), match.group(0).strip()
    match = re.search(r"\b(?:tomorrow|завтра)\b", text)
    if match:
        return max(1, int(round(1.0 / step))), match.group(0)
    return None


def _measure(frame: pd.DataFrame, profile: Mapping[str, Any], question: str, skip: Sequence[str]) -> Tuple[Optional[str], List[str], str]:
    """(measure, candidates, source): the numeric measure named in the question, or the only one."""
    candidates = [column for column, role in (profile.get("roles") or {}).items()
                  if role == "measure" and column not in skip and column in frame.columns
                  and pd.api.types.is_numeric_dtype(frame[column])]
    words = re.findall(r"\w+", str(question or "").lower())
    forms = {form for word in words for form in (word, word[:-1] if word.endswith("s") else word)}
    named = [column for column in candidates if column.lower() in forms
             or {term for term in column_terms(column) if len(term) >= 3} & forms]
    if len(named) == 1:
        return named[0], candidates, "question"
    if len(candidates) == 1:
        return candidates[0], candidates, "only_measure"
    return None, named or candidates, "ambiguous"


def _future_dates(grid: pd.DatetimeIndex, horizon: int, step_days: float) -> List[str]:
    frequency = pd.infer_freq(grid[-min(len(grid), 60):]) if len(grid) >= 3 else None
    if frequency:
        dates = pd.date_range(grid[-1], periods=horizon + 1, freq=frequency)[1:]
    else:
        dates = pd.DatetimeIndex([grid[-1] + pd.Timedelta(days=step_days * step) for step in range(1, horizon + 1)])
    timed = any(stamp.hour or stamp.minute for stamp in grid[-min(len(grid), 60):])
    return [stamp.isoformat() if timed else stamp.date().isoformat() for stamp in dates]


def _series(frame: pd.DataFrame, unit: str, time: str, measure: str) -> Tuple[pd.DatetimeIndex, Dict[str, np.ndarray], Dict[str, List[str]]]:
    """Complete series that end at the last period, one per unit; the rest are counted by reason."""
    data = pd.DataFrame({"unit": frame[unit].astype(str), "time": as_times(frame[time]),
                         "value": pd.to_numeric(frame[measure], errors="coerce")}).dropna()
    table = data.groupby(["unit", "time"])["value"].sum().unstack("time").sort_index(axis=1)
    grid = pd.DatetimeIndex(table.columns)
    kept: Dict[str, np.ndarray] = {}
    dropped: Dict[str, List[str]] = {"missing_periods": [], "ended_early": []}
    for name, row in table.iterrows():
        present = np.flatnonzero(row.notna().to_numpy())
        if present[-1] != len(grid) - 1:
            dropped["ended_early"].append(str(name))
        elif present.size != present[-1] - present[0] + 1:
            dropped["missing_periods"].append(str(name))
        else:
            kept[str(name)] = row.to_numpy(dtype=float)[present[0]:]
    return grid, kept, dropped


def _finite(values: np.ndarray, digits: int = 4) -> List[Optional[float]]:
    return [round(float(value), digits) if np.isfinite(value) else None for value in values]


def _report(status: str, message: str, **fields: Any) -> Dict[str, Any]:
    return {"contract": REPORT_CONTRACT, "status": status, "summary": message, **fields}


def run_panel_forecast(frame: pd.DataFrame, profile: Mapping[str, Any], question: str = "", *,
                       horizon: Optional[int] = None, measure: Optional[str] = None, seed: int = 0,
                       methods: Sequence[str] = BASELINES + ("global_gbm",)) -> Dict[str, Any]:
    """Forecast every unit of a panel with intervals, or say what is missing."""
    time, entity = profile.get("time") or {}, profile.get("entity") or {}
    if time.get("kind") != "date" or not entity.get("column") or time.get("resolution") not in SEASONS:
        return _report("not_applicable", "Forecasting many series needs calendar dates in regular steps and a "
                       "column that names each series (store, product, sensor).")
    return _forecast(frame, profile, question, unit=str(entity["column"]), horizon=horizon, measure=measure,
                     seed=seed, methods=methods)


def run_series_forecast(frame: pd.DataFrame, profile: Mapping[str, Any], question: str = "", *,
                        horizon: Optional[int] = None, measure: Optional[str] = None) -> Dict[str, Any]:
    """Forecast one series (the whole table over time) with intervals, or say what is missing.

    The same engine as the panel forecast with one unit: the simple methods compete on overlapping
    rolling windows (one series has too few errors otherwise), the most accurate one is used, and the
    conformal intervals are checked on the last window.  Rows that share a period are added up.
    """
    time = profile.get("time") or {}
    if time.get("kind") != "date" or time.get("resolution") not in SEASONS:
        return _report("not_applicable", "A forecast needs calendar dates in regular steps (days, weeks, months).")
    return _forecast(frame, profile, question, unit=None, horizon=horizon, measure=measure, seed=0,
                     methods=BASELINES)


def _single_windows(length: int, steps: int, season: int) -> Optional[Tuple[int, int]]:
    """(windows, scoring period) for one series: overlapping windows, two seasons of history when possible.

    Windows that end before the last one starts calibrate the check: at least 4 (the 80% interval
    can be checked), up to ``SINGLE_CALIBRATION`` (enough for the 95% one).
    """
    for period in ((season, 1) if season > 1 else (1,)):
        history = max(2 * period, period + 2, 8)
        windows = min(steps + SINGLE_CALIBRATION, length - steps - history + 1)
        if windows - steps >= MIN_SINGLE_CALIBRATION:
            return windows, period
    return None


def _forecast(frame: pd.DataFrame, profile: Mapping[str, Any], question: str, *, unit: Optional[str],
              horizon: Optional[int], measure: Optional[str], seed: int, methods: Sequence[str]) -> Dict[str, Any]:
    time = profile.get("time") or {}
    time_column, resolution = str(time["column"]), str(time["resolution"])
    single = unit is None
    skip = (time_column,) if single else (unit, time_column)
    if measure is None:
        measure, candidates, measure_source = _measure(frame, profile, question, skip)
        if measure is None:
            return _report("needs_target", "Which measure should be forecast? The question does not name one of "
                           "the measures.", candidates=candidates, unit_column=unit, time_column=time_column)
    else:
        measure_source = "explicit"
    if single:
        frame = frame.assign(**{SINGLE_UNIT: "all"})
    grid, series, dropped = _series(frame, SINGLE_UNIT if single else unit, time_column, measure)
    if len(series) > MAX_UNITS:
        return _report("insufficient_data", f"{len(series)} series: the dashboard forecasts at most {MAX_UNITS}; "
                       "use the Python workflow for larger panels.", target=measure)
    if single and not series:
        return _report("insufficient_data", f"'{measure}' has missing periods in '{time_column}': a forecast needs "
                       "one value for every period.", target=measure)
    if not single and len(series) < 2:
        return _report("insufficient_data", "Fewer than two complete series end at the last period.", target=measure,
                       dropped={key: len(value) for key, value in dropped.items()})
    asked = parse_horizon(question, resolution) if horizon is None else (int(horizon), "explicit")
    steps, horizon_source = (asked[0], "question") if asked else (DEFAULT_HORIZONS[resolution], "default")
    if horizon is not None:
        horizon_source = "explicit"
    season = SEASONS[resolution]
    shortest = min(values.size for values in series.values())
    if single:
        fit = _single_windows(shortest, steps, season)
        windows, period, stride = (fit[0], fit[1], 1) if fit else (None, 1, 1)
    else:
        windows = next((count for count in WINDOWS if shortest - count * steps >= max(min(season, 7) + 2, 8)), None)
        period = season if windows and shortest - windows * steps >= 2 * season and season > 1 else 1
        stride = steps
    if windows is None:
        longest = max(1, (shortest - 8) // 2)
        what = "The series" if single else "The shortest series"
        return _report("insufficient_data", f"{what} has {shortest} {resolution} periods: too short to "
                       f"check a {steps}-step forecast on past windows. The longest horizon that fits is about "
                       f"{longest} steps.", target=measure, horizon=steps, longest_horizon=longest)
    chosen = tuple(method for method in methods if not (method == "seasonal_naive" and period == 1))
    names = sorted(series)
    result = forecast_panel_with_intervals([series[name] for name in names], horizon=steps, period=period,
                                           model_period=season, windows=windows, methods=chosen, seed=seed,
                                           max_rows=MAX_ROWS, stride=stride)
    dates = _future_dates(grid, steps, STEP_DAYS[resolution])
    forecasts = []
    for index, name in enumerate(names):
        item = {"unit": name, "point": _finite(result["point"][index])}
        for level, bounds in result["intervals"].items():
            key = f"{float(level) * 100:.0f}"
            item[f"lower_{key}"] = _finite(bounds["lower"][index])
            item[f"upper_{key}"] = _finite(bounds["upper"][index])
        forecasts.append(item)
    check = result["check"]
    coverage = ", ".join(f"the {float(level):.0%} interval held {value:.0%}" for level, value in check["coverage"].items())
    if check["unchecked_levels"]:
        coverage += ("; " if coverage else "") + ", ".join(
            f"the {level:.0%} interval could not be checked (too few past errors)" for level in check["unchecked_levels"])
    method_name = "the global model" if result["method"] == "global_gbm" else f"the simple method {result['method']}"
    whose = f"{measure}" if single else f"{measure} for {len(names)} {unit} series"
    reason = result["method_reason"] if not single else (
        f"the most accurate simple method on {windows} past windows")
    summary = (f"{whose}, {steps} {resolution} steps ahead with {method_name} "
               f"({reason}). On the last {steps} past periods, forecast as if they were the future, "
               f"{coverage}.")
    notes = list(result["notes"])
    rows_per_period = float(time.get("rows_per_period") or 1.0)
    if single and rows_per_period > 1.0:
        notes.append(f"About {rows_per_period:.1f} rows share each period: their {measure} values are added up.")
    if not single and any(dropped.values()):
        notes.append(f"Left out: {len(dropped['missing_periods'])} series with missing periods, "
                     f"{len(dropped['ended_early'])} that stop before {dates and grid[-1].date()}.")
    if period == 1 and season > 1:
        notes.append(f"Less than two seasons ({season} steps) of history: errors are scaled without the season.")
    naive = result["methods"].get("naive")
    return _report(
        "ok", summary, mode="series" if single else "panel", naive_mase=naive,
        target=measure, target_source=measure_source, unit_column=unit, time_column=time_column,
        resolution=resolution, horizon=steps, horizon_source=horizon_source, horizon_words=asked[1] if asked else None,
        season=season, scoring_period=period, windows=windows, window_stride=stride, units=len(names), dates=dates,
        last_observed=grid[-1].isoformat(), method=result["method"], method_reason=result["method_reason"],
        best_baseline=result["best_baseline"], comparisons=result["comparisons"], methods=result["methods"],
        levels=result["levels"],
        quantiles={level: _finite(np.asarray(values)) for level, values in result["quantiles"].items()},
        check=check, forecasts=forecasts,
        dropped={key: len(value) for key, value in dropped.items()}, notes=notes,
    )


def safe_run_series_forecast(frame: pd.DataFrame, profile: Mapping[str, Any], question: str = "", **options: Any) -> Dict[str, Any]:
    """``run_series_forecast`` for the dashboard: a failure gives an error report, not a broken upload."""
    try:
        return run_series_forecast(frame, profile, question, **options)
    except Exception as error:  # noqa: BLE001 - the dashboard must still render
        return _report("error", f"The forecast failed: {type(error).__name__}: {error}", mode="series")


def safe_run_panel_forecast(frame: pd.DataFrame, profile: Mapping[str, Any], question: str = "", **options: Any) -> Dict[str, Any]:
    """``run_panel_forecast`` for the dashboard: a failure gives an error report, not a broken upload."""
    try:
        return run_panel_forecast(frame, profile, question, **options)
    except Exception as error:  # noqa: BLE001 - the dashboard must still render
        return _report("error", f"The forecast failed: {type(error).__name__}: {error}")
