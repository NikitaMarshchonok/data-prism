"""Forecasts of many series with honest prediction intervals.

A point forecast says "about 120"; a planner needs "between 95 and 150 in 8
weeks out of 10".  This module turns the many-series forecast of
``panel_forecast`` into a forecast a person can plan with:

1. **Rolling windows.** The last ``windows`` blocks of ``horizon`` steps are
   forecast, each from the history before it, with every simple method and the
   global model.
2. **Method choice.** The global model is used only when it is reliably more
   accurate than the best simple method over the windows (both bootstrap
   ratios below 1, as in ``compare_scores``); otherwise the best simple method
   is used.  A model that cannot show it is better is not used.
3. **Conformal intervals.** For each step ahead, the absolute errors of the
   chosen method in the windows, divided by each series' own scale (the MASE
   scale), give a distribution of scaled errors.  The interval is the forecast
   plus or minus the ``level`` quantile of that distribution times the
   series' scale (split conformal prediction, Vovk et al. 2005; Lei et al.
   2018), with the finite-sample rank ``ceil((n + 1) * level)``.  Widths never
   shrink with the step ahead.  No distribution is assumed.
4. **A check the user can see.** The choice and the intervals are first made
   from all windows but the last, and the last window is forecast as if it
   were the future: the measured coverage there ("the 80% interval held 78%
   of values") is reported next to the forecast.  Then everything is redone
   with all windows for the real future.

What the coverage means: about ``level`` of future values across series and
steps fall inside, *if the coming periods behave like the recent windows*
(exchangeability).  It is not a promise for each series, and a sudden change
(a new competitor, a pandemic) breaks it; the measured coverage on the last
window is the evidence.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .panel_forecast import BASELINES, baseline_forecast, compare_scores, default_settings, global_forecast, mase_scale

LEVELS = (0.8, 0.95)
MIN_CALIBRATION_SCORES = 20


def series_scale(history: np.ndarray, period: int) -> float:
    """The unit errors are measured in: the MASE scale, else the mean absolute level, else 1."""
    scale = mase_scale(history, period)
    if scale is None:
        level = float(np.mean(np.abs(history))) if history.size else 0.0
        scale = level if np.isfinite(level) and level > 0 else 1.0
    return float(scale)


def conformal_quantiles(scores: np.ndarray, level: float) -> np.ndarray:
    """Per-step quantile of scaled absolute errors (rows: series x windows, columns: steps ahead).

    Uses the finite-sample rank ``ceil((n + 1) * level)`` of split conformal
    prediction; with too few scores for the level the width is infinite.
    Widths are made non-decreasing in the step ahead.
    """
    scores = np.asarray(scores, dtype=float)
    result = np.full(scores.shape[1], np.inf)
    for step in range(scores.shape[1]):
        values = np.sort(scores[:, step][np.isfinite(scores[:, step])])
        rank = math.ceil((values.size + 1) * level)
        if values.size and rank <= values.size:
            result[step] = values[rank - 1]
    return np.maximum.accumulate(result)


def _forecast(method: str, histories: Sequence[np.ndarray], horizon: int, period: int, model_period: int,
              seed: int, max_rows: Optional[int]) -> List[np.ndarray]:
    if method != "global_gbm":
        return [baseline_forecast(method, history, horizon, period) for history in histories]
    settings = default_settings(horizon, model_period, seed=seed)
    if max_rows is not None:
        settings = replace(settings, max_rows=int(max_rows))
    return global_forecast(histories, horizon, settings)[0]


def _choose(per_series: Dict[str, np.ndarray], methods: Sequence[str], seed: int) -> Tuple[str, str, Optional[str], Dict[str, object]]:
    """(method, reason, best simple method, comparisons) from per-series MASE averaged over windows."""
    simple = [method for method in methods if method != "global_gbm"]
    best = min(simple, key=lambda method: float(np.mean(per_series[method]))) if simple else None
    if best is None:
        return "global_gbm", "the only method offered", None, {}
    if "global_gbm" not in methods:
        return best, "the most accurate simple method on the past windows", best, {}
    comparison = compare_scores(per_series["global_gbm"], per_series[best], seed=seed)
    comparisons = {best: comparison} if comparison else {}
    if comparison and comparison["verdict"] == "better":
        return "global_gbm", f"the global model was reliably more accurate than {best}", best, comparisons
    verdict = (comparison or {}).get("verdict", "too few series to compare")
    return best, f"the global model was not reliably more accurate than {best} ({verdict})", best, comparisons


def forecast_panel_with_intervals(
    panel: Sequence[Sequence[float]],
    *,
    horizon: int,
    period: int,
    model_period: Optional[int] = None,
    windows: int = 4,
    levels: Sequence[float] = LEVELS,
    methods: Sequence[str] = BASELINES + ("global_gbm",),
    nonnegative: Optional[bool] = None,
    seed: int = 0,
    max_rows: Optional[int] = None,
    stride: Optional[int] = None,
) -> Dict[str, object]:
    """Choose a method on rolling windows, check it on the last one, and forecast every series with intervals.

    ``stride`` is the distance between window origins (default: ``horizon``, windows that do not overlap).
    One series gives only one error per step and window, so a single series uses overlapping windows
    (stride 1) to collect enough errors for a 95% interval.  The check then calibrates only on windows
    that end before the last window starts, so the last window stays unseen.
    """
    series = [np.asarray(values, dtype=float) for values in panel]
    stride = int(horizon if stride is None else stride)
    if not series or horizon < 1 or windows < 2 or not 1 <= stride <= horizon:
        raise ValueError("need series, a positive horizon, at least two windows and a stride from 1 to the horizon")
    if any(not np.all(np.isfinite(values)) for values in series):
        raise ValueError("series must be finite")
    if any(not 0.5 <= level < 1 for level in levels):
        raise ValueError("levels must be between 0.5 and 1")
    shortest = min(values.size for values in series)
    if shortest - (windows - 1) * stride - horizon < max(period + 2, 8):
        raise ValueError("series are too short for these windows")
    # Windows that end before the last window starts: the check calibrates on these only.
    calibration = [index for index in range(windows) if (windows - 1 - index) * stride >= horizon]
    if len(calibration) < 1:
        raise ValueError("too few windows before the last one to check the intervals")
    model_period = int(model_period or period)
    if nonnegative is None:
        nonnegative = all(float(values.min()) >= 0 for values in series)
    methods = tuple(methods)
    notes: List[str] = []

    # 1. Forecast each window from the history before it.
    per_window: List[Dict[str, Dict[str, np.ndarray]]] = []
    for back in range(windows, 0, -1):
        end = [values.size - (back - 1) * stride for values in series]
        train = [values[: stop - horizon] for values, stop in zip(series, end)]
        test = np.vstack([values[stop - horizon: stop] for values, stop in zip(series, end)])
        scales = np.array([series_scale(history, period) for history in train])
        window: Dict[str, Dict[str, np.ndarray]] = {}
        for method in methods:
            try:
                forecasts = np.vstack(_forecast(method, train, horizon, period, model_period, seed + back, max_rows))
            except ValueError as error:  # the global model needs enough history
                if method != "global_gbm":
                    raise
                notes.append(f"The global model was skipped: {error}.")
                methods = tuple(item for item in methods if item != "global_gbm")
                for earlier in per_window:
                    earlier.pop("global_gbm", None)
                continue
            errors = np.abs(test - forecasts) / scales[:, None]
            window[method] = {"scaled_errors": errors, "mase": errors.mean(axis=1)}
        per_window.append(window)

    def choose(indices: Sequence[int]):
        per_series = {method: np.mean([per_window[i][method]["mase"] for i in indices], axis=0) for method in methods}
        return _choose(per_series, methods, seed)

    def quantiles(method: str, indices: Sequence[int]) -> Dict[float, np.ndarray]:
        scores = np.vstack([per_window[i][method]["scaled_errors"] for i in indices])
        return {level: conformal_quantiles(scores, level) for level in levels}

    # 2. The check: choose and calibrate without the last window, then score it as if it were the future.
    check_method, _, check_best, _ = choose(calibration)
    check_quantiles = quantiles(check_method, calibration)
    last = per_window[-1][check_method]["scaled_errors"]
    # An open interval (too few past errors for its level) always "covers": its coverage says nothing.
    checked = [level for level in levels if np.all(np.isfinite(check_quantiles[level]))]
    coverage = {f"{level:.2f}": float(np.mean(last <= check_quantiles[level][None, :])) for level in checked}
    coverage_by_step = {f"{level:.2f}": np.mean(last <= check_quantiles[level][None, :], axis=0).tolist()
                        for level in checked}
    check = {
        "method": check_method,
        "best_simple_method": check_best,
        "calibration_scores_per_step": len(series) * len(calibration),
        "coverage": coverage,
        "unchecked_levels": [float(level) for level in levels if level not in checked],
        "coverage_by_step": coverage_by_step,
        "mase": float(per_window[-1][check_method]["mase"].mean()),
        "best_simple_mase": float(per_window[-1][check_best]["mase"].mean()) if check_best else None,
    }

    # 3. The real forecast: choose and calibrate with every window, refit on all history.
    everything = list(range(windows))
    method, reason, best, comparisons = choose(everything)
    final_quantiles = quantiles(method, everything)
    calibration_scores = len(series) * windows
    if calibration_scores < MIN_CALIBRATION_SCORES:
        notes.append(f"Only {calibration_scores} calibration errors per step: interval widths are rough.")
    points = np.vstack(_forecast(method, series, horizon, period, model_period, seed, max_rows))
    scales = np.array([series_scale(values, period) for values in series])
    intervals = {}
    for level in levels:
        width = final_quantiles[level][None, :] * scales[:, None]
        lower, upper = points - width, points + width
        if nonnegative:
            lower = np.maximum(lower, 0.0)
        intervals[f"{level:.2f}"] = {"lower": lower, "upper": upper}
    if nonnegative:
        points = np.maximum(points, 0.0)
        notes.append("The data has no negative values, so forecasts and lower bounds are cut at zero.")
    if any(not np.all(np.isfinite(final_quantiles[level])) for level in levels):
        notes.append("Some steps have too few past errors for the widest interval; it is left open.")
    return {
        "method": method,
        "method_reason": reason,
        "best_baseline": best,
        "comparisons": comparisons,
        "horizon": int(horizon),
        "period": int(period),
        "model_period": model_period,
        "windows": int(windows),
        "levels": [float(level) for level in levels],
        "methods": {name: float(np.mean([window[name]["mase"].mean() for window in per_window])) for name in methods},
        "quantiles": {f"{level:.2f}": final_quantiles[level].tolist() for level in levels},
        "calibration_scores_per_step": calibration_scores,
        "check": check,
        "point": points,
        "intervals": intervals,
        "nonnegative": bool(nonnegative),
        "notes": notes,
    }
