"""Forecasting many series at once, judged honestly against strong baselines.

A company rarely has one series: it has sales per store, demand per product,
load per meter.  This module forecasts a panel of such series and answers the
question a careful forecaster asks first: does a learned model beat the simple
methods that are notoriously hard to beat?

Methods
-------
* ``naive``: the last value.
* ``seasonal_naive``: the value one season ago.
* ``naive2``: the last value after removing a multiplicative seasonal pattern
  when a seasonality test finds one (the M4 competition's reference method).
* ``theta``: simple exponential smoothing with half the long-run drift on the
  seasonally adjusted series (Assimakopoulos & Nikolopoulos 2000, in the form
  of Hyndman & Billah 2003), the method that won M3 and a standard M4 benchmark.
* ``global_gbm``: one gradient-boosted tree model trained on windows of *all*
  series (each window divided by its own recent level, so series of any size
  share one model), predicting every step of the horizon directly.  This is the
  approach behind most winning entries of M5.

Evaluation
----------
Every method sees only the history before the forecast origin; the global
model is trained only on windows whose targets end before the origin and stops
boosting on the most recent of them.  Accuracy is scored with the M4 measures:
MASE (errors divided by the in-sample error of the seasonal naive method) and
sMAPE, and OWA relative to ``naive2``.  A method is called better than a
reference only when bootstrap intervals over series exclude 1 for both the
typical (geometric-mean) and the average MASE ratio, so neither a few lucky
series nor a win on most series hiding large misses on others can
manufacture a win.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize, signal, stats


BASELINES = ("naive", "seasonal_naive", "naive2", "theta")
SEASONALITY_CRITICAL = 1.645  # 90% one-sided, as in the M4 benchmarks
SEASONS_AVERAGED = 4


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------

def naive(history: np.ndarray, horizon: int) -> np.ndarray:
    return np.repeat(float(history[-1]), horizon)


def seasonal_naive(history: np.ndarray, horizon: int, period: int) -> np.ndarray:
    if period <= 1 or history.size < period:
        return naive(history, horizon)
    last = history[-period:]
    return np.array([last[step % period] for step in range(horizon)], dtype=float)


def _acf(values: np.ndarray, lags: int) -> np.ndarray:
    """Sample autocorrelations 1..lags with the biased (n) denominator, as R's ``acf``."""
    centred = values - values.mean()
    denominator = float(np.dot(centred, centred))
    if denominator <= 0:
        return np.zeros(lags)
    return np.array([float(np.dot(centred[lag:], centred[:-lag])) / denominator for lag in range(1, lags + 1)])


def is_seasonal(history: np.ndarray, period: int) -> bool:
    """M4 seasonality test: the autocorrelation at the seasonal lag exceeds its 90% limit."""
    if period <= 1 or history.size < 3 * period:
        return False
    acf = _acf(history, period)
    limit = SEASONALITY_CRITICAL / math.sqrt(history.size) * math.sqrt(1.0 + 2.0 * float(np.sum(acf[:-1] ** 2)))
    return bool(abs(acf[-1]) > limit)


def seasonal_indices(history: np.ndarray, period: int) -> Optional[np.ndarray]:
    """Classical multiplicative decomposition (R's ``decompose``): one index per position in the season.

    ``None`` when the series is not seasonal by the test above or has values
    that are not positive (a multiplicative pattern is then undefined).
    """
    if not is_seasonal(history, period) or np.any(history <= 0):
        return None
    if period % 2 == 0:
        weights = np.r_[0.5, np.ones(period - 1), 0.5] / period
    else:
        weights = np.ones(period) / period
    half = weights.size // 2
    trend = np.full(history.size, np.nan)
    trend[half: history.size - half] = np.convolve(history, weights, mode="valid")
    ratio = history / trend
    positions = np.arange(history.size) % period
    figure = np.array([np.nanmean(ratio[positions == position]) for position in range(period)])
    if not np.all(np.isfinite(figure)) or np.any(figure <= 0):
        return None
    return figure / figure.mean()


def _deseasonalize(history: np.ndarray, horizon: int, period: int) -> Tuple[np.ndarray, np.ndarray]:
    """The adjusted history and the seasonal factors for the next ``horizon`` steps."""
    figure = seasonal_indices(history, period)
    if figure is None:
        return history.astype(float), np.ones(horizon)
    inside = figure[np.arange(history.size) % period]
    outside = figure[(history.size + np.arange(horizon)) % period]
    return history / inside, outside


def naive2(history: np.ndarray, horizon: int, period: int) -> np.ndarray:
    adjusted, outside = _deseasonalize(history, horizon, period)
    return float(adjusted[-1]) * outside


def _ses(values: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Final level and one-step squared error of simple exponential smoothing started at the first value.

    level_t = alpha * y_t + (1 - alpha) * level_(t-1), run as a linear filter.
    """
    if values.size < 2:
        return float(values[-1]), 0.0
    levels = signal.lfilter([alpha], [1.0, alpha - 1.0], values[1:], zi=[(1.0 - alpha) * values[0]])[0]
    prior = np.r_[values[0], levels[:-1]]
    errors = values[1:] - prior
    return float(levels[-1]), float(np.dot(errors, errors))


def theta(history: np.ndarray, horizon: int, period: int) -> np.ndarray:
    """Theta method: SES on the adjusted series plus half the slope of its linear trend."""
    adjusted, outside = _deseasonalize(history, horizon, period)
    n = adjusted.size
    if n < 3:
        return naive(history, horizon)
    result = optimize.minimize_scalar(lambda a: _ses(adjusted, a)[1], bounds=(1e-4, 0.9999), method="bounded",
                                      options={"xatol": 1e-4})
    alpha = float(result.x)
    level, _ = _ses(adjusted, alpha)
    slope = float(np.polyfit(np.arange(n, dtype=float), adjusted, 1)[0])
    steps = np.arange(1, horizon + 1, dtype=float)
    drift = 0.5 * slope * (steps - 1.0 + 1.0 / alpha - (1.0 - alpha) ** n / alpha)
    return (level + drift) * outside


def baseline_forecast(method: str, history: np.ndarray, horizon: int, period: int) -> np.ndarray:
    if method == "naive":
        return naive(history, horizon)
    if method == "seasonal_naive":
        return seasonal_naive(history, horizon, period)
    if method == "naive2":
        return naive2(history, horizon, period)
    if method == "theta":
        return theta(history, horizon, period)
    raise ValueError(f"unknown baseline {method!r}")


# --------------------------------------------------------------------------
# Accuracy
# --------------------------------------------------------------------------

def mase_scale(history: np.ndarray, period: int) -> Optional[float]:
    """In-sample mean absolute error of the seasonal naive method (M4 definition)."""
    lag = period if period > 1 and history.size > period else 1
    if history.size <= lag:
        return None
    scale = float(np.mean(np.abs(history[lag:] - history[:-lag])))
    return scale if scale > 0 and np.isfinite(scale) else None


def smape(actual: np.ndarray, forecast: np.ndarray) -> float:
    denominator = np.abs(actual) + np.abs(forecast)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(denominator > 0, 2.0 * np.abs(actual - forecast) / denominator, 0.0)
    return float(100.0 * np.mean(terms))


def mase(actual: np.ndarray, forecast: np.ndarray, scale: float) -> float:
    return float(np.mean(np.abs(actual - forecast)) / scale)


def _verdict(low: float, high: float) -> str:
    return "better" if high < 1 else "worse" if low > 1 else "no_reliable_difference"


def compare_scores(candidate: Sequence[float], reference: Sequence[float], *, alpha: float = 0.05,
                   resamples: int = 2000, seed: int = 0) -> Optional[Dict[str, object]]:
    """Is the candidate more accurate than the reference across series?

    Two summaries of per-series MASE, each with a percentile bootstrap
    interval over series:

    * the *typical* ratio, the geometric mean of candidate / reference: does
      the candidate do better on most series?
    * the *average* ratio, mean candidate MASE / mean reference MASE (the
      competition score): does it do better once large misses count in full?

    The candidate is called better (or worse) only when both agree; a method
    that wins on most series but loses badly on a few is ``mixed``.
    """
    c, r = np.asarray(candidate, dtype=float), np.asarray(reference, dtype=float)
    keep = np.isfinite(c) & np.isfinite(r) & (c > 0) & (r > 0)
    c, r = c[keep], r[keep]
    if c.size < 5:
        return None
    logs = np.log(c / r)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, logs.size, size=(resamples, logs.size))
    typical = np.exp(logs[draws].mean(axis=1))
    average = c[draws].mean(axis=1) / r[draws].mean(axis=1)
    bounds = [alpha / 2.0, 1.0 - alpha / 2.0]
    typical_low, typical_high = np.quantile(typical, bounds)
    average_low, average_high = np.quantile(average, bounds)
    better = int(np.sum(logs < 0))
    ties = int(np.sum(logs == 0))
    sign = stats.binomtest(better, logs.size - ties, 0.5).pvalue if logs.size - ties > 0 else 1.0
    verdicts = {_verdict(typical_low, typical_high), _verdict(average_low, average_high)}
    if verdicts == {"better"}:
        verdict = "better"
    elif verdicts == {"worse"}:
        verdict = "worse"
    elif verdicts == {"better", "worse"}:
        verdict = "mixed"
    else:
        verdict = "no_reliable_difference"
    return {
        "ratio": float(np.exp(logs.mean())),
        "ratio_interval": [float(typical_low), float(typical_high)],
        "mean_ratio": float(c.mean() / r.mean()),
        "mean_ratio_interval": [float(average_low), float(average_high)],
        "series_improved": better / logs.size,
        "sign_test_p_value": float(sign),
        "series": int(logs.size),
        "verdict": verdict,
    }


# --------------------------------------------------------------------------
# One model for all series
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class GlobalSettings:
    window: int  # lags given to the model
    period: int  # season used for the seasonal-lag feature (may differ from the scoring period)
    max_rows: int = 400_000
    max_iter: int = 600
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 50
    l2_regularization: float = 1.0
    seed: int = 0


def default_settings(horizon: int, period: int, *, seed: int = 0) -> GlobalSettings:
    window = int(min(max(2 * horizon, 2 * period if period <= 24 else 26, 14), 120))
    return GlobalSettings(window=window, period=int(period), seed=seed)


def _window_features(series: np.ndarray, origin: int, steps: np.ndarray, settings: GlobalSettings) -> Tuple[np.ndarray, float]:
    """Features for forecasting ``series[origin + steps]`` from ``series[: origin + 1]``.

    Every value used is at or before ``origin``.  Values are divided by the
    mean absolute value of the recent window, so the model learns shapes, not
    sizes.  Missing lags (short history) are NaN, which the trees handle.
    """
    window, period = settings.window, settings.period
    start = max(0, origin + 1 - window)
    recent = series[start: origin + 1]
    scale = float(np.mean(np.abs(recent))) if recent.size else 0.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    lags = np.full(window, np.nan)
    lags[window - recent.size:] = recent / scale  # oldest first, most recent last
    last = recent[-1] / scale
    tail = recent[-min(recent.size, max(period, 7)):] / scale
    shared = np.r_[
        lags,
        np.nanmean(recent[-min(recent.size, 4):]) / scale,
        tail.mean(),
        np.std(recent / scale) if recent.size > 1 else 0.0,
        math.log(scale),
        math.log1p(origin + 1),
    ]
    rows = np.full((steps.size, shared.size + 4), np.nan)
    rows[:, : shared.size] = shared
    rows[:, shared.size] = steps
    if period > 1:
        for index, step in enumerate(steps):
            # Values at the same position in the season as the target: the most
            # recent one, and the mean over up to four seasons (one noisy value
            # rarely shows the pattern; several do).
            backs = origin + step - period * (math.ceil(step / period) + np.arange(SEASONS_AVERAGED))
            backs = backs[backs >= 0]
            if backs.size:
                seasonal = series[backs[0]] / scale
                rows[index, shared.size + 1] = seasonal
                rows[index, shared.size + 2] = seasonal - last
                rows[index, shared.size + 3] = series[backs].mean() / scale
    return rows, scale


def _training_windows(panel: Sequence[np.ndarray], cutoffs: Sequence[int], horizon: int, settings: GlobalSettings,
                      rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sampled (features, scaled target, target position from the cutoff) whose targets are at or before each cutoff."""
    candidates = []
    for index, (series, cutoff) in enumerate(zip(panel, cutoffs)):
        first = min(settings.window, max(1, cutoff // 4))
        last = cutoff - 1  # an origin needs at least one target at or before the cutoff
        if last >= first:
            candidates.append((index, first, last))
    total = sum(last - first + 1 for _, first, last in candidates) * horizon
    # Sample origins (keeping every step of a sampled origin) rather than rows,
    # so long histories cost time in proportion to what is kept.
    keep = min(1.0, settings.max_rows / total) if total else 0.0
    features, targets, distance = [], [], []
    for index, first, last in candidates:
        series, cutoff = panel[index], cutoffs[index]
        origins = np.arange(first, last + 1)
        if keep < 1.0:
            count = int(rng.binomial(origins.size, keep))
            origins = np.sort(rng.choice(origins, size=count, replace=False)) if count else origins[:0]
        for origin in origins:
            steps = np.arange(1, min(horizon, cutoff - origin) + 1)
            rows, scale = _window_features(series, int(origin), steps, settings)
            features.append(rows)
            targets.append(series[origin + steps] / scale)
            distance.append(cutoff - (origin + steps))
    if not features:
        return np.empty((0, 0)), np.empty(0), np.empty(0)
    return np.vstack(features), np.concatenate(targets), np.concatenate(distance)


def global_forecast(panel: Sequence[np.ndarray], horizon: int, settings: GlobalSettings) -> Tuple[List[np.ndarray], Dict[str, float]]:
    """Fit one model on all series (history only) and forecast the next ``horizon`` steps of each."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(settings.seed)
    cutoffs = [series.size - 1 for series in panel]
    features, targets, distance = _training_windows(panel, cutoffs, horizon, settings, rng)
    if targets.size < 200:
        raise ValueError("too little history to train one model on all series")
    # Early stopping on the most recent targets only: a random validation split
    # would score windows that overlap the training windows in time.
    recent = distance < horizon
    if recent.sum() < 50 or (~recent).sum() < 150:
        recent = np.zeros(distance.size, dtype=bool)
        recent[np.argsort(distance, kind="stable")[: max(50, distance.size // 10)]] = True
    # Lags older than any history (short series) are missing in every fitted row; trees cannot bin them.
    columns = ~np.all(np.isnan(features[~recent]), axis=0)
    features = features[:, columns]
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=settings.learning_rate,
        max_iter=settings.max_iter,
        max_leaf_nodes=settings.max_leaf_nodes,
        min_samples_leaf=settings.min_samples_leaf,
        l2_regularization=settings.l2_regularization,
        early_stopping=True,
        n_iter_no_change=30,
        random_state=settings.seed,
    )
    model.fit(features[~recent], targets[~recent], X_val=features[recent], y_val=targets[recent])
    steps = np.arange(1, horizon + 1)
    forecasts = []
    for series in panel:
        rows, scale = _window_features(series, series.size - 1, steps, settings)
        forecasts.append(model.predict(rows[:, columns]) * scale)
    return forecasts, {"training_windows": int(targets.size), "boosting_rounds": int(model.n_iter_)}


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------

def evaluate_panel(
    train: Sequence[Sequence[float]],
    test: Sequence[Sequence[float]],
    *,
    horizon: int,
    period: int,
    model_period: Optional[int] = None,
    methods: Sequence[str] = BASELINES + ("global_gbm",),
    reference: str = "naive2",
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, object]:
    """Forecast each test window from its training history and score every method.

    ``period`` is the season used for MASE, ``naive2`` and ``theta`` (the M4
    convention uses 1 for daily and weekly data); ``model_period`` is the
    season offered to the global model as a feature (for example 7 for daily
    data), defaulting to ``period``.
    """
    histories = [np.asarray(values, dtype=float) for values in train]
    actuals = [np.asarray(values, dtype=float)[:horizon] for values in test]
    if len(histories) != len(actuals) or not histories:
        raise ValueError("train and test must hold the same, non-empty list of series")
    if any(values.size < horizon for values in actuals):
        raise ValueError("every test window must cover the horizon")
    if any(not np.all(np.isfinite(values)) for values in histories + actuals):
        raise ValueError("series must be finite")
    forecasts: Dict[str, List[np.ndarray]] = {}
    details: Dict[str, object] = {}
    for method in methods:
        if method == "global_gbm":
            settings = default_settings(horizon, model_period or period, seed=seed)
            forecasts[method], details[method] = global_forecast(histories, horizon, settings)
        else:
            forecasts[method] = [baseline_forecast(method, history, horizon, period) for history in histories]
    scales = [mase_scale(history, period) for history in histories]
    usable = [index for index, scale in enumerate(scales) if scale is not None]
    per_series = {
        method: {
            "mase": np.array([mase(actuals[i], forecasts[method][i], scales[i]) for i in usable]),
            "smape": np.array([smape(actuals[i], forecasts[method][i]) for i in usable]),
        }
        for method in methods
    }
    summary = {method: {"mase": float(values["mase"].mean()), "smape": float(values["smape"].mean())}
               for method, values in per_series.items()}
    if reference in summary:
        base = summary[reference]
        for method, values in summary.items():
            values["owa"] = 0.5 * (values["smape"] / base["smape"] + values["mase"] / base["mase"]) if base["smape"] > 0 and base["mase"] > 0 else None
    baselines = [method for method in methods if method != "global_gbm"]
    best_baseline = min(baselines, key=lambda method: summary[method]["mase"]) if baselines else None
    comparisons = {}
    if "global_gbm" in methods and best_baseline:
        for name in dict.fromkeys([best_baseline, reference]):
            if name in per_series:
                comparisons[name] = compare_scores(per_series["global_gbm"]["mase"], per_series[name]["mase"], alpha=alpha, seed=seed)
    return {
        "series": len(histories),
        "scored_series": len(usable),
        "horizon": int(horizon),
        "period": int(period),
        "methods": summary,
        "best_baseline": best_baseline,
        "comparisons": comparisons,
        "details": details,
        "per_series_mase": {method: values["mase"].tolist() for method, values in per_series.items()},
    }


def backtest_panel(
    panel: Sequence[Sequence[float]],
    *,
    horizon: int,
    period: int,
    origins: int = 3,
    model_period: Optional[int] = None,
    methods: Sequence[str] = BASELINES + ("global_gbm",),
    reference: str = "naive2",
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, object]:
    """Rolling-origin evaluation: the last ``origins`` windows of ``horizon`` steps, each forecast from what came before.

    Each series' MASE is averaged over the windows before methods are
    compared, so the comparison counts series, not windows (windows of one
    series are not independent).
    """
    series = [np.asarray(values, dtype=float) for values in panel]
    if origins < 1:
        raise ValueError("origins must be positive")
    runs = []
    for back in range(origins, 0, -1):
        end = [values.size - (back - 1) * horizon for values in series]
        train = [values[: stop - horizon] for values, stop in zip(series, end)]
        test = [values[stop - horizon: stop] for values, stop in zip(series, end)]
        if any(values.size < max(period + 2, 8) for values in train):
            raise ValueError("series are too short for this many evaluation windows")
        runs.append(evaluate_panel(train, test, horizon=horizon, period=period, model_period=model_period,
                                   methods=methods, reference=reference, alpha=alpha, seed=seed + back))
    if any(run["scored_series"] != len(series) for run in runs):
        raise ValueError("some series have no in-sample variation to scale errors by")
    per_series = {method: np.mean([run["per_series_mase"][method] for run in runs], axis=0) for method in methods}
    summary = {
        method: {
            "mase": float(np.mean([run["methods"][method]["mase"] for run in runs])),
            "smape": float(np.mean([run["methods"][method]["smape"] for run in runs])),
        }
        for method in methods
    }
    if reference in summary:
        base = summary[reference]
        for values in summary.values():
            values["owa"] = 0.5 * (values["smape"] / base["smape"] + values["mase"] / base["mase"])
    baselines = [method for method in methods if method != "global_gbm"]
    best_baseline = min(baselines, key=lambda method: summary[method]["mase"]) if baselines else None
    comparisons = {}
    if "global_gbm" in methods and best_baseline:
        for name in dict.fromkeys([best_baseline, reference]):
            if name in per_series:
                comparisons[name] = compare_scores(per_series["global_gbm"], per_series[name], alpha=alpha, seed=seed)
    return {
        "series": len(series),
        "horizon": int(horizon),
        "period": int(period),
        "origins": int(origins),
        "methods": summary,
        "best_baseline": best_baseline,
        "comparisons": comparisons,
        "per_origin": [{method: values["mase"] for method, values in run["methods"].items()} for run in runs],
        "details": [run["details"] for run in runs],
    }
