"""Synthetic ground truth for the many-series forecast benchmark.

Two promises are checked on panels whose truth is known:

* when no method can beat the naive forecast (random walks), the global model
  must not be called better than the best simple method more often than the
  test level allows;
* when series share a pattern that one series alone shows too briefly
  (a common weekly cycle in new series too short to show it alone, of very
  different sizes),
  the global model must find it and be called better.

Each scenario also reports what a comparison of averages without intervals
would say ("the model had the lower average error"): on random walks it
reports a win in about one run in ten.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

import numpy as np

from .panel_forecast import backtest_panel


@dataclass(frozen=True)
class Scenario:
    name: str
    metric: str  # false_alarm or detection
    threshold: float
    generate: Callable[[np.random.Generator], List[np.ndarray]]
    description: str


def _random_walks(rng: np.random.Generator, series: int = 60, length: int = 200) -> List[np.ndarray]:
    level = rng.lognormal(4.0, 1.0, series)
    steps = rng.normal(0.0, 0.03, (series, length))
    return [level[i] * np.exp(np.cumsum(steps[i])) for i in range(series)]


def _shared_week(rng: np.random.Generator, series: int = 150, length: int = 32) -> List[np.ndarray]:
    """New series: two and a half weeks of history each, one weekly shape shared by all, noisy days.

    Alone, a series is too short for its seasonality to be estimated (the
    test needs three full weeks) and its last week is noisy; together, the
    series show the shape clearly.  This is the cold-start case of new
    products or stores.
    """
    shape = np.array([0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 0.9])
    level = rng.lognormal(3.0, 2.0, series)  # sizes from tiny to very large
    day = (np.arange(length) + rng.integers(0, 7, series)[:, None]) % 7
    noise = rng.lognormal(0.0, 0.25, (series, length))
    return [level[i] * shape[day[i]] * noise[i] for i in range(series)]


def _verdict(report: dict) -> str:
    best = report.get("best_baseline")
    return str(((report.get("comparisons") or {}).get(best) or {}).get("verdict"))


SCENARIOS = (
    Scenario("random_walks", "false_alarm", 0.05, _random_walks,
             "60 random walks of 200 days: nothing beats the last value, so 'the model is better' is a false alarm"),
    Scenario("shared_weekly_pattern", "detection", 0.80, _shared_week,
             "150 new series with 18 days of history before the 14-day forecast, one shared weekly shape, sizes from 1 to 10,000+: the global model must win"),
)


def evaluate_panel_forecasts(seeds: int = 40, *, base_seed: int = 20261205) -> dict:
    if seeds < 1:
        raise ValueError("seeds must be positive")
    report = {"seeds": seeds, "scenarios": []}
    for offset, scenario in enumerate(SCENARIOS):
        rng = np.random.default_rng(base_seed + offset)
        hits = lower_mean = 0
        for index in range(seeds):
            panel = scenario.generate(rng)
            result = backtest_panel(panel, horizon=14, period=7, origins=1, methods=("naive", "seasonal_naive", "theta", "global_gbm"),
                                    reference="naive", seed=index)
            verdict = _verdict(result)
            hits += verdict == "better"
            methods = result["methods"]
            lower_mean += methods["global_gbm"]["mase"] < methods[result["best_baseline"]]["mase"]
        rate = hits / seeds
        allowance = 2.0 * float(np.sqrt(scenario.threshold * (1.0 - scenario.threshold) / seeds))
        passed = rate <= scenario.threshold + allowance if scenario.metric == "false_alarm" else rate >= scenario.threshold - allowance
        report["scenarios"].append({
            "name": scenario.name,
            "description": scenario.description,
            "metric": scenario.metric,
            "threshold": scenario.threshold,
            "rate": rate,
            "naive_rate": lower_mean / seeds,
            "allowance": round(allowance, 4),
            "passed": bool(passed),
        })
    report["passed"] = all(item["passed"] for item in report["scenarios"])
    return report


def _seasonal_trending(rng: np.random.Generator, series: int = 40, length: int = 160) -> List[np.ndarray]:
    """A shared weekly shape on slowly drifting levels of very different sizes, with multiplicative noise."""
    shape = np.array([0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 0.9])
    level = rng.lognormal(3.0, 1.5, series)
    day = (np.arange(length) + rng.integers(0, 7, series)[:, None]) % 7
    drift = np.exp(np.cumsum(rng.normal(0.0, 0.01, (series, length)), axis=1))
    return [level[i] * shape[day[i]] * drift[i] * rng.lognormal(0.0, 0.15, length) for i in range(series)]


def _level_shift(rng: np.random.Generator) -> List[np.ndarray]:
    """Random walks whose last 14 days jump up by 30%: the future does not behave like the past."""
    panel = _random_walks(rng)
    for values in panel:
        values[-14:] *= 1.3
    return panel


INTERVAL_SCENARIOS = (
    ("random_walks", _random_walks, "60 random walks of 200 days"),
    ("seasonal_trending", _seasonal_trending, "40 series of 160 days with a shared weekly shape and drifting levels"),
    ("level_shift", _level_shift, "random walks that jump 30% at the start of the forecast: coverage must fail"),
)


def evaluate_interval_coverage(seeds: int = 40, *, methods=("naive", "seasonal_naive", "naive2", "theta"),
                               base_seed: int = 20261206) -> dict:
    """Share of true future values inside the delivered 80% and 95% intervals, averaged over seeds.

    The last 14 values of each generated series are hidden, the rest is
    forecast with ``forecast_panel_with_intervals`` and the hidden values are
    compared with the intervals.  Also reports the coverage the forecast
    itself measured on its last past window, which is all a user can see.
    """
    from .panel_forecast_intervals import forecast_panel_with_intervals

    report = {"seeds": seeds, "methods": list(methods), "scenarios": []}
    for offset, (name, generate, description) in enumerate(INTERVAL_SCENARIOS):
        rng = np.random.default_rng(base_seed + offset)
        future, checked = {0.8: [], 0.95: []}, {0.8: [], 0.95: []}
        for index in range(seeds):
            panel = generate(rng)
            history, truth = [values[:-14] for values in panel], np.vstack([values[-14:] for values in panel])
            result = forecast_panel_with_intervals(history, horizon=14, period=7, methods=methods, seed=index)
            for level in future:
                bounds = result["intervals"][f"{level:.2f}"]
                future[level].append(float(np.mean((truth >= bounds["lower"]) & (truth <= bounds["upper"]))))
                checked[level].append(result["check"]["coverage"][f"{level:.2f}"])
        report["scenarios"].append({
            "name": name, "description": description,
            "future_coverage": {f"{level:.2f}": round(float(np.mean(values)), 3) for level, values in future.items()},
            "measured_on_last_window": {f"{level:.2f}": round(float(np.mean(values)), 3) for level, values in checked.items()},
        })
    return report


if __name__ == "__main__":  # pragma: no cover - manual reporting helper
    import json

    print(json.dumps(evaluate_panel_forecasts(), indent=2))
    print(json.dumps(evaluate_interval_coverage(), indent=2))
