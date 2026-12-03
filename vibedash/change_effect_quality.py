"""Synthetic ground-truth evaluation of "did the change work?".

Each scenario draws seeded tables whose true effect is known and runs the
whole change-effect engine on them, from reading the question or the on/off
column to the verdict.  Thresholds are the contract: a change that raises
false alarms, loses power, or brings back the bias of the textbook two-way
fixed-effects regression fails the test suite.

Every scenario also reports what a naive analyst would conclude, so the
report shows why the engine's extra work matters:

* panel and single-series scenarios: a t-test of the changed units' values
  after the change against before it (shared growth and shocks count as
  "effect");
* the drifting-units scenario: the permutation test alone, without the
  parallel-trends check;
* the staggered, growing-effect scenario: the two-way fixed-effects
  regression of the value on a post-change dummy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .change_effect_engine import DEFAULT_ALPHA, ChangeEffectEngine


@dataclass(frozen=True)
class Case:
    frame: pd.DataFrame
    prompt: str
    truth: float
    treated_mask: np.ndarray  # units x periods: cells that had the change
    values: np.ndarray        # units x periods outcome matrix
    in_window: np.ndarray     # units x periods: cells around the change for the naive test


@dataclass(frozen=True)
class Scenario:
    name: str
    metric: str  # false_alarm, detection, bias
    threshold: float
    generate: Callable[[np.random.Generator], Case]
    description: str


def _ar_noise(rng: np.random.Generator, units: int, periods: int, rho: float, scale: float) -> np.ndarray:
    shocks = rng.normal(0.0, scale, (units, periods))
    noise = np.zeros_like(shocks)
    for period in range(periods):
        noise[:, period] = shocks[:, period] + (rho * noise[:, period - 1] if period else 0.0)
    return noise


def _stores(
    rng: np.random.Generator,
    *,
    effect: float = 0.0,
    units: int = 20,
    treated: int = 5,
    days: int = 168,
    start: int = 112,
    stagger: Optional[tuple[int, ...]] = None,
    growth: float = 0.0,
    drift: float = 0.0,
    flag: bool = False,
) -> Case:
    """Daily sales of stores sharing a market trend, weekly cycle and shocks."""
    dates = pd.date_range("2025-01-06", periods=days, freq="D")
    common = np.cumsum(rng.normal(0.0, 2.0, days)) + 15.0 * (dates.day_of_week >= 5)
    level = rng.normal(300.0, 50.0, units)
    values = level[:, None] + common[None, :] + _ar_noise(rng, units, days, 0.5, 10.0)
    names = [f"Store {index + 1:02d}" for index in range(units)]
    chosen = rng.choice(units, treated, replace=False)
    starts: list[Optional[int]] = [None] * units
    for order, unit in enumerate(chosen):
        starts[unit] = stagger[order % len(stagger)] if stagger else start
    periods = np.arange(days)
    mask = np.zeros((units, days), dtype=bool)
    gains = np.zeros((units, days))
    for unit, first in enumerate(starts):
        if first is None:
            continue
        values[unit] += drift * (periods - first) / 7.0
        mask[unit, first:] = True
        gains[unit, first:] = effect + growth * (periods[first:] - first)
    values += gains
    truth = float(gains[mask].mean()) if mask.any() else 0.0
    frame = pd.DataFrame({
        "Date": np.tile(dates, units),
        "Store": np.repeat(names, days),
        "Sales": values.ravel(),
    })
    window = np.zeros_like(mask)
    for unit, first in enumerate(starts):
        if first is not None:
            window[unit, max(0, first - 28): first + 28] = True
    if flag:
        frame["Promo"] = np.where(mask.ravel(), "Yes", "No")
        prompt = "Did the promo work for Sales?"
    else:
        changed = ", ".join(names[unit] for unit in sorted(chosen))
        prompt = f"Did the promo launched on {dates[start].date()} in {changed} increase Sales?"
    return Case(frame, prompt, truth, mask, values, window)


def _states(rng: np.random.Generator, *, effect: float = 0.0) -> Case:
    """Yearly consumption of 39 states, one of which passed a law (a Proposition-99-like design)."""
    units, years, start = 39, 31, 19  # 1970-2000, law from 1989
    trend = np.cumsum(rng.normal(-1.5, 2.0, years))
    level = rng.normal(120.0, 25.0, units)
    slope = rng.normal(0.0, 0.3, units)
    values = level[:, None] + trend[None, :] + slope[:, None] * np.arange(years) + _ar_noise(rng, units, years, 0.6, 4.0)
    treated = int(rng.integers(units))
    mask = np.zeros((units, years), dtype=bool)
    mask[treated, start:] = True
    values[mask] += effect
    frame = pd.DataFrame({
        "state": np.repeat(np.arange(1, units + 1), years),
        "year": np.tile(np.arange(1970, 1970 + years), units),
        "consumption": values.ravel(),
    })
    window = np.zeros_like(mask)
    window[treated, start - 5: start + 5] = True
    prompt = f"Did the law passed in 1989 reduce consumption in state {treated + 1}?"
    return Case(frame, prompt, float(effect), mask, values, window)


def _daily_total(rng: np.random.Generator, *, effect: float = 0.0) -> Case:
    """One company-wide daily series: trend, weekly and yearly season, autocorrelated noise."""
    days, start = 730, 600
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    periods = np.arange(days)
    values = (
        1000.0 + 0.2 * periods + 60.0 * (dates.day_of_week >= 5)
        + 80.0 * np.sin(2 * np.pi * periods / 365.25) + _ar_noise(rng, 1, days, 0.7, 25.0)[0]
    )
    mask = (periods >= start)[None, :]
    values = values + effect * mask[0]
    frame = pd.DataFrame({"Date": dates, "Orders": values})
    window = ((periods >= start - 28) & (periods < start + 28))[None, :]
    prompt = f"Did the new checkout launched on {dates[start].date()} increase Orders?"
    return Case(frame, prompt, float(effect), mask, values[None, :], window)


SCENARIOS = (
    Scenario("panel_null", "false_alarm", 0.05, lambda rng: _stores(rng),
             "5 of 20 stores named in the question, no effect; the market trend is shared"),
    Scenario("panel_staggered_null", "false_alarm", 0.05,
             lambda rng: _stores(rng, flag=True, stagger=(84, 98, 112, 126, 140)),
             "On/off column switching on at five different dates, no effect"),
    Scenario("panel_effect", "detection", 0.80, lambda rng: _stores(rng, effect=15.0),
             "5 of 20 stores, effect +15 per store-day (about 5% of sales)"),
    Scenario("panel_drifting_units", "false_alarm", 0.10, lambda rng: _stores(rng, drift=4.0),
             "Changed stores were already pulling ahead before the change, no effect of the change itself"),
    Scenario("staggered_growing_effect", "bias", 0.10,
             lambda rng: _stores(rng, units=15, treated=12, days=140, stagger=(90, 105, 120), growth=0.5, flag=True),
             "12 of 15 stores switch on at three dates; the effect grows by 0.5 a day (relative bias of the average effect)"),
    Scenario("yearly_one_state_null", "false_alarm", 0.05, lambda rng: _states(rng),
             "One of 39 states named in the question, yearly data, no effect"),
    Scenario("yearly_one_state_effect", "detection", 0.70, lambda rng: _states(rng, effect=-25.0),
             "One of 39 states, yearly data, effect -25 (about 20%)"),
    Scenario("single_series_null", "false_alarm", 0.05, lambda rng: _daily_total(rng),
             "One daily series with trend, seasons and autocorrelation, no effect"),
    Scenario("single_series_effect", "detection", 0.70, lambda rng: _daily_total(rng, effect=150.0),
             "One daily series, a level jump of +150 (about 13%)"),
)


def _naive_before_after(case: Case, alpha: float) -> bool:
    before = case.values[case.in_window & ~case.treated_mask]
    after = case.values[case.in_window & case.treated_mask]
    if before.size < 2 or after.size < 2:
        return False
    return bool(stats.ttest_ind(after, before, equal_var=False).pvalue <= alpha)


def two_way_fixed_effects(values: np.ndarray, treated: np.ndarray) -> float:
    """The textbook TWFE coefficient on a balanced panel (double-demeaned dummy)."""
    def demean(matrix: np.ndarray) -> np.ndarray:
        return matrix - matrix.mean(axis=1, keepdims=True) - matrix.mean(axis=0, keepdims=True) + matrix.mean()

    dummy = demean(treated.astype(float))
    return float((dummy * demean(values)).sum() / (dummy * dummy).sum())


def evaluate_change_effect(
    seeds: int = 200, *, alpha: float = DEFAULT_ALPHA, draws: int = 199, base_seed: int = 20261203
) -> dict:
    """False alarms, detection and bias of the change-effect engine against known truth."""
    if seeds < 1:
        raise ValueError("seeds must be positive")
    report = {"seeds": seeds, "alpha": alpha, "draws": draws, "scenarios": []}
    for offset, scenario in enumerate(SCENARIOS):
        rng = np.random.default_rng(base_seed + offset)
        hits = naive = 0
        estimates, truths, naive_estimates = [], [], []
        for _ in range(seeds):
            case = scenario.generate(rng)
            result = ChangeEffectEngine(case.frame, prompt=case.prompt, alpha=alpha, draws=draws).analyze()
            item = (result.get("results") or [None])[0] if result.get("status") == "ok" else None
            if scenario.metric == "bias":
                if item is not None:
                    estimates.append(float(item["effect"]))
                    truths.append(case.truth)
                    naive_estimates.append(two_way_fixed_effects(case.values, case.treated_mask))
                continue
            flagged = bool(item and item.get("significant"))
            hits += flagged if scenario.metric == "false_alarm" else bool(
                flagged and np.sign(item["effect"]) == np.sign(case.truth)
            )
            if scenario.name == "panel_drifting_units":
                naive += bool(item and item.get("p_value") is not None and item["p_value"] <= alpha)
            else:
                naive += _naive_before_after(case, alpha)
        entry = {
            "name": scenario.name,
            "description": scenario.description,
            "metric": scenario.metric,
            "threshold": scenario.threshold,
        }
        if scenario.metric == "bias":
            truth = float(np.mean(truths)) if truths else float("nan")
            bias = abs(float(np.mean(estimates)) - truth) / abs(truth) if truths else float("inf")
            entry.update(
                evaluated=len(estimates),
                truth=round(truth, 4),
                mean_estimate=round(float(np.mean(estimates)), 4) if estimates else None,
                relative_bias=round(bias, 4),
                naive_mean_estimate=round(float(np.mean(naive_estimates)), 4) if naive_estimates else None,
                naive_relative_bias=round(abs(float(np.mean(naive_estimates)) - truth) / abs(truth), 4) if truths else None,
                passed=bool(len(estimates) >= 0.9 * seeds and bias <= scenario.threshold),
            )
        else:
            rate = hits / seeds
            # Two binomial standard errors, so a gate run on a few hundred
            # seeds does not fail (or pass) on sampling noise alone.
            allowance = 2.0 * float(np.sqrt(scenario.threshold * (1.0 - scenario.threshold) / seeds))
            passed = rate <= scenario.threshold + allowance if scenario.metric == "false_alarm" else rate >= scenario.threshold - allowance
            entry.update(rate=rate, naive_rate=naive / seeds, allowance=round(allowance, 4), passed=bool(passed))
        report["scenarios"].append(entry)
    report["passed"] = all(item["passed"] for item in report["scenarios"])
    return report


if __name__ == "__main__":  # pragma: no cover - manual reporting helper
    import json

    print(json.dumps(evaluate_change_effect(500), indent=2))
