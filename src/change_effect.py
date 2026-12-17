"""Estimate what a change (a promotion, a new price, a policy) did, with honest uncertainty.

"Did it work?" is the question business owners ask most, and the usual
answer, the average after the change minus the average before, mixes the
change with everything else that moved at the same time: growth, the season,
a holiday, a competitor.  This module answers it in two designs.

**Comparison units exist** (some stores, regions or users got the change and
others did not, possibly on different dates).  The effect is estimated by
imputation (Borusyak, Jaravel and Spiess 2024): a two-way model, unit level
plus a shared value per period, is fitted only on cells without the change
(units that never changed and the periods before a unit changed).  It
predicts what each changed cell would have been without the change, and the
effect is the average of actual minus predicted.  Unlike the classic
two-way fixed-effects regression it never compares a late adopter with an
early one, so staggered dates with effects that grow over time are not
biased.  Uncertainty comes from randomization inference: the same change
schedule is reassigned to other units many times, and the p-value is the
share of reassignments with an effect at least as large.  It needs no
normality, holds for any number of units, and says honestly when there are
too few units to ever reach significance.  Parallel trends, the assumption
behind the design, are checked by pretending the change happened a few
periods earlier, before it actually did.

**No comparison units** (one series that changed on a date).  The level
change at the date (the mean of a few periods after it minus the mean of as
many before) is compared with the level changes at every other date, where
nothing happened.  Their average is the usual drift and is subtracted; their
spread gives the uncertainty.  With a year of history before the change each
value is first compared with the same period a year earlier, which removes
the yearly season.  This design cannot separate the change from anything else
that happened on the same date, and the report says so.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats


GRAINS = ("day", "week", "month", "year")
FREQUENCY = {"day": "D", "week": "W-SUN", "month": "M", "year": "Y"}
MAX_PERIODS = 400
MIN_PRE_PERIODS = 8
#: With comparison units a changed unit needs only enough history for its own level.
MIN_PRE_PERIODS_PANEL = 3
MIN_POST_PERIODS = 1
HORIZON_CAP = {"day": 56, "week": 26, "month": 12, "year": 12}
PRETREND_LEADS = {"day": 14, "week": 4, "month": 3, "year": 3}
EXACT_LIMIT = 5_000
DEFAULT_DRAWS = 999
MIN_PLACEBO_DATES = 19
_ITERATIONS = 500
_TOLERANCE = 1e-10


# --------------------------------------------------------------------------
# Preparing a unit x period table
# --------------------------------------------------------------------------

def as_times(raw: pd.Series) -> pd.Series:
    """Dates as timestamps; whole numbers 1800-2100 are calendar years."""
    if pd.api.types.is_numeric_dtype(raw) and not pd.api.types.is_bool_dtype(raw):
        numbers = pd.to_numeric(raw, errors="coerce")
        filled = numbers.dropna()
        if not filled.empty and ((filled % 1) == 0).all() and filled.between(1800, 2100).all():
            return pd.to_datetime(numbers.astype("Int64").astype(str).where(numbers.notna()), format="%Y", errors="coerce")
        return pd.Series(pd.NaT, index=raw.index)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stamp = pd.to_datetime(raw, errors="coerce")
    if getattr(stamp.dt, "tz", None) is not None:
        stamp = stamp.dt.tz_convert("UTC").dt.tz_localize(None)
    return stamp


def choose_grain(times: pd.Series) -> Optional[str]:
    """The finest of day, week, month and year that gives at most ``MAX_PERIODS`` periods.

    Yearly values (one point per year) stay yearly: a finer grain would be
    mostly empty periods.
    """
    dated = as_times(times).dropna()
    if dated.empty:
        return None
    distinct = np.sort(dated.unique())
    if len(distinct) >= 2:
        gap = float(np.median(np.diff(distinct).astype("timedelta64[s]").astype(float))) / 86_400.0
        if gap > 300:
            return "year"
        if gap > 25:
            return "month" if _span_periods(dated, "month") <= MAX_PERIODS else "year"
    for grain in GRAINS:
        periods = dated.dt.to_period(FREQUENCY[grain])
        if int(periods.max().ordinal - periods.min().ordinal) + 1 <= MAX_PERIODS:
            return grain
    return None


def _span_periods(dated: pd.Series, grain: str) -> int:
    periods = dated.dt.to_period(FREQUENCY[grain])
    return int(periods.max().ordinal - periods.min().ordinal) + 1


_GRAIN_DAYS = {"day": 1.0, "week": 7.0, "month": 28.0, "year": 365.0}


def _one_point_per_period(times: pd.Series, grain: str) -> bool:
    """True when rows are already spaced a period apart (yearly rows, month-end dates).

    Such tables have no partly observed edge periods: a year stamped 1 January
    or a month stamped on its last day is the whole period.
    """
    distinct = np.sort(times.dropna().unique())
    if len(distinct) < 2:
        return True
    gap = float(np.median(np.diff(distinct).astype("timedelta64[s]").astype(float))) / 86_400.0
    return gap >= 0.9 * _GRAIN_DAYS[grain]


def period_table(
    times: pd.Series,
    values: pd.Series,
    units: Optional[pd.Series],
    grain: str,
    aggregation: str,
) -> tuple[pd.PeriodIndex, List[Any], np.ndarray]:
    """Aggregate rows to a unit x period matrix (NaN where a unit has no rows).

    Partly observed first and last periods are dropped: a week that holds
    only its Sunday would look like a collapse of a summed measure.  Rows
    already a period apart (yearly or monthly records) are whole periods.
    """
    stamp = as_times(times)
    numeric = pd.to_numeric(values, errors="coerce")
    owner = units if units is not None else pd.Series("all", index=times.index)
    frame = pd.DataFrame({"time": stamp, "value": numeric, "unit": owner})
    frame = frame[frame["time"].notna() & frame["unit"].notna() & np.isfinite(frame["value"].astype(float))]
    if frame.empty:
        return pd.PeriodIndex([], freq=FREQUENCY[grain]), [], np.zeros((0, 0))
    frame["period"] = frame["time"].dt.to_period(FREQUENCY[grain])
    grouped = frame.groupby(["unit", "period"])["value"]
    cells = (grouped.sum() if aggregation == "sum" else grouped.mean()).unstack("period")
    index = pd.period_range(frame["period"].min(), frame["period"].max(), freq=FREQUENCY[grain])
    cells = cells.reindex(columns=index)
    if grain != "day" and len(index) >= 3 and not _one_point_per_period(frame["time"], grain):
        first_day, last_day = frame["time"].min().normalize(), frame["time"].max().normalize()
        keep = np.ones(len(index), dtype=bool)
        if first_day > index[0].start_time.normalize():
            keep[0] = False
        if last_day < index[-1].end_time.normalize():
            keep[-1] = False
        cells = cells.loc[:, keep]
        index = index[keep]
    return index, list(cells.index), cells.to_numpy(dtype=float)


def first_period_after(index: pd.PeriodIndex, moment: pd.Timestamp) -> tuple[Optional[int], bool]:
    """Index of the first period that starts on or after ``moment`` and whether a period was split.

    A period that contains the change date part-way through is a mix of
    before and after; it is left out of the model and of the effect.
    """
    moment = pd.Timestamp(moment).normalize()
    for position, period in enumerate(index):
        start = period.start_time.normalize()
        if start >= moment:
            split = position > 0 and index[position - 1].end_time.normalize() >= moment
            return position, split
    return None, False


# --------------------------------------------------------------------------
# Two-way imputation
# --------------------------------------------------------------------------

def two_way_fit(values: np.ndarray, fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit levels and period values fitted by least squares on the ``fit`` cells only.

    Alternating projections solve the unbalanced two-way model exactly in the
    limit; a unit or period without fitted cells gets NaN (not identified).
    """
    use = fit & np.isfinite(values)
    rows, cols = values.shape
    data = np.where(use, values, 0.0)
    weight = use.astype(float)
    unit_n = weight.sum(axis=1)
    period_n = weight.sum(axis=0)
    unit = np.zeros(rows)
    period = np.zeros(cols)
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(_ITERATIONS):
            new_period = ((data - unit[:, None]) * weight).sum(axis=0) / np.where(period_n > 0, period_n, 1.0)
            new_unit = ((data - new_period[None, :]) * weight).sum(axis=1) / np.where(unit_n > 0, unit_n, 1.0)
            change = max(float(np.max(np.abs(new_period - period), initial=0.0)), float(np.max(np.abs(new_unit - unit), initial=0.0)))
            unit, period = new_unit, new_period
            if change < _TOLERANCE * (1.0 + float(np.max(np.abs(data), initial=0.0))):
                break
    unit[unit_n == 0] = np.nan
    period[period_n == 0] = np.nan
    return unit, period


def treatment_cells(starts: Sequence[Optional[int]], periods: int, horizon: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """``treated`` cells (on or after a unit's start, within ``horizon``) and ``excluded`` later cells."""
    starts_arr = np.array([np.inf if start is None else float(start) for start in starts])
    columns = np.arange(periods)[None, :]
    after = columns >= starts_arr[:, None]
    if horizon is None:
        return after, np.zeros_like(after)
    inside = columns < starts_arr[:, None] + horizon
    return after & inside, after & ~inside


@dataclass
class Imputation:
    effect: float
    baseline: float
    cells: int
    units: int
    event_effects: Dict[int, float] = field(default_factory=dict)
    pre_effects: Dict[int, float] = field(default_factory=dict)
    pre_rmse: float = float("nan")

    @property
    def statistic(self) -> float:
        """The effect in units of the changed units' own fit error before the change.

        Randomization inference is valid for any statistic; this one keeps a
        noisy unit that happens to draw the placebo from dominating the
        reference distribution (Abadie, Diamond and Hainmueller 2010 rank
        post/pre error ratios for the same reason).
        """
        if not np.isfinite(self.pre_rmse) or self.pre_rmse <= 0:
            return self.effect
        return self.effect / self.pre_rmse


def imputation_effect(
    values: np.ndarray,
    starts: Sequence[Optional[int]],
    *,
    horizon: Optional[int] = None,
    skip: Optional[np.ndarray] = None,
) -> Optional[Imputation]:
    """Average of actual minus predicted-without-change over the changed cells.

    ``skip`` marks cells left out entirely (split periods). Returns ``None``
    when no changed cell has a prediction.
    """
    treated, later = treatment_cells(starts, values.shape[1], horizon)
    ignored = later if skip is None else (later | skip)
    unit, period = two_way_fit(values, ~treated & ~ignored)
    predicted = unit[:, None] + period[None, :]
    usable = treated & ~ignored & np.isfinite(values) & np.isfinite(predicted)
    if not usable.any():
        return None
    gaps = (values - predicted)[usable]
    starts_arr = np.array([np.inf if start is None else float(start) for start in starts])
    offsets = (np.arange(values.shape[1])[None, :] - starts_arr[:, None])
    event = {}
    for offset in np.unique(offsets[usable]).astype(int):
        mask = usable & (offsets == offset)
        event[int(offset)] = float((values - predicted)[mask].mean())
    # Fit residuals of changed units before their change, by periods to go:
    # a visual check that they moved with the comparison units.
    changed = np.isfinite(starts_arr)[:, None]
    fitted_before = changed & ~treated & ~ignored & np.isfinite(values) & np.isfinite(predicted) & (offsets < 0)
    rmse = float(np.sqrt(np.mean((values - predicted)[fitted_before] ** 2))) if fitted_before.any() else float("nan")
    before = fitted_before & (offsets >= -12)
    pre = {}
    for offset in np.unique(offsets[before]).astype(int):
        mask = before & (offsets == offset)
        pre[int(offset)] = float((values - predicted)[mask].mean())
    return Imputation(
        pre_rmse=rmse,
        pre_effects=pre,
        effect=float(gaps.mean()),
        baseline=float(predicted[usable].mean()),
        cells=int(usable.sum()),
        units=int(usable.any(axis=1).sum()),
        event_effects=event,
    )


# --------------------------------------------------------------------------
# Randomization inference
# --------------------------------------------------------------------------

@dataclass
class PermutationResult:
    effect: float
    p_value: float
    draws: int
    exact: bool
    smallest_p: float
    placebo_quantile: float
    placebo_effects: List[float] = field(default_factory=list)


def _assignments(
    starts: Sequence[Optional[int]], draws: int, rng: np.random.Generator, exact_limit: int = EXACT_LIMIT
) -> tuple[List[List[Optional[int]]], bool]:
    """All distinct reassignments of the schedule when few, else ``draws`` random ones."""
    labels = list(starts)
    keys = [-1 if start is None else int(start) for start in labels]
    distinct = sorted(set(keys))
    if len(distinct) == 2:
        rare = min(distinct, key=lambda value: (keys.count(value), value))
        common = distinct[0] if rare == distinct[1] else distinct[1]
        size = keys.count(rare)
        if math.comb(len(keys), size) <= exact_limit:
            value = {key: (None if key == -1 else key) for key in distinct}
            return [
                [value[rare] if index in set(chosen) else value[common] for index in range(len(keys))]
                for chosen in itertools.combinations(range(len(keys)), size)
            ], True
    return [list(rng.permutation(np.array(labels, dtype=object))) for _ in range(draws)], False


def split_cells(starts: Sequence[Optional[int]], periods: int) -> np.ndarray:
    """The period just before each start: it holds days before and after the change."""
    cells = np.zeros((len(starts), periods), dtype=bool)
    for row, start in enumerate(starts):
        if start is not None and 1 <= start <= periods:
            cells[row, start - 1] = True
    return cells


def permutation_test(
    values: np.ndarray,
    starts: Sequence[Optional[int]],
    *,
    horizon: Optional[int] = None,
    split: bool = False,
    draws: int = DEFAULT_DRAWS,
    seed: int = 20261203,
    exact_limit: int = EXACT_LIMIT,
) -> Optional[PermutationResult]:
    """Reassign the change schedule to other units and rank the observed effect.

    Valid under the sharp null of no effect for any unit when the schedule
    could have fallen on any unit (exchangeable units).  With ``split`` the
    period holding the change date is left out, for every reassignment too.
    """
    periods = values.shape[1]

    def estimate(assignment: Sequence[Optional[int]]) -> Optional[Imputation]:
        skip = split_cells(assignment, periods) if split else None
        return imputation_effect(values, assignment, horizon=horizon, skip=skip)

    observed = estimate(starts)
    if observed is None:
        return None
    rng = np.random.default_rng(seed)
    assignments, exact = _assignments(starts, draws, rng, exact_limit)
    results = [result for result in map(estimate, assignments) if result is not None]
    if not results:
        return None
    placebo = [result.effect for result in results]
    magnitudes = np.abs(np.array(placebo))
    statistics = np.abs(np.array([result.statistic for result in results]))
    tolerance = 1e-9 * (1.0 + abs(observed.statistic))
    beyond = int(np.sum(statistics >= abs(observed.statistic) - tolerance))
    if exact:
        # The observed assignment is one of the enumerated ones.
        p_value, smallest = beyond / len(placebo), 1.0 / len(placebo)
    else:
        p_value, smallest = (1 + beyond) / (1 + len(placebo)), 1.0 / (1 + len(placebo))
    return PermutationResult(
        effect=observed.effect,
        p_value=float(min(1.0, p_value)),
        draws=len(placebo),
        exact=exact,
        smallest_p=float(smallest),
        placebo_quantile=float(np.quantile(magnitudes, 0.95)),
        placebo_effects=[float(value) for value in placebo],
    )


def pretrend_check(
    values: np.ndarray,
    starts: Sequence[Optional[int]],
    leads: int,
    *,
    draws: int = DEFAULT_DRAWS,
    seed: int = 20261204,
    exact_limit: int = EXACT_LIMIT,
    min_pre: int = MIN_PRE_PERIODS,
) -> Optional[Dict[str, Any]]:
    """Pretend each change happened ``leads`` periods early, using only data before it.

    Cells from the true change on are removed, so the pseudo effect can only
    come from changed units already drifting away from the others: the
    parallel-trends assumption failing.
    """
    treated, _ = treatment_cells(starts, values.shape[1])
    truncated = np.where(treated, np.nan, values)
    pseudo = [None if start is None else start - leads for start in starts]
    if any(start is not None and start < min_pre for start in pseudo):
        return None
    result = permutation_test(truncated, pseudo, horizon=leads, draws=draws, seed=seed, exact_limit=exact_limit)
    if result is None:
        return None
    return {"leads": int(leads), "effect": result.effect, "p_value": result.p_value, "smallest_p": result.smallest_p}


# --------------------------------------------------------------------------
# One series: the jump at the change date against jumps at other dates
# --------------------------------------------------------------------------

JUMP_CAP = {"day": 28, "week": 8, "month": 6, "year": 3}


def _jump(values: np.ndarray, start: int, width: int, gap: int = 0) -> float:
    """Mean of ``width`` periods from ``start`` minus the mean of ``width`` periods ending ``gap`` before it."""
    after = values[start:start + width]
    before = values[start - gap - width:start - gap]
    if np.isfinite(after).sum() < max(1, width // 2) or np.isfinite(before).sum() < max(1, width // 2):
        return float("nan")
    return float(np.nanmean(after) - np.nanmean(before))


PERIODS_PER_YEAR = {"day": 364, "week": 52, "month": 12, "year": 0}


def before_after(
    values: np.ndarray,
    grain: str,
    start: int,
    *,
    split: bool = False,
) -> Optional[Dict[str, Any]]:
    """The level change at ``start``, judged against the level changes at every other date.

    The statistic is the mean of the ``width`` periods after the change minus
    the mean of the ``width`` periods before it.  The same difference is taken
    at every date whose windows do not touch the change.  Their average is
    the usual drift (trend) over such a span and is subtracted; the p-value is
    judged against the spread of the drift-corrected jumps.  No trend shape is
    extrapolated.

    The window is the longest (up to four weeks of days, eight weeks or six
    months) that still leaves enough other dates to judge the spread; a
    shorter history gets a shorter window rather than no answer.

    With at least a year of history before the change, every value is first
    compared with the same period a year earlier (364 days keeps the
    weekday), which removes the yearly season: a summer peak then cannot pass
    for the effect of a change made in June.  With less history the season
    stays in, and ``seasonal_adjustment`` is False so the report can say so.
    """
    gap = 1 if split else 0
    largest = min(len(values) - start, start - gap, JUMP_CAP[grain])
    step = 7 if grain == "day" else 1
    smallest = MIN_WIDTH[grain]
    widths = [width for width in range(largest, smallest - 1, -1) if grain != "day" or width % step == 0]
    if not widths and largest >= MIN_POST_PERIODS:
        widths = [largest]
    fallback = None
    for width in widths:
        result = _jump_test(values, grain, start, width, gap)
        if result is None:
            continue
        if result.get("degrees_of_freedom", 0) >= MIN_JUMP_DEGREES:
            return result
        fallback = fallback or result
    return fallback


MIN_WIDTH = {"day": 7, "week": 4, "month": 3, "year": 2}
MIN_JUMP_DEGREES = 4


def _jump_test(values: np.ndarray, grain: str, start: int, width: int, gap: int) -> Optional[Dict[str, Any]]:
    """The jump test for one window width (whole weeks for daily data)."""
    lag = PERIODS_PER_YEAR[grain]
    if width < MIN_POST_PERIODS:
        return None
    yearly = lag > 0 and start - gap - lag >= max(width, MIN_PRE_PERIODS)
    if yearly:
        series = np.full(len(values), np.nan)
        series[lag:] = values[lag:] - values[:-lag]
        first = lag
        # Windows near one year after the change hold the change inside the lag.
        reserved = [(start - gap - width, start + width), (start + lag - gap - width, start + lag + width)]
    else:
        series = values.astype(float)
        first = 0
        reserved = [(start - gap - width, start + width)]
    if start - gap - first < max(width, MIN_PRE_PERIODS):
        return None
    observed = _jump(series, start, width, gap)
    if not np.isfinite(observed):
        return None
    placebo = []
    for fake in range(first + width, len(series) - width + 1):
        if any(fake + width > low and fake - width < high for low, high in reserved):
            continue
        jump = _jump(series, fake, width)
        if np.isfinite(jump):
            placebo.append(jump)
    before_mean = float(np.nanmean(values[start - gap - width:start - gap]))
    drift = float(np.mean(placebo)) if placebo else 0.0
    effect = observed - drift
    result: Dict[str, Any] = {
        "width": int(width),
        "seasonal_adjustment": bool(yearly),
        "raw_jump": float(np.nanmean(values[start:start + width]) - before_mean),
        "pre_level": before_mean,
        "drift": drift,
        "effect": effect,
        "baseline": float(np.nanmean(values[start:start + width])) - effect,
        "placebo_dates": len(placebo),
        "event_effects": {
            int(offset): float(values[start + offset] - before_mean)
            for offset in range(width) if np.isfinite(values[start + offset])
        },
    }
    degrees = len(placebo) // width - 1
    if degrees >= 1:
        # Neighbouring placebo jumps share most of their data, so roughly one
        # in ``width`` of them is independent.  The jump is compared with
        # their spread on a t reference with that many degrees of freedom;
        # ranking it among all of them would treat them as independent and
        # report too many effects (about 10% instead of 5% in simulations).
        spread = float(np.std(placebo, ddof=1))
        if spread > 0:
            statistic = effect / spread
            result["p_value"] = float(2.0 * stats.t.sf(abs(statistic), degrees))
            margin = float(stats.t.ppf(0.975, degrees)) * spread
            result["interval"] = (effect - margin, effect + margin)
            result["degrees_of_freedom"] = int(degrees)
    return result


# --------------------------------------------------------------------------
# One series: interrupted time series (segmented regression)
# --------------------------------------------------------------------------

#: Periods just before the change that are checked for a move the model did not expect.
LEAD_PERIODS = {"day": 28, "week": 8, "month": 6, "year": 3}
LEAD_ALPHA = 0.10
SIMULATIONS = 199
LEAD_SIMULATIONS = 99
_MIN_SPARE_ROWS = 6


def _season_columns(positions: np.ndarray, grain: str, harmonics: int) -> List[np.ndarray]:
    """Weekday columns (days) and ``harmonics`` sines and cosines of the yearly cycle."""
    columns: List[np.ndarray] = []
    if grain == "day":
        for day in range(1, 7):
            columns.append((positions % 7 == day).astype(float))
    period = YEAR_PERIODS.get(grain, 0.0)
    for harmonic in range(1, harmonics + 1):
        angle = 2.0 * np.pi * harmonic * positions / period
        columns.append(np.sin(angle))
        if not (period == 12.0 and harmonic == 6):  # sin(pi * t) is zero at whole months
            columns.append(np.cos(angle))
    return columns


YEAR_PERIODS = {"day": 364.0, "week": 52.0, "month": 12.0}
#: Yearly harmonics tried, by grain; 6 for months is a free value per calendar month.
HARMONIC_CHOICES = {"day": (0, 2, 3), "week": (0, 1, 2, 3), "month": (0, 1, 2, 3, 6)}


def _choose_harmonics(target: np.ndarray, positions: np.ndarray, start: int, grain: str) -> int:
    """The yearly season the history supports, by BIC on the periods before the change.

    A year of history is needed before any yearly term is tried.  A smooth
    season costs two columns; a December peak needs all six harmonics (one
    value per month).  BIC picks the shape the data before the change
    supports instead of a fixed one: a free month-by-month season fitted on
    three years spends most of the series on itself.
    """
    history = positions < start
    if grain not in YEAR_PERIODS or int(history.sum()) < YEAR_PERIODS[grain]:
        return 0
    y, t = target[history], positions[history]
    best, chosen = math.inf, 0
    for harmonics in HARMONIC_CHOICES[grain]:
        design = np.column_stack([np.ones(len(t)), t] + _season_columns(t, grain, harmonics))
        if design.shape[1] + _MIN_SPARE_ROWS > len(t):
            continue
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        rss = float(np.sum((y - design @ beta) ** 2))
        if rss <= 0:
            return harmonics
        bic = len(t) * math.log(rss / len(t)) + design.shape[1] * math.log(len(t))
        if bic < best:
            best, chosen = bic, harmonics
    return chosen


def _ar1(residuals: np.ndarray) -> float:
    denominator = float(np.sum(residuals[:-1] ** 2))
    if denominator <= 0:
        return 0.0
    return float(np.clip(np.sum(residuals[1:] * residuals[:-1]) / denominator, -0.95, 0.95))


def _prais_winsten(target: np.ndarray, design: np.ndarray, contrast: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Regression with AR(1) errors (Prais-Winsten, iterated): the contrast, its t statistic, coefficients."""
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    rho = _ar1(target - design @ beta)
    for _ in range(3):
        scale = math.sqrt(1.0 - rho ** 2)
        x = np.vstack([design[:1] * scale, design[1:] - rho * design[:-1]])
        y = np.concatenate([target[:1] * scale, target[1:] - rho * target[:-1]])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        rho = _ar1(target - design @ beta)
    errors = y - x @ beta
    degrees = max(1, len(target) - design.shape[1] - 1)
    covariance = float(errors @ errors) / degrees * np.linalg.pinv(x.T @ x)
    estimate = float(contrast @ beta)
    spread = math.sqrt(max(float(contrast @ covariance @ contrast), 1e-300))
    return estimate, estimate / spread, beta


BIAS_DRAWS = 40


def _residual(target: np.ndarray, design: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    return target - design @ beta


def _innovation_scale(residuals: np.ndarray, rho: float, parameters: int) -> float:
    innovations = residuals[1:] - rho * residuals[:-1]
    return float(np.std(innovations, ddof=min(len(innovations) - 1, parameters)))


def _ar_noise(rng: np.random.Generator, size: int, rho: float, scale: float) -> np.ndarray:
    shocks = rng.normal(0.0, scale, size + 50)
    noise = np.zeros(size + 50)
    for index in range(1, size + 50):
        noise[index] = shocks[index] + rho * noise[index - 1]
    return noise[50:]


def _segmented(
    target: np.ndarray, positions: np.ndarray, start: int, grain: str, sims: int, seed: int,
) -> Optional[Dict[str, Any]]:
    """Level and slope change at ``start`` with AR(1) errors; t judged against simulated series without a change."""
    pre_periods = int(np.sum(positions < start))
    base = [np.ones(len(positions)), (positions - start) / max(1.0, float(start))]
    base += _season_columns(positions, grain, _choose_harmonics(target, positions, start, grain))
    null_design = np.column_stack(base)
    after = positions >= start
    if not after.any() or pre_periods < max(MIN_PRE_PERIODS, null_design.shape[1] + _MIN_SPARE_ROWS):
        return None
    since = np.where(after, positions - start, 0).astype(float)
    design = np.column_stack([null_design, after.astype(float), since])
    contrast = np.zeros(design.shape[1])
    contrast[-2], contrast[-1] = 1.0, float(np.mean(since[after]))
    estimate, statistic, _ = _prais_winsten(target, design, contrast)
    if not np.isfinite(statistic):
        return None
    # Small samples make the AR(1) t statistic too wide-tailed for a t table (the
    # estimated correlation is biased low).  Its distribution is simulated instead:
    # series with the fitted trend, season and correlation but no change.
    null_beta, *_ = np.linalg.lstsq(null_design, target, rcond=None)
    fitted = null_design @ null_beta
    season_fit = null_design[:, 2:] @ null_beta[2:]
    residuals = target - fitted
    estimated = _ar1(residuals)
    rng = np.random.default_rng(seed)
    # The estimated correlation is biased low, more so with a trend and a season in
    # the model; the bias is measured on series simulated with it and added back once.
    rho = float(np.clip(estimated + (1.0 + 3.0 * estimated) / len(target), -0.95, 0.97))
    scale = _innovation_scale(residuals, rho, null_design.shape[1])
    refits = [_ar1(_residual(fitted + _ar_noise(rng, len(target), rho, scale), null_design)) for _ in range(BIAS_DRAWS)]
    rho = float(np.clip(rho + (rho - float(np.mean(refits))), -0.95, 0.97))
    scale = _innovation_scale(residuals, rho, null_design.shape[1])
    simulated = np.empty(sims)
    for draw in range(sims):
        _, simulated[draw], _ = _prais_winsten(fitted + _ar_noise(rng, len(target), rho, scale), design, contrast)
    simulated = np.abs(simulated[np.isfinite(simulated)])
    if simulated.size < 20:
        return None
    critical = float(np.quantile(simulated, 0.95))
    spread = abs(estimate / statistic)
    return {
        "estimate": estimate,
        "p_value": float((1 + np.sum(simulated >= abs(statistic))) / (simulated.size + 1)),
        "interval": (estimate - critical * spread, estimate + critical * spread),
        "autocorrelation": rho,
        "parameters": int(design.shape[1]),
        "season_terms": int(null_design.shape[1] - 2),
        "season_fit": season_fit,
    }


#: How much better a step elsewhere must fit than a step at the change date (in units of the error variance).
STEP_MARGIN = 4.0
#: A step this many periods or more before the change date counts as a move before the change.
EARLIER_BY = {"day": 7, "week": 2, "month": 2, "year": 2}


def _best_step(target: np.ndarray, positions: np.ndarray, start: int, reach: int, grain: str) -> Optional[int]:
    """Where a single step in level fits best within ``reach`` periods of the change date.

    Returns that position when it fits clearly better (by ``STEP_MARGIN`` error variances) than a
    step at the change date, otherwise None.  A step that fits best several periods before the
    change means the series moved before it: the date the person gave does not explain the move.
    """
    harmonics = _choose_harmonics(target, positions, start, grain)
    base = np.column_stack([np.ones(len(positions)), positions / max(1.0, float(start))]
                           + _season_columns(positions, grain, harmonics))
    scores: Dict[int, float] = {}
    for step in range(start - reach, start + reach + 1):
        moved = (positions >= step).astype(float)
        if moved.sum() < 2 or (1 - moved).sum() < base.shape[1] + _MIN_SPARE_ROWS:
            continue
        design = np.column_stack([base, moved])
        residual = _residual(target, design)
        scores[step] = float(residual @ residual)
    if start not in scores:
        return None
    best = min(scores, key=scores.get)
    if best > start - EARLIER_BY[grain]:
        return None
    variance = scores[best] / max(1, len(target) - base.shape[1] - 1)
    # Neighbouring errors move together, so a step fits noise better than with independent
    # errors; the margin grows with the long-run variance factor (1 + rho) / (1 - rho).
    design = np.column_stack([base, (positions >= best).astype(float)])
    rho = max(0.0, _ar1(_residual(target, design)))
    margin = STEP_MARGIN * (1.0 + rho) / (1.0 - min(rho, 0.9))
    if variance > 0 and (scores[start] - scores[best]) / variance > margin:
        return best
    return None


def interrupted_series(
    values: np.ndarray,
    grain: str,
    start: int,
    *,
    split: bool = False,
    sims: int = SIMULATIONS,
    seed: int = 0,
) -> Optional[Dict[str, Any]]:
    """The change at ``start`` as a break in the series' own trend and season (segmented regression).

    The series before the change gives a trend, a season and how strongly
    neighbouring periods move together (AR(1) errors, Prais-Winsten).  After
    the change the level and the slope may both differ: a jump on the day and
    an effect that grows are both effects.  The reported effect is their
    average over the periods after the change (at most ``HORIZON_CAP``),
    on the log scale when every value is positive (a relative effect, which
    also makes growth straight).  The p-value and the interval come from
    series simulated with the same trend, season and correlation but no
    change (a parametric bootstrap of the t statistic); a t table is too
    optimistic with a few dozen periods (in simulations 12-30% false alarms
    instead of 5%).

    The model trusts its trend.  ``lead_p_value`` checks that trust where it
    matters: the same test at a date ``LEAD_PERIODS`` before the change, on
    the history only.  A small value means the series had already moved
    shortly before the change, and the caller should not use this model.
    """
    horizon = min(len(values) - start, HORIZON_CAP[grain])
    if horizon < 1 or start < MIN_PRE_PERIODS:
        return None
    window = np.asarray(values[:start + horizon], dtype=float)
    positions = np.arange(len(window))
    keep = np.isfinite(window)
    if split and start >= 1:
        keep[start - 1] = False  # the period that holds the change date is part before, part after
    log_scale = bool(keep.any() and np.all(window[keep] > 0))
    target = np.log(window[keep]) if log_scale else window[keep]
    positions = positions[keep]
    fit = _segmented(target, positions, start, grain, sims, seed)
    if fit is None:
        return None
    lead = min(LEAD_PERIODS[grain], max(3, horizon))
    history = positions < start
    lead_fit = _segmented(target[history], positions[history], start - lead, grain, LEAD_SIMULATIONS, seed + 1) \
        if start - lead >= MIN_PRE_PERIODS else None
    # The model's effect must point the same way as the plain change from the last
    # ``lead`` periods before to the periods after (season removed).  A trend bent by a
    # move shortly before the change gives an "effect" that the plain change does not show.
    season = fit["season_fit"]
    recent = (positions < start) & (positions >= start - lead)
    later = positions >= start
    plain = float(np.mean((target - season)[later]) - np.mean((target - season)[recent])) if recent.any() else 0.0
    moved_at = _best_step(target, positions, start, 2 * lead, grain)
    after_values = window[start:][np.isfinite(window[start:])]
    actual = float(np.mean(after_values))
    low, high = fit["interval"]
    if log_scale:
        baseline = actual / math.exp(fit["estimate"])
        effect = actual - baseline
        interval = (baseline * (math.exp(low) - 1.0), baseline * (math.exp(high) - 1.0))
    else:
        effect = fit["estimate"]
        baseline = actual - effect
        interval = (low, high)
    return {
        "effect": float(effect),
        "baseline": float(baseline),
        "p_value": fit["p_value"],
        "interval": (float(interval[0]), float(interval[1])),
        "log_scale": log_scale,
        "periods_after": int(np.isfinite(window[start:]).sum()),
        "autocorrelation": fit["autocorrelation"],
        "season_terms": fit["season_terms"],
        "seasonal_adjustment": fit["season_terms"] > 0,
        "lead_periods": int(lead) if lead_fit else None,
        "lead_p_value": lead_fit["p_value"] if lead_fit else None,
        "moved_before": int(start - moved_at) if moved_at is not None else 0,
        "plain_change_agrees": bool(plain == 0.0 or math.copysign(1.0, plain) == math.copysign(1.0, fit["estimate"])),
        "simulations": int(sims),
    }
