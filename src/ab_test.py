"""Statistics for reading a randomized experiment (an A/B test).

The functions work on plain vectors of per-user values.  The engine in
``vibedash/ab_test_engine.py`` decides what a user, a variant and a metric
are; this module only answers, for one metric and one variant against the
control:

* is the split of users what the test was set up to give (sample-ratio
  mismatch, SRM)?  A broken split means the groups are no longer comparable
  and no effect should be read from them;
* how large is the difference, absolutely and relative to the control, with
  a confidence interval (Welch for means and rates, Fieller's interval for the
  relative lift, the delta method for ratio metrics such as revenue per order);
* how much of the noise can be removed with each user's value before the test
  (CUPED, Deng et al. 2013), which keeps the estimate unbiased because a
  pre-test value cannot be changed by the variant;
* what is the smallest effect the test could have detected (the minimum
  detectable effect at 80% power), so "no difference" is never read as "no
  effect" when the test was too small to see one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
from scipy import stats


SRM_ALPHA = 0.001
POWER = 0.80
#: CUPED is skipped when the pre-test value differs between variants this
#: clearly: it was probably measured after the start, and adjusting for it
#: would remove part of the effect.
BALANCE_ALPHA = 0.001
#: CUPED needs the covariate to explain at least this share of the variance
#: to be worth reporting; below it the adjustment only adds noise.
MIN_VARIANCE_REDUCTION = 0.01


@dataclass(frozen=True)
class Comparison:
    """One variant against the control on one metric."""

    n_control: int
    n_variant: int
    mean_control: float
    mean_variant: float
    difference: float
    standard_error: float
    degrees_of_freedom: float
    p_value: float
    interval: tuple[float, float]
    relative: Optional[float]
    relative_interval: Optional[tuple[float, float]]
    detectable_effect: float
    detectable_relative: Optional[float]
    adjustment: Dict[str, float] = field(default_factory=dict)


def srm_check(counts: Mapping[str, int], expected: Optional[Mapping[str, float]] = None) -> Dict[str, object]:
    """Chi-square goodness of fit of user counts against the planned split."""
    labels = list(counts)
    observed = np.array([float(counts[label]) for label in labels])
    total = float(observed.sum())
    if expected:
        weights = np.array([float(expected.get(label, 0.0)) for label in labels])
    else:
        weights = np.ones(len(labels))
    if total <= 0 or len(labels) < 2 or weights.sum() <= 0 or (weights <= 0).any():
        return {"p_value": None, "flagged": False, "observed_share": {}, "expected_share": {}}
    weights = weights / weights.sum()
    statistic, p_value = stats.chisquare(observed, total * weights)
    return {
        "p_value": float(p_value),
        "statistic": float(statistic),
        "flagged": bool(p_value < SRM_ALPHA),
        "observed_share": {label: float(value / total) for label, value in zip(labels, observed)},
        "expected_share": {label: float(value) for label, value in zip(labels, weights)},
    }


def _finish(
    n_control: int,
    n_variant: int,
    mean_control: float,
    mean_variant: float,
    var_control: float,
    var_variant: float,
    alpha: float,
    *,
    reference_mean: Optional[float] = None,
) -> Optional[Comparison]:
    """Welch difference, delta-method relative lift and the detectable effect.

    ``var_*`` are variances of the per-user values (or of the linearized
    values for a ratio); ``reference_mean`` is the unadjusted control mean the
    relative lift refers to (CUPED shifts both means by the same amount).
    """
    if n_control < 2 or n_variant < 2:
        return None
    a, b = var_control / n_control, var_variant / n_variant
    variance = a + b
    if not np.isfinite(variance) or variance <= 0:
        return None
    se = math.sqrt(variance)
    denominator = (a * a / (n_control - 1) if n_control > 1 else 0.0) + (b * b / (n_variant - 1) if n_variant > 1 else 0.0)
    df = variance * variance / denominator if denominator > 0 else float(n_control + n_variant - 2)
    difference = mean_variant - mean_control
    statistic = difference / se
    p_value = float(2.0 * stats.t.sf(abs(statistic), df))
    critical = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    interval = (difference - critical * se, difference + critical * se)
    detectable = (critical + float(stats.norm.ppf(POWER))) * se
    base = mean_control if reference_mean is None else reference_mean
    relative = relative_interval = detectable_relative = None
    if base > 0 and np.isfinite(base):
        ratio = (base + difference) / base
        relative = ratio - 1.0
        detectable_relative = detectable / base
        # Fieller's interval for variant mean / control mean: it excludes 1
        # exactly when the Welch test is significant, and keeps its coverage
        # with skewed revenue where the symmetric delta interval falls short.
        g = critical * critical * a / base ** 2
        if g < 1.0:
            half = critical / base * math.sqrt(b * (1.0 - g) + ratio * ratio * a)
            relative_interval = ((ratio - half) / (1.0 - g) - 1.0, (ratio + half) / (1.0 - g) - 1.0)
    return Comparison(
        n_control=int(n_control),
        n_variant=int(n_variant),
        mean_control=float(mean_control),
        mean_variant=float(mean_variant),
        difference=float(difference),
        standard_error=float(se),
        degrees_of_freedom=float(df),
        p_value=float(min(1.0, max(0.0, p_value))),
        interval=(float(interval[0]), float(interval[1])),
        relative=None if relative is None else float(relative),
        relative_interval=None if relative_interval is None else (float(relative_interval[0]), float(relative_interval[1])),
        detectable_effect=float(detectable),
        detectable_relative=None if detectable_relative is None else float(detectable_relative),
    )


def _clean(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def compare_means(control: Sequence[float], variant: Sequence[float], *, alpha: float = 0.05) -> Optional[Comparison]:
    """Difference of per-user means (a rate when the values are 0/1)."""
    c, v = _clean(control), _clean(variant)
    if c.size < 2 or v.size < 2:
        return None
    return _finish(c.size, v.size, float(c.mean()), float(v.mean()), float(c.var(ddof=1)), float(v.var(ddof=1)), alpha)


def compare_counts(successes_control: int, total_control: int, successes_variant: int, total_variant: int, *, alpha: float = 0.05) -> Optional[Comparison]:
    """Difference of two proportions from counts (a summary table of the test)."""
    if total_control < 2 or total_variant < 2:
        return None
    if not (0 <= successes_control <= total_control and 0 <= successes_variant <= total_variant):
        return None
    pc, pv = successes_control / total_control, successes_variant / total_variant
    # Variances of 0/1 values with n - 1 in the denominator, as for raw rows.
    vc = pc * (1 - pc) * total_control / (total_control - 1)
    vv = pv * (1 - pv) * total_variant / (total_variant - 1)
    return _finish(total_control, total_variant, pc, pv, vc, vv, alpha)


def compare_ratios(
    numerator_control: Sequence[float],
    denominator_control: Sequence[float],
    numerator_variant: Sequence[float],
    denominator_variant: Sequence[float],
    *,
    alpha: float = 0.05,
) -> Optional[Comparison]:
    """Ratio of sums per variant (revenue per order, clicks per session).

    The user is the randomized unit, so the ratio's variance comes from the
    per-user numerators and denominators (delta method), not from treating
    every order or session as independent.
    """
    def parts(numerator: Sequence[float], denominator: Sequence[float]):
        x, y = np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)
        keep = np.isfinite(x) & np.isfinite(y)
        x, y = x[keep], y[keep]
        if x.size < 2 or y.sum() <= 0:
            return None
        ratio = x.sum() / y.sum()
        linear = (x - ratio * y) / y.mean()  # per-user influence on the ratio
        return x.size, float(ratio), float(linear.var(ddof=1))

    control, variant = parts(numerator_control, denominator_control), parts(numerator_variant, denominator_variant)
    if control is None or variant is None:
        return None
    return _finish(control[0], variant[0], control[1], variant[1], control[2], variant[2], alpha)


def cuped_theta(values: np.ndarray, covariate: np.ndarray) -> Optional[float]:
    """Regression slope of the metric on its pre-test value, pooled over variants."""
    if values.size < 3 or covariate.var() <= 0:
        return None
    return float(np.cov(values, covariate, ddof=1)[0, 1] / covariate.var(ddof=1))


def compare_means_cuped(
    control: Sequence[float],
    variant: Sequence[float],
    control_before: Sequence[float],
    variant_before: Sequence[float],
    *,
    alpha: float = 0.05,
) -> Optional[Comparison]:
    """CUPED: the difference of means after removing what the pre-test value predicts.

    Returns ``None`` when the adjustment does not apply (the pre-test value is
    missing, constant, imbalanced between variants, or explains almost nothing);
    the caller then reports the plain comparison.
    """
    c, v = np.asarray(control, dtype=float), np.asarray(variant, dtype=float)
    cx, vx = np.asarray(control_before, dtype=float), np.asarray(variant_before, dtype=float)
    keep_c = np.isfinite(c) & np.isfinite(cx)
    keep_v = np.isfinite(v) & np.isfinite(vx)
    c, cx, v, vx = c[keep_c], cx[keep_c], v[keep_v], vx[keep_v]
    if c.size < 10 or v.size < 10:
        return None
    balance = stats.ttest_ind(vx, cx, equal_var=False)
    if not np.isfinite(balance.pvalue) or balance.pvalue < BALANCE_ALPHA:
        return None
    values, covariate = np.concatenate([c, v]), np.concatenate([cx, vx])
    theta = cuped_theta(values, covariate)
    if theta is None:
        return None
    centre = covariate.mean()
    ac, av = c - theta * (cx - centre), v - theta * (vx - centre)
    total = float(values.var(ddof=1))
    reduction = 1.0 - float(np.concatenate([ac, av]).var(ddof=1)) / total if total > 0 else 0.0
    if reduction < MIN_VARIANCE_REDUCTION:
        return None
    result = _finish(
        c.size, v.size, float(ac.mean()), float(av.mean()), float(ac.var(ddof=1)), float(av.var(ddof=1)), alpha,
        reference_mean=float(c.mean()),
    )
    if result is None:
        return None
    return Comparison(**{
        **result.__dict__,
        "mean_control": float(c.mean()),
        "mean_variant": float(v.mean()),
        "adjustment": {"theta": theta, "variance_reduction": reduction, "balance_p_value": float(balance.pvalue)},
    })


def holm(p_values: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (family-wise error control)."""
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * values[index]))
        adjusted[index] = running
    return [float(value) for value in adjusted]


# --------------------------------------------------------------------------
# Results checked every day: always-valid inference
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Look:
    """Cumulative per-variant summaries at one check (for example the end of a day)."""

    label: str
    n_control: int
    mean_control: float
    var_control: float
    n_variant: int
    mean_variant: float
    var_variant: float


def mixture_boundary(alpha: float) -> float:
    """Mixing-variance multiplier that makes the mixture boundary tightest near the last look.

    With tau^2 = V_last * (-2 log a + log(-2 log a + 1)) the normal-mixture
    sequential test is close to optimal at the sample size reached
    (Howard, Ramdas, McAuliffe and Sekhon 2021).
    """
    return -2.0 * math.log(alpha) + math.log(-2.0 * math.log(alpha) + 1.0)


def _likelihood_ratio(theta: float, variance: float, tau2: float) -> float:
    exponent = theta * theta * tau2 / (2.0 * variance * (variance + tau2))
    return math.sqrt(variance / (variance + tau2)) * math.exp(min(exponent, 700.0))


def _half_width(variance: float, tau2: float, alpha: float) -> float:
    return math.sqrt(2.0 * variance * (variance + tau2) / tau2 * (math.log(1.0 / alpha) + 0.5 * math.log((variance + tau2) / variance)))


def sequential_test(looks: Sequence[Look], *, alpha: float = 0.05) -> Optional[Dict[str, object]]:
    """Mixture sequential probability ratio test (mSPRT) over the checks made.

    The p-value and the confidence sequence stay valid whenever the test is
    stopped, including "stop as soon as it looks significant" (Johari, Pekelis
    and Walsh 2017): the chance that a variant without effect is ever declared
    a winner is at most alpha.  The price is width: at the same sample size the
    interval is about 1.4 times wider than the fixed-sample one.
    """
    usable = []
    for look in looks:
        if look.n_control < 2 or look.n_variant < 2:
            continue
        variance = look.var_control / look.n_control + look.var_variant / look.n_variant
        if variance > 0 and np.isfinite(variance):
            usable.append((look, variance))
    if not usable:
        return None
    last_look, last_variance = usable[-1]
    tau2 = last_variance * mixture_boundary(alpha)
    p_value, lower, upper = 1.0, -math.inf, math.inf
    crossed = None
    for look, variance in usable:
        theta = look.mean_variant - look.mean_control
        p_value = min(p_value, 1.0 / _likelihood_ratio(theta, variance, tau2))
        half = _half_width(variance, tau2, alpha)
        lower, upper = max(lower, theta - half), min(upper, theta + half)
        if crossed is None and p_value <= alpha:
            crossed = look.label
    theta = last_look.mean_variant - last_look.mean_control
    more = None
    if p_value > alpha and theta != 0:
        # How many times the current sample would make today's difference
        # conclusive, if it is real (the same tau keeps the comparison fair).
        for factor in (1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0):
            if 1.0 / _likelihood_ratio(theta, last_variance / factor, tau2) <= alpha:
                more = factor
                break
    if lower > upper:
        # Checks disagree beyond chance (the effect moved over time); keep the latest interval.
        half = _half_width(last_variance, tau2, alpha)
        lower, upper = theta - half, theta + half
    return {
        "p_value": float(min(1.0, p_value)),
        "interval": [float(lower), float(upper)],
        "looks": len(usable),
        "first_conclusive_look": crossed,
        "sample_factor_needed": more,
        "tau2": float(tau2),
    }


# --------------------------------------------------------------------------
# For whom did it work?  Differences of the effect between segments
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SegmentEffect:
    """The effect of one variant inside one segment, on the scale the segments are compared on."""

    n_control: int
    n_variant: int
    mean_control: float
    mean_variant: float
    estimate: float  # log(variant mean / control mean) on the relative scale, else the difference
    standard_error: float
    scale: str  # relative or absolute


def segment_effect(control: Sequence[float], variant: Sequence[float], *, scale: str = "relative") -> Optional[SegmentEffect]:
    """Effect inside a segment.

    On the relative scale the estimate is the log of the ratio of means, with
    the delta-method variance var(c)/(n m_c^2) + var(v)/(n m_v^2): a lift of
    +10% in every segment is then the *same* effect even when the segments'
    baselines differ, which is how lifts are read in practice.  The absolute
    scale (difference of means) is used when a mean is not positive.
    """
    c, v = _clean(control), _clean(variant)
    if c.size < 2 or v.size < 2:
        return None
    mc, mv = float(c.mean()), float(v.mean())
    vc, vv = float(c.var(ddof=1)) / c.size, float(v.var(ddof=1)) / v.size
    if scale == "relative":
        if mc <= 0 or mv <= 0:
            return None
        estimate = math.log(mv / mc)
        variance = vc / mc ** 2 + vv / mv ** 2
    else:
        estimate = mv - mc
        variance = vc + vv
    if not np.isfinite(variance) or variance <= 0:
        return None
    return SegmentEffect(int(c.size), int(v.size), mc, mv, float(estimate), float(math.sqrt(variance)), scale)


def heterogeneity(estimates: Sequence[float], standard_errors: Sequence[float]) -> Optional[Dict[str, object]]:
    """Does the effect differ between segments?  Cochran's Q with random-effects shrinkage.

    Q compares each segment's effect with their precision-weighted mean; under
    "the same effect everywhere" it follows a chi-square with k - 1 degrees of
    freedom.  This one test per segmentation replaces k separate tests of
    "did it work in segment i", which is where false findings come from: with
    13 segments an A/A test shows at least one "winning" segment about 40% of
    the time.

    The between-segment variance tau^2 (DerSimonian-Laird) shrinks each
    segment's effect toward the common one in proportion to its noise, so the
    largest segment effect is not over-reported (the winner's curse).
    """
    d, s = np.asarray(estimates, dtype=float), np.asarray(standard_errors, dtype=float)
    keep = np.isfinite(d) & np.isfinite(s) & (s > 0)
    d, s = d[keep], s[keep]
    if d.size < 2:
        return None
    w = 1.0 / s ** 2
    pooled = float(np.sum(w * d) / np.sum(w))
    q = float(np.sum(w * (d - pooled) ** 2))
    df = d.size - 1
    p_value = float(stats.chi2.sf(q, df))
    scale = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (q - df) / scale) if scale > 0 else 0.0
    weight = tau2 / (tau2 + s ** 2)
    return {
        "q": q,
        "df": df,
        "p_value": p_value,
        "pooled": pooled,
        "pooled_se": float(math.sqrt(1.0 / np.sum(w))),
        "tau2": tau2,
        "shrunken": [float(pooled + share * (value - pooled)) for share, value in zip(weight, d)],
    }
