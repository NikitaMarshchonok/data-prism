"""Experiments on Data Prism itself: who sees which version, and did the change help.

The same rules the product applies to its users' A/B tests apply to its own:

* **Assignment** is a hash of the experiment's salt and the visitor, so a visitor always sees the
  same variant, no table of assignments is needed and the split cannot drift with traffic.
* **Exposure** is recorded the first time a visitor actually sees the variant.  Only exposed visitors
  are analysed, and only once they had the full ``within_days`` to convert ("matured"), so the last
  days never drag the rate down.
* **The split is checked first** (sample-ratio mismatch, chi-square at 0.001).  A broken split means
  the groups are not comparable and no effect is read, however good it looks.
* **The plan is fixed before the start**: the baseline rate, the smallest effect worth shipping and
  from them the sample size per variant.  The mixing variance of the always-valid test (mSPRT,
  Johari, Pekelis and Walsh 2017) is set from that plan, not from the data, so looking every day
  and stopping at the first significant day keeps the false-win rate at ``alpha``.
* **Guardrails**: events that must not fall (for example people who upload their own data).  A
  primary win with a guardrail that is reliably worse is a trade-off, not a win.
* **The result is a Finding** (``src.core.contract``), with the same verdicts and evidence levels as
  every engine: better, worse, mixed, no reliable difference, keep collecting, invalid design.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from scipy import stats

from src.ab_test import _half_width, _likelihood_ratio, compare_counts, mixture_boundary, srm_check
from src.core.contract import Check, Effect, Finding
from src.product_analytics import EVENTS, _first_after, _timelines

ENGINE = "product_experiment"


@dataclass(frozen=True)
class Experiment:
    """One planned experiment on the product.  The first variant is the control."""

    name: str
    hypothesis: str
    variants: Tuple[str, str]
    metric: str
    baseline_rate: float
    minimum_effect: float  # absolute lift of the metric rate worth shipping, such as 0.05 = 5 points
    weights: Tuple[float, float] = (0.5, 0.5)
    guardrails: Tuple[str, ...] = ()  # events whose rate must not fall by more than ``margin``
    margin: float = 0.03
    within_days: int = 7
    alpha: float = 0.05
    power: float = 0.80
    salt: str = ""

    def __post_init__(self) -> None:
        if len(self.variants) != 2 or len(set(self.variants)) != 2:
            raise ValueError("an experiment compares exactly two distinct variants")
        if len(self.weights) != 2 or min(self.weights) <= 0:
            raise ValueError("each variant needs a positive share of traffic")
        for event in (self.metric, *self.guardrails):
            if event not in EVENTS:
                raise ValueError(f"unknown product event {event!r}")
        if not 0 < self.baseline_rate < 1 or not 0 < self.minimum_effect < 1 - self.baseline_rate:
            raise ValueError("the baseline rate and the effect must describe a rate between 0 and 1")

    @property
    def key(self) -> str:
        return self.salt or self.name

    def planned_per_variant(self) -> int:
        """Visitors per variant to detect ``minimum_effect`` with ``power`` (two proportions, two-sided).

        For unequal weights the smaller variant gets this many and the larger one proportionally more.
        """
        p1, p2 = self.baseline_rate, self.baseline_rate + self.minimum_effect
        ratio = max(self.weights) / min(self.weights)  # larger arm = ratio * smaller arm
        z_alpha = stats.norm.ppf(1 - self.alpha / 2)
        z_power = stats.norm.ppf(self.power)
        pooled = (p1 + ratio * p2) / (1 + ratio)
        numerator = (z_alpha * math.sqrt(pooled * (1 - pooled) * (1 + 1 / ratio))
                     + z_power * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / ratio)) ** 2
        return int(math.ceil(numerator / self.minimum_effect ** 2))

    def planned_variance(self) -> float:
        """Variance of the rate difference at the planned size: it fixes the mSPRT mixing variance."""
        n_small = self.planned_per_variant()
        ratio = max(self.weights) / min(self.weights)
        p = self.baseline_rate
        return p * (1 - p) / n_small + p * (1 - p) / (n_small * ratio)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "hypothesis": self.hypothesis, "variants": list(self.variants),
                "weights": list(self.weights), "metric": self.metric, "baseline_rate": self.baseline_rate,
                "minimum_effect": self.minimum_effect, "guardrails": list(self.guardrails), "margin": self.margin,
                "within_days": self.within_days, "alpha": self.alpha, "power": self.power,
                "planned_per_variant": self.planned_per_variant()}


#: Experiments the product knows.  None runs unless DATA_PRISM_EXPERIMENTS names it.
EXPERIMENTS: Dict[str, Experiment] = {
    "landing_demo_first": Experiment(
        name="landing_demo_first",
        hypothesis=("Making the demo the main button of the first screen gets more new visitors to a result "
                    "within 7 days than leading with the upload form, without fewer of them trying their own data."),
        variants=("upload_first", "demo_first"),
        metric="result_ready",
        baseline_rate=0.30,
        minimum_effect=0.05,
        guardrails=("data_checked", "result_used"),
        margin=0.03,
    ),
}


def active_experiments(setting: Optional[str]) -> Tuple[str, ...]:
    """Names from a comma-separated setting that are known experiments, in registry order."""
    wanted = {part.strip() for part in str(setting or "").split(",") if part.strip()}
    return tuple(name for name in EXPERIMENTS if name in wanted)


def assign(experiment: Experiment, visitor: str) -> str:
    """The visitor's variant: the same every time, independent between experiments."""
    digest = hashlib.sha256(f"{experiment.key}:{visitor}".encode("utf-8")).digest()
    point = int.from_bytes(digest[:8], "big") / 2 ** 64
    share = experiment.weights[0] / sum(experiment.weights)
    return experiment.variants[0] if point < share else experiment.variants[1]


# ---------------------------------------------------------------------- analysis

def _now(now: Optional[datetime]) -> datetime:
    value = now or datetime.now(timezone.utc)
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _converted(timeline: Mapping[str, Sequence[Tuple[datetime, Optional[str]]]], event: str, start: datetime,
               within: timedelta) -> bool:
    return _first_after(timeline.get(event, ()), start, start + within) is not None


def _guardrail(event: str, control: Tuple[int, int], variant: Tuple[int, int], margin: float,
               alpha: float) -> Dict[str, Any]:
    comparison = compare_counts(control[0], control[1], variant[0], variant[1], alpha=alpha)
    item: Dict[str, Any] = {"event": event, "control": list(control), "variant": list(variant), "margin": margin}
    if comparison is None:
        item.update(status="unclear", difference=None, interval=None)
        return item
    low, high = comparison.interval
    if high < 0 and -comparison.difference > margin / 2:
        status = "harmed"       # reliably lower, by a noticeable amount
    elif low > -margin:
        status = "safe"         # any fall is smaller than the margin
    else:
        status = "unclear"      # the interval still allows a fall beyond the margin
    item.update(status=status, difference=comparison.difference, interval=[low, high])
    return item


def analyze(experiment: Experiment, exposures: Iterable[Tuple[str, str, datetime]],
            rows: Iterable[Tuple[str, str, datetime, Optional[str]]], *, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Read the experiment: the split, the effect on the metric, the guardrails and a Finding."""
    now = _now(now)
    within = timedelta(days=experiment.within_days)
    control_name, variant_name = experiment.variants
    exposed = [(visitor, arm, moment) for visitor, arm, moment in exposures if arm in experiment.variants]
    timelines = _timelines(rows)
    counts = {arm: sum(1 for _, a, _ in exposed if a == arm) for arm in experiment.variants}
    split = srm_check(counts, dict(zip(experiment.variants, experiment.weights)))
    matured = sorted((moment, visitor, arm) for visitor, arm, moment in exposed if moment + within <= now)
    planned = experiment.planned_per_variant()
    ratio = max(experiment.weights) / min(experiment.weights)
    small_arm = experiment.variants[experiment.weights.index(min(experiment.weights))]

    outcome: Dict[str, Dict[str, int]] = {arm: {"visitors": 0, "converted": 0} for arm in experiment.variants}
    guard_counts = {event: {arm: [0, 0] for arm in experiment.variants} for event in experiment.guardrails}
    looks: List[Tuple[str, Dict[str, Dict[str, int]]]] = []
    current_day = None
    for moment, visitor, arm in matured:
        day = moment.strftime("%Y-%m-%d")
        if current_day is not None and day != current_day:
            looks.append((current_day, {a: dict(v) for a, v in outcome.items()}))
        current_day = day
        timeline = timelines.get(visitor, {})
        outcome[arm]["visitors"] += 1
        outcome[arm]["converted"] += _converted(timeline, experiment.metric, moment, within)
        for event in experiment.guardrails:
            guard_counts[event][arm][1] += 1
            guard_counts[event][arm][0] += _converted(timeline, event, moment, within)
    if current_day is not None:
        looks.append((current_day, {a: dict(v) for a, v in outcome.items()}))

    sequential = _sequential(experiment, looks)
    fixed = compare_counts(outcome[control_name]["converted"], outcome[control_name]["visitors"],
                           outcome[variant_name]["converted"], outcome[variant_name]["visitors"],
                           alpha=experiment.alpha)
    guardrails = [_guardrail(event, tuple(guard_counts[event][control_name]), tuple(guard_counts[event][variant_name]),
                             experiment.margin, experiment.alpha) for event in experiment.guardrails]
    progress = outcome[small_arm]["visitors"] / planned if planned else None
    report = {
        "experiment": experiment.to_dict(),
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exposed": counts,
        "split": split,
        "matured": {arm: dict(value) for arm, value in outcome.items()},
        "rates": {arm: (value["converted"] / value["visitors"] if value["visitors"] else None)
                  for arm, value in outcome.items()},
        "sequential": sequential,
        "fixed_sample": None if fixed is None else {
            "difference": fixed.difference, "interval": list(fixed.interval), "p_value": fixed.p_value,
            "relative": fixed.relative, "note": "for reference only: valid at the planned size, not at every look"},
        "guardrails": guardrails,
        "progress": None if progress is None else round(progress, 3),
        "larger_variant_planned": int(math.ceil(planned * ratio)),
    }
    report["finding"] = _finding(experiment, report).to_dict()
    return report


def _sequential(experiment: Experiment, looks: Sequence[Tuple[str, Mapping[str, Mapping[str, int]]]]) -> Optional[Dict[str, Any]]:
    """mSPRT on the rate difference with the mixing variance fixed by the plan."""
    tau2 = experiment.planned_variance() * mixture_boundary(experiment.alpha)
    control_name, variant_name = experiment.variants
    p_value, lower, upper, crossed, last = 1.0, -math.inf, math.inf, None, None
    used = 0
    for label, state in looks:
        nc, nv = state[control_name]["visitors"], state[variant_name]["visitors"]
        if nc < 2 or nv < 2:
            continue
        pc, pv = state[control_name]["converted"] / nc, state[variant_name]["converted"] / nv
        # A rate of exactly 0 or 1 has no variance; borrow the pooled rate so early looks stay usable.
        pooled = (state[control_name]["converted"] + state[variant_name]["converted"]) / (nc + nv)
        vc = pc * (1 - pc) if 0 < pc < 1 else pooled * (1 - pooled)
        vv = pv * (1 - pv) if 0 < pv < 1 else pooled * (1 - pooled)
        variance = vc / nc + vv / nv
        if variance <= 0:
            continue
        used += 1
        theta = pv - pc
        p_value = min(p_value, 1.0 / _likelihood_ratio(theta, variance, tau2))
        half = _half_width(variance, tau2, experiment.alpha)
        lower, upper = max(lower, theta - half), min(upper, theta + half)
        if crossed is None and p_value <= experiment.alpha:
            crossed = label
        last = (theta, variance)
    if last is None:
        return None
    if lower > upper:
        half = _half_width(last[1], tau2, experiment.alpha)
        lower, upper = last[0] - half, last[0] + half
    return {"difference": last[0], "p_value": min(1.0, p_value), "interval": [lower, upper], "looks": used,
            "first_conclusive_look": crossed, "tau2": tau2}


def _finding(experiment: Experiment, report: Mapping[str, Any]) -> Finding:
    control_name, variant_name = experiment.variants
    subject = (experiment.name, experiment.metric)
    split = report["split"]
    sequential = report["sequential"]
    rates = report["rates"]
    checks = [Check("sample_ratio", "failed" if split.get("flagged") else "passed",
                    f"p = {split['p_value']:.4f}" if split.get("p_value") is not None else "not enough visitors yet")]
    for guard in report["guardrails"]:
        checks.append(Check(f"guardrail:{guard['event']}",
                            {"harmed": "failed", "safe": "passed"}.get(guard["status"], "warning"), guard["status"]))
    limitations = (
        "Visitors are browsers: one person on two browsers is two visitors.",
        "Visitors who opted out of product analytics, or whose browser sends Global Privacy Control, are not in the test.",
    )
    common = dict(engine=ENGINE, task="experiment", kind="product_experiment", subject=subject,
                  baseline=f"{control_name} (control)", checks=tuple(checks), limitations=limitations,
                  source=f"product_experiments.{experiment.name}")
    if split.get("flagged"):
        return Finding(status="answered", verdict="invalid_design", evidence="strong",
                       headline=(f"The split of {experiment.name} is broken (sample-ratio mismatch): the groups are "
                                 "not comparable, so no effect is read."),
                       action="Find why one variant gets more visitors (a redirect, a bot, a cache), fix it and restart.",
                       **common)
    if sequential is None:
        return Finding(status="insufficient_data", verdict="not_answered", evidence="none",
                       headline=f"{experiment.name}: no visitor has had the full {experiment.within_days} days yet.",
                       **common)
    effect = Effect.build(sequential["difference"], "absolute",
                          f"change of the {experiment.metric} rate ({variant_name} minus {control_name})",
                          sequential["interval"], 1 - experiment.alpha)
    rate_text = (f"{rates[variant_name]:.1%} with {variant_name} against {rates[control_name]:.1%} with {control_name}"
                 if rates[variant_name] is not None and rates[control_name] is not None else "")
    harmed = [guard["event"] for guard in report["guardrails"] if guard["status"] == "harmed"]
    if sequential["p_value"] <= experiment.alpha:
        better = sequential["difference"] > 0
        if better and harmed:
            return Finding(status="answered", verdict="mixed", evidence="moderate", effect=effect,
                           headline=(f"{variant_name} raises {experiment.metric} ({rate_text}) but lowers "
                                     f"{', '.join(harmed)}: a trade-off, not a clear win."),
                           action="Decide whether the gain is worth the loss before shipping.", **common)
        return Finding(status="answered", verdict="better" if better else "worse", evidence="strong", effect=effect,
                       headline=f"{variant_name} {'beats' if better else 'loses to'} {control_name} on {experiment.metric}: {rate_text}.",
                       action=(f"Ship {variant_name}." if better else f"Keep {control_name}; stop the experiment."),
                       **common)
    upper = sequential["interval"][1]
    lower = sequential["interval"][0]
    points = f"{experiment.minimum_effect * 100:.0f} percentage points"
    progress = report["progress"] or 0.0
    if progress >= 1 and upper < experiment.minimum_effect and lower > -experiment.minimum_effect:
        return Finding(status="answered", verdict="no_reliable_difference", evidence="none", effect=effect,
                       headline=(f"At the planned size, {variant_name} and {control_name} do not differ reliably on "
                                 f"{experiment.metric} ({rate_text}); an effect of {points} or more is ruled out."),
                       action="Keep the simpler version and stop the experiment.", **common)
    if progress >= 2:
        return Finding(status="answered", verdict="no_reliable_difference", evidence="none", effect=effect,
                       headline=(f"At twice the planned size, {variant_name} and {control_name} still do not differ "
                                 f"reliably on {experiment.metric} ({rate_text}); any effect is too small to find "
                                 "with this traffic."),
                       action="Keep the simpler version and stop the experiment.", **common)
    return Finding(status="answered", verdict="keep_collecting", evidence="weak", effect=effect,
                   headline=(f"{experiment.name}: not decided yet ({rate_text}); {report['progress']:.0%} of the "
                             "planned visitors have had the full time to convert."),
                   action="Keep the experiment running; the result stays valid whenever you look.", **common)
