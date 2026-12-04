"""Synthetic ground-truth evaluation of the A/B test reader.

Each scenario draws seeded experiment tables whose truth is known and runs
the whole engine on them: finding the split, rolling events up per user,
the split check, the tests and the recommendation.  Thresholds are the
contract; a change that names winners in A/A tests, misses real lifts or
reads a broken split fails the test suite.

Every scenario also reports what a common shortcut would conclude:

* several metrics: a win on *any* metric at p < 0.05, without correction;
* events: a t-test on event rows, as if every order were its own user;
* three variants: any variant at p < 0.05 against the control, uncorrected;
* pre-test values: the same test without CUPED (and, for the conversion
  lift, the plain test on conversion alone, which ignores the check metrics);
* results checked every day: the p-value at the check where the test was stopped;
* segments: "it worked for segment X" from any of 13 segments at p < 0.05, and
  "it worked on one device but not another" (one significant, one not);
* the summary table, the novelty checks, the remaining segment checks and the
  broken split have no shortcut to compare with.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .ab_test_engine import DEFAULT_ALPHA, ABTestEngine


@dataclass(frozen=True)
class Scenario:
    name: str
    metric: str  # false_alarm or detection
    threshold: float
    generate: Callable[[np.random.Generator], Tuple[pd.DataFrame, str]]
    hit: Callable[[dict], bool]
    naive: Optional[Callable[[pd.DataFrame, float], bool]]
    description: str


def _split(rng: np.random.Generator, users: int, labels=("control", "treatment"), shares=None) -> np.ndarray:
    return rng.choice(np.array(labels, dtype=object), size=users, p=shares)


def _users(rng: np.random.Generator, *, users: int = 20_000, lift: float = 0.0, base: float = 0.05) -> pd.DataFrame:
    group = _split(rng, users)
    treated = group == "treatment"
    converted = rng.random(users) < base * np.where(treated, 1.0 + lift, 1.0)
    revenue = np.where(converted, rng.lognormal(3.5, 1.0, users), 0.0)
    return pd.DataFrame({
        "user_id": np.arange(1, users + 1),
        "group": group,
        "converted": converted.astype(int),
        "revenue": revenue,
        "pages_viewed": rng.poisson(rng.gamma(2.0, 2.0, users)) + 1,
        "minutes_on_site": rng.gamma(2.0, 3.0, users),
    })


def _heavy_revenue(rng: np.random.Generator) -> pd.DataFrame:
    users = 6_000
    group = _split(rng, users, ("A", "B"))
    buyer = rng.random(users) < 0.08
    return pd.DataFrame({"variant": group, "revenue": np.where(buyer, rng.lognormal(3.0, 1.4, users), 0.0)})


def _events(rng: np.random.Generator) -> pd.DataFrame:
    """Orders of repeat customers: a customer's orders are alike, so rows are not independent."""
    users = 3_000
    group = _split(rng, users)
    taste = rng.normal(0.0, 1.2, users)
    orders = rng.poisson(rng.gamma(1.5, 2.0, users)) + 1
    owner = np.repeat(np.arange(users), orders)
    value = np.exp(3.0 + taste[owner] + rng.normal(0.0, 0.4, owner.size))
    return pd.DataFrame({"customer_id": owner + 1000, "variant": group[owner], "order_value": value})


def _three_variants(rng: np.random.Generator) -> pd.DataFrame:
    users = 30_000
    return pd.DataFrame({
        "variant": _split(rng, users, ("control", "B", "C")),
        "signed_up": (rng.random(users) < 0.10).astype(int),
    })


def _with_history(rng: np.random.Generator, lift: float = 0.0) -> pd.DataFrame:
    users = 4_000
    group = _split(rng, users)
    habit = rng.gamma(2.0, 25.0, users)
    before = habit * rng.lognormal(0.0, 0.25, users)
    after = habit * rng.lognormal(0.0, 0.25, users) * np.where(group == "treatment", 1.0 + lift, 1.0)
    return pd.DataFrame({"group": group, "spend": after, "spend_before": before})


def _broken_split(rng: np.random.Generator) -> pd.DataFrame:
    frame = _users(rng, users=40_000)
    lost = (frame["group"] == "treatment") & (rng.random(len(frame)) < 0.05)
    return frame[~lost].reset_index(drop=True)


def _summary_table(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for day in pd.date_range("2025-03-03", periods=14):
        for label in ("A", "B"):
            visitors = int(rng.poisson(1_500))
            rows.append({"date": day, "variant": label, "visitors": visitors, "purchases": int(rng.binomial(visitors, 0.04))})
    return pd.DataFrame(rows)


def _dated_users(rng: np.random.Generator, *, days: int = 28, per_day: int = 2_000, lift: float = 0.0,
                 early_only: bool = False) -> pd.DataFrame:
    """Users assigned day by day; ``early_only`` gives the lift only to the first half (a novelty effect)."""
    users = days * per_day
    day = np.repeat(np.arange(days), per_day)
    group = _split(rng, users)
    gain = np.where(group == "treatment", lift, 0.0)
    if early_only:
        gain = np.where(day < days // 2, gain, 0.0)
    converted = rng.random(users) < 0.05 * (1.0 + gain)
    stamps = pd.Timestamp("2025-03-03") + pd.to_timedelta(day, unit="D") + pd.to_timedelta(rng.integers(0, 86_400, users), unit="s")
    return pd.DataFrame({"user_id": np.arange(1, users + 1), "assigned_at": stamps, "group": group, "converted": converted.astype(int)})


def _stopped_when_significant(rng: np.random.Generator) -> pd.DataFrame:
    """An A/A test checked every evening and stopped the first time p < 0.05 (or after 28 days)."""
    frame = _dated_users(rng)
    day = (frame["assigned_at"] - frame["assigned_at"].min()).dt.days
    for last in range(1, int(day.max()) + 1):
        seen = frame[day <= last]
        control, treatment = seen.loc[seen["group"] == "control", "converted"], seen.loc[seen["group"] == "treatment", "converted"]
        if stats.ttest_ind(treatment, control, equal_var=False).pvalue <= 0.05:
            return seen.reset_index(drop=True)
    return frame


def _naive_last_check(frame: pd.DataFrame, alpha: float) -> bool:
    return _welch(frame, "group", "converted", "control", "treatment") <= alpha


def _decision(report: dict) -> str:
    return str((report.get("recommendation") or {}).get("decision"))


def _any_primary_win(report: dict) -> bool:
    return any(item.get("primary") and item.get("significant") for item in report.get("results") or [])


def _welch(frame: pd.DataFrame, split: str, column: str, control, other) -> float:
    a, b = frame.loc[frame[split] == control, column], frame.loc[frame[split] == other, column]
    return float(stats.ttest_ind(b, a, equal_var=False).pvalue)


def _naive_any_metric(frame: pd.DataFrame, alpha: float) -> bool:
    return any(_welch(frame, "group", column, "control", "treatment") <= alpha
               for column in ("converted", "revenue", "pages_viewed", "minutes_on_site"))


_DEVICES = np.array(["mobile", "desktop", "tablet"], dtype=object)


def _segmented(rng: np.random.Generator, *, users: int = 120_000, lift=None, base=None, plan_effect: float = 0.0) -> pd.DataFrame:
    """Users with device, country and new/returning; ``lift`` and ``base`` map a device to its lift and baseline."""
    group = _split(rng, users)
    device = rng.choice(_DEVICES, size=users, p=[0.5, 0.35, 0.15])
    gain = pd.Series(device).map(lambda name: (lift or {}).get(name, 0.0)).to_numpy(float)
    rate = pd.Series(device).map(lambda name: (base or {}).get(name, 0.05)).to_numpy(float)
    treated = group == "treatment"
    converted = rng.random(users) < rate * np.where(treated, 1.0 + gain, 1.0)
    frame = pd.DataFrame({
        "user_id": np.arange(1, users + 1),
        "group": group,
        "device": device,
        "country": rng.choice(np.array(list("ABCDEFGH"), dtype=object), size=users),
        "new_user": rng.integers(0, 2, users),
        "converted": converted.astype(int),
    })
    if plan_effect:
        # Chosen after seeing the variant: the treatment nudges users to the pro plan.
        pro = rng.random(users) < np.where(treated, 0.20 + plan_effect, 0.20)
        frame["plan_chosen"] = np.where(pro, "pro", "basic")
    return frame


def _differs(report: dict, column: Optional[str] = None) -> bool:
    segments = report.get("segments") or {}
    return any(column in (None, item["column"]) for item in segments.get("differs") or [])


def _segment_verdict(report: dict, column: str, segment: str) -> Optional[str]:
    for item in (report.get("segments") or {}).get("tested") or []:
        if item["column"] == column:
            for row in item["levels"]:
                if row["segment"] == segment:
                    return row["verdict"]
    return None


def _segment_p_values(frame: pd.DataFrame) -> list:
    values = []
    for column in ("device", "country", "new_user"):
        for level in frame[column].unique():
            part = frame[frame[column] == level]
            values.append(_welch(part, "group", "converted", "control", "treatment"))
    return values


def _naive_any_segment(frame: pd.DataFrame, alpha: float) -> bool:
    """'It worked for segment X': any of the 13 segments at p < alpha."""
    return min(_segment_p_values(frame)) <= alpha


def _naive_here_not_there(frame: pd.DataFrame, alpha: float) -> bool:
    """'It worked on one device but not another': one device significant, another not."""
    values = [_welch(frame[frame["device"] == name], "group", "converted", "control", "treatment") for name in _DEVICES]
    return min(values) <= alpha < max(values)


SCENARIOS = (
    Scenario("aa_several_metrics", "false_alarm", 0.05, lambda rng: (_users(rng), "Analyze the A/B test"),
             _any_primary_win, _naive_any_metric,
             "A/A test, 20,000 users, conversion plus three other metrics; a win on the first metric is a false alarm"),
    Scenario("aa_skewed_revenue", "false_alarm", 0.05, lambda rng: (_heavy_revenue(rng), "Which variant won?"),
             _any_primary_win, lambda frame, alpha: _welch(frame, "variant", "revenue", "A", "B") <= alpha,
             "A/A test on revenue per user: 8% buyers, log-normal amounts"),
    Scenario("aa_orders_of_repeat_customers", "false_alarm", 0.05, lambda rng: (_events(rng), "Did variant B work in the experiment?"),
             _any_primary_win, lambda frame, alpha: _welch(frame, "variant", "order_value", "control", "treatment") <= alpha,
             "A/A test stored as orders: 3,000 customers with about four similar orders each"),
    Scenario("aa_three_variants", "false_alarm", 0.05, lambda rng: (_three_variants(rng), "Compare the variants"),
             _any_primary_win,
             lambda frame, alpha: any(_welch(frame, "variant", "signed_up", "control", level) <= alpha for level in ("B", "C")),
             "A/A/A test with two variants against one control; any named winner is a false alarm"),
    Scenario("aa_summary_table", "false_alarm", 0.05, lambda rng: (_summary_table(rng), "Did B beat A in the A/B test?"),
             _any_primary_win, None,
             "A/A test given as daily visitors and purchases per variant"),
    Scenario("conversion_lift", "detection", 0.80, lambda rng: (_users(rng, users=80_000, lift=0.10), "Analyze the A/B test"),
             lambda report: _decision(report) == "ship" and (report.get("recommendation") or {}).get("variant") == "treatment",
             lambda frame, alpha: _welch(frame, "group", "converted", "control", "treatment") <= alpha,
             "Conversion 5.0% → 5.5% (+10%) with 40,000 users per group"),
    Scenario("cuped_small_lift", "detection", 0.75, lambda rng: (_with_history(rng, lift=0.04), "Did the treatment raise spend?"),
             lambda report: _decision(report) == "ship",
             lambda frame, alpha: _welch(frame, "group", "spend", "control", "treatment") <= alpha,
             "Spend +4% with 2,000 users per group and each user's spend before the test"),
    Scenario("aa_checked_daily", "false_alarm", 0.05,
             lambda rng: (_stopped_when_significant(rng), "Analyze the A/B test"),
             lambda report: _decision(report) in {"ship", "trade_off"}, _naive_last_check,
             "A/A test checked every evening and stopped at the first p < 0.05; the naive reader reports that p-value"),
    Scenario("dated_lift_run_to_the_end", "detection", 0.80,
             lambda rng: (_dated_users(rng, lift=0.15), "Analyze the A/B test"),
             lambda report: _decision(report) == "ship", _naive_last_check,
             "Conversion +15% over 28 days of 2,000 users a day, judged by the always-valid test"),
    Scenario("novelty_effect", "detection", 0.60,
             lambda rng: (_dated_users(rng, lift=0.25, early_only=True), "Analyze the A/B test"),
             lambda report: any((item.get("novelty") or {}).get("flagged") for item in report.get("results") or []),
             None,
             "Conversion +25% for users who joined in the first two weeks, no lift later: the novelty warning must fire"),
    Scenario("aa_novelty_warning", "false_alarm", 0.05,
             lambda rng: (_dated_users(rng), "Analyze the A/B test"),
             lambda report: any((item.get("novelty") or {}).get("flagged") for item in report.get("results") or []),
             None,
             "A/A test over 28 days: a novelty warning is a false alarm"),
    Scenario("broken_split", "detection", 0.90, lambda rng: (_broken_split(rng), "Analyze the A/B test"),
             lambda report: _decision(report) == "fix_the_split",
             None,
             "5% of treatment users lost by tracking; the split check must stop the readout"),
    Scenario("aa_segments", "false_alarm", 0.05,
             lambda rng: (_segmented(rng, users=20_000), "Analyze the A/B test"),
             lambda report: _differs(report), _naive_any_segment,
             "A/A test split by device, country and new/returning (13 segments); any 'differs' is a false alarm"),
    Scenario("uniform_lift_segments", "false_alarm", 0.05,
             lambda rng: (_segmented(rng, lift={"mobile": 0.10, "desktop": 0.10, "tablet": 0.10},
                                     base={"mobile": 0.02, "desktop": 0.08, "tablet": 0.05}), "Analyze the A/B test"),
             lambda report: _differs(report), _naive_here_not_there,
             "+10% on every device with different baselines (2%, 8%, 5%); 'works on one device, not another' is a false alarm"),
    Scenario("lift_only_on_mobile", "detection", 0.80,
             lambda rng: (_segmented(rng, lift={"mobile": 0.20}), "Analyze the A/B test"),
             lambda report: _differs(report, "device") and _segment_verdict(report, "device", "mobile") == "better",
             None,
             "+20% conversion on mobile only, 120,000 users: the device split must be found and mobile named"),
    Scenario("harmed_segment", "detection", 0.80,
             lambda rng: (_segmented(rng, lift={"mobile": 0.15, "desktop": 0.15, "tablet": -0.40}), "Analyze the A/B test"),
             lambda report: _segment_verdict(report, "device", "tablet") == "worse",
             None,
             "+15% on mobile and desktop but -40% on tablet: the harmed segment must be named"),
    Scenario("segment_changed_by_variant", "detection", 0.90,
             lambda rng: (_segmented(rng, users=20_000, plan_effect=0.05), "Analyze the A/B test: for whom did it work?"),
             lambda report: any(item["column"] == "plan_chosen" for item in (report.get("segments") or {}).get("skipped") or [])
             and not any(item["column"] == "plan_chosen" for item in (report.get("segments") or {}).get("tested") or []),
             None,
             "A plan chosen after seeing the variant must not split users (the split check on segments must reject it)"),
)


def evaluate_ab_tests(seeds: int = 200, *, alpha: float = DEFAULT_ALPHA, base_seed: int = 20261204) -> dict:
    """False alarms and detection of the A/B test reader against known truth."""
    if seeds < 1:
        raise ValueError("seeds must be positive")
    report = {"seeds": seeds, "alpha": alpha, "scenarios": []}
    for offset, scenario in enumerate(SCENARIOS):
        rng = np.random.default_rng(base_seed + offset)
        hits = naive = srm_flags = 0
        for _ in range(seeds):
            frame, prompt = scenario.generate(rng)
            result = ABTestEngine(frame, prompt=prompt, alpha=alpha).analyze()
            hits += bool(result.get("status") == "ok" and scenario.hit(result))
            naive += bool(scenario.naive is not None and scenario.naive(frame, alpha))
            srm_flags += bool((result.get("srm") or {}).get("flagged"))
        rate = hits / seeds
        allowance = 2.0 * float(np.sqrt(scenario.threshold * (1.0 - scenario.threshold) / seeds))
        passed = rate <= scenario.threshold + allowance if scenario.metric == "false_alarm" else rate >= scenario.threshold - allowance
        report["scenarios"].append({
            "name": scenario.name,
            "description": scenario.description,
            "metric": scenario.metric,
            "threshold": scenario.threshold,
            "rate": rate,
            "naive_rate": naive / seeds if scenario.naive is not None else None,
            "split_flag_rate": srm_flags / seeds,
            "allowance": round(allowance, 4),
            "passed": bool(passed),
        })
    report["passed"] = all(item["passed"] for item in report["scenarios"])
    return report


if __name__ == "__main__":  # pragma: no cover - manual reporting helper
    import json

    print(json.dumps(evaluate_ab_tests(500), indent=2))
