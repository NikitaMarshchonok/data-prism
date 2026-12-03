"""Synthetic ground-truth evaluation of segment comparisons.

Each scenario draws many seeded datasets whose truth is known and runs the
full statistical engine on them, so column selection, level filtering and the
FDR step are measured together with the tests.  Thresholds are the contract:
a change that raises false alarms or loses power fails the test suite.

Null scenarios include the hard cases for mean and rate tests in business
data: skewed (log-normal) values, unequal group sizes and variances, and
sparse rates where Pearson's chi-square approximation is not trusted.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .statistical_engine import DEFAULT_ALPHA, StatisticalValidationEngine


SEGMENTS = ("North", "South", "East", "West")


def _labels(sizes) -> np.ndarray:
    return np.repeat(np.array(SEGMENTS[: len(sizes)]), sizes)


def _lognormal_equal_means(rng: np.random.Generator, sizes, sigmas, mean: float = 100.0) -> np.ndarray:
    parts = []
    for size, sigma in zip(sizes, sigmas):
        mu = np.log(mean) - sigma * sigma / 2.0
        parts.append(rng.lognormal(mu, sigma, size))
    return np.concatenate(parts)


def _means_null_normal(rng: np.random.Generator) -> pd.DataFrame:
    sizes = (30, 30, 30, 30)
    return pd.DataFrame({"Region": _labels(sizes), "Revenue": rng.normal(100, 15, sum(sizes))})


def _means_null_skewed(rng: np.random.Generator) -> pd.DataFrame:
    sizes = (40, 60, 120, 240)
    values = _lognormal_equal_means(rng, sizes, (0.9, 0.6, 0.75, 0.5))
    return pd.DataFrame({"Region": _labels(sizes), "Revenue": values})


def _means_null_skewed_small(rng: np.random.Generator) -> pd.DataFrame:
    sizes = (10, 20, 40, 80)
    values = _lognormal_equal_means(rng, sizes, (1.2, 0.8, 0.6, 0.5))
    return pd.DataFrame({"Region": _labels(sizes), "Revenue": values})


def _means_one_segment_higher(rng: np.random.Generator) -> pd.DataFrame:
    sizes = (50, 50, 50, 50)
    shift = np.repeat([0.0, 0.0, 0.0, 9.0], sizes)
    return pd.DataFrame({"Region": _labels(sizes), "Revenue": rng.normal(100, 15, sum(sizes)) + shift})


def _rates(rng: np.random.Generator, sizes, rates) -> pd.DataFrame:
    labels = _labels(sizes)
    probability = np.repeat(rates, sizes)
    renewed = np.where(rng.random(len(labels)) < probability, "Yes", "No")
    return pd.DataFrame({"Region": labels, "Renewed": renewed})


def _rates_null_balanced(rng: np.random.Generator) -> pd.DataFrame:
    return _rates(rng, (100, 100, 100), (0.3, 0.3, 0.3))


def _rates_null_sparse(rng: np.random.Generator) -> pd.DataFrame:
    return _rates(rng, (12, 30, 80, 200), (0.08, 0.08, 0.08, 0.08))


def _rates_one_segment_higher(rng: np.random.Generator) -> pd.DataFrame:
    return _rates(rng, (150, 150, 150, 150), (0.10, 0.10, 0.10, 0.22))


@dataclass(frozen=True)
class GroupScenario:
    name: str
    family: str
    metric: str
    threshold: float
    generate: Callable[[np.random.Generator], pd.DataFrame]
    description: str
    expected_top: str | None = None


GROUP_SCENARIOS = (
    GroupScenario("means_null_normal", "multi-group-comparison", "false_alarm", 0.07, _means_null_normal,
                  "Four equal-mean normal groups of 30."),
    GroupScenario("means_null_skewed", "multi-group-comparison", "false_alarm", 0.08, _means_null_skewed,
                  "Four log-normal groups with equal means, unequal sizes (40-240) and unequal spread."),
    GroupScenario("means_null_skewed_small", "multi-group-comparison", "known_limit", 0.20, _means_null_skewed_small,
                  "Known limit: a 10-row group with very uneven values (log-normal sigma 1.2). Means of so few skewed "
                  "values are unstable; the bootstrap reduces but does not remove false alarms."),
    GroupScenario("means_one_higher", "multi-group-comparison", "detection", 0.80, _means_one_segment_higher,
                  "One of four groups of 50 is 0.6 standard deviations higher (theoretical ANOVA power about 0.86); "
                  "detected and named highest.", "West"),
    GroupScenario("rates_null_balanced", "rate-comparison", "false_alarm", 0.07, _rates_null_balanced,
                  "Three segments of 100 with the same 30% rate."),
    GroupScenario("rates_null_sparse", "rate-comparison", "false_alarm", 0.07, _rates_null_sparse,
                  "Four segments (12-200 rows) with the same 8% rate: sparse cells, exact test path."),
    GroupScenario("rates_one_higher", "rate-comparison", "detection", 0.80, _rates_one_segment_higher,
                  "One of four segments has a 22% rate instead of 10%; detected and named highest.", "West"),
)


def _find(report: dict, family: str) -> dict | None:
    return next((test for test in report.get("tests") or [] if test.get("family") == family), None)


def _top(test: dict) -> str | None:
    estimates = test.get("estimates") or {}
    return estimates.get("highest_group") or estimates.get("highest_segment")


def evaluate_group_comparisons(seeds: int = 300, *, alpha: float = DEFAULT_ALPHA, base_seed: int = 20261127) -> dict:
    """Rates of false alarms, detection, and pairwise errors under partial nulls."""
    if seeds < 1:
        raise ValueError("seeds must be positive")
    report = {"seeds": seeds, "alpha": alpha, "scenarios": []}
    for offset, scenario in enumerate(GROUP_SCENARIOS):
        rng = np.random.default_rng(base_seed + offset)
        hits = 0
        null_pair_errors = 0
        for _ in range(seeds):
            frame = scenario.generate(rng)
            result = StatisticalValidationEngine(frame, alpha=alpha).analyze(max_results=20)
            test = _find(result, scenario.family)
            if test is None:
                continue
            if scenario.metric in {"false_alarm", "known_limit"}:
                hits += bool(test.get("significant"))
                continue
            hits += bool(test.get("significant") and _top(test) == scenario.expected_top)
            pairs = (test.get("estimates") or {}).get("pairwise") or []
            null_pair_errors += any(
                scenario.expected_top not in (pair.get("higher"), pair.get("lower")) for pair in pairs
            )
        rate = hits / seeds
        # The threshold is a property of the method, not of one batch of seeds:
        # allow two binomial standard errors so a gate run on a few hundred
        # seeds does not fail (or pass) on sampling noise alone.
        allowance = 2.0 * float(np.sqrt(scenario.threshold * (1.0 - scenario.threshold) / seeds))
        if scenario.metric in {"false_alarm", "known_limit"}:
            passed = rate <= scenario.threshold + allowance
        else:
            passed = rate >= scenario.threshold - allowance
        entry = {
            "name": scenario.name,
            "family": scenario.family,
            "description": scenario.description,
            "metric": scenario.metric,
            "threshold": scenario.threshold,
            "rate": rate,
            "allowance": round(allowance, 4),
            "passed": bool(passed),
        }
        if scenario.family == "multi-group-comparison" and scenario.metric == "detection":
            # Three of the four groups are equal: any reported pair among them is
            # a family-wise error, which the max-|t| adjustment keeps near alpha.
            entry["null_pair_error_rate"] = null_pair_errors / seeds
            pair_allowance = 2.0 * float(np.sqrt(alpha * (1.0 - alpha) / seeds))
            entry["passed"] = bool(passed and entry["null_pair_error_rate"] <= alpha + pair_allowance)
        report["scenarios"].append(entry)
    report["passed"] = all(item["passed"] for item in report["scenarios"])
    return report


# --------------------------------------------------------------------------
# Segments compared over time
# --------------------------------------------------------------------------

PLANS = ("Starter", "Growth", "Enterprise")
_SEGMENT_TEMPORAL = {"time_column": "Date"}


def _dated_segments(
    rng: np.random.Generator,
    *,
    phi: float = 0.5,
    segment_sd: float = 4.0,
    enterprise_shift: float = 0.0,
    rate: bool = False,
    enterprise_rate_shift: float = 0.0,
    days: int = 364,
    rows_per_day: int = 3,
) -> pd.DataFrame:
    """Daily rows for three plans sharing trend, weekly season and shocks.

    Each plan also wanders on its own with AR(1) weekly offsets: the time
    dependence that makes ordinary tests on the raw rows over-confident.
    """
    weeks = np.arange(days) // 7
    week_count = int(weeks.max()) + 1
    common = (
        5.0 * np.sin(2 * np.pi * np.arange(days) / 7)
        + np.linspace(0.0, 20.0, days)
        + rng.normal(0.0, 5.0, week_count)[weeks]
    )
    offsets = np.empty((len(PLANS), week_count))
    offsets[:, 0] = rng.normal(0.0, segment_sd, len(PLANS))
    for week in range(1, week_count):
        offsets[:, week] = phi * offsets[:, week - 1] + rng.normal(0.0, segment_sd * np.sqrt(1 - phi**2), len(PLANS))
    day_index = np.repeat(np.arange(days), rows_per_day)
    plan_index = rng.integers(0, len(PLANS), len(day_index))
    level = 100.0 + common[day_index] + offsets[plan_index, weeks[day_index]]
    frame = pd.DataFrame({
        "Date": pd.date_range("2025-01-06", periods=days, freq="D")[day_index],
        "Plan": np.array(PLANS)[plan_index],
    })
    if rate:
        probability = 0.30 + (level - 110.0) / 200.0 + (plan_index == 2) * enterprise_rate_shift
        frame["Renewed"] = np.where(rng.random(len(day_index)) < np.clip(probability, 0.01, 0.99), "Yes", "No")
    else:
        frame["Revenue"] = level + rng.normal(0.0, 10.0, len(day_index)) + (plan_index == 2) * enterprise_shift
    return frame


SEGMENT_SCENARIOS = (
    ("dated_null_independent", "false_alarm", 0.07, {"phi": 0.0},
     "Equal plans; each plan's weekly wobble is independent from week to week."),
    ("dated_null_persistent", "false_alarm", 0.08, {"phi": 0.5},
     "Equal plans; each plan's weekly wobble carries over half of itself to the next week."),
    ("dated_null_very_persistent", "known_limit", 0.20, {"phi": 0.8},
     "Known limit: plans wander for months (AR 0.8 per week) in one year of data; such runs look like gaps."),
    ("dated_shift", "detection", 0.70, {"enterprise_shift": 5.0},
     "Enterprise revenue is 5% higher throughout; detected and named highest.", "Enterprise"),
    ("dated_rates_null", "false_alarm", 0.07, {"rate": True},
     "Equal renewal rates per plan that move together with the season."),
    ("dated_rates_shift", "detection", 0.60, {"rate": True, "enterprise_rate_shift": 0.12},
     "Enterprise renews 12 points more often (about 7 Enterprise rows a week for a year); detected and named "
     "highest.", "Enterprise"),
)


def evaluate_segments_over_time(seeds: int = 300, *, alpha: float = DEFAULT_ALPHA, base_seed: int = 20261128) -> dict:
    """False alarms and detection of time-aware segment comparisons.

    ``naive_rate`` is the share flagged by Welch's ANOVA or chi-square on the
    raw rows, ignoring time: what an ordinary scan would have reported.
    """
    from src.group_statistics import rate_difference_test, welch_anova
    from .segment_time_engine import SegmentTimeEngine

    if seeds < 1:
        raise ValueError("seeds must be positive")
    report = {"seeds": seeds, "alpha": alpha, "scenarios": []}
    for offset, scenario in enumerate(SEGMENT_SCENARIOS):
        name, metric, threshold, kwargs, description = scenario[:5]
        expected = scenario[5] if len(scenario) > 5 else None
        rng = np.random.default_rng(base_seed + offset)
        hits = naive = 0
        for _ in range(seeds):
            frame = _dated_segments(rng, **kwargs)
            result = SegmentTimeEngine(frame, _SEGMENT_TEMPORAL, alpha=alpha).analyze()
            test = (result.get("tests") or [None])[0]
            if test is not None and test.get("significant"):
                hits += expected is None or test.get("highest_segment") == expected
            if kwargs.get("rate"):
                table = frame.groupby("Plan")["Renewed"].agg(lambda values: int((values == "Yes").sum()))
                sizes = frame["Plan"].value_counts().reindex(table.index)
                naive_test = rate_difference_test(table.to_list(), sizes.to_list())
                naive += bool(naive_test and naive_test.p_value <= alpha)
            else:
                anova = welch_anova([frame.loc[frame["Plan"] == plan, "Revenue"].to_numpy() for plan in PLANS])
                naive += bool(anova and anova.p_value <= alpha)
        rate = hits / seeds
        allowance = 2.0 * float(np.sqrt(threshold * (1.0 - threshold) / seeds))
        passed = rate <= threshold + allowance if metric in {"false_alarm", "known_limit"} else rate >= threshold - allowance
        report["scenarios"].append({
            "name": name,
            "description": description,
            "metric": metric,
            "threshold": threshold,
            "rate": rate,
            "naive_rate": naive / seeds,
            "allowance": round(allowance, 4),
            "passed": bool(passed),
        })
    report["passed"] = all(item["passed"] for item in report["scenarios"])
    return report


# --------------------------------------------------------------------------
# Rows that repeat the same entity (players, patients, stores)
# --------------------------------------------------------------------------
#
# Each entity has its own level, so its rows are correlated (intra-class
# correlation, ICC).  Without clustering, twenty rows of one player count as
# twenty independent players.  ``naive_rate`` runs the same engine on the
# same rows with the entity column removed: what the scan reported before.


def _entity_effects(rng: np.random.Generator, entity: np.ndarray, count: int, icc: float) -> np.ndarray:
    return rng.normal(0.0, np.sqrt(icc), count)[entity] + rng.normal(0.0, np.sqrt(1.0 - icc), len(entity))


def _players_team(rng: np.random.Generator, shift: float = 0.0) -> pd.DataFrame:
    players, rows = 30, 20
    player = np.repeat(np.arange(players), rows)
    team = rng.permutation(np.repeat(["Red", "Blue"], players // 2))[player]
    minutes = 70.0 + 10.0 * (_entity_effects(rng, player, players, 0.5) + shift * (team == "Red"))
    return pd.DataFrame({"Player": [f"P{index}" for index in player], "Team": team, "Minutes": minutes})


def _players_position_skewed(rng: np.random.Generator) -> pd.DataFrame:
    players, rows = 30, 20
    player = np.repeat(np.arange(players), rows)
    position = rng.choice(["Defender", "Midfielder", "Forward"], players, p=(0.5, 0.3, 0.2))[player]
    rating = np.exp(0.8 * _entity_effects(rng, player, players, 0.5))
    return pd.DataFrame({"Player": [f"P{index}" for index in player], "Position": position, "Rating": rating})


def _players_two_measures(rng: np.random.Generator) -> pd.DataFrame:
    players, rows = 30, 20
    player = np.repeat(np.arange(players), rows)
    return pd.DataFrame({
        "Player": [f"P{index}" for index in player],
        "Minutes": 70.0 + 10.0 * _entity_effects(rng, player, players, 0.6),
        "Distance": 9.0 + 1.2 * _entity_effects(rng, player, players, 0.6),
    })


def _patients_rate(rng: np.random.Generator) -> pd.DataFrame:
    patients, visits = 16, 8
    patient = np.repeat(np.arange(patients), visits)
    arm = rng.permutation(np.repeat(["Drug", "Placebo"], patients // 2))[patient]
    improved = np.where(_entity_effects(rng, patient, patients, 0.5) > 0.3, "Yes", "No")
    return pd.DataFrame({"patient_id": [f"PT{index:03d}" for index in patient], "Arm": arm, "Improved": improved})


def _stores(rng: np.random.Generator, promo_lift: float = 0.0) -> pd.DataFrame:
    stores = 12
    sizes = rng.choice([5, 20, 60, 150], stores)
    store = np.repeat(np.arange(stores), sizes)
    store_format = rng.permutation(np.array(["Mall"] * 3 + ["Street"] * (stores - 3)))[store]
    promo = rng.choice(["Yes", "No"], len(store), p=(0.3, 0.7))
    revenue = np.exp(7.0 + 0.5 * _entity_effects(rng, store, stores, 0.3) + promo_lift * (promo == "Yes"))
    return pd.DataFrame({"Store": [f"S{index}" for index in store], "Format": store_format, "Revenue": revenue}
                        if promo_lift == 0.0 else
                        {"Store": [f"S{index}" for index in store], "Promo": promo, "Revenue": revenue})


ENTITY_SCENARIOS = (
    ("players_team_null", "false_alarm", 0.07, ["Minutes", "Team"], _players_team, "Player",
     "30 players x 20 matches, ICC 0.5, team fixed per player, no team difference."),
    ("players_position_skewed_null", "false_alarm", 0.07, ["Rating", "Position"], _players_position_skewed, "Player",
     "30 players, unequal positions (50/30/20%), log-normal ratings with ICC 0.5, no position difference."),
    ("players_correlation_null", "false_alarm", 0.07, ["Minutes", "Distance"], _players_two_measures, "Player",
     "Two unrelated measures that both vary mostly between players (ICC 0.6)."),
    ("patients_rate_null", "false_alarm", 0.07, ["Improved", "Arm"], _patients_rate, "patient_id",
     "16 patients x 8 visits, arm fixed per patient, improvement depends on the patient but not the arm."),
    ("stores_unbalanced_null", "false_alarm", 0.07, ["Revenue", "Format"], _stores, "Store",
     "12 stores of 5 to 150 rows, 3 mall versus 9 street stores, log-normal revenue, no format difference."),
    ("players_team_difference", "detection", 0.70, ["Minutes", "Team"],
     lambda rng: _players_team(rng, shift=0.75), "Player",
     "One team plays 0.75 standard deviations more minutes (15 players per team, ICC 0.5)."),
    ("stores_promo_lift", "detection", 0.70, ["Revenue", "Promo"],
     lambda rng: _stores(rng, promo_lift=0.15), "Store",
     "Promotion days earn 16% more within each store; 12 unbalanced stores."),
)


def evaluate_repeated_entities(seeds: int = 300, *, alpha: float = DEFAULT_ALPHA, base_seed: int = 20261129) -> dict:
    """False alarms and detection when rows repeat the same entity."""
    if seeds < 1:
        raise ValueError("seeds must be positive")
    report = {"seeds": seeds, "alpha": alpha, "scenarios": []}
    for offset, (name, metric, threshold, columns, generate, entity, description) in enumerate(ENTITY_SCENARIOS):
        rng = np.random.default_rng(base_seed + offset)
        hits = naive = 0
        for _ in range(seeds):
            frame = generate(rng)
            for target, data in (("clustered", frame), ("naive", frame.drop(columns=entity))):
                result = StatisticalValidationEngine(data, alpha=alpha).analyze(max_results=20)
                test = next((item for item in result.get("tests") or [] if item.get("columns") == columns), None)
                flagged = bool(test and test.get("significant"))
                if target == "clustered":
                    hits += flagged
                else:
                    naive += flagged
        rate = hits / seeds
        allowance = 2.0 * float(np.sqrt(threshold * (1.0 - threshold) / seeds))
        passed = rate <= threshold + allowance if metric == "false_alarm" else rate >= threshold - allowance
        report["scenarios"].append({
            "name": name,
            "description": description,
            "metric": metric,
            "threshold": threshold,
            "rate": rate,
            "naive_rate": naive / seeds,
            "allowance": round(allowance, 4),
            "passed": bool(passed),
        })
    report["passed"] = all(item["passed"] for item in report["scenarios"])
    return report


# --------------------------------------------------------------------------
# Entities followed over time (players by match, stores by day, patients by visit)
# --------------------------------------------------------------------------
#
# On top of the entity's own level, every row carries a trend and shocks that
# all entities share on the same date, and each entity's noise is
# autocorrelated.  Ordinary tests were withheld on such data before; the
# ``naive_rate`` is what a row-level scan reports once dates and entities are
# ignored.


def _autoregressive(rng: np.random.Generator, entities: int, periods: int, rho: float) -> np.ndarray:
    noise = np.zeros((entities, periods))
    noise[:, 0] = rng.normal(size=entities)
    for period in range(1, periods):
        noise[:, period] = rho * noise[:, period - 1] + np.sqrt(1.0 - rho * rho) * rng.normal(size=entities)
    return noise


def _players_by_match(rng: np.random.Generator, team_shift: float = 0.0) -> pd.DataFrame:
    players, matches = 30, 25
    dates = pd.date_range("2025-08-02", periods=matches, freq="7D")
    team = rng.permutation(np.repeat(["Red", "Blue"], players // 2))
    trend = np.linspace(-1.0, 1.0, matches)[None, :]

    def measure() -> np.ndarray:
        return (
            rng.normal(0.0, 0.6, players)[:, None] + rng.normal(0.0, 0.8, matches)[None, :]
            + 0.8 * trend + 0.7 * _autoregressive(rng, players, matches, 0.6)
        )

    frame = pd.DataFrame({
        "Player": np.repeat([f"P{index}" for index in range(players)], matches),
        "Date": np.tile(dates, players),
        "Team": np.repeat(team, matches),
        "Minutes": (70.0 + 10.0 * (measure() + team_shift * (team == "Red")[:, None])).ravel(),
        "Distance": (9.0 + 1.2 * measure()).ravel(),
    })
    return frame.sample(frac=0.9, random_state=int(rng.integers(2**31))).reset_index(drop=True)


def _stores_by_day(rng: np.random.Generator, promo_lift: float = 0.0) -> pd.DataFrame:
    stores, days = 20, 120
    dates = pd.date_range("2025-01-01", periods=days)
    store_format = rng.permutation(np.array(["Mall"] * 6 + ["Street"] * (stores - 6)))
    weekly = 0.2 * np.sin(2.0 * np.pi * np.arange(days) / 7.0)[None, :]
    level = (
        rng.normal(0.0, 0.3, stores)[:, None] + weekly + np.linspace(0.0, 0.4, days)[None, :]
        + rng.normal(0.0, 0.15, days)[None, :] + 0.25 * _autoregressive(rng, stores, days, 0.7)
    )
    promo = rng.random((stores, days)) < 0.25
    return pd.DataFrame({
        "Store": np.repeat([f"S{index}" for index in range(stores)], days),
        "Date": np.tile(dates, stores),
        "Format": np.repeat(store_format, days),
        "Promo": np.where(promo, "Yes", "No").ravel(),
        "Revenue": np.exp(8.0 + level + promo_lift * promo).ravel(),
    })


def _patients_by_visit(rng: np.random.Generator) -> pd.DataFrame:
    patients = 24
    arm = rng.permutation(np.repeat(["Drug", "Placebo"], patients // 2))
    level = rng.normal(0.0, 0.8, patients)
    rows = []
    for patient in range(patients):
        visits = int(rng.integers(6, 11))
        days = np.sort(rng.choice(365, visits, replace=False))
        values = 5.0 + level[patient] + 0.8 * np.cos(2.0 * np.pi * days / 365.0) + rng.normal(0.0, 0.6, visits)
        for day, value in zip(days, values):
            rows.append((f"PT{patient:02d}", pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(day)), arm[patient], value))
    return pd.DataFrame(rows, columns=["patient_id", "Visit date", "Arm", "Lab value"])


PANEL_SCENARIOS = (
    ("players_by_match_team_null", "false_alarm", 0.07, ["Minutes", "Team"], _players_by_match, ["Player", "Date"],
     "30 players over 25 weekly matches: player level, season trend, match-day shocks, autocorrelated form; no team difference."),
    ("players_by_match_correlation_null", "false_alarm", 0.07, ["Minutes", "Distance"], _players_by_match, ["Player", "Date"],
     "Two measures that both follow the season trend and match-day swings but are otherwise unrelated."),
    ("stores_by_day_format_null", "false_alarm", 0.07, ["Revenue", "Format"], _stores_by_day, ["Store", "Date"],
     "20 stores over 120 days (weekly pattern, growth, shared daily shocks, AR 0.7), 6 mall versus 14 street, no format difference."),
    ("patients_by_visit_arm_null", "false_alarm", 0.07, ["Lab value", "Arm"], _patients_by_visit, ["patient_id", "Visit date"],
     "24 patients with 6 to 10 visits on irregular dates and a seasonal swing; arm fixed per patient, no arm difference."),
    ("players_by_match_team_gap", "detection", 0.80, ["Minutes", "Team"],
     lambda rng: _players_by_match(rng, team_shift=0.9), ["Player", "Date"],
     "One team plays 0.9 standard deviations more minutes."),
    ("stores_by_day_promo_lift", "detection", 0.80, ["Revenue", "Promo"],
     lambda rng: _stores_by_day(rng, promo_lift=0.08), ["Store", "Date"],
     "Promotion days earn 8% more within each store."),
)


def evaluate_entities_over_time(seeds: int = 300, *, alpha: float = DEFAULT_ALPHA, base_seed: int = 20261130) -> dict:
    """False alarms and detection when the same entities are followed over time."""
    if seeds < 1:
        raise ValueError("seeds must be positive")
    report = {"seeds": seeds, "alpha": alpha, "scenarios": []}
    for offset, (name, metric, threshold, columns, generate, design, description) in enumerate(PANEL_SCENARIOS):
        rng = np.random.default_rng(base_seed + offset)
        hits = naive = 0
        for _ in range(seeds):
            frame = generate(rng)
            frame = frame[[column for column in frame.columns if column in set(design) | set(columns)]]
            for target, data in (("panel", frame), ("naive", frame.drop(columns=design))):
                result = StatisticalValidationEngine(data, alpha=alpha).analyze(max_results=20)
                test = next((item for item in result.get("tests") or [] if item.get("columns") == columns), None)
                flagged = bool(test and test.get("significant"))
                if target == "panel":
                    hits += flagged
                else:
                    naive += flagged
        rate = hits / seeds
        allowance = 2.0 * float(np.sqrt(threshold * (1.0 - threshold) / seeds))
        passed = rate <= threshold + allowance if metric == "false_alarm" else rate >= threshold - allowance
        report["scenarios"].append({
            "name": name,
            "description": description,
            "metric": metric,
            "threshold": threshold,
            "rate": rate,
            "naive_rate": naive / seeds,
            "allowance": round(allowance, 4),
            "passed": bool(passed),
        })
    report["passed"] = all(item["passed"] for item in report["scenarios"])
    return report


# --------------------------------------------------------------------------
# One dated series (daily sales, weekly sign-ups, monthly revenue)
# --------------------------------------------------------------------------
#
# Columns share a trend, the yearly season and the weekday rhythm, and their
# own noise is strongly autocorrelated (or a random walk).  Ordinary tests
# were withheld on such data before; the ``naive_rate`` is what a row-level
# scan reports once the date column is dropped.


def _series_noise(rng: np.random.Generator, length: int, rho: float) -> np.ndarray:
    return _autoregressive(rng, 1, length, rho)[0]


def _daily_series(
    rng: np.random.Generator,
    *,
    days: int = 365,
    rho: float = 0.8,
    random_walk: bool = False,
    promo: str = "random",
    link: float = 0.0,
    lift: float = 0.0,
) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=days)
    season = np.sin(2.0 * np.pi * dates.day_of_year.to_numpy() / 365.25)
    weekend = (dates.day_of_week.to_numpy() >= 5).astype(float)
    shared = np.linspace(0.0, 3.0, days) + 1.5 * season + weekend
    if random_walk:
        visitors_noise = np.cumsum(rng.normal(0.0, 0.3, days))
        revenue_noise = np.cumsum(rng.normal(0.0, 0.3, days))
    else:
        visitors_noise = _series_noise(rng, days, rho)
        revenue_noise = _series_noise(rng, days, rho)
    if promo == "weekend":
        on = rng.random(days) < np.where(weekend > 0, 0.6, 0.15)
    elif promo == "campaigns":
        weeks = days // 7 + 1
        high = np.sin(2.0 * np.pi * np.arange(weeks) * 7.0 / 365.25) > 0
        on = np.repeat(rng.random(weeks) < np.where(high, 0.5, 0.15), 7)[:days]
    else:
        on = rng.random(days) < 0.3
    visitors = 500.0 + 60.0 * (shared + visitors_noise)
    revenue = 9000.0 + 900.0 * (shared + revenue_noise + link * visitors_noise + lift * on)
    return pd.DataFrame({
        "Date": dates,
        "Revenue": revenue,
        "Visitors": visitors,
        "Promo": np.where(on, "Yes", "No"),
    })


def _weekly_series(rng: np.random.Generator) -> pd.DataFrame:
    weeks = 156
    dates = pd.date_range("2023-01-01", periods=weeks, freq="7D")
    season = np.cos(2.0 * np.pi * dates.day_of_year.to_numpy() / 365.25)
    shared = np.linspace(0.0, 2.0, weeks) + 1.2 * season
    return pd.DataFrame({
        "Date": dates,
        "Signups": 200.0 + 30.0 * (shared + _series_noise(rng, weeks, 0.7)),
        "Ad spend": 5000.0 + 800.0 * (shared + _series_noise(rng, weeks, 0.7)),
    })


def _monthly_series(rng: np.random.Generator) -> pd.DataFrame:
    months = 120
    dates = pd.date_range("2015-01-01", periods=months, freq="MS")
    season = np.array([0.0, -0.3, 0.2, 0.4, 0.6, 1.0, 1.2, 1.1, 0.5, 0.2, 0.8, 1.6])[dates.month.to_numpy() - 1]
    shared = np.linspace(0.0, 2.5, months) + season
    return pd.DataFrame({
        "Month": dates,
        "Sales": 1e5 + 1.5e4 * (shared + _series_noise(rng, months, 0.6)),
        "Price index": 100.0 + 4.0 * (shared + _series_noise(rng, months, 0.6)),
    })


def _stockouts(rng: np.random.Generator) -> pd.DataFrame:
    """Daily stock-outs that grow more likely with demand; campaigns cluster in the high season."""
    frame = _daily_series(rng, promo="campaigns")
    dates = frame["Date"]
    season = np.sin(2.0 * np.pi * dates.dt.day_of_year.to_numpy() / 365.25)
    pressure = -2.2 + np.linspace(0.0, 1.0, len(frame)) + 1.6 * season + 0.8 * _series_noise(rng, len(frame), 0.7)
    stockout = rng.random(len(frame)) < 1.0 / (1.0 + np.exp(-pressure))
    return pd.DataFrame({
        "Date": dates,
        "Revenue": frame["Revenue"],
        "Promo": frame["Promo"],
        "Stockout": np.where(stockout, "Yes", "No"),
    })


def _weather_days(rng: np.random.Generator, effect: float = 0.0, days: int = 730) -> pd.DataFrame:
    """Two years of days: rain and sun follow the season; snow and fog come in a few short spells.

    Rainy days are more common in winter, when the measure is higher anyway.
    The rare kinds sit in two or three windows each, which leaves the joint
    test of all four kinds with almost no degrees of freedom.
    """
    dates = pd.date_range("2023-01-01", periods=days)
    season = np.cos(2.0 * np.pi * dates.day_of_year.to_numpy() / 365.25)
    pressure = -0.4 + 1.2 * season + 0.8 * _series_noise(rng, days, 0.6)
    kind = np.where(rng.random(days) < 1.0 / (1.0 + np.exp(-pressure)), "rain", "sun").astype(object)
    winter = np.flatnonzero(season > 0.8)
    winter = winter[winter < days - 6]
    for label in ("snow", "snow", "fog", "fog"):
        start = int(rng.choice(winter)) if label == "snow" else int(rng.integers(0, days - 6))
        kind[start:start + int(rng.integers(3, 6))] = label
    value = 5.0 + 3.0 * season + _series_noise(rng, days, 0.7) + effect * (kind == "rain")
    return pd.DataFrame({"Date": dates, "Rainfall": value, "Weather": kind})


SERIES_SCENARIOS = (
    ("daily_correlation_null", "false_alarm", 0.07, ["Revenue", "Visitors"], _daily_series, "Date",
     "One year of days: shared growth, yearly season and weekend lift, AR 0.8 noise; visitors do not drive revenue."),
    ("daily_random_walk_null", "false_alarm", 0.07, ["Revenue", "Visitors"],
     lambda rng: _daily_series(rng, random_walk=True), "Date",
     "Both measures wander as independent random walks on top of the shared patterns."),
    ("daily_promo_on_weekends_null", "false_alarm", 0.07, ["Revenue", "Promo"],
     lambda rng: _daily_series(rng, promo="weekend"), "Date",
     "Promotions fall mostly on weekends, when revenue is higher anyway; promotions add nothing."),
    ("daily_promo_campaigns_null", "false_alarm", 0.07, ["Revenue", "Promo"],
     lambda rng: _daily_series(rng, promo="campaigns"), "Date",
     "Week-long campaigns, more of them in the high season; campaigns add nothing."),
    ("weekly_correlation_null", "false_alarm", 0.07, ["Signups", "Ad spend"], _weekly_series, "Date",
     "Three years of weeks with growth and a yearly season; ad spend does not drive sign-ups."),
    ("monthly_correlation_null", "false_alarm", 0.07, ["Sales", "Price index"], _monthly_series, "Month",
     "Ten years of months with growth and a monthly season; prices do not drive sales."),
    ("daily_stockout_rate_null", "false_alarm", 0.07, ["Stockout", "Promo"], _stockouts, "Date",
     "Stock-outs grow more likely with demand and season, campaigns cluster in the high season; campaigns cause none."),
    ("daily_rare_weather_kinds_null", "false_alarm", 0.07, ["Rainfall", "Weather"], _weather_days, "Date",
     "Rain follows the wet season and a few short snow and fog spells leave the joint test almost no degrees of "
     "freedom; the weather kind adds nothing."),
    ("daily_visitors_drive_revenue", "detection", 0.80, ["Revenue", "Visitors"],
     lambda rng: _daily_series(rng, link=0.5), "Date",
     "Day-to-day swings in visitors carry into revenue (partial r about 0.45)."),
    ("daily_promo_lift", "detection", 0.80, ["Revenue", "Promo"],
     lambda rng: _daily_series(rng, lift=0.5), "Date",
     "Promotion days earn half a noise standard deviation more."),
    ("daily_rain_effect_with_rare_kinds", "detection", 0.80, ["Rainfall", "Weather"],
     lambda rng: _weather_days(rng, effect=0.5), "Date",
     "Rainy days measure half a noise standard deviation more; rare snow and fog spells must not hide it."),
)


def evaluate_single_series(seeds: int = 300, *, alpha: float = DEFAULT_ALPHA, base_seed: int = 20261202) -> dict:
    """False alarms and detection on one dated series."""
    if seeds < 1:
        raise ValueError("seeds must be positive")
    report = {"seeds": seeds, "alpha": alpha, "scenarios": []}
    for offset, (name, metric, threshold, columns, generate, time_column, description) in enumerate(SERIES_SCENARIOS):
        rng = np.random.default_rng(base_seed + offset)
        hits = naive = 0
        for _ in range(seeds):
            frame = generate(rng)
            for target, data in (("series", frame), ("naive", frame.drop(columns=time_column))):
                result = StatisticalValidationEngine(data, alpha=alpha).analyze(max_results=20)
                test = next(
                    (item for item in result.get("tests") or [] if set(item.get("columns") or []) == set(columns)),
                    None,
                )
                flagged = bool(test and test.get("significant"))
                if target == "series":
                    hits += flagged
                else:
                    naive += flagged
        rate = hits / seeds
        allowance = 2.0 * float(np.sqrt(threshold * (1.0 - threshold) / seeds))
        passed = rate <= threshold + allowance if metric == "false_alarm" else rate >= threshold - allowance
        report["scenarios"].append({
            "name": name,
            "description": description,
            "metric": metric,
            "threshold": threshold,
            "rate": rate,
            "naive_rate": naive / seeds,
            "allowance": round(allowance, 4),
            "passed": bool(passed),
        })
    report["passed"] = all(item["passed"] for item in report["scenarios"])
    return report


if __name__ == "__main__":  # pragma: no cover - manual reporting helper
    import json

    print(json.dumps({
        "segments": evaluate_group_comparisons(1000),
        "segments_over_time": evaluate_segments_over_time(1000),
        "repeated_entities": evaluate_repeated_entities(1000),
        "entities_over_time": evaluate_entities_over_time(1000),
        "single_series": evaluate_single_series(1000),
    }, indent=2))
