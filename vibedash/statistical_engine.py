"""Auditable statistical validation for automatically generated hypotheses."""

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
from scipy import stats

from src.column_semantics import columns_for_role, profile_dataframe_columns
from src.analysis_context import is_relevant
from src.structural_dependencies import additive_pair_dependency, detect_additive_dependencies
from src.semantic_contract import ALLOWED_UNITS, infer_column_unit
from src.cluster_inference import (
    ClusterRobustOLS,
    adjusted_level_means,
    group_design,
    group_difference,
    group_equality,
)
from src.group_statistics import (
    GroupMeansComparison,
    PairwiseDifference,
    RateTestResult,
    WelchAnovaResult,
    compare_group_means,
    holm,
    newcombe_difference,
    rate_difference_test,
    welch_anova,
    wilson_interval,
)
from src.repeated_entities import detect_entity_column, entity_labels, panel_periods
from src.serial_windows import (
    MIN_WINDOWS,
    contrast_levels,
    full_rank,
    residualize,
    series_shortfall,
    series_windows,
    window_inputs,
)
from src.statistical_primitives import (
    WelchResult,
    benjamini_hochberg as _benjamini_hochberg,
    pearson_summary,
    welch_independent_summary,
)


DEFAULT_ALPHA = 0.05
MIN_PAIRED_SAMPLE = 8
MIN_GROUP_SAMPLE = 8
MAX_NUMERIC_COLUMNS = 8
MAX_CATEGORICAL_COLUMNS = 5
MAX_GROUP_LEVELS = 12
MAX_REPORTED_PAIRS = 6
# A positive measure whose raw skew is above HEAVY_TAIL_SKEW while its logarithm is nearly symmetric
# (orbital periods, incomes, file sizes) is compared on the log scale: a few huge values would otherwise
# swamp the means and hide a difference in typical values.
HEAVY_TAIL_SKEW = 2.0
LOG_SYMMETRIC_SKEW = 1.0
# ... and only when the logs of each group spread about equally (largest / smallest SD at most this).
LOG_SPREAD_RATIO = 1.5
# Rows that repeat an entity are tested with entity-clustered (CR2) methods.
# In simulations (skewed values, unequal entity sizes and group splits) the
# clustered tests kept false alarms at or below 5% from 6 entities and 3 per
# group; 8 entities leaves a margin. Below that, inference is withheld.
MIN_ENTITIES = 8
MIN_ENTITIES_PER_GROUP = 3
MAGNITUDE_RANK = {"large": 0, "medium": 1, "small": 2, "negligible": 3}
_POSITIVE_LABELS = frozenset({"yes", "y", "true", "t", "1", "1.0"})


@dataclass
class StatisticalTestResult:
    """A JSON-serializable statistical result with effect and uncertainty."""

    test_id: str
    family: str
    title: str
    method: str
    null_hypothesis: str
    columns: List[str]
    sample_size: int
    statistic: float
    raw_p_value: float
    adjusted_p_value: Optional[float]
    significant: Optional[bool]
    effect_size: Dict[str, Any]
    confidence_interval: Dict[str, Any]
    estimates: Dict[str, Any]
    limitations: List[str]
    interpretation: str = ""
    structural_dependency: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class StatisticalValidationEngine:
    """Scan a bounded set of relationships and control false discoveries.

    Numeric pairs use Pearson correlation with a Fisher-z confidence interval.
    Numeric outcomes split by a binary categorical column use Welch's t-test,
    a confidence interval for the mean difference and Hedges' g.  Columns with
    three to twelve adequately sized levels use Welch's ANOVA with
    Holm-adjusted pairwise Welch comparisons.  A two-level outcome compared
    across segments is tested as a difference in rates.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        alpha: float = DEFAULT_ALPHA,
        *,
        column_profiles: Optional[Mapping[Any, Mapping[str, Any]]] = None,
        analysis_context: Optional[Mapping[str, Any]] = None,
        structural_dependencies: Optional[List[Mapping[str, Any]]] = None,
    ):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        self.df = df
        self.analysis_context = dict(analysis_context or {})
        self.alpha = float(alpha)
        self.column_profiles = (
            dict(column_profiles)
            if column_profiles is not None
            else profile_dataframe_columns(df)
        )
        self.structural_dependencies = (
            structural_dependencies if structural_dependencies is not None
            else detect_additive_dependencies(df, self.column_profiles, self.analysis_context)
        )
        self.entity_design: Optional[Dict[str, Any]] = None
        self._entities: Optional[pd.Series] = None
        self.panel_design: Optional[Dict[str, Any]] = None
        self._periods: Optional[pd.Series] = None
        self.series_design: Optional[Dict[str, Any]] = None
        self._windows: Optional[pd.Series] = None
        # Distinct units (one row each) grouped in a few strata (students in 3 schools): links are tested within strata.
        self._strata: Optional[pd.Series] = None
        self._strata_column: Optional[str] = None
        self._tested_pairs: List[List[str]] = []
        self._shared_cache: Dict[Any, Optional[str]] = {}
        self._side_cache: Dict[Any, bool] = {}
        self._shared_notes: Dict[str, str] = {}

    def analyze(self, max_results: int = 6) -> Dict[str, Any]:
        """Return corrected test results, ordered by adjusted p-value."""
        if max_results < 1:
            return self._empty_report("No results requested.")

        temporal_columns = [
            str(column) for column in self.df.columns
            if self.column_profiles.get(column, {}).get("role") == "temporal"
        ]
        design = detect_entity_column(
            self.df, self.column_profiles, self.analysis_context, min_entities=MIN_ENTITIES
        )
        if temporal_columns and not self.df.empty:
            # A date is a risk indicator, not proof of serial dependence (or
            # independence). Ordinary IID tests are never run on dated rows.
            # Entities observed over time are tested with entity clustering
            # and period effects. A single series is tested within contiguous
            # time windows, clustered by window, after removing the trend,
            # the yearly season and the weekday rhythm.
            if design is None:
                series = series_windows(self.df, self._time_column(temporal_columns))
                if series is None:
                    return self._temporal_withheld_report(
                        temporal_columns,
                        series_too_short=True,
                        shortfall=series_shortfall(self.df, self._time_column(temporal_columns)),
                    )
                self.series_design = series
                self._windows = series["codes"]
            elif design["entity_count"] < MIN_ENTITIES:
                return self._few_entities_report(design)
            else:
                panel = panel_periods(self.df, self._time_column(temporal_columns), entity_labels(self.df, design))
                if panel is None:
                    return self._temporal_withheld_report(temporal_columns, entity_design=design)
                self.panel_design = panel
                self._periods = panel["codes"]
        elif design is not None and design["entity_count"] < MIN_ENTITIES:
            if not self._rows_are_distinct_units(design):
                return self._few_entities_report(design)
            # Every row is its own unit (a student), the few-valued column only groups them (3 schools): rows are
            # not repeats of one unit, so links are tested within each group instead of being withheld.
            self._strata = self.df[design["entity_column"]].astype(str).where(self.df[design["entity_column"]].notna())
            self._strata_column = str(design["entity_column"])
            design = None
        self.entity_design = design
        self._entities = entity_labels(self.df, design)

        candidates = (
            self._correlation_candidates()
            + self._group_candidates()
            + self._rate_candidates()
        )
        if not candidates:
            report = self._empty_report(
                "No eligible hypotheses: more numeric variation or adequately sized groups are required."
            )
            if design is not None or self.series_design is not None:
                report["design"] = _design_summary(design, self.panel_design, self.series_design)
            if self._shared_notes:
                report["methodology_notes"] = list(self._shared_notes.values()) + report["methodology_notes"]
            return report

        adjusted = _benjamini_hochberg([item.raw_p_value for item in candidates])
        for result, adjusted_p_value in zip(candidates, adjusted):
            result.adjusted_p_value = adjusted_p_value
            result.significant = adjusted_p_value <= self.alpha
            dependency = (
                additive_pair_dependency(result.columns, self.structural_dependencies)
                if result.family == "correlation" else None
            )
            if not dependency and result.family == "correlation":
                dependency = _near_identical(result)
            if dependency:
                result.structural_dependency = dict(dependency)
                result.limitations.insert(0, _dependency_text(dependency))
            if not result.significant and "pairwise" in result.estimates:
                result.estimates["pairwise"] = []
            result.interpretation = self._interpret(result)

        # Significant results lead, larger practical effects first. Ordering
        # by tiny adjusted p-values alone would rank a negligible difference in
        # a large file above a large one that is merely "very" significant.
        # Magnitude classes are comparable across families; raw effect values
        # are not (r, g, omega squared, V), so they only break remaining ties.
        # A test of exactly what the question names ("tip" between "smoker" groups, "is X related to Y")
        # leads and is always shown, significant or not.
        named_groups = set(self.analysis_context.get("group_columns") or [])
        named_focus = set(self.analysis_context.get("focus_columns") or []) - named_groups
        def named(item: StatisticalTestResult) -> bool:
            columns = set(item.columns)
            if named_groups and named_focus:
                return bool(columns & named_groups and columns & named_focus)
            return len(named_focus) >= 2 and len(columns & named_focus) >= 2  # "is X related to Y?"

        candidates.sort(
            key=lambda item: (
                not named(item),
                not is_relevant({"columns": item.columns}, self.analysis_context),
                bool(item.structural_dependency),
                not item.significant,
                MAGNITUDE_RANK.get(item.effect_size.get("magnitude"), len(MAGNITUDE_RANK)),
                item.adjusted_p_value if item.adjusted_p_value is not None else 1.0,
                -abs(float(item.effect_size["value"])),
                item.test_id,
            )
        )
        significant_count = sum(bool(item.significant) for item in candidates)
        asked = [item for item in candidates if named(item)][:max_results]
        displayed = asked + _diversified([item for item in candidates if item not in asked], max_results - len(asked))
        summary = (
            f"Evaluated {len(candidates)} automatically generated hypotheses; "
            f"{significant_count} remained significant at FDR {self.alpha:.0%}."
        )
        if design is not None:
            summary += (
                f" Rows repeat the same {design['entity_column']} "
                f"({design['entity_count']} distinct values), so each test uses the variation "
                f"between {design['entity_column']} values, not between rows."
            )
        if self.panel_design is not None:
            summary += (
                f" Rows run over time ({self.panel_design['time_column']}); swings shared by every "
                f"{design['entity_column']} in the same {_GRAIN_WORDS[self.panel_design['grain']]} are removed "
                "before testing."
            )
        if self.series_design is not None:
            series = self.series_design
            grain = _GRAIN_WORDS[series["grain"]]
            summary += (
                f" Rows run over time ({series['time_column']}) as one series, so each test compares rows of the "
                f"same {grain} after removing {_pattern_words(series['patterns'])}, and treats the "
                f"{series['usable_windows']} {grain}s, not the rows, as the evidence."
            )
        design_summary = _design_summary(design, self.panel_design, self.series_design)
        if self.series_design is not None:
            design_summary["tested_pairs"] = list(self._tested_pairs)
        return {
            "status": "ok",
            "alpha": self.alpha,
            "correction": "Benjamini-Hochberg false discovery rate (FDR)",
            "candidate_test_count": len(candidates),
            "displayed_test_count": len(displayed),
            "significant_test_count": significant_count,
            "summary": summary,
            "design": design_summary,
            "tests": [item.to_dict() for item in displayed],
            "methodology_notes": self._design_notes(design) + list(self._shared_notes.values()) + [
                "P-values are adjusted across every eligible hypothesis, not only displayed results.",
                (
                    f"The automatic scan is bounded to the first {MAX_NUMERIC_COLUMNS} eligible numeric "
                    f"and {MAX_CATEGORICAL_COLUMNS} categorical columns; group comparisons use levels with at "
                    f"least {MIN_GROUP_SAMPLE} rows and at most {MAX_GROUP_LEVELS} such levels."
                ),
                "Identifiers and temporal fields are excluded; numeric category codes are tested as categories, not measures.",
                "Confidence intervals quantify uncertainty; effect sizes quantify practical magnitude.",
                "Statistical association alone does not establish causality or business importance.",
                "Detected exact integer total/component relationships remain in the FDR family, but are labelled and are not promoted as independent discoveries. The bounded arithmetic scan is not an exhaustive leakage or dependency check.",
            ],
        }

    def evidence_insights(
        self,
        report: Optional[Dict[str, Any]] = None,
        max_results: int = 3,
    ) -> List[Dict[str, Any]]:
        """Convert the leading statistical tests to the existing insight contract."""
        report = report if report is not None else self.analyze(max_results=max_results)
        if report.get("inference_status") == "withheld":
            return []
        insights = []
        relevant_tests = [test for test in report.get("tests", [])
                          if is_relevant(test, self.analysis_context)
                          and not test.get("structural_dependency")
                          and not additive_pair_dependency(test.get("columns") or [], self.structural_dependencies)]
        for test in relevant_tests[:max_results]:
            adjusted_p = float(test["adjusted_p_value"])
            effect = test["effect_size"]
            interval = test["confidence_interval"]
            evidence = [
                f"Method: {test['method']}",
                (
                    f"Raw p-value: {_format_probability(test['raw_p_value'])}; "
                    f"FDR-adjusted p-value: {_format_probability(adjusted_p)}"
                ),
                (
                    f"{effect['name']}: {effect['value']:.3f} "
                    f"({effect['magnitude']} magnitude)"
                ),
                (
                    f"{interval['level']:.0%} CI: "
                    f"[{interval['lower']:.3f}, {interval['upper']:.3f}]"
                ),
            ]
            insights.append(
                {
                    "insight_id": f"statistical-{test['test_id']}",
                    "category": "statistical-validation",
                    "title": test["title"],
                    "statement": test["interpretation"],
                    "evidence": evidence,
                    "recommendation": (
                        "Validate assumptions and reproduce the result on independent data before acting."
                        if test["significant"]
                        else "Treat the result as inconclusive; collect more data or test a pre-specified hypothesis."
                    ),
                    "confidence": _sample_support(int(
                        (test.get("estimates") or {}).get("entity_count") or test["sample_size"]
                    )),
                    "severity": "warning" if test["significant"] else "info",
                    "sample_size": int(test["sample_size"]),
                    "metrics": {
                        "raw_p_value": float(test["raw_p_value"]),
                        "adjusted_p_value": adjusted_p,
                        "effect_size": float(effect["value"]),
                        "ci_lower": float(interval["lower"]),
                        "ci_upper": float(interval["upper"]),
                    },
                    "type": "evidence",
                }
            )
        return insights

    def _correlation_candidates(self) -> List[StatisticalTestResult]:
        columns = self._numeric_columns()[:MAX_NUMERIC_COLUMNS]
        results = []
        for left_index, left in enumerate(columns):
            for right in columns[left_index + 1 :]:
                paired = pd.DataFrame(
                    {
                        "left": pd.to_numeric(self.df[left], errors="coerce"),
                        "right": pd.to_numeric(self.df[right], errors="coerce"),
                    }
                ).replace([np.inf, -np.inf], np.nan).dropna()
                if (
                    len(paired) < MIN_PAIRED_SAMPLE
                    or paired["left"].nunique() < 2
                    or paired["right"].nunique() < 2
                ):
                    continue

                summary = pearson_summary(paired["left"], paired["right"])
                if summary is None:
                    continue
                correlation = summary.correlation
                lower, upper = summary.confidence_interval
                p_value = summary.p_value
                method = "Pearson correlation"
                estimates: Dict[str, Any] = {"pearson_r": round(float(correlation), 6)}
                limitations = [
                    "Pearson correlation measures linear association and can be sensitive to outliers.",
                    "Association does not establish causality; confounding may explain the pattern.",
                ]
                if self.series_design is not None:
                    clustered = self._clustered_correlation(paired)
                    if clustered is None:
                        continue
                    p_value, (lower, upper), extra = clustered
                    estimates.update(extra)
                    correlation = extra["within_window_r"]
                    grain = _GRAIN_WORDS[self.series_design["grain"]]
                    method = (
                        f"Within-{grain} correlation, {grain}-clustered test "
                        f"(CR2; {_pattern_words(self.series_design['patterns'], short=True)} removed)"
                    )
                    limitations = [
                        self._period_limitation("Values are", pooled=estimates["pearson_r"]),
                    ] + self._clustered_limitations(extra["window_count"], extra["rows_tested"]) + limitations
                elif self._strata is not None:
                    within = self._within_strata(paired)
                    if within is None:
                        continue
                    correlation, p_value, (lower, upper), levels = within
                    method = f"Within-{self._strata_column} correlation ({levels} {self._strata_column} effects removed)"
                    estimates["within_strata_r"] = round(correlation, 6)
                    limitations = [
                        f"Rows are distinct units grouped in {levels} {self._strata_column} values: each "
                        f"{self._strata_column}'s own level is removed and the link is tested within them "
                        f"(pooled r={estimates['pearson_r']:.2f}). With so few {self._strata_column} values nothing "
                        f"can be said about differences between them.",
                    ] + limitations
                elif self._entities is not None:
                    clustered = self._clustered_correlation(paired)
                    if clustered is None:
                        continue
                    p_value, (lower, upper), extra = clustered
                    method = "Pearson correlation, entity-clustered test (CR2)"
                    estimates.update(extra)
                    limitations = self._clustered_limitations(extra["entity_count"], int(len(paired))) + limitations
                    if self._periods is not None:
                        correlation = extra["within_period_r"]
                        method = "Within-period correlation, entity-clustered test (CR2, period effects removed)"
                        limitations.insert(0, (
                            f"Tested within each {_GRAIN_WORDS[self.panel_design['grain']]}: swings that every "
                            f"{self.entity_design['entity_column']} shares at the same time (pooled r="
                            f"{estimates['pearson_r']:.2f}) are removed first."
                        ))
                    within, between = extra.get("within_entity_r"), extra.get("between_entity_r")
                    if within is not None and between is not None and within * between < 0 and min(abs(within), abs(between)) >= 0.1:
                        limitations.insert(0, (
                            f"Within one {self.entity_design['entity_column']} the association runs the other way "
                            f"(r={within:.2f}) than between {self.entity_design['entity_column']} values (r={between:.2f}); "
                            "the pooled correlation hides this."
                        ))
                self._tested_pairs.append([str(left), str(right)])
                results.append(
                    StatisticalTestResult(
                        test_id=f"pearson-{left}-{right}",
                        family="correlation",
                        title=f"Linear association: {left} vs {right}",
                        method=method,
                        null_hypothesis="The population linear correlation is zero.",
                        columns=[str(left), str(right)],
                        sample_size=int(len(paired)),
                        statistic=round(float(correlation), 6),
                        raw_p_value=p_value,
                        adjusted_p_value=None,
                        significant=None,
                        effect_size={
                            "name": "Pearson r",
                            "value": round(float(correlation), 6),
                            "magnitude": _correlation_magnitude(correlation),
                        },
                        confidence_interval={
                            "level": 0.95,
                            "lower": round(lower, 6),
                            "upper": round(upper, 6),
                            "parameter": "Pearson r",
                        },
                        estimates=estimates,
                        limitations=limitations,
                    )
                )
        return results

    @staticmethod
    def _log_scale(arrays: List[Any]) -> bool:
        """Whether to compare groups on the log scale (see ``HEAVY_TAIL_SKEW``)."""
        values = np.concatenate([np.asarray(item, dtype=float) for item in arrays]) if arrays else np.array([])
        if len(values) < 3 * MIN_GROUP_SAMPLE or not np.all(np.isfinite(values)) or np.any(values <= 0):
            return False
        logged = np.log(values)
        if float(np.std(values)) == 0.0 or float(np.std(logged)) == 0.0:
            return False
        raw_skew = float(pd.Series(values).skew())
        log_skew = float(pd.Series(logged).skew())
        if not (raw_skew > HEAVY_TAIL_SKEW and abs(log_skew) < LOG_SYMMETRIC_SKEW):
            return False
        # With the same spread of logs, equal typical values mean equal means, so the log test answers the
        # question about means. With uneven spread they part ways (log-normal mean = exp(mu + sigma^2 / 2)).
        spreads = [float(np.std(np.log(np.asarray(item, dtype=float)), ddof=1)) for item in arrays if len(item) > 1]
        return len(spreads) == len(arrays) and min(spreads) > 0 and max(spreads) / min(spreads) <= LOG_SPREAD_RATIO

    _LOG_LIMITATION = (
        "The measure is heavy-tailed (a few values are many times larger than the rest), so groups are compared "
        "on the log scale: the test is about typical (geometric mean) values, and differences are log ratios."
    )

    def _group_candidates(self) -> List[StatisticalTestResult]:
        numeric_columns = self._numeric_columns()[:MAX_NUMERIC_COLUMNS]
        categorical_columns = self._categorical_columns()[:MAX_CATEGORICAL_COLUMNS]
        results = []
        for category in categorical_columns:
            counts = self.df[category].dropna().value_counts()
            levels = list(counts.index)
            if self._entities is not None or self.series_design is not None:
                for numeric in numeric_columns:
                    result = self._clustered_group_result(numeric, category, levels)
                    if result is not None:
                        results.append(result)
                continue
            if len(levels) == 2:
                left_level, right_level = levels
                for numeric in numeric_columns:
                    left = _finite_numeric(
                        self.df.loc[self.df[category] == left_level, numeric]
                    )
                    right = _finite_numeric(
                        self.df.loc[self.df[category] == right_level, numeric]
                    )
                    if len(left) < MIN_GROUP_SAMPLE or len(right) < MIN_GROUP_SAMPLE:
                        continue
                    if self._log_scale([left, right]):
                        logged = (np.log(np.asarray(left, dtype=float)), np.log(np.asarray(right, dtype=float)))
                        result = self._welch_result(
                            numeric, category, left_level, right_level, *logged,
                            method="Welch's t-test on log values (heavy-tailed measure)",
                            means=tuple(float(np.exp(np.mean(item))) for item in logged),
                            log_scale=True,
                        )
                    else:
                        result = self._welch_result(
                            numeric,
                            category,
                            left_level,
                            right_level,
                            left,
                            right,
                        )
                    if result is not None:
                        results.append(result)
                continue
            sized = [level for level in levels if int(counts[level]) >= MIN_GROUP_SAMPLE]
            if len(sized) < 3 or len(sized) > MAX_GROUP_LEVELS:
                continue
            excluded_rows = int(counts.sum() - counts[sized].sum())
            for numeric in numeric_columns:
                values = _finite_numeric(self.df[numeric])
                labels = self.df.loc[values.index, category]
                groups = [
                    (level, values[labels == level].to_numpy(dtype=float))
                    for level in sized
                ]
                groups = [item for item in groups if len(item[1]) >= MIN_GROUP_SAMPLE]
                if len(groups) < 3:
                    continue
                log_scale = self._log_scale([array for _, array in groups])
                if log_scale:
                    groups = [(level, np.log(array)) for level, array in groups]
                result = self._anova_result(numeric, category, groups, excluded_rows, log_scale=log_scale)
                if result is not None:
                    results.append(result)
        return results

    def _anova_result(
        self,
        numeric: Any,
        category: Any,
        groups: List[Any],
        excluded_rows: int,
        *,
        comparison: Optional[GroupMeansComparison] = None,
        limitations: Optional[List[str]] = None,
        extra_estimates: Optional[Dict[str, Any]] = None,
        group_entities: Optional[List[int]] = None,
        log_scale: bool = False,
    ) -> Optional[StatisticalTestResult]:
        names = [str(level) for level, _ in groups]
        arrays = [values for _, values in groups]
        if comparison is None:
            comparison = compare_group_means(arrays)
        if comparison is None:
            return None
        summary, pairs = comparison.anova, comparison.pairs
        order = sorted(range(len(names)), key=lambda index: (-summary.means[index], names[index]))
        top, bottom = order[0], order[-1]
        extreme = next(
            pair for pair in pairs if {pair.left, pair.right} == {top, bottom}
        )
        sign = 1.0 if extreme.left == top else -1.0
        lower, upper = sorted(
            (sign * extreme.confidence_interval[0], sign * extreme.confidence_interval[1])
        )
        pairwise = []
        for pair in sorted(pairs, key=lambda item: (item.adjusted_p_value, -abs(item.difference))):
            if pair.adjusted_p_value > self.alpha:
                continue
            low_ci, high_ci = pair.confidence_interval
            if pair.difference > 0:
                high, low = pair.left, pair.right
            else:
                high, low = pair.right, pair.left
                low_ci, high_ci = -high_ci, -low_ci
            pairwise.append({
                "higher": names[high],
                "lower": names[low],
                "difference": round(abs(pair.difference), 6),
                "adjusted_p_value": pair.adjusted_p_value,
                "ci_lower": round(low_ci, 6),
                "ci_upper": round(high_ci, 6),
            })
        if limitations is None:
            limitations = [
                "Welch's ANOVA compares group means without assuming equal variances; it assumes independent observations.",
                "Means are sensitive to outliers; a few very large values can drive a group difference.",
                "Pairwise differences are family-wise adjusted, and their intervals hold simultaneously across all pairs.",
                "Association with a segment does not establish that the segment causes the difference.",
            ]
        if excluded_rows:
            limitations.append(
                f"{excluded_rows} rows in levels with fewer than {MIN_GROUP_SAMPLE} observations were not compared."
            )
        if log_scale:
            limitations.insert(0, self._LOG_LIMITATION)
        shown = (lambda value: float(np.exp(value))) if log_scale else (lambda value: float(value))
        return StatisticalTestResult(
            test_id=f"welch-anova-{numeric}-{category}",
            family="multi-group-comparison",
            title=f"Group differences: {numeric} across {category}",
            method=comparison.method + (" on log values (heavy-tailed measure)" if log_scale else ""),
            null_hypothesis=(f"Typical (geometric mean) {numeric} is equal in every {category} group." if log_scale
                             else f"Mean {numeric} is equal in every {category} group."),
            columns=[str(numeric), str(category)],
            sample_size=int(sum(summary.sizes)),
            statistic=round(summary.statistic, 6),
            raw_p_value=comparison.p_value,
            adjusted_p_value=None,
            significant=None,
            effect_size={
                "name": "omega squared",
                "value": round(summary.omega_squared, 6),
                "magnitude": _variance_explained_magnitude(summary.omega_squared),
            },
            confidence_interval={
                "level": 0.95,
                "lower": round(lower, 6),
                "upper": round(upper, 6),
                "parameter": (f"Log ratio of typical values ({names[top]} / {names[bottom]}), simultaneous"
                              if log_scale else f"Mean difference ({names[top]} - {names[bottom]}), simultaneous"),
            },
            estimates={
                "group_column": str(category),
                "value_column": str(numeric),
                "unit": self._unit(numeric),
                "group_count": len(names),
                "groups": [
                    {
                        "group": names[index],
                        "size": summary.sizes[index],
                        "mean": round(shown(summary.means[index]), 6),
                        **({"entities": group_entities[index]} if group_entities else {}),
                    }
                    for index in order
                ],
                "highest_group": names[top],
                "lowest_group": names[bottom],
                "highest_mean": round(shown(summary.means[top]), 6),
                "lowest_mean": round(shown(summary.means[bottom]), 6),
                "mean_difference": round(shown(summary.means[top]) - shown(summary.means[bottom]), 6),
                **({"scale": "log", "mean_kind": "geometric"} if log_scale else {}),
                "df_between": round(summary.df_between, 3),
                "df_within": round(summary.df_within, 3),
                "pairs_tested": len(pairs),
                "pairwise": pairwise[:MAX_REPORTED_PAIRS],
                "excluded_rows": excluded_rows,
                **(extra_estimates or {}),
            },
            limitations=limitations,
        )

    def _unit(self, column: Any) -> str:
        profile = self.column_profiles.get(column) or {}
        confirmed = profile.get("unit")
        if confirmed in ALLOWED_UNITS and confirmed != "none":
            return str(confirmed)
        inferred = infer_column_unit(self.df, column, profile)
        return inferred if inferred != "none" else "number"

    def _rate_candidates(self) -> List[StatisticalTestResult]:
        categorical_columns = self._categorical_columns()[:MAX_CATEGORICAL_COLUMNS]
        binary = {}
        for column in categorical_columns:
            counts = self.df[column].dropna().value_counts()
            if len(counts) == 2 and int(counts.min()) >= MIN_GROUP_SAMPLE:
                binary[column] = counts
        focus = set(self.analysis_context.get("focus_columns") or [])
        results = []
        seen = set()
        for outcome, outcome_counts in binary.items():
            for segment in categorical_columns:
                if segment == outcome:
                    continue
                pair = frozenset((str(outcome), str(segment)))
                if segment in binary:
                    if pair in seen:
                        continue
                    if _outcome_preference(segment, binary[segment], focus) < _outcome_preference(
                        outcome, outcome_counts, focus
                    ):
                        continue
                seen.add(pair)
                result = self._rate_result(outcome, outcome_counts, segment)
                if result is not None:
                    results.append(result)
        return results

    def _rate_result(self, outcome: Any, outcome_counts: pd.Series, segment: Any) -> Optional[StatisticalTestResult]:
        if self._shared_assignment(outcome) or self._shared_assignment(segment) or self._side_by_side(segment):
            return None
        frame = self.df[[outcome, segment]].dropna()
        per_entity_count = None
        if self._entities is not None:
            owners = self._entities.loc[frame.index].to_numpy()
            spread = frame.groupby(owners, sort=False).nunique()
            if bool((spread[outcome] <= 1).all() and (spread[segment] <= 1).all()):
                # Both columns are fixed per entity: the data hold one outcome
                # per entity, so compare entities directly with the exact or
                # chi-square table test instead of an approximate clustered one.
                frame = frame.groupby(owners, sort=False).first()
                per_entity_count = int(len(frame))
        series = self.series_design is not None
        if series:
            mask, windows, _ = window_inputs(self.series_design, frame.index)
            frame = frame[mask]
        segment_counts = frame[segment].value_counts()
        sized = [level for level in segment_counts.index if int(segment_counts[level]) >= MIN_GROUP_SAMPLE]
        entities = None
        if series:
            entities = pd.Series(windows, index=frame.index)
            kept = contrast_levels(frame[segment].to_numpy(dtype=object), windows, sized, MIN_ENTITIES_PER_GROUP)
            if len(sized) >= 2 and len(kept) < 2:
                self._shared_notes.setdefault(str(segment), (
                    f"{segment} was not tested: it rarely changes within a {_GRAIN_WORDS[self.series_design['grain']]}, "
                    "so its effect cannot be separated from everything else that changed over time."
                ))
            sized = kept
        elif self._entities is not None and per_entity_count is None:
            entities = self._entities.loc[frame.index]
            per_level = entities.groupby(frame[segment].to_numpy()).nunique()
            sized = [level for level in sized if int(per_level.get(level, 0)) >= MIN_ENTITIES_PER_GROUP]
        if len(sized) < 2 or len(sized) > MAX_GROUP_LEVELS:
            return None
        positive = _positive_level(outcome_counts)
        frame = frame[frame[segment].isin(sized)]
        events = (frame[outcome] == positive).groupby(frame[segment]).sum()
        sizes = frame[segment].value_counts()
        names = [str(level) for level in sized]
        successes = [int(events.get(level, 0)) for level in sized]
        totals = [int(sizes[level]) for level in sized]
        test = rate_difference_test(successes, totals)
        if test is None:
            return None
        rates = [x / n for x, n in zip(successes, totals)]
        order = sorted(range(len(names)), key=lambda index: (-rates[index], names[index]))
        top, bottom = order[0], order[-1]
        pair_count = len(names) * (len(names) - 1) // 2
        level = 1.0 - (1.0 - 0.95) / pair_count
        effective = [float(total) for total in totals]
        extra: Dict[str, Any] = {}
        if entities is not None:
            clustered = self._clustered_rate(frame, outcome, segment, positive, sized, entities)
            if clustered is None:
                return None
            test, effective, extra = clustered["test"], clustered["effective"], clustered["extra"]
            rates = clustered["rates"]
            order = sorted(range(len(names)), key=lambda index: (-rates[index], names[index]))
            top, bottom = order[0], order[-1]
            gap = clustered["gap"](top, bottom, level)
            if gap is None:
                return None
            lower, upper = gap
        else:
            lower, upper = newcombe_difference(successes[top], totals[top], successes[bottom], totals[bottom], level)
        segments = []
        for index in order:
            low, high = wilson_interval(rates[index] * effective[index], effective[index])
            segments.append({
                "segment": names[index],
                "size": totals[index],
                "events": successes[index],
                "rate": round(rates[index], 6),
                "ci_lower": round(low, 6),
                "ci_upper": round(high, 6),
            })
        excluded_rows = int(segment_counts.sum() - sum(totals))
        limitations = [
            "Rows are assumed to be independent observations of the outcome.",
            "Rate differences between segments are associations; other differences between the segments may explain them.",
            f"The interval for the highest-minus-lowest rate is simultaneous across all {pair_count} segment pairs.",
        ]
        if per_entity_count is not None:
            entity = self.entity_design["entity_column"]
            limitations[0] = (
                f"Each {entity} has a single {outcome} and {segment}, so the test counts each of the "
                f"{sum(totals)} {entity} values once; different {entity} values are assumed independent."
            )
            extra = {
                "entity_column": entity,
                "entity_count": int(sum(totals)),
                "segment_fixed_within_entity": True,
                "compared_per_entity": True,
            }
        if series:
            limitations = [self._period_limitation("Rates are")] + self._clustered_limitations(
                extra["window_count"], int(sum(totals))
            ) + limitations[1:]
        elif entities is not None:
            limitations = self._clustered_limitations(extra["entity_count"], int(sum(totals))) + limitations[1:]
            if self._periods is not None:
                limitations.insert(0, self._period_limitation("Rates are"))
            if extra.get("segment_fixed_within_entity"):
                limitations.insert(1, (
                    f"Each {self.entity_design['entity_column']} belongs to one {segment}, so this compares "
                    f"{extra['entity_count']} {self.entity_design['entity_column']} values, not {sum(totals)} rows."
                ))
        overall_note = extra.pop("overall_test_note", None)
        if overall_note:
            limitations.append(overall_note)
        if excluded_rows:
            limitations.append(
                f"{excluded_rows} {'entities' if per_entity_count is not None else 'rows'} in segments with fewer "
                f"than {MIN_GROUP_SAMPLE} observations were not compared."
            )
        self._tested_pairs.append([str(outcome), str(segment)])
        return StatisticalTestResult(
            test_id=f"rate-{outcome}-{segment}",
            family="rate-comparison",
            title=f"Rate differences: {outcome} = {positive} across {segment}",
            method=(
                f"{test.method}, one row per {self.entity_design['entity_column']}"
                if per_entity_count is not None else test.method
            ),
            null_hypothesis=f"The share of {outcome} = {positive} is equal in every {segment} group.",
            columns=[str(outcome), str(segment)],
            sample_size=int(sum(totals)),
            statistic=round(test.statistic, 6),
            raw_p_value=test.p_value,
            adjusted_p_value=None,
            significant=None,
            effect_size={
                "name": "Cramer's V (bias-corrected)",
                "value": round(test.cramers_v, 6),
                "magnitude": _correlation_magnitude(test.cramers_v),
            },
            confidence_interval={
                "level": 0.95,
                "lower": round(lower, 6),
                "upper": round(upper, 6),
                "parameter": f"Rate difference ({names[top]} - {names[bottom]}), simultaneous",
            },
            estimates={
                "outcome_column": str(outcome),
                "positive_level": str(positive),
                "segment_column": str(segment),
                "overall_rate": round(sum(successes) / sum(totals), 6),
                "segments": segments,
                "highest_segment": names[top],
                "lowest_segment": names[bottom],
                "highest_rate": round(rates[top], 6),
                "lowest_rate": round(rates[bottom], 6),
                "rate_difference": round(rates[top] - rates[bottom], 6),
                "min_expected_count": round(test.min_expected_count, 3),
                "excluded_rows": excluded_rows,
                **extra,
            },
            limitations=limitations,
        )

    def _welch_result(
        self,
        numeric: Any,
        category: Any,
        left_level: Any,
        right_level: Any,
        left: Any,
        right: Any,
        *,
        summary: Optional[WelchResult] = None,
        method: str = "Welch's independent-samples t-test",
        limitations: Optional[List[str]] = None,
        extra_estimates: Optional[Dict[str, Any]] = None,
        means: Optional[tuple] = None,
        log_scale: bool = False,
    ) -> Optional[StatisticalTestResult]:
        left_values = np.asarray(left, dtype=float)
        right_values = np.asarray(right, dtype=float)
        if summary is None:
            summary = welch_independent_summary(left_values, right_values)
        if summary is None:
            return None
        left_name = str(left_level)
        right_name = str(right_level)
        return StatisticalTestResult(
            test_id=f"welch-{numeric}-{category}-{left_name}-{right_name}",
            family="group-comparison",
            title=f"Group difference: {numeric} by {category}",
            method=method,
            null_hypothesis=(f"Typical (geometric mean) {numeric} is equal for {left_name} and {right_name}."
                             if log_scale else f"Mean {numeric} is equal for {left_name} and {right_name}."),
            columns=[str(numeric), str(category)],
            sample_size=int(len(left_values) + len(right_values)),
            statistic=round(summary.statistic, 6),
            raw_p_value=summary.p_value,
            adjusted_p_value=None,
            significant=None,
            effect_size={
                "name": "Hedges' g",
                "value": round(summary.hedges_g, 6),
                "magnitude": _standardized_effect_magnitude(summary.hedges_g),
            },
            confidence_interval={
                "level": 0.95,
                "lower": round(summary.confidence_interval[0], 6),
                "upper": round(summary.confidence_interval[1], 6),
                "parameter": (f"Log ratio of typical values ({left_name} / {right_name})" if log_scale
                              else f"Mean difference ({left_name} - {right_name})"),
            },
            estimates={
                "group_column": str(category),
                "value_column": str(numeric),
                "group_a": left_name,
                "group_b": right_name,
                "group_a_size": int(len(left_values)),
                "group_b_size": int(len(right_values)),
                "group_a_mean": round(float(means[0] if means else np.mean(left_values)), 6),
                "group_b_mean": round(float(means[1] if means else np.mean(right_values)), 6),
                "mean_difference": round(summary.mean_difference, 6),
                **({"scale": "log", "mean_kind": "geometric"} if log_scale else {}),
                **(
                    extra_estimates
                    if extra_estimates
                    else {"welch_degrees_of_freedom": round(summary.degrees_of_freedom, 3)}
                ),
            },
            limitations=limitations or ([self._LOG_LIMITATION] if log_scale else []) + [
                "Welch's t-test assumes independent observations and estimates a difference in means.",
                "Outliers, dependence, selection bias or confounding can invalidate the conclusion.",
            ],
        )

    def _interpret(self, result: StatisticalTestResult) -> str:
        if result.structural_dependency:
            return (
                _dependency_text(result.structural_dependency)
                + " Test statistics are retained for audit, not promoted as a separate explanatory finding."
            )
        adjusted = _format_probability(result.adjusted_p_value or 0.0)
        effect = result.effect_size
        interval = result.confidence_interval
        if result.family == "correlation":
            if result.significant:
                return (
                    f"The linear association remains statistically detectable after FDR correction "
                    f"(adjusted p={adjusted}, {effect['name']}={effect['value']:.3f}, "
                    f"95% CI [{interval['lower']:.3f}, {interval['upper']:.3f}]). "
                    "This does not imply causation."
                )
            return (
                f"The scan did not find sufficient evidence of a linear association after FDR "
                f"correction (adjusted p={adjusted}). This does not prove that the variables are unrelated."
            )

        estimates = result.estimates
        if result.family == "multi-group-comparison":
            if result.significant:
                pairs = estimates.get("pairwise") or []
                detail = (
                    f" {len(pairs)} of {estimates['pairs_tested']} pairs differ after family-wise adjustment."
                    if pairs else " No single pair is distinguishable after family-wise adjustment."
                )
                return (
                    f"Mean {estimates['value_column']} differs across {estimates['group_column']} after FDR correction "
                    f"(adjusted p={adjusted}, {effect['name']}={effect['value']:.3f}). Highest: "
                    f"{estimates['highest_group']} ({estimates['highest_mean']:.4g}); lowest: "
                    f"{estimates['lowest_group']} ({estimates['lowest_mean']:.4g}); simultaneous 95% CI for the gap "
                    f"[{interval['lower']:.4g}, {interval['upper']:.4g}].{detail}"
                )
            return (
                f"The scan did not find sufficient evidence that mean {estimates['value_column']} differs across "
                f"{estimates['group_column']} after FDR correction (adjusted p={adjusted}). "
                "This does not prove that the groups are equivalent."
            )
        if result.family == "rate-comparison":
            label = f"{estimates['outcome_column']} = {estimates['positive_level']}"
            if result.significant:
                return (
                    f"The share of {label} differs across {estimates['segment_column']} after FDR correction "
                    f"(adjusted p={adjusted}, {effect['name']}={effect['value']:.3f}). Highest: "
                    f"{estimates['highest_segment']} ({estimates['highest_rate']:.1%}); lowest: "
                    f"{estimates['lowest_segment']} ({estimates['lowest_rate']:.1%}); simultaneous 95% CI for the gap "
                    f"[{interval['lower']:.1%}, {interval['upper']:.1%}]."
                )
            return (
                f"The scan did not find sufficient evidence that the share of {label} differs across "
                f"{estimates['segment_column']} after FDR correction (adjusted p={adjusted}). "
                "This does not prove that the rates are equal."
            )
        if result.significant:
            return (
                f"The mean difference remains statistically detectable after FDR correction "
                f"(adjusted p={adjusted}, {effect['name']}={effect['value']:.3f}; "
                f"95% CI for {estimates['group_a']} - {estimates['group_b']}: "
                f"[{interval['lower']:.3f}, {interval['upper']:.3f}])."
            )
        return (
            f"The scan did not find sufficient evidence of a mean difference after FDR correction "
            f"(adjusted p={adjusted}). This does not prove that the groups are equivalent."
        )

    # ------------------------------------------------------------------
    # Repeated entities: tests clustered by player, patient, store, ...
    # ------------------------------------------------------------------

    def _entity_column_names(self) -> set:
        return {self.entity_design["entity_column"]} if self.entity_design else set()

    def _clustered_limitations(self, entity_count: int, rows: int) -> List[str]:
        if self.series_design is not None:
            grain = _GRAIN_WORDS[self.series_design["grain"]]
            return [
                (
                    f"Neighbouring rows may be correlated; uncertainty comes from the {entity_count} {grain}s, "
                    f"not from the {rows} rows (CR2 errors clustered by {grain})."
                ),
                (
                    f"Different {grain}s are treated as roughly independent; a dependence that lasts much longer "
                    f"than a {grain} would make the result look more certain than it is."
                ),
            ]
        entity = self.entity_design["entity_column"]
        return [
            (
                f"Rows of the same {entity} may be correlated; uncertainty comes from the {entity_count} "
                f"distinct {entity} values, not from the {rows} rows (CR2 cluster-robust errors)."
            ),
            f"Different {entity} values are assumed to be independent of each other.",
        ]

    def _model_inputs(self, index: pd.Index) -> Dict[str, Any]:
        """Rows used, cluster labels, absorbed periods and nuisance columns for a clustered test."""
        if self.series_design is not None:
            mask, windows, nuisance = window_inputs(self.series_design, index)
            return {"mask": mask, "clusters": windows, "absorb": windows, "nuisance": nuisance}
        periods = self._period_codes(index)
        return {
            "mask": np.ones(len(index), dtype=bool),
            "clusters": self._entities.loc[index].to_numpy(),
            "absorb": periods,
            "nuisance": np.zeros((len(index), 0)),
        }

    def _series_extra(self, cluster_count: int, rows: int) -> Dict[str, Any]:
        return {
            "time_column": self.series_design["time_column"],
            "window_grain": self.series_design["grain"],
            "window_count": int(cluster_count),
            "rows_tested": int(rows),
            "removed_patterns": list(self.series_design["patterns"]),
        }

    def _clustered_correlation(self, paired: pd.DataFrame) -> Optional[tuple]:
        inputs = self._model_inputs(paired.index)
        mask = inputs["mask"]
        clusters = inputs["clusters"]
        entity_count = int(pd.Series(clusters).nunique())
        if entity_count < MIN_ENTITIES or int(mask.sum()) < MIN_PAIRED_SAMPLE:
            return None
        left = paired["left"].to_numpy(dtype=float)[mask]
        right = paired["right"].to_numpy(dtype=float)[mask]
        periods = inputs["absorb"]
        nuisance = full_rank(inputs["nuisance"], periods) if periods is not None else inputs["nuisance"]
        if periods is not None and len(left) <= len(np.unique(periods)) + nuisance.shape[1] + 2:
            return None
        within_period_r = None
        if periods is None:
            left_centred, right_centred = left - left.mean(), right - right.mean()
            design = lambda values: np.column_stack([np.ones(len(values)), values])
            contrast = np.array([[0.0, 1.0]])
        else:
            left_centred = residualize(left, periods, nuisance)
            right_centred = residualize(right, periods, nuisance)
            design = lambda values: np.column_stack([values[:, None], nuisance])
            contrast = _padded(np.array([[1.0]]), nuisance.shape[1])
        if left_centred.std() <= 1e-12 or right_centred.std() <= 1e-12:
            return None
        left_scaled = left_centred / left_centred.std()
        right_scaled = right_centred / right_centred.std()
        if periods is not None:
            within_period_r = round(float(np.mean(left_scaled * right_scaled)), 6)
        try:
            model = ClusterRobustOLS(right_scaled, design(left_scaled), clusters, absorb=periods)
            test = model.test(contrast)
        except np.linalg.LinAlgError:
            return None
        if test is None:
            return None
        lower, upper = test.interval(0.95)
        if self.series_design is not None:
            extra = self._series_extra(entity_count, len(left))
            extra.update({
                "within_window_r": within_period_r,
                "clustered_degrees_of_freedom": round(test.df_denominator, 3),
            })
            return test.p_value, (max(-1.0, lower), min(1.0, upper)), extra
        # Within- and between-entity correlations use period-adjusted values
        # when periods are absorbed, so a shared trend does not inflate them.
        frame = pd.DataFrame({"left": left_centred, "right": right_centred, "entity": clusters})
        centred = frame[["left", "right"]] - frame.groupby("entity")[["left", "right"]].transform("mean")
        means = frame.groupby("entity")[["left", "right"]].mean()
        extra = {
            "entity_column": self.entity_design["entity_column"],
            "entity_count": entity_count,
            "within_entity_r": _safe_correlation(centred["left"], centred["right"]),
            "between_entity_r": _safe_correlation(means["left"], means["right"]),
            "clustered_degrees_of_freedom": round(test.df_denominator, 3),
        }
        if within_period_r is not None:
            extra["within_period_r"] = within_period_r
            extra["period_grain"] = self.panel_design["grain"]
        return test.p_value, (max(-1.0, lower), min(1.0, upper)), extra

    def _clustered_groups(self, numeric: Any, category: Any, levels: List[Any]) -> Optional[Dict[str, Any]]:
        values = _finite_numeric(self.df[numeric])
        inputs = self._model_inputs(values.index)
        mask = inputs["mask"]
        labels = self.df.loc[values.index, category].to_numpy(dtype=object)[mask]
        clusters = np.asarray(inputs["clusters"])
        series = self.series_design is not None
        if series:
            sized = [level for level in levels if int((labels == level).sum()) >= MIN_GROUP_SAMPLE]
            kept = contrast_levels(labels, clusters, sized, MIN_ENTITIES_PER_GROUP)
            if len(sized) >= 2 and len(kept) < 2:
                grain = _GRAIN_WORDS[self.series_design["grain"]]
                self._shared_notes.setdefault(str(category), (
                    f"{category} was not tested: it rarely changes within a {grain}, so its effect cannot be "
                    "separated from everything else that changed over time."
                ))
        else:
            kept = []
            for level in levels:
                level_mask = labels == level
                if int(level_mask.sum()) >= MIN_GROUP_SAMPLE and int(pd.Series(clusters[level_mask]).nunique()) >= MIN_ENTITIES_PER_GROUP:
                    kept.append(level)
        if len(kept) < 2 or len(kept) > MAX_GROUP_LEVELS:
            return None
        inside = pd.Series(labels).isin(kept).to_numpy()
        group_entities = clusters[inside]
        entity_count = int(pd.Series(group_entities).nunique())
        if entity_count < MIN_ENTITIES:
            return None
        codes = pd.Categorical(labels[inside], categories=kept).codes.astype(int)
        counts = self.df[category].dropna().value_counts()
        between = bool(
            pd.DataFrame({"entity": group_entities, "label": codes})
            .groupby("entity")["label"].nunique().max() == 1
        )
        periods = inputs["absorb"]
        periods = periods[inside] if periods is not None else None
        nuisance = inputs["nuisance"][inside]
        if periods is not None:
            nuisance = full_rank(nuisance, periods)
        values_used = values.to_numpy(dtype=float)[mask][inside]
        return {
            "values": values_used,
            "codes": codes,
            "periods": periods,
            "nuisance": nuisance,
            "entities": group_entities,
            "levels": kept,
            "entity_count": entity_count,
            "group_entities": [
                int(pd.Series(group_entities[codes == index]).nunique())
                for index in range(len(kept))
            ],
            "excluded_rows": int(counts.sum() - counts[kept].sum()),
            "between_entities": False if series else between,
        }

    def _clustered_group_result(self, numeric: Any, category: Any, levels: List[Any]) -> Optional[StatisticalTestResult]:
        if self._shared_assignment(category) or self._side_by_side(category):
            return None
        data = self._clustered_groups(numeric, category, levels)
        if data is None:
            return None
        values, codes, kept = data["values"], data["codes"], data["levels"]
        log_scale = self._log_scale([values])
        if log_scale:
            values = np.log(np.asarray(values, dtype=float))
        # Rare groups seen in too few windows or entities are left out; the
        # common groups are still compared (a few snow days must not hide a
        # clear rain-versus-sun difference).
        left_out = [str(level) for level in levels if level not in kept]
        count = len(kept)
        periods = data["periods"]
        nuisance = data["nuisance"]
        absorbed = periods is not None
        series = self.series_design is not None
        extra_columns = nuisance.shape[1]
        try:
            model = ClusterRobustOLS(
                values,
                np.column_stack([group_design(codes, count, absorbed), nuisance]),
                data["entities"],
                absorb=periods,
            )
        except np.linalg.LinAlgError:
            # A segment that only changes from one period to the next cannot
            # be told apart from the period itself.
            return None
        means = adjusted_level_means(model, codes, count, float(values.mean()), absorbed)
        # A rare group seen in a few unusual windows can get an adjusted mean
        # outside every observed value (negative rainfall). Such a mean is an
        # extrapolation; it is shown at the observed boundary and flagged.
        outside = [
            str(kept[index]) for index in range(count)
            if not float(values.min()) <= float(means[index]) <= float(values.max())
        ]
        means = np.clip(means, float(values.min()), float(values.max()))
        if series:
            limitations = [self._period_limitation("Group means are")] + self._clustered_limitations(
                data["entity_count"], int(len(values))
            )
            extra = self._series_extra(data["entity_count"], len(values))
            # Effect sizes use values with window means and time patterns
            # removed, so a season that coincides with a segment does not
            # make a negligible difference look large.
            residuals = residualize(values, periods, np.column_stack([group_design(codes, count, True), nuisance]))
            arrays = [residuals[codes == index] + float(means[index]) for index in range(count)]
        else:
            entity = self.entity_design["entity_column"]
            limitations = self._clustered_limitations(data["entity_count"], int(len(values)))
            if absorbed:
                limitations.insert(0, self._period_limitation("Group means are"))
            if data["between_entities"]:
                limitations.append(
                    f"Each {entity} belongs to one {category}, so this compares {data['entity_count']} "
                    f"{entity} values, not {len(values)} rows."
                )
            extra = {
                "entity_column": entity,
                "entity_count": data["entity_count"],
                "segment_fixed_within_entity": data["between_entities"],
            }
            arrays = [values[codes == index] for index in range(count)]
        limitations += [
            "Means are sensitive to outliers; a few very large values can drive a group difference.",
            "Association with a segment does not establish that the segment causes the difference.",
        ]
        if left_out:
            shown = ", ".join(left_out[:5]) + ("…" if len(left_out) > 5 else "")
            limitations.append(
                f"Groups seen in too few {'windows' if series else 'entities'} or rows were left out of the comparison: {shown}."
            )
        if outside:
            limitations.append(
                f"The adjusted mean of {', '.join(outside)} fell outside the observed values and is shown at the "
                "nearest observed value; that group is rare or concentrated in a few periods, so its estimate is unstable."
            )
        unit = "windows" if series else "entities"
        if count == 2:
            test = model.test(_padded(group_difference(2, 0, 1, absorbed), extra_columns))
            plain = welch_independent_summary(arrays[0], arrays[1])
            if test is None or plain is None:
                return None
            summary = WelchResult(
                statistic=test.statistic,
                p_value=test.p_value,
                degrees_of_freedom=test.df_denominator,
                mean_difference=test.estimate[0],
                standard_error=float(test.standard_error),
                confidence_interval=test.interval(0.95),
                hedges_g=plain.hedges_g,
            )
            extra.update({
                f"group_a_{unit}": data["group_entities"][0],
                f"group_b_{unit}": data["group_entities"][1],
                "clustered_degrees_of_freedom": round(test.df_denominator, 3),
            })
            if absorbed and not series:
                extra["period_grain"] = self.panel_design["grain"]
            self._tested_pairs.append([str(numeric), str(category)])
            if log_scale:
                limitations.insert(0, self._LOG_LIMITATION)
            return self._welch_result(
                numeric, category, kept[0], kept[1], arrays[0], arrays[1],
                summary=summary,
                method=self._group_method("two", absorbed) + (" on log values (heavy-tailed measure)" if log_scale else ""),
                limitations=limitations,
                extra_estimates=extra,
                means=tuple(float(np.exp(mean)) if log_scale else float(mean) for mean in means[:2]),
                log_scale=log_scale,
            )
        omnibus = model.test(_padded(group_equality(count, absorbed), extra_columns))
        plain = welch_anova(arrays)
        if plain is None:
            return None
        index_pairs = [(left, right) for left in range(count) for right in range(left + 1, count)]
        level = 1.0 - (1.0 - 0.95) / len(index_pairs)
        tests = [
            model.test(_padded(group_difference(count, left, right, absorbed), extra_columns))
            for left, right in index_pairs
        ]
        if any(test is None for test in tests):
            return None
        adjusted_p = holm([test.p_value for test in tests])
        omnibus_p, joint_note = _omnibus_p_value(omnibus, [test.p_value for test in tests])
        if joint_note:
            if omnibus is not None:
                extra["joint_test_degrees_of_freedom"] = round(omnibus.df_denominator, 3)
            extra["overall_test"] = "bonferroni_pairs"
            limitations.append(joint_note)
            if omnibus is None:
                omnibus = _as_f_test(min(tests, key=lambda item: item.p_value))
        pairs = [
            PairwiseDifference(
                left=left,
                right=right,
                difference=test.estimate[0],
                p_value=test.p_value,
                adjusted_p_value=pair_p,
                confidence_interval=test.interval(level),
            )
            for (left, right), test, pair_p in zip(index_pairs, tests, adjusted_p)
        ]
        anova = WelchAnovaResult(
            statistic=omnibus.statistic,
            p_value=omnibus_p,
            df_between=float(count - 1),
            df_within=omnibus.df_denominator,
            omega_squared=plain.omega_squared,
            sizes=tuple(len(array) for array in arrays),
            means=tuple(float(mean) for mean in means),
        )
        method = self._group_method("many", absorbed)
        if joint_note:
            method += "; overall test: Bonferroni over pairs"
        comparison = GroupMeansComparison(
            anova=anova,
            p_value=omnibus_p,
            method=method,
            pairs=pairs,
        )
        if absorbed and not series:
            extra["period_grain"] = self.panel_design["grain"]
        limitations.append(
            f"Pairwise differences are Holm-adjusted; the gap interval is Bonferroni-simultaneous across {len(pairs)} pairs."
        )
        self._tested_pairs.append([str(numeric), str(category)])
        return self._anova_result(
            numeric, category, list(zip(kept, arrays)), data["excluded_rows"],
            comparison=comparison,
            limitations=limitations,
            extra_estimates=extra,
            group_entities=None if series else data["group_entities"],
            log_scale=log_scale,
        )

    def _group_method(self, kind: str, absorbed: bool) -> str:
        if self.series_design is not None:
            grain = _GRAIN_WORDS[self.series_design["grain"]]
            patterns = _pattern_words(self.series_design["patterns"], short=True)
            if kind == "two":
                return f"Mean difference within {grain}s, {grain}-clustered (CR2; {patterns} removed)"
            if kind == "many":
                return (
                    f"Comparison of means within {grain}s ({grain}-clustered CR2 Wald F test; {patterns} removed; "
                    "Holm-adjusted pairs)"
                )
            return f"Comparison of rates within {grain}s ({grain}-clustered CR2 linear probability model; {patterns} removed)"
        if kind == "two":
            return (
                "Entity-clustered mean difference within periods (CR2, period effects removed)"
                if absorbed else "Entity-clustered mean difference (CR2, Bell-McCaffrey df)"
            )
        if kind == "many":
            return (
                "Entity-clustered comparison of means within periods (CR2 Wald F test, period effects removed, Holm-adjusted pairs)"
                if absorbed else "Entity-clustered comparison of means (CR2 Wald F test, Holm-adjusted pairs)"
            )
        return (
            "Entity-clustered comparison of rates within periods (CR2 linear probability model, period effects removed)"
            if absorbed else "Entity-clustered comparison of rates (CR2 linear probability model)"
        )

    def _clustered_rate(
        self,
        frame: pd.DataFrame,
        outcome: Any,
        segment: Any,
        positive: Any,
        sized: List[Any],
        entities: pd.Series,
    ) -> Optional[Dict[str, Any]]:
        entities = entities.loc[frame.index]
        inside = frame[segment].isin(sized).to_numpy()
        labels = frame[segment].to_numpy(dtype=object)[inside]
        events = (frame[outcome] == positive).to_numpy(dtype=float)[inside]
        groups = entities.to_numpy()[inside]
        entity_count = int(pd.Series(groups).nunique())
        if entity_count < MIN_ENTITIES:
            return None
        codes = pd.Categorical(labels, categories=sized).codes.astype(int)
        count = len(sized)
        series = self.series_design is not None
        if series:
            periods = groups
            nuisance = full_rank(window_inputs(self.series_design, frame.index)[2][inside], periods)
        else:
            periods = self._period_codes(frame.index)
            periods = periods[inside] if periods is not None else None
            nuisance = np.zeros((len(groups), 0))
        absorbed = periods is not None
        extra_columns = nuisance.shape[1]
        try:
            model = ClusterRobustOLS(
                events, np.column_stack([group_design(codes, count, absorbed), nuisance]), groups, absorb=periods
            )
        except np.linalg.LinAlgError:
            return None
        omnibus = model.test(_padded(group_equality(count, absorbed), extra_columns))
        joint = omnibus
        joint_note = None
        if count > 2 and (omnibus is None or omnibus.df_denominator < MIN_JOINT_DF):
            pair_tests = [
                model.test(_padded(group_difference(count, left, right, absorbed), extra_columns))
                for left in range(count) for right in range(left + 1, count)
            ]
            if any(item is None for item in pair_tests):
                return None
            omnibus_p, joint_note = _omnibus_p_value(omnibus, [item.p_value for item in pair_tests])
            if omnibus is None:
                omnibus = _as_f_test(min(pair_tests, key=lambda item: item.p_value))
        if omnibus is None:
            return None
        if joint_note is None:
            omnibus_p = omnibus.p_value
        plain = rate_difference_test(
            [int(events[codes == index].sum()) for index in range(count)],
            [int((codes == index).sum()) for index in range(count)],
        )
        if plain is None:
            return None
        test = RateTestResult(
            statistic=omnibus.statistic if count > 2 else omnibus.statistic ** 2,
            p_value=omnibus_p,
            method=self._group_method("rate", absorbed) + ("; overall test: Bonferroni over pairs" if joint_note else ""),
            cramers_v=plain.cramers_v,
            min_expected_count=plain.min_expected_count,
        )
        rates = [
            float(np.clip(value, 0.0, 1.0))
            for value in adjusted_level_means(model, codes, count, float(events.mean()), absorbed)
        ]
        effective = []
        for index in range(count):
            mask = codes == index
            rate = float(events[mask].mean())
            entities_here = int(pd.Series(groups[mask]).nunique())
            variance = float(model.covariance[index, index]) if not absorbed else 0.0
            if 0.0 < rate < 1.0 and variance > 0:
                effective.append(float(np.clip(rate * (1.0 - rate) / variance, 1.0, mask.sum())))
            else:
                effective.append(float(entities_here))
        between = bool(pd.DataFrame({"entity": groups, "label": codes}).groupby("entity")["label"].nunique().max() == 1)

        def gap(top: int, bottom: int, level: float) -> Optional[tuple]:
            result = model.test(_padded(group_difference(count, top, bottom, absorbed), extra_columns))
            if result is None:
                return None
            lower, upper = result.interval(level)
            return max(-1.0, lower), min(1.0, upper)

        if series:
            extra = self._series_extra(entity_count, len(events))
            extra["clustered_degrees_of_freedom"] = round(omnibus.df_denominator, 3)
        else:
            extra = {
                "entity_column": self.entity_design["entity_column"],
                "entity_count": entity_count,
                "segment_fixed_within_entity": between,
                "clustered_degrees_of_freedom": round(omnibus.df_denominator, 3),
            }
            if absorbed:
                extra["period_grain"] = self.panel_design["grain"]
        if joint_note:
            if joint is not None:
                extra["joint_test_degrees_of_freedom"] = round(joint.df_denominator, 3)
            extra["overall_test"] = "bonferroni_pairs"
            extra["overall_test_note"] = joint_note
        return {"test": test, "rates": rates, "effective": effective, "extra": extra, "gap": gap}

    def _shared_assignment(self, column: Any) -> Optional[str]:
        """The coarser column that sets ``column`` for whole groups of entities at once.

        Home/away, for example, changes from match to match but is the same
        for every player of a team on a given date.  Players of one team then
        share it together with whatever else happened to that team on that
        date, so they are not independent evidence about it, and with only a
        few teams the comparison has too few independent units.  Such columns
        are not tested.
        """
        if self._periods is None or self._entities is None:
            return None
        if column in self._shared_cache:
            return self._shared_cache[column]
        found = None
        entity = self.entity_design["entity_column"]
        frame = pd.DataFrame({
            "value": self.df[column],
            "entity": self._entities,
            "period": self._periods,
        }).dropna(subset=["value"])
        varies_within_entity = bool(frame.groupby("entity")["value"].nunique().max() > 1)
        if varies_within_entity:
            for other in self.df.columns:
                if other in (column, self.entity_design["column"]):
                    continue
                if (self.column_profiles.get(other) or {}).get("role") not in {"category", "identifier"}:
                    continue
                groups = self.df[other]
                levels = int(groups.nunique(dropna=True))
                if levels < 2 or levels >= MIN_ENTITIES:
                    continue
                cells = frame.assign(group=groups.loc[frame.index]).dropna(subset=["group"])
                nested = bool(cells.groupby("entity")["group"].nunique().max() == 1)
                if not nested:
                    continue
                if bool(cells.groupby(["group", "period"])["value"].nunique().max() == 1):
                    found = str(other)
                    self._shared_notes[str(column)] = (
                        f"{column} was not tested: it is set for a whole {other} at a time (every {entity} of one "
                        f"{other} shares it in a period), and with {levels} {other} values there are too few "
                        "independent units to compare it."
                    )
                    break
        self._shared_cache[column] = found
        return found

    def _side_by_side(self, column: Any) -> bool:
        """Groups that appear together at the same dates are left to the segment-over-time comparison.

        That comparison takes differences between groups on the same date,
        which removes every shock of that date exactly; testing the same pair
        here as well would report the same question twice with two p-values.
        """
        if self.series_design is None:
            return False
        if column in self._side_cache:
            return self._side_cache[column]
        from .segment_time_engine import MAX_LEVELS as SEGMENT_TIME_LEVELS

        frame = pd.DataFrame({"value": self.df[column], "point": self.series_design["points"]}).dropna()
        result = False
        if not frame.empty and frame["value"].nunique() <= SEGMENT_TIME_LEVELS:
            shared = frame.groupby("point")["value"].transform("nunique") >= 2
            result = bool(shared.mean() >= 0.5)
        if result:
            self._shared_notes[str(column)] = (
                f"{column} was compared in the segment comparison over time instead: its groups appear side by "
                f"side on the same dates, and that method compares them date by date."
            )
        self._side_cache[column] = result
        return result

    def _period_codes(self, index: pd.Index) -> Optional[np.ndarray]:
        return None if self._periods is None else self._periods.loc[index].to_numpy()

    def _period_limitation(self, subject: str, pooled: Optional[float] = None) -> str:
        if self.series_design is not None:
            grain = _GRAIN_WORDS[self.series_design["grain"]]
            text = (
                f"{subject} compared within the same {grain}, after removing "
                f"{_pattern_words(self.series_design['patterns'])}: patterns that move with time cannot create "
                "the result."
            )
            if pooled is not None:
                text += f" Without these adjustments the correlation would read r={pooled:.2f}."
            return text
        grain = _GRAIN_WORDS[self.panel_design["grain"]]
        return (
            f"{subject} compared within the same {grain}: a rise or fall that every "
            f"{self.entity_design['entity_column']} shares in a {grain} is removed first, so "
            "seasons, trends and one-off days cannot create the difference."
        )

    def _time_column(self, temporal_columns: List[str]) -> Any:
        """The same time axis the trend engine uses: confirmed, then requested, then profiler order."""
        requested = set(self.analysis_context.get("time_columns") or [])
        columns = [
            column for column in self.df.columns
            if str(column) in temporal_columns and self.df[column].nunique(dropna=True) > 1
        ] or [column for column in self.df.columns if str(column) in temporal_columns]
        columns.sort(key=lambda column: (
            (self.column_profiles.get(column) or {}).get("is_time") is not True,
            str(column) not in requested,
        ))
        return columns[0]

    def _temporal_withheld_report(
        self,
        temporal_columns: List[str],
        entity_design: Optional[Mapping[str, Any]] = None,
        *,
        series_too_short: bool = False,
        shortfall: Optional[str] = None,
    ) -> Dict[str, Any]:
        notes = [
            "A temporal field does not itself prove autocorrelation; this is a conservative eligibility rule.",
            "Neither a low lag-1 autocorrelation nor shuffling rows establishes independence.",
            "Review the sampling unit, repeated entities, serial dependence and seasonality before choosing an inferential method.",
            "FDR correction cannot repair invalid individual p-values.",
        ]
        if entity_design is None:
            notes.append(
                "Data that follow several entities over time (players, stores, patients) are tested with "
                "entity-clustered methods; no column here repeats an entity."
            )
            notes.append(
                f"A single dated series is tested within contiguous time windows, which needs at least "
                f"{MIN_WINDOWS} windows (weeks, months, quarters or years) of four or more time points each; "
                + (
                    "here every time point is a year or longer, so a window never holds several points. "
                    f"Yearly data can be tested across at least {MIN_ENTITIES} independent units (countries, "
                    "stores, people) each observed over the years."
                    if shortfall == "coarse" else "this history is shorter or too irregular."
                )
            )
        else:
            notes.append(
                f"Rows repeat the same {entity_design['entity_column']}, but different "
                f"{entity_design['entity_column']} values are rarely observed in the same period, so shared "
                "swings over time cannot be separated from the relationships being tested."
            )
        return {
            "status": "inference_withheld",
            "inference_status": "withheld",
            "reason": "temporal_design_unverified",
            "series_too_short": bool(series_too_short),
            "series_shortfall": shortfall if series_too_short else None,
            "temporal_columns": temporal_columns,
            "alpha": self.alpha,
            "correction": None,
            "candidate_test_count": 0,
            "displayed_test_count": 0,
            "significant_test_count": None,
            "summary": (
                "Inferential validation withheld: the rows form one series over time with one point per year "
                "or coarser, so no time window holds several points to compare. Ordinary Pearson/Welch "
                "p-values and confidence intervals are not reported, because neighbouring rows are not "
                "independent. Descriptive calculations remain available; significance is not assessed."
            ) if series_too_short and shortfall == "coarse" else (
                "Inferential validation withheld: the rows form one series over time, and the history is too "
                f"short to compare rows within at least {MIN_WINDOWS} time windows. Ordinary Pearson/Welch "
                "p-values and confidence intervals are not reported, because neighbouring rows are not "
                "independent. Descriptive calculations remain available; significance is not assessed."
            ) if series_too_short else (
                "Inferential validation withheld: temporal fields are present, "
                "but independence of observations and the time-series design "
                "have not been established. Ordinary Pearson/Welch p-values "
                "and confidence intervals are not reported. Descriptive "
                "calculations remain available; significance is not assessed."
            ),
            "tests": [],
            "methodology_notes": notes,
        }

    def _design_notes(self, design: Optional[Mapping[str, Any]]) -> List[str]:
        if self.series_design is not None:
            series = self.series_design
            grain = _GRAIN_WORDS[series["grain"]]
            return [
                (
                    f"Rows run over time ({series['time_column']}, {series['resolution']} data) and no column repeats "
                    f"an entity, so the rows form one series. Neighbouring rows are not independent, and trends or "
                    "seasons move many columns together, so ordinary tests would report false discoveries."
                ),
                (
                    f"Each test compares rows within the same {grain} ({series['usable_windows']} {grain}s with a "
                    f"median of {series['median_points_per_window']:g} time points), after removing "
                    f"{_pattern_words(series['patterns'])}. Errors are clustered by {grain} (CR2 with "
                    "Bell-McCaffrey degrees of freedom), so the "
                    f"{grain}s, not the rows, are the evidence."
                ),
                (
                    f"The {grain} is the longest window that still gives at least 12 windows (at least {MIN_WINDOWS}); "
                    "longer windows make the windows closer to independent, more windows make tests more precise."
                ),
                (
                    "Two groups are compared with a clustered t-test, three or more with a clustered Wald F test and "
                    "Holm-adjusted pairs, Yes/No outcomes with a clustered linear probability model; correlations "
                    "are partial correlations after the same adjustments."
                ),
                "A column that only changes from one window to the next cannot be separated from time and is not tested.",
            ] + ([
                f"{series['rows_without_time']} rows without a usable {series['time_column']} were left out of the tests."
            ] if series["rows_without_time"] else [])
        if design is None:
            return [
                "The sampling design and independence of observations have not been verified automatically; these tests are conditional on their assumptions.",
                "No column repeats an entity (such as a player, patient or store), so rows are treated as independent observations.",
                "Three or more groups use Welch's ANOVA (bootstrap-t p-value up to 5,000 rows) with family-wise adjusted pairwise differences and simultaneous intervals, reported only when the overall test survives FDR; a two-level outcome across segments is a rate comparison (chi-square when every expected count is at least 5, otherwise Fisher's exact or a seeded Monte Carlo exact test).",
            ]
        entity = design["entity_column"]
        notes = [
            (
                f"Rows repeat the same {entity} ({design['entity_count']} distinct values, median "
                f"{design['median_rows_per_entity']:g} rows each; {_REASON_TEXT[design['reason']]}). "
                f"Every test clusters by {entity}: CR2 cluster-robust standard errors with Bell-McCaffrey "
                "degrees of freedom, so repeated rows of one entity are not counted as independent evidence."
            ),
            (
                "Two groups are compared with a clustered t-test, three or more with a clustered Wald F test "
                "(moment-matched degrees of freedom) and Holm-adjusted pairs, two-level outcomes with a clustered "
                "linear probability model; correlations test the slope between standardised measures and report "
                "the within- and between-entity correlations as well."
            ),
            (
                f"Clustered tests need at least {MIN_ENTITIES} distinct {entity} values in total and "
                f"{MIN_ENTITIES_PER_GROUP} in every compared group."
            ),
        ]
        if self.panel_design is not None:
            panel = self.panel_design
            notes.append(
                f"Rows run over time ({panel['time_column']}). Each test also removes one effect per "
                f"{_GRAIN_WORDS[panel['grain']]} ({panel['periods']} periods, median "
                f"{panel['median_entities_per_period']:g} {entity} values each), so shocks shared by every {entity} "
                "at the same time cannot create a relationship; clustering by entity allows any dependence "
                "between one entity's rows over time."
            )
        if design.get("nested_from"):
            notes.append(
                f"{design['nested_from']} values sit inside {entity} values, so clustering by the coarser {entity} covers both."
            )
        others = [column for column in design.get("other_repeating_columns") or [] if column != design.get("nested_from")]
        if others:
            notes.append(
                f"Other columns also repeat ({', '.join(others)}); dependence through them is not modelled as a second clustering level."
            )
        return notes

    def _rows_are_distinct_units(self, design: Mapping[str, Any]) -> bool:
        """Another column names each row once (``student_id`` unique per row): rows are units, not repeats."""
        rows = len(self.df)
        if rows < MIN_PAIRED_SAMPLE:
            return False
        for column in self.df.columns:
            if column == design["entity_column"]:
                continue
            profile = self.column_profiles.get(column) or {}
            series = self.df[column]
            if profile.get("role") != "identifier" or series.notna().sum() < 0.95 * rows:
                continue
            if series.nunique(dropna=True) == int(series.notna().sum()):
                return True
        return False

    def _within_strata(self, paired: pd.DataFrame) -> Optional[tuple]:
        """Pearson r after removing each stratum's mean from both columns, tested with the strata as fixed effects."""
        strata = self._strata.loc[paired.index]
        keep = strata.notna()
        frame, strata = paired[keep], strata[keep]
        levels = int(strata.nunique())
        dof = len(frame) - levels - 1
        if levels < 2 or dof < MIN_PAIRED_SAMPLE:
            return None
        left = frame["left"] - frame.groupby(strata)["left"].transform("mean")
        right = frame["right"] - frame.groupby(strata)["right"].transform("mean")
        if left.std() == 0 or right.std() == 0:
            return None
        r = float(np.clip(left.corr(right), -0.999999, 0.999999))
        t_value = r * np.sqrt(dof / (1 - r ** 2))
        p_value = float(2 * stats.t.sf(abs(t_value), dof))
        half = 1.959963984540054 / np.sqrt(max(dof - 1, 1))
        lower, upper = float(np.tanh(np.arctanh(r) - half)), float(np.tanh(np.arctanh(r) + half))
        return r, p_value, (lower, upper), levels

    def _few_entities_report(self, design: Mapping[str, Any]) -> Dict[str, Any]:
        entity = design["entity_column"]
        return {
            "status": "inference_withheld",
            "inference_status": "withheld",
            "reason": "too_few_entities",
            "design": _design_summary(design),
            "alpha": self.alpha,
            "correction": None,
            "candidate_test_count": 0,
            "displayed_test_count": 0,
            "significant_test_count": None,
            "summary": (
                f"Inferential validation withheld: rows repeat the same {entity}, but there are only "
                f"{design['entity_count']} distinct values. Rows of one {entity} are not independent, and with "
                f"fewer than {MIN_ENTITIES} {entity} values the variation between them cannot be estimated "
                "reliably. Descriptive calculations remain available; significance is not assessed."
            ),
            "tests": [],
            "methodology_notes": [
                f"Treating the {design['rows']} rows as independent would count repeated rows of one {entity} as separate evidence and report false discoveries.",
                f"Entity detection: {_REASON_TEXT[design['reason']]}.",
                f"Collect data on at least {MIN_ENTITIES} {entity} values, or compare within each {entity} with a pre-specified design.",
            ],
        }

    def _numeric_columns(self) -> List[Any]:
        columns = columns_for_role(
            self.df,
            "measure",
            profiles=self.column_profiles,
            require_variation=True,
        )
        eligible = [
            column
            for column in columns
            if pd.api.types.is_numeric_dtype(self.df[column])
            and not pd.api.types.is_bool_dtype(self.df[column])
            and not pd.api.types.is_complex_dtype(self.df[column])
            and self.df[column].replace([np.inf, -np.inf], np.nan).nunique(dropna=True) >= 2
        ]
        excluded = set(self.analysis_context.get("excluded_columns") or [])
        excluded |= self._entity_column_names()
        focus = set(self.analysis_context.get("focus_columns") or [])
        return sorted(
            [column for column in eligible if str(column) not in excluded],
            key=lambda column: str(column) not in focus,
        )

    def _categorical_columns(self) -> List[Any]:
        columns = columns_for_role(
            self.df,
            "category",
            profiles=self.column_profiles,
            require_variation=True,
        )
        excluded = set(self.analysis_context.get("excluded_columns") or [])
        excluded |= self._entity_column_names()
        requested = set(self.analysis_context.get("group_columns") or [])
        return sorted(
            [column for column in columns if str(column) not in excluded],
            key=lambda column: str(column) not in requested,
        )

    def _empty_report(self, message: str) -> Dict[str, Any]:
        return {
            "status": "insufficient_data",
            "alpha": self.alpha,
            "correction": "Benjamini-Hochberg false discovery rate (FDR)",
            "candidate_test_count": 0,
            "displayed_test_count": 0,
            "significant_test_count": 0,
            "summary": message,
            "tests": [],
            "methodology_notes": [
                f"Correlation requires at least {MIN_PAIRED_SAMPLE} paired observations.",
                f"Group comparison requires at least {MIN_GROUP_SAMPLE} observations per group.",
                f"Group comparison uses categorical columns with 2 to {MAX_GROUP_LEVELS} levels of at least {MIN_GROUP_SAMPLE} rows.",
            ],
        }


MIN_JOINT_DF = 4.0
NEAR_IDENTICAL_R = 0.995
LOCKSTEP_FLOOR = 0.99


def _near_identical(result: Any) -> Optional[Dict[str, Any]]:
    """Two columns that move in lockstep are one quantity recorded twice (or derived from each other).

    Real measurements of different things almost never correlate at 0.995
    or more; columns that do are a unit conversion, a copy, a share of the
    other or a total built from it.  Reporting that as a discovery would put
    bookkeeping first.
    """
    value = abs(float((result.effect_size or {}).get("value") or 0.0))
    if value < NEAR_IDENTICAL_R:
        return None
    # On a handful of rows two different measurements can reach r = 0.995 (the heights and weights of
    # 15 groups of women: 0.9955).  Lockstep is claimed only when the data show the correlation is
    # above LOCKSTEP_FLOOR with 95% confidence (Fisher z interval), which a copy or a part of a
    # total on dozens of rows easily passes.
    size = int(getattr(result, "sample_size", 0) or 0)
    if size <= 3 or math.tanh(math.atanh(min(value, 0.9999999)) - 1.959964 / math.sqrt(size - 3)) < LOCKSTEP_FLOOR:
        return None
    first, second = result.columns[:2]
    return {
        "kind": "near_identical",
        "columns": [str(first), str(second)],
        "equation": f"{first} ≈ a + b × {second} (r = {float(result.effect_size['value']):.4f})",
    }


def _dependency_text(dependency: Mapping[str, Any]) -> str:
    if dependency.get("kind") == "near_identical":
        return (
            f"The two columns move in lockstep: {dependency['equation']}. One is very likely a copy, unit "
            "conversion or arithmetic derivative of the other, so this is not an independent discovery."
        )
    return (
        f"Observed arithmetic relationship: {dependency['equation']}. "
        "The total/component correlation is not an independent discovery or evidence of an external driver."
    )


def _as_f_test(test: Any) -> Any:
    """A one-contrast test with its signed t statistic shown as F = t squared."""
    from dataclasses import replace

    return replace(test, statistic=float(test.statistic) ** 2)


def _omnibus_p_value(omnibus: Any, pair_p_values: List[float]) -> tuple:
    """The overall p-value: the joint Wald F test, or Bonferroni over pairs when F has too few df.

    A rare group observed in only a few windows or entities leaves the joint
    CR2 test with one or two denominator degrees of freedom, and it then
    misses even a large, clear difference between two common groups.  The
    smallest pairwise p-value times the number of pairs is a valid test of
    "all groups equal" at any degrees of freedom.  The switch depends only on
    the design (the degrees of freedom do not use the outcome), so choosing
    between the two keeps the error rate.
    """
    if omnibus is not None and (omnibus.df_denominator >= MIN_JOINT_DF or not pair_p_values):
        return float(omnibus.p_value), None
    if not pair_p_values:
        return 1.0, None
    p_value = float(min(1.0, min(pair_p_values) * len(pair_p_values)))
    df_text = (
        f"had only {omnibus.df_denominator:.1f} degrees of freedom" if omnibus is not None
        else "could not be estimated"
    )
    note = (
        f"The joint test of all groups {df_text} (a rare group sits in few clusters), so the overall p-value "
        f"is the smallest pairwise p-value times {len(pair_p_values)} (Bonferroni)."
    )
    return p_value, note


_REASON_TEXT = {
    "requested": "chosen in the analysis request",
    "identifier": "the column is an identifier",
    "named": "the column name describes an entity",
    "repeated_labels": "the column has many repeating labels",
    "panel_unit": "each value appears once per time point, next to the other values",
}


_GRAIN_WORDS = {
    "exact": "time stamp",
    "day": "day",
    "week": "week",
    "month": "month",
    "quarter": "quarter",
    "year": "year",
}


def _period_demean(values: np.ndarray, periods: np.ndarray) -> np.ndarray:
    sizes = np.bincount(periods).astype(float)
    sizes[sizes == 0] = 1.0
    return values - (np.bincount(periods, weights=values) / sizes)[periods]


def _design_summary(
    design: Optional[Mapping[str, Any]],
    panel: Optional[Mapping[str, Any]] = None,
    series: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    if series is not None:
        return {
            "unit": "time_window",
            "clustered": True,
            "time_column": series["time_column"],
            "resolution": series["resolution"],
            "window_grain": series["grain"],
            "windows": int(series["windows"]),
            "usable_windows": int(series["usable_windows"]),
            "median_points_per_window": float(series["median_points_per_window"]),
            "removed_patterns": list(series["patterns"]),
            "rows_without_time": int(series["rows_without_time"]),
            "method": (
                "Window fixed effects with trend, season and weekday terms; CR2 errors clustered by window, "
                "Bell-McCaffrey degrees of freedom"
            ),
            "min_windows": MIN_WINDOWS,
        }
    if design is None:
        return {"unit": "row", "clustered": False}
    summary = {
        "unit": "entity_time" if panel else "entity",
        "clustered": True,
        "entity_column": design["entity_column"],
        "entity_count": int(design["entity_count"]),
        "rows": int(design["rows"]),
        "reason": design["reason"],
        "nested_from": design.get("nested_from"),
        "median_rows_per_entity": float(design["median_rows_per_entity"]),
        "max_rows_per_entity": int(design["max_rows_per_entity"]),
        "rows_without_entity": int(design["rows_without_entity"]),
        "other_repeating_columns": list(design.get("other_repeating_columns") or []),
        "method": "CR2 cluster-robust standard errors, Bell-McCaffrey degrees of freedom",
        "min_entities": MIN_ENTITIES,
        "min_entities_per_group": MIN_ENTITIES_PER_GROUP,
    }
    if panel:
        summary.update({
            "time_column": panel["time_column"],
            "period_grain": panel["grain"],
            "periods": int(panel["periods"]),
            "median_entities_per_period": float(panel["median_entities_per_period"]),
            "rows_without_time": int(panel["rows_without_time"]),
            "method": summary["method"] + "; one fixed effect per period",
        })
    return summary


_PATTERN_WORDS = {
    "trend": ("the trend", "trend"),
    "yearly season": ("the yearly season", "season"),
    "day of week": ("the day-of-week rhythm", "weekday"),
}


def _pattern_words(patterns: List[str], short: bool = False) -> str:
    words = [_PATTERN_WORDS[item][1 if short else 0] for item in patterns if item in _PATTERN_WORDS]
    if not words:
        return "window means"
    if len(words) == 1:
        return words[0]
    return ", ".join(words[:-1]) + (" and " if not short else ", ") + words[-1]


def _padded(contrast: np.ndarray, extra_columns: int) -> np.ndarray:
    """Extend a contrast with zeros for trailing nuisance columns."""
    if extra_columns == 0:
        return contrast
    return np.column_stack([contrast, np.zeros((contrast.shape[0], extra_columns))])


def _safe_correlation(left: pd.Series, right: pd.Series) -> Optional[float]:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if len(left) < 3 or np.std(left) <= 1e-12 or np.std(right) <= 1e-12:
        return None
    return round(float(np.corrcoef(left, right)[0, 1]), 6)


def _finite_numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def _diversified(ranked: List[StatisticalTestResult], limit: int) -> List[StatisticalTestResult]:
    """Keep the ranking, but take one result per family in turn.

    Otherwise a file with many strongly correlated measures fills every slot
    with correlations and hides the segment comparisons a reader asks about.
    Significant results still come before inconclusive ones.
    """
    selected: List[StatisticalTestResult] = []
    for tier in (
        [item for item in ranked if item.significant],
        [item for item in ranked if not item.significant],
    ):
        queues: Dict[str, List[StatisticalTestResult]] = {}
        for item in tier:
            queues.setdefault(item.family, []).append(item)
        while queues and len(selected) < limit:
            for family in list(queues):
                if len(selected) >= limit:
                    break
                selected.append(queues[family].pop(0))
                if not queues[family]:
                    del queues[family]
    return selected


def _positive_level(counts: pd.Series) -> Any:
    """The level counted as the event: an explicit yes/true/1, else the rarer one."""
    levels = list(counts.index)
    explicit = [level for level in levels if str(level).strip().lower() in _POSITIVE_LABELS]
    if len(explicit) == 1:
        return explicit[0]
    return sorted(levels, key=lambda level: (int(counts[level]), str(level)))[0]


def _outcome_preference(column: Any, counts: pd.Series, focus: set) -> tuple:
    """Lower sorts first: the focus column, then an explicit yes/no, then the rarer event."""
    explicit = any(str(level).strip().lower() in _POSITIVE_LABELS for level in counts.index)
    return (str(column) not in focus, not explicit, int(counts.min()) / int(counts.sum()), str(column))


def _variance_explained_magnitude(value: float) -> str:
    magnitude = float(value)
    if magnitude >= 0.14:
        return "large"
    if magnitude >= 0.06:
        return "medium"
    if magnitude >= 0.01:
        return "small"
    return "negligible"


def _correlation_magnitude(value: float) -> str:
    magnitude = abs(float(value))
    if magnitude >= 0.50:
        return "large"
    if magnitude >= 0.30:
        return "medium"
    if magnitude >= 0.10:
        return "small"
    return "negligible"


def _standardized_effect_magnitude(value: float) -> str:
    magnitude = abs(float(value))
    if magnitude >= 0.80:
        return "large"
    if magnitude >= 0.50:
        return "medium"
    if magnitude >= 0.20:
        return "small"
    return "negligible"


def _format_probability(value: float) -> str:
    value = float(value)
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def _sample_support(sample_size: int) -> str:
    if sample_size >= 100:
        return "high"
    if sample_size >= 30:
        return "medium"
    return "low"
