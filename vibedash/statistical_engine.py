"""Auditable statistical validation for automatically generated hypotheses."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from src.column_semantics import columns_for_role, profile_dataframe_columns
from src.analysis_context import is_relevant
from src.structural_dependencies import additive_pair_dependency, detect_additive_dependencies
from src.semantic_contract import ALLOWED_UNITS, infer_column_unit
from src.cluster_inference import (
    ClusterRobustOLS,
    cell_means_design,
    difference_contrast,
    equal_means_contrast,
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
from src.repeated_entities import detect_entity_column, entity_labels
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

    def analyze(self, max_results: int = 6) -> Dict[str, Any]:
        """Return corrected test results, ordered by adjusted p-value."""
        if max_results < 1:
            return self._empty_report("No results requested.")

        temporal_columns = [
            str(column) for column in self.df.columns
            if self.column_profiles.get(column, {}).get("role") == "temporal"
        ]
        if temporal_columns and not self.df.empty:
            # A date is a risk indicator, not proof of serial dependence (or
            # independence). Do not run IID tests and hide the caveat later.
            return {
                "status": "inference_withheld",
                "inference_status": "withheld",
                "reason": "temporal_design_unverified",
                "temporal_columns": temporal_columns,
                "alpha": self.alpha,
                "correction": None,
                "candidate_test_count": 0,
                "displayed_test_count": 0,
                "significant_test_count": None,
                "summary": (
                    "Inferential validation withheld: temporal fields are present, "
                    "but independence of observations and the time-series design "
                    "have not been established. Ordinary Pearson/Welch p-values "
                    "and confidence intervals are not reported. Descriptive "
                    "calculations remain available; significance is not assessed."
                ),
                "tests": [],
                "methodology_notes": [
                    "A temporal field does not itself prove autocorrelation; this is a conservative eligibility rule.",
                    "Neither a low lag-1 autocorrelation nor shuffling rows establishes independence.",
                    "Review the sampling unit, repeated entities, serial dependence and seasonality before choosing an inferential method.",
                    "FDR correction cannot repair invalid individual p-values.",
                ],
            }

        design = detect_entity_column(
            self.df, self.column_profiles, self.analysis_context, min_entities=MIN_ENTITIES
        )
        if design is not None and design["entity_count"] < MIN_ENTITIES:
            return self._few_entities_report(design)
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
            if design is not None:
                report["design"] = _design_summary(design)
            return report

        adjusted = _benjamini_hochberg([item.raw_p_value for item in candidates])
        for result, adjusted_p_value in zip(candidates, adjusted):
            result.adjusted_p_value = adjusted_p_value
            result.significant = adjusted_p_value <= self.alpha
            dependency = (
                additive_pair_dependency(result.columns, self.structural_dependencies)
                if result.family == "correlation" else None
            )
            if dependency:
                result.structural_dependency = dict(dependency)
                result.limitations.insert(0, (
                    f"Observed arithmetic relationship: {dependency['equation']}. "
                    "The total/component correlation is not an independent discovery."
                ))
            if not result.significant and "pairwise" in result.estimates:
                result.estimates["pairwise"] = []
            result.interpretation = self._interpret(result)

        # Significant results lead, larger practical effects first. Ordering
        # by tiny adjusted p-values alone would rank a negligible difference in
        # a large file above a large one that is merely "very" significant.
        # Magnitude classes are comparable across families; raw effect values
        # are not (r, g, omega squared, V), so they only break remaining ties.
        candidates.sort(
            key=lambda item: (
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
        displayed = _diversified(candidates, max_results)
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
        return {
            "status": "ok",
            "alpha": self.alpha,
            "correction": "Benjamini-Hochberg false discovery rate (FDR)",
            "candidate_test_count": len(candidates),
            "displayed_test_count": len(displayed),
            "significant_test_count": significant_count,
            "summary": summary,
            "design": _design_summary(design),
            "tests": [item.to_dict() for item in displayed],
            "methodology_notes": self._design_notes(design) + [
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
                if self._entities is not None:
                    clustered = self._clustered_correlation(paired)
                    if clustered is None:
                        continue
                    p_value, (lower, upper), extra = clustered
                    method = "Pearson correlation, entity-clustered test (CR2)"
                    estimates.update(extra)
                    limitations = self._clustered_limitations(extra["entity_count"], int(len(paired))) + limitations
                    within, between = extra.get("within_entity_r"), extra.get("between_entity_r")
                    if within is not None and between is not None and within * between < 0 and min(abs(within), abs(between)) >= 0.1:
                        limitations.insert(0, (
                            f"Within one {self.entity_design['entity_column']} the association runs the other way "
                            f"(r={within:.2f}) than between {self.entity_design['entity_column']} values (r={between:.2f}); "
                            "the pooled correlation hides this."
                        ))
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

    def _group_candidates(self) -> List[StatisticalTestResult]:
        numeric_columns = self._numeric_columns()[:MAX_NUMERIC_COLUMNS]
        categorical_columns = self._categorical_columns()[:MAX_CATEGORICAL_COLUMNS]
        results = []
        for category in categorical_columns:
            counts = self.df[category].dropna().value_counts()
            levels = list(counts.index)
            if self._entities is not None:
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
                result = self._anova_result(numeric, category, groups, excluded_rows)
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
        return StatisticalTestResult(
            test_id=f"welch-anova-{numeric}-{category}",
            family="multi-group-comparison",
            title=f"Group differences: {numeric} across {category}",
            method=comparison.method,
            null_hypothesis=f"Mean {numeric} is equal in every {category} group.",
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
                "parameter": f"Mean difference ({names[top]} - {names[bottom]}), simultaneous",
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
                        "mean": round(summary.means[index], 6),
                        **({"entities": group_entities[index]} if group_entities else {}),
                    }
                    for index in order
                ],
                "highest_group": names[top],
                "lowest_group": names[bottom],
                "highest_mean": round(summary.means[top], 6),
                "lowest_mean": round(summary.means[bottom], 6),
                "mean_difference": round(summary.means[top] - summary.means[bottom], 6),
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
        segment_counts = frame[segment].value_counts()
        sized = [level for level in segment_counts.index if int(segment_counts[level]) >= MIN_GROUP_SAMPLE]
        entities = None
        if self._entities is not None and per_entity_count is None:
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
            clustered = self._clustered_rate(frame, outcome, segment, positive, sized, entities, top, bottom, level)
            if clustered is None:
                return None
            test, (lower, upper), effective, extra = clustered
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
        if entities is not None:
            limitations = self._clustered_limitations(extra["entity_count"], int(sum(totals))) + limitations[1:]
            if extra.get("segment_fixed_within_entity"):
                limitations.insert(1, (
                    f"Each {self.entity_design['entity_column']} belongs to one {segment}, so this compares "
                    f"{extra['entity_count']} {self.entity_design['entity_column']} values, not {sum(totals)} rows."
                ))
        if excluded_rows:
            limitations.append(
                f"{excluded_rows} {'entities' if per_entity_count is not None else 'rows'} in segments with fewer "
                f"than {MIN_GROUP_SAMPLE} observations were not compared."
            )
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
            null_hypothesis=f"Mean {numeric} is equal for {left_name} and {right_name}.",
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
                "parameter": f"Mean difference ({left_name} - {right_name})",
            },
            estimates={
                "group_column": str(category),
                "value_column": str(numeric),
                "group_a": left_name,
                "group_b": right_name,
                "group_a_size": int(len(left_values)),
                "group_b_size": int(len(right_values)),
                "group_a_mean": round(float(np.mean(left_values)), 6),
                "group_b_mean": round(float(np.mean(right_values)), 6),
                "mean_difference": round(summary.mean_difference, 6),
                **(
                    extra_estimates
                    if extra_estimates
                    else {"welch_degrees_of_freedom": round(summary.degrees_of_freedom, 3)}
                ),
            },
            limitations=limitations or [
                "Welch's t-test assumes independent observations and estimates a difference in means.",
                "Outliers, dependence, selection bias or confounding can invalidate the conclusion.",
            ],
        )

    def _interpret(self, result: StatisticalTestResult) -> str:
        if result.structural_dependency:
            return (
                f"Observed arithmetic relationship: {result.structural_dependency['equation']}. "
                "This total/component correlation is not an independent discovery or evidence "
                "of an external driver. Test statistics are retained for audit, not promoted "
                "as a separate explanatory finding."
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
        entity = self.entity_design["entity_column"]
        return [
            (
                f"Rows of the same {entity} may be correlated; uncertainty comes from the {entity_count} "
                f"distinct {entity} values, not from the {rows} rows (CR2 cluster-robust errors)."
            ),
            f"Different {entity} values are assumed to be independent of each other.",
        ]

    def _clustered_correlation(self, paired: pd.DataFrame) -> Optional[tuple]:
        entities = self._entities.loc[paired.index]
        entity_count = int(entities.nunique())
        if entity_count < MIN_ENTITIES:
            return None
        left = paired["left"].to_numpy(dtype=float)
        right = paired["right"].to_numpy(dtype=float)
        left_scaled = (left - left.mean()) / left.std()
        right_scaled = (right - right.mean()) / right.std()
        try:
            model = ClusterRobustOLS(
                right_scaled, np.column_stack([np.ones(len(left)), left_scaled]), entities.to_numpy()
            )
            test = model.test(np.array([[0.0, 1.0]]))
        except np.linalg.LinAlgError:
            return None
        if test is None:
            return None
        lower, upper = test.interval(0.95)
        frame = pd.DataFrame({"left": left, "right": right, "entity": entities.to_numpy()})
        centred = frame[["left", "right"]] - frame.groupby("entity")[["left", "right"]].transform("mean")
        means = frame.groupby("entity")[["left", "right"]].mean()
        extra = {
            "entity_column": self.entity_design["entity_column"],
            "entity_count": entity_count,
            "within_entity_r": _safe_correlation(centred["left"], centred["right"]),
            "between_entity_r": _safe_correlation(means["left"], means["right"]),
            "clustered_degrees_of_freedom": round(test.df_denominator, 3),
        }
        return test.p_value, (max(-1.0, lower), min(1.0, upper)), extra

    def _clustered_groups(self, numeric: Any, category: Any, levels: List[Any]) -> Optional[Dict[str, Any]]:
        values = _finite_numeric(self.df[numeric])
        labels = self.df.loc[values.index, category]
        entities = self._entities.loc[values.index]
        kept = []
        for level in levels:
            mask = (labels == level).to_numpy()
            if int(mask.sum()) >= MIN_GROUP_SAMPLE and int(entities[mask].nunique()) >= MIN_ENTITIES_PER_GROUP:
                kept.append(level)
        if len(kept) < 2 or len(kept) > MAX_GROUP_LEVELS:
            return None
        inside = labels.isin(kept).to_numpy()
        group_entities = entities[inside]
        entity_count = int(group_entities.nunique())
        if entity_count < MIN_ENTITIES:
            return None
        codes = pd.Categorical(labels[inside], categories=kept).codes.astype(int)
        counts = self.df[category].dropna().value_counts()
        between = bool(
            pd.DataFrame({"entity": group_entities.to_numpy(), "label": codes})
            .groupby("entity")["label"].nunique().max() == 1
        )
        return {
            "values": values.to_numpy(dtype=float)[inside],
            "codes": codes,
            "entities": group_entities.to_numpy(),
            "levels": kept,
            "entity_count": entity_count,
            "group_entities": [
                int(pd.Series(group_entities.to_numpy()[codes == index]).nunique())
                for index in range(len(kept))
            ],
            "excluded_rows": int(counts.sum() - counts[kept].sum()),
            "between_entities": between,
        }

    def _clustered_group_result(self, numeric: Any, category: Any, levels: List[Any]) -> Optional[StatisticalTestResult]:
        data = self._clustered_groups(numeric, category, levels)
        if data is None or (len(levels) == 2) != (len(data["levels"]) == 2):
            return None
        values, codes, kept = data["values"], data["codes"], data["levels"]
        count = len(kept)
        try:
            model = ClusterRobustOLS(values, cell_means_design(codes, count), data["entities"])
        except np.linalg.LinAlgError:
            return None
        entity = self.entity_design["entity_column"]
        limitations = self._clustered_limitations(data["entity_count"], int(len(values)))
        if data["between_entities"]:
            limitations.append(
                f"Each {entity} belongs to one {category}, so this compares {data['entity_count']} "
                f"{entity} values, not {len(values)} rows."
            )
        limitations += [
            "Means are sensitive to outliers; a few very large values can drive a group difference.",
            "Association with a segment does not establish that the segment causes the difference.",
        ]
        extra = {
            "entity_column": entity,
            "entity_count": data["entity_count"],
            "segment_fixed_within_entity": data["between_entities"],
        }
        arrays = [values[codes == index] for index in range(count)]
        if count == 2:
            test = model.test(difference_contrast(2, 0, 1))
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
                "group_a_entities": data["group_entities"][0],
                "group_b_entities": data["group_entities"][1],
                "clustered_degrees_of_freedom": round(test.df_denominator, 3),
            })
            return self._welch_result(
                numeric, category, kept[0], kept[1], arrays[0], arrays[1],
                summary=summary,
                method="Entity-clustered mean difference (CR2, Bell-McCaffrey df)",
                limitations=limitations,
                extra_estimates=extra,
            )
        omnibus = model.test(equal_means_contrast(count))
        plain = welch_anova(arrays)
        if omnibus is None or plain is None:
            return None
        index_pairs = [(left, right) for left in range(count) for right in range(left + 1, count)]
        level = 1.0 - (1.0 - 0.95) / len(index_pairs)
        tests = [model.test(difference_contrast(count, left, right)) for left, right in index_pairs]
        if any(test is None for test in tests):
            return None
        adjusted = holm([test.p_value for test in tests])
        pairs = [
            PairwiseDifference(
                left=left,
                right=right,
                difference=test.estimate[0],
                p_value=test.p_value,
                adjusted_p_value=adjusted_p,
                confidence_interval=test.interval(level),
            )
            for (left, right), test, adjusted_p in zip(index_pairs, tests, adjusted)
        ]
        anova = WelchAnovaResult(
            statistic=omnibus.statistic,
            p_value=omnibus.p_value,
            df_between=float(count - 1),
            df_within=omnibus.df_denominator,
            omega_squared=plain.omega_squared,
            sizes=tuple(len(array) for array in arrays),
            means=tuple(float(np.mean(array)) for array in arrays),
        )
        comparison = GroupMeansComparison(
            anova=anova,
            p_value=omnibus.p_value,
            method="Entity-clustered comparison of means (CR2 Wald F test, Holm-adjusted pairs)",
            pairs=pairs,
        )
        limitations.append(
            f"Pairwise differences are Holm-adjusted; the gap interval is Bonferroni-simultaneous across {len(pairs)} pairs."
        )
        return self._anova_result(
            numeric, category, list(zip(kept, arrays)), data["excluded_rows"],
            comparison=comparison,
            limitations=limitations,
            extra_estimates=extra,
            group_entities=data["group_entities"],
        )

    def _clustered_rate(
        self,
        frame: pd.DataFrame,
        outcome: Any,
        segment: Any,
        positive: Any,
        sized: List[Any],
        entities: pd.Series,
        top: int,
        bottom: int,
        level: float,
    ) -> Optional[tuple]:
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
        try:
            model = ClusterRobustOLS(events, cell_means_design(codes, count), groups)
        except np.linalg.LinAlgError:
            return None
        omnibus = model.test(difference_contrast(2, 0, 1) if count == 2 else equal_means_contrast(count))
        gap = model.test(difference_contrast(count, top, bottom))
        if omnibus is None or gap is None:
            return None
        plain = rate_difference_test(
            [int(events[codes == index].sum()) for index in range(count)],
            [int((codes == index).sum()) for index in range(count)],
        )
        if plain is None:
            return None
        test = RateTestResult(
            statistic=omnibus.statistic if count > 2 else omnibus.statistic ** 2,
            p_value=omnibus.p_value,
            method="Entity-clustered comparison of rates (CR2 linear probability model)",
            cramers_v=plain.cramers_v,
            min_expected_count=plain.min_expected_count,
        )
        effective = []
        for index in range(count):
            mask = codes == index
            rate = float(events[mask].mean())
            variance = float(model.covariance[index, index])
            entities_here = int(pd.Series(groups[mask]).nunique())
            if 0.0 < rate < 1.0 and variance > 0:
                effective.append(float(np.clip(rate * (1.0 - rate) / variance, 1.0, mask.sum())))
            else:
                effective.append(float(entities_here))
        between = bool(pd.DataFrame({"entity": groups, "label": codes}).groupby("entity")["label"].nunique().max() == 1)
        lower, upper = gap.interval(level)
        extra = {
            "entity_column": self.entity_design["entity_column"],
            "entity_count": entity_count,
            "segment_fixed_within_entity": between,
            "clustered_degrees_of_freedom": round(omnibus.df_denominator, 3),
        }
        return test, (max(-1.0, lower), min(1.0, upper)), effective, extra

    def _design_notes(self, design: Optional[Mapping[str, Any]]) -> List[str]:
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


_REASON_TEXT = {
    "requested": "chosen in the analysis request",
    "identifier": "the column is an identifier",
    "named": "the column name describes an entity",
    "repeated_labels": "the column has many repeating labels",
}


def _design_summary(design: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if design is None:
        return {"unit": "row", "clustered": False}
    return {
        "unit": "entity",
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
