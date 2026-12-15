"""Read an A/B test: did a variant beat the control, and can the test be trusted?

The engine runs when a table holds a randomized split (a column such as
``group`` = control / treatment, or ``variant`` = A / B / C) and either the
question is about the experiment or the split is unmistakable (a variant-like
column name *and* control/treatment-like labels).  It answers in the order a
careful analyst would:

1. Is the split what the test was set up to give?  A sample-ratio mismatch
   (SRM) means users were lost or moved unevenly, the groups are no longer
   comparable, and no effect is reported.
2. What is the user?  When rows are events (orders, sessions) of repeated
   users, every metric is first rolled up per user, because the user was
   randomized; testing events as if they were independent gives false wins.
   Users seen in more than one variant are excluded and counted.
3. For each metric (a rate such as conversion, or a mean such as revenue per
   user): the lift with a confidence interval, the p-value, and the smallest
   effect the test could have detected.  A value measured before the test
   (``revenue_before``) is used to remove noise (CUPED).
4. A recommendation from the primary metric, checked against the others
   (a win that costs a guardrail metric is a trade-off, not a win).

Aggregated tables (one row per variant, or per variant and day, with
visitors and conversions) are read as counts.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from src.ab_test import (
    SRM_ALPHA,
    Comparison,
    Look,
    compare_counts,
    compare_means,
    compare_means_cuped,
    heterogeneity,
    holm,
    segment_effect,
    sequential_test,
    srm_check,
)
from src.column_semantics import column_terms, columns_for_role, is_identifier_name, profile_dataframe_columns
from src.semantic_contract import ALLOWED_UNITS, infer_column_unit
from src.statistical_primitives import benjamini_hochberg


AB_TEST_CONTRACT = "ab-test-v1"
DEFAULT_ALPHA = 0.05
MAX_VARIANTS = 6
MAX_METRICS = 5
MIN_USERS_PER_VARIANT = 100
MIN_SUCCESSES = 5
MIN_SHARE = 0.01
FULL_WEEK_DAYS = 7

_INTENT = re.compile(
    r"(a\s*/\s*b|\bab[\s_-]?test|split[\s-]?test|experiment|variant|control\s+group|treatment|test\s+group|"
    r"which\s+(?:version|variant|page|design)|\bwinner\b|\bbeat\b|outperform|"
    r"а\s*/\s*б|сплит|аб[\s-]?тест|эксперимент|вариант|контрольн|тестов\w*\s+групп|какая\s+версия|победил)",
    re.IGNORECASE,
)
VARIANT_TERMS = frozenset({
    "variant", "variation", "group", "arm", "bucket", "treatment", "experiment", "version", "ab", "test",
    "condition", "split", "вариант", "группа", "версия", "эксперимент", "тест",
    # A 0/1 column named for the treatment says which rows got it ("treated", "exposed").
    "treated", "treat", "exposed", "intervention",
})
CONTROL_LABELS = ("control", "ctrl", "a", "old", "baseline", "default", "original", "current", "base",
                  "контроль", "контрольная", "старый", "старая", "a-control", "0")
TREATMENT_LABELS = ("treatment", "test", "variant", "b", "c", "d", "new", "experiment", "exposed",
                    "тест", "тестовая", "новый", "новая", "1")
EXPLICIT_LABELS = frozenset({"control", "ctrl", "контроль", "контрольная", "treatment", "test", "variant", "experiment",
                             "exposed", "тест", "тестовая", "baseline"})
#: Variants must run side by side: if one ran mostly outside the control's
#: dates, the comparison is before/after, not a randomized test.
MIN_TIME_OVERLAP = 0.5
UNIT_TERMS = frozenset({
    "user", "customer", "visitor", "client", "account", "device", "member", "player", "cookie", "session",
    "id", "userid", "uid", "пользователь", "клиент", "посетитель", "игрок",
})
TOTAL_TERMS = frozenset({
    "users", "visitors", "visits", "sessions", "impressions", "views", "participants", "sample", "n", "size",
    "exposures", "recipients", "sent", "trials", "traffic", "посетители", "пользователи", "показы", "визиты",
    "сессии", "участники", "трафик",
})
SUCCESS_HINTS = re.compile(
    r"(conver|purchas|order|signup|sign_up|registr|click|buy|subscri|success|retain|retention|paid|lead|"
    r"конверс|покуп|заказ|регистр|клик|подпис|оплат)", re.IGNORECASE,
)
LOWER_IS_BETTER = re.compile(
    r"(churn|bounce|cancel|refund|cost|latency|error|complaint|unsubscri|abandon|crash|"
    r"отток|отказ|отпис|жалоб|ошибк|возврат|отмен)", re.IGNORECASE,
)
_BINARY_WORDS = {
    frozenset({"0", "1"}), frozenset({"false", "true"}), frozenset({"no", "yes"}), frozenset({"n", "y"}),
    frozenset({"нет", "да"}),
}
_POSITIVE = {"1", "true", "yes", "y", "да"}
_PRE_WORDS = frozenset({"pre", "before", "baseline", "prev", "previous", "prior", "past", "historical",
                        "history", "до", "прошлый", "предыдущий", "lag"})


_PLANNED = re.compile(
    r"(planned|pre-?registered|fixed[\s-]?(?:horizon|sample|duration)|did\s*n[o']?t\s+(?:look|peek)|without\s+peeking|"
    r"no\s+peeking|заранее|запланирован|не\s+подглядывал|фиксированн)",
    re.IGNORECASE,
)
MIN_LOOKS = 3
MAX_DAILY_LOOKS = 120
NOVELTY_MIN_DAYS = 6

#: Segments ("for whom did it work?").  Only attributes fixed before the test
#: may split users: a column the variant can change (pages seen, plan chosen)
#: would compare different kinds of users in each arm.
SEGMENT_TERMS = frozenset({
    "device", "platform", "os", "browser", "mobile", "desktop", "tablet", "ios", "android", "app", "web",
    "country", "region", "city", "state", "market", "locale", "language", "lang", "geo",
    "source", "channel", "medium", "acquisition", "referrer", "utm",
    "segment", "cohort", "tier", "membership", "loyalty",
    "new", "returning", "existing", "guest", "logged", "gender", "sex", "age",
    "устройство", "платформа", "страна", "регион", "город", "канал", "источник", "сегмент", "когорта", "пол", "возраст",
})
#: Yes/no columns are metrics unless the name says they describe the user.
SEGMENT_FLAG_TERMS = frozenset({
    "mobile", "desktop", "tablet", "ios", "android", "app", "web", "new", "returning", "existing", "guest", "logged",
    "male", "female", "gender", "sex", "weekend", "organic",
})
SEGMENT_INTENT = re.compile(
    r"(segment|for\s+whom|which\s+users|by\s+(?:device|country|platform|channel|region)|heterogene|subgroup|"
    r"сегмент|для\s+кого|у\s+кого|по\s+(?:устройств|стран|платформ|канал|регион))",
    re.IGNORECASE,
)
MAX_SEGMENT_COLUMNS = 8
MAX_SEGMENT_LEVELS = 10
MAX_RAW_SEGMENT_LEVELS = 30
MIN_SEGMENT_USERS = 200  # per arm in each segment
SEGMENT_BALANCE_ALPHA = 0.001
SEGMENT_CONSTANT_SHARE = 0.95


def planned_stop(prompt: str) -> bool:
    """True when the question says the test ran to a size or date fixed in advance."""
    return bool(_PLANNED.search(str(prompt or "")))


def wants_ab_test(prompt: str) -> bool:
    return bool(_INTENT.search(str(prompt or "")))


def _label(value: Any) -> str:
    return " ".join(str(value).strip().lower().split())


def _binary_levels(series: pd.Series) -> Optional[Any]:
    """The 'success' level of a two-level yes/no column, or ``None``."""
    present = series.dropna()
    if pd.api.types.is_bool_dtype(series):
        return True if present.nunique() == 2 else None
    levels = list(present.unique())
    if len(levels) != 2:
        return None
    labels = {_label(level) for level in levels}
    if pd.api.types.is_numeric_dtype(series):
        labels = {str(int(level)) if float(level).is_integer() else str(level) for level in levels}
    if frozenset(labels) not in _BINARY_WORDS:
        return None
    for level in levels:
        text = _label(level)
        if pd.api.types.is_numeric_dtype(series):
            text = str(int(level)) if float(level).is_integer() else text
        if text in _POSITIVE:
            return level
    return None


def parse_expected_split(prompt: str, levels: int) -> Optional[List[float]]:
    """Planned shares written in the question ("90/10", "50:50", "33/33/34"), in the order given."""
    for match in re.finditer(r"(?<![\d.])(\d{1,2}(?:\.\d+)?)\s*%?\s*(?:/|:)\s*(\d{1,2}(?:\.\d+)?)(?:\s*%?\s*(?:/|:)\s*(\d{1,2}(?:\.\d+)?))?", str(prompt or "")):
        parts = [float(part) for part in match.groups() if part is not None]
        if len(parts) == levels and abs(sum(parts) - 100.0) <= 1.0 and all(part > 0 for part in parts):
            return [part / sum(parts) for part in parts]
    return None


class ABTestEngine:
    """Read a randomized experiment stored as rows of users, events or variant totals."""

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        prompt: str = "",
        alpha: float = DEFAULT_ALPHA,
        column_profiles: Optional[Mapping[Any, Mapping[str, Any]]] = None,
        analysis_context: Optional[Mapping[str, Any]] = None,
        units: Optional[Mapping[str, str]] = None,
    ):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        self.df = df
        self.prompt = str(prompt or "")
        self.alpha = float(alpha)
        self.column_profiles = dict(column_profiles) if column_profiles is not None else profile_dataframe_columns(df)
        self.analysis_context = dict(analysis_context or {})
        self.units = {str(key): str(value) for key, value in (units or {}).items()}
        self._rows_per_user = 1.0
        self._segment_inputs: Optional[Dict[str, Any]] = None
        self._segment_skipped: List[Dict[str, str]] = []

    # ---------------------------------------------------------------- helpers

    def _status(self, status: str, summary: str, **extra: Any) -> Dict[str, Any]:
        return {"contract": AB_TEST_CONTRACT, "status": status, "summary": summary, "alpha": self.alpha,
                "results": [], **extra}

    def _excluded(self) -> set:
        return set(self.analysis_context.get("excluded_columns") or [])

    def _usable(self) -> List[Any]:
        return [column for column in self.df.columns if str(column) not in self._excluded()]

    def _unit(self, column: Any) -> str:
        explicit = self.units.get(str(column))
        if explicit in ALLOWED_UNITS and explicit != "none":
            return explicit
        profile = self.column_profiles.get(column) or {}
        confirmed = profile.get("unit")
        if confirmed in ALLOWED_UNITS and confirmed != "none":
            return confirmed
        inferred = infer_column_unit(self.df, column, profile)
        return inferred if inferred != "none" else "number"

    def _named(self, column: Any) -> bool:
        """The column's name in the question, also with spaces for underscores ("subject line" for subject_line)."""
        name = _label(column)
        names = {name, re.sub(r"[_\-]+", " ", name)}
        return bool(name) and any(re.search(rf"(?<![\w]){re.escape(text)}(?![\w])", self.prompt, re.IGNORECASE)
                                  for text in names if text)

    # ---------------------------------------------------------------- design

    def find_variant(self) -> Optional[Dict[str, Any]]:
        """The column that holds the randomized split, with its control level."""
        asked = wants_ab_test(self.prompt)
        best = None
        rows = len(self.df)
        for column in self._usable():
            series = self.df[column]
            profile = self.column_profiles.get(column) or {}
            if profile.get("role") == "temporal" or pd.api.types.is_float_dtype(series) and not profile.get("is_integer_like"):
                continue
            counts = series.dropna().value_counts()
            # A summary table can hold one row per variant.
            minimum = 1 if rows <= 50 else max(2, MIN_SHARE * rows)
            if not 2 <= len(counts) <= MAX_VARIANTS or counts.min() < minimum:
                continue
            labels = [_label(level) for level in counts.index]
            named = bool(column_terms(column) & VARIANT_TERMS)
            control_like = sum(label in CONTROL_LABELS for label in labels)
            treatment_like = sum(label in TREATMENT_LABELS or re.fullmatch(r"(variant|group|version|test)[\s_-]?\w{1,2}", label) is not None for label in labels)
            pattern = control_like >= 1 and control_like + treatment_like >= len(labels) and not set(labels) <= {"0", "1"}
            # Bare A/B or old/new labels also name ordinary groups; without a
            # question about an experiment, a label must say control or treatment.
            explicit = any(label in EXPLICIT_LABELS for label in labels)
            binary = _binary_levels(series) is not None
            if binary and not named:
                continue  # a yes/no outcome is a metric, not a split
            mentioned = self._named(column)
            if not (pattern and named and explicit or (asked and (named or pattern or mentioned))):
                continue
            # A column named as the split outranks one whose labels only look like arms (hospital A/B).
            score = (int(mentioned), int(named), int(pattern), -len(counts))
            if best is None or score > best[0]:
                best = (score, column, counts)
        if best is None:
            return None
        _, column, counts = best
        levels = list(counts.index)
        control = next((level for level in levels if _label(level) in CONTROL_LABELS[:7]), None)
        if control is None:
            control = next((level for level in levels if _label(level) in CONTROL_LABELS), None)
        reason = "control-like label"
        if control is None:
            control = sorted(levels, key=lambda level: _label(level))[0]
            reason = "first label in order (no level is called control)"
        ordered = [control] + sorted((level for level in levels if level != control), key=lambda level: _label(level))
        return {"column": column, "levels": ordered, "control": control, "control_reason": reason}

    def _id_like(self, column: Any) -> bool:
        """Identifiers, including whole-number codes that are (almost) unique per row (``userid``)."""
        profile = self.column_profiles.get(column) or {}
        if profile.get("role") == "identifier" or is_identifier_name(column):
            return True
        series = self.df[column]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            return False
        present = series.dropna()
        whole = bool(present.size) and bool(((present - present.round()).abs() <= 1e-9).all())
        named = bool(column_terms(column) & UNIT_TERMS) or bool(re.search(r"id$", str(column).lower()))
        return whole and (present.nunique() >= 0.95 * present.size or (named and present.nunique() >= 0.05 * present.size))

    def _unit_column(self, variant: Any) -> Optional[Any]:
        candidates = []
        for column in self._usable():
            if column == variant:
                continue
            profile = self.column_profiles.get(column) or {}
            terms = column_terms(column)
            if self._id_like(column) or (terms & UNIT_TERMS and profile.get("role") != "measure"):
                if profile.get("role") == "temporal":
                    continue
                unique = int(self.df[column].nunique(dropna=True))
                if unique >= 0.05 * len(self.df) and unique >= 20:
                    candidates.append((unique, column))
        return max(candidates, key=lambda item: item[0])[1] if candidates else None

    def _time_column(self) -> Optional[Any]:
        columns = columns_for_role(self.df, "temporal", profiles=self.column_profiles, require_variation=True)
        columns = [column for column in columns if str(column) not in self._excluded()]
        return columns[0] if columns else None

    def _covariate_for(self, metric: Any, candidates: Sequence[Any]) -> Optional[Any]:
        stem = column_terms(metric) - _PRE_WORDS
        for column in candidates:
            terms = column_terms(column)
            if terms & _PRE_WORDS and (terms - _PRE_WORDS) == stem and stem:
                return column
        return None

    # ---------------------------------------------------------------- analysis

    def analyze(self) -> Dict[str, Any]:
        if self.df.empty:
            return self._status("not_requested", "No data.")
        design = self.find_variant()
        if design is None:
            if wants_ab_test(self.prompt):
                return self._status(
                    "insufficient_data",
                    "The question is about an experiment, but no column holds the variants (2 to 6 groups such as "
                    "control / treatment or A / B, each with at least 1% of rows).",
                )
            return self._status("not_requested", "No experiment split was found and none was asked about.")
        sequential = self._ran_at_different_times(design)
        if sequential is not None:
            return self._status(
                "insufficient_data",
                f"The variants ran at different times ({sequential}), so this is a before/after comparison, not a "
                "randomized test: anything else that changed between the periods is mixed into the difference.",
                design=self._public_design(design, None, False, 0),
            )
        totals = self._summary_table(design)
        if totals is not None:
            return self._finish(design, totals["comparisons"], totals["counts"], totals["notes"], kind="summary_table",
                                unit_column=None, extra={"rows_per_variant": totals["rows_per_variant"]})
        return self._user_level(design)

    def _ran_at_different_times(self, design: Mapping[str, Any]) -> Optional[str]:
        time_column = self._time_column()
        if time_column is None:
            return None
        stamps = pd.to_datetime(self.df[time_column], errors="coerce")
        variant = self.df[design["column"]]
        spans = {}
        for level in design["levels"]:
            chosen = stamps[variant == level].dropna()
            if chosen.empty:
                return None
            spans[level] = (chosen.min(), chosen.max())
        start, end = spans[design["control"]]
        for level in design["levels"][1:]:
            low, high = spans[level]
            overlap = (min(end, high) - max(start, low)).total_seconds()
            shorter = min((end - start).total_seconds(), (high - low).total_seconds())
            if shorter <= 0:
                continue
            if overlap / shorter < MIN_TIME_OVERLAP:
                return (f"{design['control']}: {start.date()} to {end.date()}; {level}: {low.date()} to {high.date()}")
        return None

    # .................................................. aggregated variant totals

    def _summary_table(self, design: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        variant = design["column"]
        frame = self.df[self.df[variant].notna()]
        numeric = [
            column for column in self._usable()
            if column != variant and pd.api.types.is_numeric_dtype(frame[column]) and not pd.api.types.is_bool_dtype(frame[column])
            and (self.column_profiles.get(column) or {}).get("is_integer_like") and (frame[column].dropna() >= 0).all()
        ]
        totals = [column for column in numeric if column_terms(column) & TOTAL_TERMS]
        if not totals or len(frame) > 1000:
            return None
        total = max(totals, key=lambda column: frame[column].sum())
        if frame[total].mean() < 30:
            return None
        successes = [
            column for column in numeric
            if column != total and column not in totals and (frame[column] <= frame[total]).all() and frame[column].sum() > 0
        ]
        successes.sort(key=lambda column: (SUCCESS_HINTS.search(str(column)) is None, -frame[column].sum()))
        if not successes:
            return None
        grouped = frame.groupby(variant)[[total] + successes].sum()
        rows = frame[variant].value_counts()
        counts = {level: int(grouped.loc[level, total]) for level in design["levels"]}
        comparisons = []
        control = design["control"]
        for metric in successes[:MAX_METRICS]:
            for level in design["levels"][1:]:
                result = compare_counts(
                    int(grouped.loc[control, metric]), counts[control], int(grouped.loc[level, metric]), counts[level],
                    alpha=self.alpha,
                )
                comparisons.append({
                    "metric": f"{metric} per {total}", "column": str(metric), "kind": "rate", "variant": level,
                    "result": result, "successes": (int(grouped.loc[control, metric]), int(grouped.loc[level, metric])),
                    "lower_is_better": bool(LOWER_IS_BETTER.search(str(metric))),
                    "looks": self._count_looks(frame, variant, total, metric, control, level),
                })
        notes = [f"Read as a summary table: {metric_list(successes[:MAX_METRICS])} out of {total}, summed per variant."]
        if int(rows.max()) > 1:
            notes.append(
                f"Several rows per variant (for example days) were added up; a {total[:-1] if str(total).endswith('s') else total} "
                "counted on several rows is counted more than once, which this test treats as separate people."
            )
        return {"comparisons": comparisons, "counts": counts, "notes": notes,
                "rows_per_variant": {str(level): int(rows.get(level, 0)) for level in design["levels"]}}

    # .................................................. one row per user or event

    def _user_level(self, design: Mapping[str, Any]) -> Dict[str, Any]:
        variant = design["column"]
        frame = self.df[self.df[variant].notna()]
        unit = self._unit_column(variant)
        time_column = self._time_column()
        skip = {variant, unit, time_column}
        binary, numeric, covariates, segments = [], [], [], []
        for column in self._usable():
            if column in skip:
                continue
            profile = self.column_profiles.get(column) or {}
            if profile.get("role") == "temporal" or self._id_like(column):
                continue
            series = frame[column]
            role = self._segment_role(column, series)
            if role == "segment":
                segments.append(column)
            elif _binary_levels(series) is not None:
                binary.append(column)
            elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series) and series.nunique() > 2:
                if column_terms(column) & _PRE_WORDS:
                    covariates.append(column)
                    segments.append(column)  # measured before the test, so a fair way to split users
                else:
                    numeric.append(column)
        notes: List[str] = []
        users = frame
        mixed = 0
        event_level = unit is not None and frame[unit].duplicated().any()
        if event_level:
            per_user = frame.groupby(unit, sort=False)
            arms = per_user[variant].nunique()
            mixed = int((arms > 1).sum())
            kept = arms.index[arms == 1]
            frame = frame[frame[unit].isin(kept)]
            per_user = frame.groupby(unit, sort=False)
            pieces = {variant: per_user[variant].first(), "__rows": per_user.size()}
            if time_column is not None:
                pieces["__first"] = pd.to_datetime(frame[time_column], errors="coerce").groupby(frame[unit], sort=False).min()
            flags = pd.DataFrame({
                column: np.where(frame[column].isna(), np.nan, (frame[column] == _binary_levels(self.df[column])).astype(float))
                for column in binary
            }, index=frame.index)
            flags[unit] = frame[unit]
            rolled = flags.groupby(unit, sort=False).max() if binary else None
            for column in binary:
                pieces[column] = rolled[column]
            for column in numeric:
                summed = self._unit(column) in {"count", "currency"}
                pieces[column] = per_user[column].sum(min_count=1) if summed else per_user[column].mean()
            for column in covariates:
                pieces[column] = per_user[column].mean()
            for column in segments:
                if column in covariates:
                    continue
                # A segment must describe the user, so it may not change between a user's rows.
                if (per_user[column].nunique(dropna=True) <= 1).mean() < SEGMENT_CONSTANT_SHARE:
                    self._segment_skipped.append({"column": str(column), "reason": "changes between rows of the same user"})
                    continue
                pieces[column] = per_user[column].first()
            users = pd.DataFrame(pieces).reset_index(drop=True)
            self._rows_per_user = float(users["__rows"].mean())
            notes.append(
                f"Rows repeat {unit}: each metric was first rolled up per {unit} (yes/no metrics: at least once; amounts "
                "and counts: summed; other numbers: averaged), because users, not rows, were randomized."
            )
            if mixed:
                notes.append(f"{mixed} {unit} value(s) appear in more than one variant and were left out.")
        else:
            users = frame.copy()
            if time_column is not None:
                users["__first"] = pd.to_datetime(users[time_column], errors="coerce")
            for column in binary:
                positive = _binary_levels(self.df[column])
                users[column] = np.where(users[column].isna(), np.nan, (users[column] == positive).astype(float))
        notes.extend(self._assignment_notes(frame, variant))
        counts = {level: int((users[variant] == level).sum()) for level in design["levels"]}
        metrics = self._metric_order(binary, numeric, event_level)
        if not metrics:
            return self._status("insufficient_data", "The experiment has no metric to compare (a yes/no outcome or a number per user).",
                                design=self._public_design(design, unit, event_level, mixed))
        comparisons = []
        control = design["control"]
        base = users[users[variant] == control]
        for metric in metrics:
            kind = "rate" if metric in binary else "mean"
            covariate = self._covariate_for(metric, covariates) if kind == "mean" else None
            for level in design["levels"][1:]:
                other = users[users[variant] == level]
                result = None
                if covariate is not None:
                    result = compare_means_cuped(base[metric], other[metric], base[covariate], other[covariate], alpha=self.alpha)
                if result is None:
                    result = compare_means(base[metric], other[metric], alpha=self.alpha)
                entry = {
                    "metric": str(metric) if metric != "__rows" else f"rows per {unit}",
                    "column": str(metric), "kind": kind if metric != "__rows" else "mean", "variant": level, "result": result,
                    "lower_is_better": bool(LOWER_IS_BETTER.search(str(metric))),
                    "covariate": str(covariate) if covariate is not None and result is not None and result.adjustment else None,
                }
                if kind == "rate":
                    entry["successes"] = (int(np.nansum(base[metric])), int(np.nansum(other[metric])))
                if result is not None and "__first" in users:
                    entry["looks"] = self._user_looks(base, other, metric, covariate if result.adjustment else None, result)
                    if metric == metrics[0]:
                        entry["novelty"] = self._novelty(base, other, metric)
                comparisons.append(entry)
        if metrics and segments:
            self._segment_inputs = {"users": users, "columns": [column for column in segments if column in users],
                                    "metric": metrics[0], "variant": variant, "control": control,
                                    "levels": list(design["levels"][1:]), "rate": metrics[0] in binary}
        if time_column is not None:
            stamps = pd.to_datetime(self.df[time_column], errors="coerce").dropna()
            if not stamps.empty:
                days = (stamps.max() - stamps.min()).total_seconds() / 86_400.0
                if days < FULL_WEEK_DAYS - 1:
                    notes.append(
                        f"The test ran about {max(1, round(days))} day(s), less than a full week: weekday and weekend "
                        "users can react differently, so a result may not hold for a whole week."
                    )
        return self._finish(design, comparisons, counts, notes, kind="event_level" if event_level else "user_level",
                            unit_column=unit, extra={"mixed_users": mixed, "time_column": None if time_column is None else str(time_column)})

    # .................................................. checks over time

    @staticmethod
    def _period(stamps: pd.Series) -> Optional[pd.Series]:
        """Day of each user's first appearance (week when the test ran for months)."""
        days = stamps.dt.floor("D")
        distinct = days.dropna().nunique()
        if distinct < MIN_LOOKS:
            return None
        return days.dt.to_period("W").dt.start_time if distinct > MAX_DAILY_LOOKS else days

    def _user_looks(self, base: pd.DataFrame, other: pd.DataFrame, metric: Any, covariate: Any, result: Comparison) -> List[Look]:
        """Cumulative summaries at the end of each day, as an analyst checking daily would have seen them.

        Each user enters on the day first seen, with the metric as finally
        observed; with CUPED the same adjustment as the final comparison is used.
        """
        def values(frame: pd.DataFrame) -> pd.Series:
            value = frame[metric].astype(float)
            if covariate is not None:
                theta = result.adjustment["theta"]
                pooled = pd.concat([base, other])
                keep = pooled[metric].notna() & pooled[covariate].notna()
                value = value - theta * (frame[covariate].astype(float) - pooled.loc[keep, covariate].astype(float).mean())
            return value

        stamps = pd.concat([base["__first"], other["__first"]])
        periods = self._period(stamps)
        if periods is None:
            return []
        control = pd.DataFrame({"value": values(base).to_numpy(), "period": periods.iloc[: len(base)].to_numpy()}).dropna()
        variant = pd.DataFrame({"value": values(other).to_numpy(), "period": periods.iloc[len(base):].to_numpy()}).dropna()
        looks = []
        for moment in sorted(set(control["period"]) | set(variant["period"])):
            c = control.loc[control["period"] <= moment, "value"].to_numpy()
            v = variant.loc[variant["period"] <= moment, "value"].to_numpy()
            if c.size >= 2 and v.size >= 2:
                looks.append(Look(str(pd.Timestamp(moment).date()), c.size, float(c.mean()), float(c.var(ddof=1)),
                                  v.size, float(v.mean()), float(v.var(ddof=1))))
        return looks

    def _count_looks(self, frame: pd.DataFrame, variant: Any, total: Any, metric: Any, control: Any, level: Any) -> List[Look]:
        time_column = self._time_column()
        if time_column is None:
            return []
        stamps = pd.to_datetime(frame[time_column], errors="coerce")
        periods = self._period(stamps)
        if periods is None:
            return []
        daily = pd.DataFrame({"period": periods, "arm": frame[variant], "n": frame[total], "x": frame[metric]}).dropna()
        looks = []
        for moment in sorted(daily["period"].unique()):
            upto = daily[daily["period"] <= moment]
            parts = []
            for arm in (control, level):
                chosen = upto[upto["arm"] == arm]
                n, x = float(chosen["n"].sum()), float(chosen["x"].sum())
                if n < 2:
                    break
                rate = x / n
                parts.append((int(n), rate, rate * (1 - rate) * n / (n - 1)))
            if len(parts) == 2:
                looks.append(Look(str(pd.Timestamp(moment).date()), *parts[0], *parts[1]))
        return looks

    def _novelty(self, base: pd.DataFrame, other: pd.DataFrame, metric: Any) -> Optional[Dict[str, Any]]:
        """Does the lift differ between users who joined early and late in the test?

        A larger lift among early users is the usual sign of a novelty effect
        (users try what is new, then return to habit).  Late users also had less
        time to act, so the relative lifts are compared, and this is a warning,
        not a verdict.
        """
        days = pd.concat([base["__first"], other["__first"]]).dt.floor("D")
        if days.nunique() < NOVELTY_MIN_DAYS:
            return None
        cut = days.quantile(0.5)
        parts = []
        for early in (True, False):
            pick_c = (base["__first"].dt.floor("D") <= cut) if early else (base["__first"].dt.floor("D") > cut)
            pick_v = (other["__first"].dt.floor("D") <= cut) if early else (other["__first"].dt.floor("D") > cut)
            result = compare_means(base.loc[pick_c, metric], other.loc[pick_v, metric], alpha=self.alpha)
            if result is None or result.relative is None or result.mean_control <= 0:
                return None
            parts.append(result)
        early, late = parts
        # Delta-method standard errors of each relative lift, then a z-test of their gap.
        def relative_se(result: Comparison) -> float:
            return result.standard_error / result.mean_control
        gap = early.relative - late.relative
        se = float(np.hypot(relative_se(early), relative_se(late)))
        if se <= 0:
            return None
        p_value = float(2 * stats.norm.sf(abs(gap) / se))
        return {
            "split_day": str(pd.Timestamp(cut).date()),
            "early_relative": float(early.relative),
            "late_relative": float(late.relative),
            "p_value": p_value,
            "flagged": bool(p_value <= self.alpha and abs(early.relative) > abs(late.relative)),
        }

    # .................................................. segments

    def _segment_role(self, column: Any, series: pd.Series) -> Optional[str]:
        """``"segment"`` when a column describes the user rather than measures the outcome."""
        name = str(column)
        if SUCCESS_HINTS.search(name) or LOWER_IS_BETTER.search(name):
            return None
        terms = column_terms(column)
        if terms & _PRE_WORDS:
            return None  # pre-test numbers are handled as covariates (and split into quarters)
        if _binary_levels(series) is not None:
            return "segment" if terms & SEGMENT_FLAG_TERMS else None
        present = series.dropna()
        levels = int(present.nunique())
        if levels < 2:
            return None
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            # Numbers are metrics unless the name says they describe the user (age, tier).
            return "segment" if terms & {"age", "tier", "cohort", "segment", "возраст", "когорта", "сегмент"} else None
        if levels > MAX_RAW_SEGMENT_LEVELS:
            return None
        if terms & SEGMENT_TERMS or self._named(column) or SEGMENT_INTENT.search(self.prompt):
            return "segment"
        return None

    @staticmethod
    def _segment_labels(series: pd.Series) -> pd.Series:
        """Readable segment labels: quarters for many-valued numbers, the values themselves otherwise."""
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series) and series.nunique() > MAX_SEGMENT_LEVELS:
            ranks = series.rank(method="first")
            quarter = pd.qcut(ranks, 4, labels=False)
            edges = series.groupby(quarter).agg(["min", "max"])
            names = {index: f"Q{int(index) + 1} ({row['min']:.4g}–{row['max']:.4g})" for index, row in edges.iterrows()}
            return quarter.map(names).astype(object)
        return series.map(lambda value: None if pd.isna(value) else str(value)).astype(object)

    def _segment_levels(self, labels: pd.Series, arm: pd.Series, control: Any, other: Any,
                        outcome: pd.Series, rate: bool) -> Optional[pd.Series]:
        """Merge segments too small to read into "other"; ``None`` when fewer than two remain."""
        def large_enough(mask: pd.Series) -> bool:
            for level in (control, other):
                chosen = mask & (arm == level)
                if int(chosen.sum()) < MIN_SEGMENT_USERS:
                    return False
                if rate and float(np.nansum(outcome[chosen])) < MIN_SUCCESSES:
                    return False
            return True

        sizes = labels.value_counts()
        keep = [level for level in sizes.index if large_enough(labels == level)][: MAX_SEGMENT_LEVELS - 1]
        merged = labels.where(labels.isin(keep), "other")
        merged = merged.where(labels.notna(), None)
        if "other" in set(merged.dropna()) and not large_enough(merged == "other"):
            merged = merged.where(merged != "other", None)
        return merged if merged.dropna().nunique() >= 2 else None

    def _segments(self, results: List[Mapping[str, Any]], recommendation: Mapping[str, Any], broken: bool) -> Optional[Dict[str, Any]]:
        """For whom did it work?  One heterogeneity test per segmentation, corrected across segmentations."""
        inputs = self._segment_inputs
        if not inputs or broken:
            return None
        primary = {item["variant"]: item for item in results if item["primary"]}
        if not primary or all(item["verdict"] == "too_small" for item in primary.values()):
            return None
        users, variant, control, metric = inputs["users"], inputs["variant"], inputs["control"], inputs["metric"]
        arm, outcome = users[variant], pd.to_numeric(users[metric], errors="coerce")
        skipped = list(self._segment_skipped)
        tested: List[Dict[str, Any]] = []
        for column in inputs["columns"][:MAX_SEGMENT_COLUMNS]:
            labels = self._segment_labels(users[column])
            # Randomization balances every attribute fixed before the test; one that differs
            # between arms was probably changed by the variant and cannot split users fairly.
            present = labels.notna()
            table = pd.crosstab(labels[present], arm[present])
            if table.shape[0] >= 2 and table.shape[1] >= 2:
                balance = float(stats.chi2_contingency(table.values)[1])
                if balance < SEGMENT_BALANCE_ALPHA:
                    skipped.append({"column": str(column), "reason": "differs between variants, so the variant may have changed it"})
                    continue
            for level in inputs["levels"]:
                if str(level) not in primary:
                    continue
                merged = self._segment_levels(labels, arm, control, level, outcome, inputs["rate"])
                if merged is None:
                    skipped.append({"column": str(column), "reason": "fewer than two segments large enough to compare"})
                    continue
                names = [name for name in merged.value_counts().index]
                means_positive = all(
                    outcome[(merged == name) & (arm == side)].mean() > 0 for name in names for side in (control, level)
                )
                scale = "relative" if means_positive else "absolute"
                effects = {}
                for name in names:
                    effect = segment_effect(outcome[(merged == name) & (arm == control)], outcome[(merged == name) & (arm == level)], scale=scale)
                    if effect is not None:
                        effects[name] = effect
                if len(effects) < 2:
                    continue
                summary = heterogeneity([effect.estimate for effect in effects.values()], [effect.standard_error for effect in effects.values()])
                if summary is None:
                    continue
                tested.append({"column": str(column), "variant": str(level), "scale": scale, "effects": effects, "summary": summary})
        if not tested and not skipped:
            return None
        for item, value in zip(tested, holm([item["summary"]["p_value"] for item in tested]) if tested else []):
            item["adjusted_p_value"] = float(value)
        lower = bool(next(iter(primary.values())).get("lower_is_better"))
        public = [self._public_segments(item, lower) for item in tested]
        return {
            "metric": str(metric),
            "tested": public,
            "skipped": skipped,
            "differs": [item for item in public if item["differs"]],
        }

    @staticmethod
    def _segment_advice(recommendation: Dict[str, Any], segments: Optional[Mapping[str, Any]]) -> None:
        """Segments refine the decision; they never overturn it.

        A winner that is reliably worse for one segment gets a warning (ship,
        but check that segment).  With no overall winner, a segment where the
        variant reliably did better is a hypothesis for a new test aimed at it,
        not a reason to ship there: it was found by looking at many segments.
        """
        if not segments:
            return
        decision, chosen = recommendation.get("decision"), recommendation.get("variant")
        warnings, hypotheses = [], []
        for item in segments.get("differs") or []:
            for row in item["levels"]:
                entry = {"column": item["column"], "segment": row["segment"], "variant": item["variant"],
                         "effect": row["effect"], "scale": item["scale"]}
                shipped = decision in {"ship", "trade_off"}
                if row["verdict"] == "worse" and (not shipped or item["variant"] == chosen):
                    warnings.append(entry)
                elif not shipped and decision != "fix_the_split" and row["verdict"] == "better":
                    hypotheses.append(entry)
        if warnings:
            recommendation["segment_warnings"] = warnings
        if hypotheses:
            recommendation["segment_hypotheses"] = hypotheses

    def _segment_notes(self, segments: Optional[Mapping[str, Any]]) -> List[str]:
        if not segments:
            return []
        notes = []
        tested = segments.get("tested") or []
        if tested:
            columns = sorted({item["column"] for item in tested})
            notes.append(
                f"For whom did it work: the effect on {segments['metric']} was compared across {metric_list(columns)} "
                "with one test per split (does the effect differ between segments?), Holm-corrected across splits, "
                "instead of testing every segment on its own (with a dozen segments, an experiment with no effect shows "
                "a 'winning' segment about 40% of the time). Segment effects are also shown shrunk toward the common "
                "effect, because the largest of many noisy estimates is usually too large."
            )
            for item in tested:
                if not item["differs"]:
                    continue
                parts = ", ".join(
                    f"{row['segment']} {self._effect_text(row['effect'], item['scale'])}" for row in item["levels"][:4]
                )
                notes.append(f"The effect of {item['variant']} differs by {item['column']} "
                             f"(adjusted p={item['adjusted_p_value']:.2g}): {parts}.")
        for item in segments.get("skipped") or []:
            if "variant may have changed" in item["reason"] or "changes between rows" in item["reason"]:
                notes.append(f"{item['column']} was not used to split users: it {item['reason']}.")
        return notes

    @staticmethod
    def _effect_text(value: float, scale: str) -> str:
        return f"{value:+.1%}" if scale == "relative" else f"{value:+.4g}"

    def _public_segments(self, item: Mapping[str, Any], lower: bool) -> Dict[str, Any]:
        summary, scale = item["summary"], item["scale"]
        differs = bool(item["adjusted_p_value"] <= self.alpha)
        names = list(item["effects"])
        level_p = [float(2 * stats.norm.sf(abs(effect.estimate) / effect.standard_error)) for effect in item["effects"].values()]
        adjusted = holm(level_p)
        z = float(stats.norm.ppf(1 - self.alpha / 2))

        def shown(value: float) -> float:
            return float(np.expm1(value)) if scale == "relative" else float(value)

        levels = []
        for name, effect, p_value, p_adjusted, shrunk in zip(names, item["effects"].values(), level_p, adjusted, summary["shrunken"]):
            verdict = "no_reliable_effect"
            # A segment is called better or worse only when the effect differs between
            # segments at all; otherwise "worked here, not there" is noise.
            if differs and p_adjusted <= self.alpha:
                verdict = "better" if (effect.estimate > 0) != lower else "worse"
            levels.append({
                "segment": name,
                "n_control": effect.n_control,
                "n_variant": effect.n_variant,
                "control_value": effect.mean_control,
                "variant_value": effect.mean_variant,
                "effect": shown(effect.estimate),
                "interval": [shown(effect.estimate - z * effect.standard_error), shown(effect.estimate + z * effect.standard_error)],
                "shrunken_effect": shown(shrunk),
                "p_value": p_value,
                "adjusted_p_value": float(p_adjusted),
                "verdict": verdict,
            })
        levels.sort(key=lambda row: row["shrunken_effect"], reverse=not lower)
        return {
            "column": item["column"],
            "variant": item["variant"],
            "scale": scale,
            "p_value": summary["p_value"],
            "adjusted_p_value": item["adjusted_p_value"],
            "differs": differs,
            "common_effect": shown(summary["pooled"]),
            "levels": levels,
        }

    def _assignment_notes(self, frame: pd.DataFrame, variant: Any) -> List[str]:
        """A second column that should match the split (``landing_page`` for ``group``) but sometimes does not."""
        notes = []
        levels = frame[variant].nunique()
        for column in self._usable():
            if column == variant or self._id_like(column):
                continue
            other = frame[column]
            if other.nunique() != levels or _binary_levels(other) is not None:
                continue
            table = pd.crosstab(frame[variant], other)
            agree = int(table.max(axis=1).sum())
            disagree = int(table.values.sum()) - agree
            if disagree and agree >= 0.95 * table.values.sum() and table.idxmax(axis=1).nunique() == levels:
                notes.append(
                    f"{column} does not match {variant} in {disagree:,} row(s) ({disagree / table.values.sum():.1%}): those users "
                    "may not have seen their variant. They are kept in their assigned group (intention to treat), which "
                    "keeps the comparison randomized but can dilute the effect."
                )
        return notes

    def _metric_order(self, binary: List[Any], numeric: List[Any], event_level: bool) -> List[Any]:
        focus = [str(name) for name in self.analysis_context.get("focus_columns") or []]
        candidates = binary + numeric
        named = [column for column in candidates if str(column) in focus or self._named(column)]
        hinted = [column for column in binary if SUCCESS_HINTS.search(str(column))]
        currency = [column for column in numeric if self._unit(column) == "currency"]
        ordered: List[Any] = []
        for column in named + hinted + binary + currency + numeric:
            if column not in ordered:
                ordered.append(column)
        if event_level and self._rows_per_user >= 1.2:
            ordered.append("__rows")
        return ordered[:MAX_METRICS]

    # ---------------------------------------------------------------- verdicts

    def _finish(
        self,
        design: Mapping[str, Any],
        comparisons: List[Dict[str, Any]],
        counts: Mapping[Any, int],
        notes: List[str],
        *,
        kind: str,
        unit_column: Optional[Any],
        extra: Mapping[str, Any],
    ) -> Dict[str, Any]:
        levels = design["levels"]
        planned = parse_expected_split(self.prompt, len(levels))
        expected = {str(level): share for level, share in zip(levels, planned)} if planned else None
        srm = srm_check({str(level): int(counts.get(level, 0)) for level in levels}, expected)
        srm["planned"] = "from the question" if planned else "equal split assumed"
        if planned:
            notes.append("The planned split was read from the question in the order " + ", ".join(str(level) for level in levels) + ".")
        valid = [entry for entry in comparisons if entry["result"] is not None]
        if not valid:
            return self._status("insufficient_data", "Too few users per variant to compare.",
                                design=self._public_design(design, unit_column, kind == "event_level", extra.get("mixed_users", 0)),
                                srm=srm, counts={str(level): int(value) for level, value in counts.items()})
        primary = valid[0]["metric"]
        first = [entry for entry in valid if entry["metric"] == primary]
        rest = [entry for entry in valid if entry["metric"] != primary]
        for entry, value in zip(first, holm([entry["result"].p_value for entry in first])):
            entry["adjusted_p_value"] = value
        if rest:
            for entry, value in zip(rest, benjamini_hochberg([entry["result"].p_value for entry in rest])):
                entry["adjusted_p_value"] = float(value)
        monitoring = self._monitoring(valid, first, rest)
        results = [self._public(entry, entry["metric"] == primary, srm["flagged"], monitoring) for entry in valid]
        recommendation = self._recommend(results, srm, design)
        segments = self._segments(results, recommendation, srm["flagged"])
        self._segment_advice(recommendation, segments)
        report = self._status(
            "ok",
            self._summary(results, recommendation, srm, design),
            design={**self._public_design(design, unit_column, kind == "event_level", extra.get("mixed_users", 0)), "kind": kind},
            counts={str(level): int(value) for level, value in counts.items()},
            srm=srm,
            primary_metric=primary,
            recommendation=recommendation,
            results=results,
            monitoring=monitoring,
            segments=segments,
            notes=notes + self._monitoring_notes(monitoring, results) + self._segment_notes(segments) + self._method_notes(kind),
        )
        report["design"].update({key: value for key, value in extra.items() if key != "mixed_users"})
        return report

    def _monitoring(self, valid: List[Dict[str, Any]], first: List[Dict[str, Any]], rest: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Sequential (always-valid) tests over the daily checks, when the data is dated."""
        looks = max((len(entry.get("looks") or []) for entry in valid), default=0)
        if looks < MIN_LOOKS:
            return {"mode": "fixed", "reason": "no_dates", "looks": looks}
        for entry in valid:
            entry["sequential"] = sequential_test(entry.get("looks") or [], alpha=self.alpha)
        for group, correction in ((first, holm), (rest, benjamini_hochberg)):
            tested = [entry for entry in group if entry.get("sequential")]
            if tested:
                for entry, value in zip(tested, correction([entry["sequential"]["p_value"] for entry in tested])):
                    entry["sequential"]["adjusted_p_value"] = float(value)
        labels = [look.label for look in (valid[0].get("looks") or [])]
        days = None
        if len(labels) >= 2:
            days = (pd.Timestamp(labels[-1]) - pd.Timestamp(labels[0])).days + 1
        planned = planned_stop(self.prompt)
        return {
            "mode": "fixed" if planned else "sequential",
            "reason": "planned_in_question" if planned else "dated_checks",
            "looks": looks,
            "first_check": labels[0] if labels else None,
            "last_check": labels[-1] if labels else None,
            "days": days,
        }

    def _public(self, entry: Mapping[str, Any], primary: bool, broken: bool, monitoring: Mapping[str, Any]) -> Dict[str, Any]:
        result: Comparison = entry["result"]
        adjusted = float(entry.get("adjusted_p_value", result.p_value))
        sequential = entry.get("sequential")
        lower = entry.get("lower_is_better", False)
        too_small = min(result.n_control, result.n_variant) < MIN_USERS_PER_VARIANT or (
            entry["kind"] == "rate" and min(entry.get("successes", (MIN_SUCCESSES, MIN_SUCCESSES))) < MIN_SUCCESSES
        )
        if broken:
            verdict = "invalid_split"
        elif too_small:
            verdict = "too_small"
        elif adjusted <= self.alpha:
            verdict = "increase" if result.difference > 0 else "decrease"
            if (monitoring.get("mode") == "sequential" and sequential
                    and sequential.get("adjusted_p_value", sequential["p_value"]) > self.alpha):
                # Significant at the last check, but not by a test that stays
                # valid when results are checked every day.
                verdict = "not_yet_confirmed"
        else:
            verdict = "no_detectable_effect"
        good = None
        if verdict in {"increase", "decrease"}:
            good = (verdict == "increase") != lower
        direction_good = None if verdict != "not_yet_confirmed" else (result.difference > 0) != lower
        public_sequential = None
        if sequential:
            low, high = sequential["interval"]
            base = result.mean_control
            factor = sequential.get("sample_factor_needed")
            days = monitoring.get("days")
            public_sequential = {
                "p_value": sequential["p_value"],
                "adjusted_p_value": sequential.get("adjusted_p_value", sequential["p_value"]),
                "interval": [low, high],
                "relative_interval": [low / base, high / base] if base > 0 and np.isfinite(low) and np.isfinite(high) else None,
                "checks": sequential["looks"],
                "first_conclusive_check": sequential.get("first_conclusive_look"),
                "sample_factor_needed": factor,
                # At least a full week in total: weekday and weekend users differ.
                "extra_days_needed": int(max(np.ceil((factor - 1.0) * days), FULL_WEEK_DAYS - days)) if factor and days else None,
            }
        return {
            "metric": entry["metric"],
            "column": entry["column"],
            "kind": entry["kind"],
            "primary": primary,
            "variant": str(entry["variant"]),
            "n_control": result.n_control,
            "n_variant": result.n_variant,
            "control_value": result.mean_control,
            "variant_value": result.mean_variant,
            "difference": result.difference,
            "interval": list(result.interval),
            "relative": result.relative,
            "relative_interval": list(result.relative_interval) if result.relative_interval else None,
            "p_value": result.p_value,
            "adjusted_p_value": adjusted,
            "detectable_effect": result.detectable_effect,
            "detectable_relative": result.detectable_relative,
            "cuped": (
                {"covariate": entry.get("covariate"), "variance_reduction": result.adjustment.get("variance_reduction")}
                if result.adjustment else None
            ),
            "lower_is_better": bool(lower),
            "verdict": verdict,
            "good": good,
            "direction_good": direction_good,
            "significant": verdict in {"increase", "decrease"},
            "sequential": public_sequential,
            "novelty": entry.get("novelty"),
        }

    def _recommend(self, results: List[Mapping[str, Any]], srm: Mapping[str, Any], design: Mapping[str, Any]) -> Dict[str, Any]:
        if srm.get("flagged"):
            return {"decision": "fix_the_split", "variant": None}
        primary = [item for item in results if item["primary"]]
        if all(item["verdict"] == "too_small" for item in primary):
            return {"decision": "too_small", "variant": None}
        def harmed(variant: str) -> List[str]:
            return [item["metric"] for item in results if not item["primary"] and item["variant"] == variant and item["good"] is False]

        winners = [item for item in primary if item["good"] is True]
        if winners:
            best = max(winners, key=lambda item: abs(item["difference"]))
            hurt = harmed(best["variant"])
            return {"decision": "trade_off" if hurt else "ship", "variant": best["variant"], "harmed_metrics": hurt}
        hurt = sorted({metric for item in primary for metric in harmed(item["variant"])})
        pending = [item for item in primary if item["verdict"] == "not_yet_confirmed"]
        if pending:
            lead = max(pending, key=lambda item: abs(item["difference"]))
            return {
                "decision": "keep_running",
                "variant": lead["variant"],
                "direction_good": lead["direction_good"],
                "extra_days_needed": (lead.get("sequential") or {}).get("extra_days_needed"),
                "harmed_metrics": hurt,
            }
        if all(item["good"] is False or harmed(item["variant"]) for item in primary):
            return {"decision": "keep_control", "variant": None, "harmed_metrics": hurt}
        return {"decision": "no_winner", "variant": None, "harmed_metrics": hurt}

    def _summary(self, results, recommendation, srm, design) -> str:
        control = design["control"]
        if recommendation["decision"] == "fix_the_split":
            shares = ", ".join(f"{level} {share:.1%}" for level, share in srm["observed_share"].items())
            return (f"The split is broken (sample-ratio mismatch, p={srm['p_value']:.2g}; observed {shares}), so the "
                    "variants are not comparable and no winner is named.")
        primary = [item for item in results if item["primary"]]
        parts = []
        for item in primary:
            relative = f" ({item['relative']:+.1%})" if item.get("relative") is not None else ""
            if item["verdict"] in {"increase", "decrease", "not_yet_confirmed"}:
                parts.append(f"{item['variant']} vs {control}: {item['metric']} {item['control_value']:.4g} → "
                             f"{item['variant_value']:.4g}{relative}, adjusted p={item['adjusted_p_value']:.2g}")
            elif item["verdict"] == "too_small":
                parts.append(f"{item['variant']} vs {control}: too few users or conversions to compare {item['metric']}")
            else:
                detectable = item.get("detectable_relative")
                size = f"{detectable:.1%}" if detectable is not None else f"{item['detectable_effect']:.4g}"
                parts.append(f"{item['variant']} vs {control}: no reliable difference in {item['metric']}{relative}; "
                             f"the test could detect about ±{size}")
        lead = {
            "ship": f"{recommendation.get('variant')} wins on {primary[0]['metric']}.",
            "trade_off": f"{recommendation.get('variant')} wins on {primary[0]['metric']} but is worse on "
                         f"{', '.join(recommendation.get('harmed_metrics') or [])}.",
            "keep_control": (
                f"Keep the control ({control}): no variant is better on {primary[0]['metric']}"
                + (f", and the variant is worse on {', '.join(recommendation['harmed_metrics'])}." if recommendation.get("harmed_metrics") else ".")
            ),
            "no_winner": f"No variant reliably beats the control on {primary[0]['metric']}.",
            "too_small": "The test is too small to compare the variants.",
            "keep_running": (
                f"{recommendation.get('variant')} looks {'better' if recommendation.get('direction_good') else 'worse'} on "
                f"{primary[0]['metric']}, but not yet by a test that allows for checking results every day; keep the test running"
                + (f" (about {recommendation['extra_days_needed']} more days if the difference is as large as it looks now; "
                   "early differences usually shrink, so plan for longer)." if recommendation.get("extra_days_needed") else ".")
            ),
        }[recommendation["decision"]]
        tail = ""
        shipped = recommendation["decision"] in {"ship", "trade_off"}
        for warning in (recommendation.get("segment_warnings") or [])[:2]:
            tail += (f" {'But for' if shipped else 'For'} {warning['column']} = {warning['segment']}, {warning['variant']} is "
                     f"reliably worse ({self._effect_text(warning['effect'], warning['scale'])})"
                     + ("; check that segment before a full rollout." if shipped else
                        "; fixing the variant for that segment may be worth a new test."))
        for hint in (recommendation.get("segment_hypotheses") or [])[:2]:
            tail += (f" For {hint['column']} = {hint['segment']}, {hint['variant']} did better "
                     f"({self._effect_text(hint['effect'], hint['scale'])}); found among several segments, so treat it as "
                     "a hypothesis for a new test aimed at that segment, not a reason to ship there.")
        return lead + " " + "; ".join(parts) + "." + tail

    def _public_design(self, design, unit, event_level, mixed) -> Dict[str, Any]:
        return {
            "variant_column": str(design["column"]),
            "control": str(design["control"]),
            "control_reason": design["control_reason"],
            "variants": [str(level) for level in design["levels"]],
            "unit_column": None if unit is None else str(unit),
            "event_level": bool(event_level),
            "mixed_users": int(mixed),
        }

    def _monitoring_notes(self, monitoring: Mapping[str, Any], results: List[Mapping[str, Any]]) -> List[str]:
        notes = []
        if monitoring.get("mode") == "sequential":
            notes.append(
                f"The data has dates, so we rebuilt the {monitoring['looks']} daily checks an analyst could have made "
                f"({monitoring.get('first_check')} to {monitoring.get('last_check')}). Checking every day and stopping "
                "at the first significant result turns a 5% false-win rate into about 25-30%, so a winner must also pass "
                "a sequential test (mixture SPRT) whose p-value and interval stay valid however often results were checked."
            )
        elif monitoring.get("reason") == "planned_in_question":
            notes.append("The question says the stopping point was fixed in advance, so the fixed-sample test is used; it "
                         "is only valid if results were not used to decide when to stop.")
        else:
            notes.append("The data has no dates, so the result assumes the test ran to a size fixed in advance; if it was "
                         "stopped early because it looked good, the false-win rate is higher than stated.")
        for item in results:
            novelty = item.get("novelty")
            if novelty and novelty.get("flagged"):
                notes.append(
                    f"The lift of {item['variant']} on {item['metric']} is larger among users who joined early "
                    f"({novelty['early_relative']:+.1%}, until {novelty['split_day']}) than among later users "
                    f"({novelty['late_relative']:+.1%}, p={novelty['p_value']:.2g}): this can be a novelty effect that "
                    "fades, so check the effect again after a few more weeks."
                )
        return notes

    def _method_notes(self, kind: str) -> List[str]:
        notes = [
            f"The split is checked first (sample-ratio mismatch test, flagged below p={SRM_ALPHA}); a broken split "
            "means users were lost or moved unevenly and no effect is read from the groups.",
            "Each variant is compared with the control by a Welch test on per-user values (a rate for yes/no metrics), "
            "with a Fieller interval for the relative lift.",
            "The first metric decides (Holm correction across variants); other metrics are checks, corrected with "
            "Benjamini-Hochberg, and a significantly worse check turns a win into a trade-off.",
            "'Could detect about ±X' is the effect the test would find 80% of the time; smaller effects may exist.",
        ]
        if kind != "summary_table":
            notes.append("Where a value from before the test exists (same name with 'before', 'pre', 'baseline'), it is "
                         "used to remove noise (CUPED); it is skipped when it differs between variants.")
        return notes


def metric_list(columns: Sequence[Any]) -> str:
    names = [str(column) for column in columns]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
