"""Answer "did the change work?" for a promotion, price change or policy.

The engine runs only when the person asks (a change date in the question,
such as "did the promotion from 2025-03-01 in stores A and B work?") or when
the table holds a flag that switches on once and stays on (``New price``:
No ... No, Yes ... Yes).  It finds who changed and when, picks comparison
units that did not change, and estimates the effect with the methods in
``src/change_effect.py``.  Every estimate comes with what it rests on: the
number of comparison units, a parallel-trends check and the smallest effect
the data could have detected.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.analysis_context import column_aliases
from src.change_effect import (
    EXACT_LIMIT,
    HORIZON_CAP,
    LEAD_ALPHA,
    MIN_PRE_PERIODS,
    MIN_PRE_PERIODS_PANEL,
    MIN_WIDTH,
    PRETREND_LEADS,
    as_times,
    before_after,
    choose_grain,
    first_period_after,
    interrupted_series,
    period_table,
    permutation_test,
    pretrend_check,
)
from src.column_semantics import columns_for_role, profile_dataframe_columns
from src.repeated_entities import detect_entity_column
from src.semantic_contract import ALLOWED_UNITS, infer_column_unit
from src.statistical_primitives import benjamini_hochberg

from .temporal_engine import SUMMED_UNITS


CHANGE_EFFECT_CONTRACT = "change-effect-v1"
DEFAULT_ALPHA = 0.05
MAX_MEASURES = 3
MAX_UNIT_LEVELS = 2_000
PRETREND_ALPHA = 0.05
#: A pre-period gap this large relative to the effect makes the effect untrustworthy.
PRETREND_SHARE = 0.25
MIN_CONTROL_UNITS = 2
#: Reassignments x unit-period cells per test: about 20 seconds of refits.
CELL_BUDGET = 20_000_000
MIN_DRAWS = 199

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    "янв": 1, "фев": 2, "мар": 3, "апр": 4, "мая": 5, "май": 5, "июн": 6, "июл": 7,
    "авг": 8, "сен": 9, "окт": 10, "ноя": 11, "дек": 12,
}
_MONTH_WORD = r"([a-zа-яё]{3,10})"
_INTENT = re.compile(
    r"(launch|start|introduc|chang|promo|campaign|effect|impact|work|help|since|after|roll|price|discount|"
    r"test|experiment|redesign|new\b|reduc|increas|lift|boost|drop|rais|lower|improv|law|policy|"
    r"сработ|эффект|помог|запуст|ввел|ввели|акци|измен|после|начал|скидк|цен|кампани|внедр|тест|"
    r"эксперимент|нов|сниз|повыс|увелич|уменьш|рост|закон|политик)",
    re.IGNORECASE,
)
_FLAG_PAIRS = (
    {"0", "1"}, {"no", "yes"}, {"false", "true"}, {"n", "y"}, {"off", "on"}, {"нет", "да"},
    {"before", "after"}, {"до", "после"}, {"old", "new"}, {"control", "treatment"},
    {"untreated", "treated"}, {"0.0", "1.0"},
)
_AFTER_WORDS = {"1", "yes", "true", "y", "on", "да", "after", "после", "new", "treatment", "treated", "1.0"}


# --------------------------------------------------------------------------
# Reading the request
# --------------------------------------------------------------------------

def parse_change_dates(prompt: str) -> List[Dict[str, Any]]:
    """Dates written in the question, in order, with how each was read."""
    text = str(prompt or "")
    found: List[tuple[int, pd.Timestamp, str]] = []

    def add(position: int, year: int, month: int, day: int, note: str) -> None:
        try:
            found.append((position, pd.Timestamp(year=year, month=month, day=day), note))
        except (ValueError, OverflowError):
            pass

    for match in re.finditer(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)", text):
        add(match.start(), int(match[1]), int(match[2]), int(match[3]), "year-month-day")
    for match in re.finditer(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d)", text):
        add(match.start(), int(match[3]), int(match[2]), int(match[1]), "day.month.year")
    cyrillic = bool(re.search(r"[а-яё]", text, re.IGNORECASE))
    for match in re.finditer(r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)", text):
        first, second = int(match[1]), int(match[2])
        if first > 12 or (cyrillic and second <= 12):
            add(match.start(), int(match[3]), second, first, "day/month/year")
        else:
            add(match.start(), int(match[3]), first, second, "month/day/year")
    for match in re.finditer(rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH_WORD}\.?,?\s+(\d{{4}})", text, re.IGNORECASE):
        month = _MONTHS.get(match[2].lower()[:3])
        if month:
            add(match.start(), int(match[3]), month, int(match[1]), "day month year")
    for match in re.finditer(rf"{_MONTH_WORD}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})", text, re.IGNORECASE):
        month = _MONTHS.get(match[1].lower()[:3])
        if month:
            add(match.start(), int(match[3]), month, int(match[2]), "month day, year")
    for pattern, year_group, quarter_group in (
        (r"\bQ([1-4])\s*[-/ ']?\s*(\d{4})(?!\d)", 2, 1),
        (r"(?<!\d)(\d{4})\s*[-/ ]?\s*Q([1-4])\b", 1, 2),
        (r"\b([1-4])(?:st|nd|rd|th)?\s+quarter\s+(?:of\s+)?(\d{4})(?!\d)", 2, 1),
        (r"(?<!\d)([1-4])(?:-?(?:й|ий|ый|го))?\s*(?:кв\.?|квартал\w*)\s*(\d{4})(?!\d)", 2, 1),
    ):
        for match in re.finditer(pattern, text, re.IGNORECASE):
            add(match.start(), int(match[year_group]), 3 * int(match[quarter_group]) - 2, 1, "quarter (first day)")
    for match in re.finditer(r"(?<![\d-])(\d{4})-(\d{1,2})(?![\d-])", text):
        add(match.start(), int(match[1]), int(match[2]), 1, "year-month (first day)")
    for match in re.finditer(
        r"(?:since|after|from|starting|in|начиная\s+с|с|со|после|от|в)\s+(\d{4})(?:\s*(?:г\.?|года?|году))?(?![\d\-./])",
        text, re.IGNORECASE,
    ):
        year = int(match[1])
        if 1800 <= year <= 2100 and not any(abs(match.start(1) - position) < 12 for position, _, _ in found):
            add(match.start(1), year, 1, 1, "year (1 January)")
    taken = {position for position, _, _ in found}
    for match in re.finditer(rf"(?<!\d\s){_MONTH_WORD}\s+(\d{{4}})(?!\d)", text, re.IGNORECASE):
        month = _MONTHS.get(match[1].lower()[:3])
        if month and not any(abs(match.start() - position) < 12 for position in taken):
            add(match.start(), int(match[2]), month, 1, "month year (first day)")
    found.sort(key=lambda item: item[0])
    unique: List[Dict[str, Any]] = []
    for _, moment, note in found:
        if all(item["date"] != moment for item in unique):
            unique.append({"date": moment, "read_as": note})
    return unique


def wants_change_effect(prompt: str) -> bool:
    return bool(parse_change_dates(prompt)) and bool(_INTENT.search(str(prompt or "")))


def mentioned_values(prompt: str, dataframe: pd.DataFrame, column: Any) -> List[Any]:
    """Values of ``column`` named in the question.

    Text labels match as whole words; a bare number matches only after the
    column's name ("store 3"), so a year or an amount is not read as a unit.
    """
    text = str(prompt or "")
    values = dataframe[column].dropna().unique()
    if len(values) > MAX_UNIT_LEVELS:
        return []
    aliases = [alias for alias in column_aliases(str(column)) if alias]
    found = []
    for value in values:
        label = str(value).strip()
        if not label:
            continue
        escaped = re.escape(label)
        if re.search(r"[^\W\d_]", label) and len(label) >= 2:
            if re.search(rf"(?<![\w]){escaped}(?![\w])", text, re.IGNORECASE):
                found.append(value)
        elif any(re.search(rf"(?<![\w]){re.escape(alias)}s?\s*(?:#|№|no\.?)?\s*{escaped}(?![\w.])", text, re.IGNORECASE) for alias in aliases):
            found.append(value)
    return found


def _flag_levels(series: pd.Series) -> Optional[tuple[Any, Any]]:
    """(before level, after level) for a two-level column with on/off style labels."""
    present = series.dropna()
    levels = list(present.unique())
    if len(levels) != 2:
        return None
    labels = {str(level).strip().lower() for level in levels}
    if pd.api.types.is_bool_dtype(series):
        labels = {"false", "true"}
    if not any(labels == pair for pair in _FLAG_PAIRS):
        return None
    after = next(level for level in levels if str(level).strip().lower() in _AFTER_WORDS)
    before = next(level for level in levels if level is not after and level != after)
    return before, after


# Column names that say "this marks a change": a law, a policy, the period after a launch.
_CHANGE_NAME = re.compile(
    r"(law|polic|post|treat|after|launch|promo|campaign|program|interven|switch|reform|rollout|adopt|enact|"
    r"закон|после|запуск|акци|программ|реформ|внедр)",
    re.IGNORECASE,
)


def flag_view(series: pd.Series) -> Optional[pd.Series]:
    """The column as an on/off flag: itself when it has on/off labels, or ``> 0`` for a 0-1 share.

    A share column (0 before the change, the part of the period it was in force, 1 after; as in
    many policy datasets) is on from its first value above zero.
    """
    if _flag_levels(series) is not None:
        return series
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        return None
    filled = pd.to_numeric(series, errors="coerce").dropna()
    if filled.nunique() < 3 or not filled.between(0, 1).all() or not (filled == 0).any() or not (filled == 1).any():
        return None
    return (pd.to_numeric(series, errors="coerce") > 0).astype("Int64").where(series.notna())


def names_column(prompt: str, column: Any) -> bool:
    """Whether the question names the column (as a whole word, underscores read as spaces)."""
    text = str(prompt or "").lower()
    name = str(column).strip().lower()
    return any(re.search(rf"(?<![\w]){re.escape(form)}(?![\w])", text) for form in {name, name.replace("_", " ")} if form)


def choose_switch(
    candidates: Sequence[tuple[Any, Mapping[str, Any]]], prompt: str,
) -> Optional[tuple[Any, Mapping[str, Any]]]:
    """The one on/off column that marks the change, or None when the choice is not clear.

    A column the question names wins, then one whose name says change (law, policy, post...).
    Several unnamed columns that each switch on once (region-year dummies, for example) are not
    guessed between: the question must say which one, and the router asks.
    """
    if not candidates:
        return None
    named = [item for item in candidates if names_column(prompt, item[0])]
    if named:
        return named[0]
    hinted = [item for item in candidates if _CHANGE_NAME.search(str(item[0]))]
    if len(hinted) == 1 or (hinted and len(candidates) == len(hinted)):
        return hinted[0]
    return candidates[0] if len(candidates) == 1 else None


def switch_schedule(
    times: pd.Series,
    flag: pd.Series,
    units: Optional[pd.Series],
) -> Optional[Dict[str, Any]]:
    """Start time per unit for a flag that switches on once and stays on.

    Units that never switch are comparison units; units that are on from
    their first row have no "before" and are left out.  ``None`` when any
    unit switches back and forth (a promotion on random days is not a change).
    """
    levels = _flag_levels(flag)
    if levels is None:
        return None
    before, after = levels
    stamp = as_times(times)
    owner = units if units is not None else pd.Series("all", index=times.index)
    frame = pd.DataFrame({"time": stamp, "on": flag == after, "unit": owner, "known": flag.notna()})
    frame = frame[frame["time"].notna() & frame["unit"].notna() & frame["known"]].sort_values("time", kind="stable")
    if frame.empty:
        return None
    starts: Dict[Any, Optional[pd.Timestamp]] = {}
    always_on: List[Any] = []
    for unit, rows in frame.groupby("unit", sort=False):
        on = rows["on"].to_numpy()
        if on.all():
            always_on.append(unit)
            continue
        if not on.any():
            starts[unit] = None
            continue
        first = int(np.argmax(on))
        if not on[first:].all():
            return None
        # A day that holds both states (several rows) counts from its first "on" row.
        starts[unit] = pd.Timestamp(rows["time"].iloc[first])
    if not any(start is not None for start in starts.values()):
        return None
    return {"before": before, "after": after, "starts": starts, "always_on": always_on}


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------

class ChangeEffectEngine:
    """Estimate the effect of a dated change on up to ``MAX_MEASURES`` measures."""

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        prompt: str = "",
        alpha: float = DEFAULT_ALPHA,
        column_profiles: Optional[Mapping[Any, Mapping[str, Any]]] = None,
        analysis_context: Optional[Mapping[str, Any]] = None,
        units: Optional[Mapping[str, str]] = None,
        draws: int = 999,
    ):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        self.df = df
        self.prompt = str(prompt or "")
        self.alpha = float(alpha)
        self.column_profiles = dict(column_profiles) if column_profiles is not None else profile_dataframe_columns(df)
        self.analysis_context = dict(analysis_context or {})
        self.units = {str(key): str(value) for key, value in (units or {}).items()}
        self.draws = int(draws)

    # ---------------------------------------------------------------- helpers

    def _status(self, status: str, summary: str, **extra: Any) -> Dict[str, Any]:
        return {"contract": CHANGE_EFFECT_CONTRACT, "status": status, "summary": summary, "alpha": self.alpha, "results": [], **extra}

    def _excluded(self) -> set:
        return set(self.analysis_context.get("excluded_columns") or [])

    def _time_column(self) -> Optional[Any]:
        columns = columns_for_role(self.df, "temporal", profiles=self.column_profiles, require_variation=True)
        columns = [column for column in columns if str(column) not in self._excluded()]
        columns.sort(key=lambda column: (
            (self.column_profiles.get(column) or {}).get("is_time") is not True,
            not (self.column_profiles.get(column) or {}).get("is_temporal"),
        ))
        return columns[0] if columns else None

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

    def _measures(self, skip: Sequence[Any]) -> List[Any]:
        columns = columns_for_role(self.df, "measure", profiles=self.column_profiles, require_variation=True)
        focus = [str(name) for name in self.analysis_context.get("focus_columns") or []]
        columns = [column for column in columns if str(column) not in self._excluded() and column not in skip]
        focused = [column for column in columns if str(column) in focus]
        return (focused or columns)[:MAX_MEASURES]

    def _label_columns(self, time_column: Any) -> List[Any]:
        """Columns that can name units: categories, identifiers and whole-number codes (state 3)."""
        columns = []
        for column in self.df.columns:
            if column == time_column or str(column) in self._excluded():
                continue
            profile = self.column_profiles.get(column) or {}
            if profile.get("role") in {"category", "identifier"} or (
                profile.get("role") == "measure" and profile.get("is_integer_like")
                and int(profile.get("unique_count") or 0) <= MAX_UNIT_LEVELS
            ):
                columns.append(column)
        return columns

    # ---------------------------------------------------------------- request

    def _request(self, time_column: Any) -> Optional[Dict[str, Any]]:
        times = as_times(self.df[time_column])
        first, last = times.min(), times.max()
        if wants_change_effect(self.prompt):
            for candidate in parse_change_dates(self.prompt):
                moment = candidate["date"]
                if not first < moment <= last:
                    continue
                request: Dict[str, Any] = {"source": "question", "date": moment, "read_as": candidate["read_as"]}
                best = None
                for column in self._label_columns(time_column):
                    named = mentioned_values(self.prompt, self.df, column)
                    levels = int(self.df[column].nunique(dropna=True))
                    if named and len(named) < levels:
                        key = (len(named), levels)
                        if best is None or key > best[0]:
                            best = (key, column, named)
                if best is not None:
                    _, column, named = best
                    units = self.df[column]
                    request.update(unit_column=column, starts={
                        unit: (moment if unit in set(named) else None) for unit in units.dropna().unique()
                    })
                else:
                    request.update(unit_column=None, starts={"all": moment})
                return request
        # An on/off column is only read as "the change" when the question is
        # about a change or names the column: "Analyze the data" on a table
        # with a post-period indicator must not answer a question nobody asked.
        asked = bool(_INTENT.search(self.prompt or ""))
        labels = set(self._label_columns(time_column))
        candidates = []
        for column in self.df.columns:
            if column == time_column or not (asked or names_column(self.prompt, column)):
                continue
            flag = flag_view(self.df[column]) if column in labels or names_column(self.prompt, column) \
                or _CHANGE_NAME.search(str(column)) else None
            if flag is None:
                continue
            profiles = {key: value for key, value in self.column_profiles.items() if key != column}
            design = detect_entity_column(self.df.drop(columns=[column]), profiles, self.analysis_context, min_entities=2)
            unit_column = design["column"] if design else None
            units = self.df[unit_column] if unit_column is not None else None
            schedule = switch_schedule(self.df[time_column], flag, units)
            if schedule is None:
                continue
            candidates.append((column, {
                "source": "column",
                "flag_column": column,
                "after_level": schedule["after"],
                "unit_column": unit_column,
                "starts": schedule["starts"],
                "always_on": schedule["always_on"],
            }))
        chosen = choose_switch(candidates, self.prompt)
        return dict(chosen[1]) if chosen else None

    # ---------------------------------------------------------------- analysis

    def analyze(self) -> Dict[str, Any]:
        if self.df.empty:
            return self._status("not_requested", "No data.")
        time_column = self._time_column()
        if time_column is None:
            if wants_change_effect(self.prompt):
                return self._status("insufficient_data", "The question names a change date, but the table has no date column.")
            return self._status("not_requested", "No change date was named and no on/off column switches once.")
        request = self._request(time_column)
        if request is None:
            if wants_change_effect(self.prompt):
                return self._status(
                    "insufficient_data",
                    "The question names a change date, but it is not inside the dated history (it needs data before and after it).",
                    time_column=str(time_column),
                )
            return self._status("not_requested", "No change date was named and no on/off column switches once.")
        grain = choose_grain(self.df[time_column])
        if grain is None:
            return self._status("insufficient_data", "The dated history is too long or has no usable dates.")
        skip = [column for column in (request.get("flag_column"), request.get("unit_column")) if column is not None]
        measures = self._measures(skip)
        if not measures:
            return self._status("insufficient_data", "There is no numeric measure to evaluate the change on.")
        units = self.df[request["unit_column"]] if request.get("unit_column") is not None else None
        results = []
        skipped = []
        for measure in measures:
            unit = self._unit(measure)
            aggregation = "sum" if unit in SUMMED_UNITS else "mean"
            outcome = self._measure_effect(time_column, measure, units, request, grain, aggregation)
            if isinstance(outcome, str):
                skipped.append({"measure": str(measure), "reason": outcome})
            else:
                outcome.update(measure=str(measure), unit=unit, aggregation=aggregation)
                results.append(outcome)
        if not results:
            return self._status(
                "insufficient_data",
                skipped[0]["reason"] if skipped else "The change could not be evaluated.",
                request=_public_request(request, time_column), skipped=skipped,
            )
        tested = [item for item in results if item.get("p_value") is not None]
        adjusted = benjamini_hochberg([item["p_value"] for item in tested]) if tested else []
        for item, value in zip(tested, adjusted):
            item["adjusted_p_value"] = float(value)
        for item in results:
            item["verdict"] = self._verdict(item)
            item["significant"] = item["verdict"] in {"increase", "decrease"}
        design = results[0]["design"]
        report = self._status(
            "ok",
            self._summary(results, request),
            request=_public_request(request, time_column),
            design=design,
            grain=grain,
            results=results,
            skipped=skipped,
            notes=self._notes(design, request),
        )
        return report

    def _measure_effect(
        self,
        time_column: Any,
        measure: Any,
        units: Optional[pd.Series],
        request: Mapping[str, Any],
        grain: str,
        aggregation: str,
    ) -> Dict[str, Any] | str:
        index, labels, values = period_table(self.df[time_column], self.df[measure], units, grain, aggregation)
        if values.size == 0 or len(index) < MIN_PRE_PERIODS + 1:
            return f"{measure}: too few periods to compare before and after the change."
        schedule = request["starts"]
        starts: List[Optional[int]] = []
        split = False
        for label in labels:
            moment = schedule.get(label) if isinstance(schedule, Mapping) else None
            if moment is None:
                starts.append(None)
                continue
            position, was_split = first_period_after(index, moment)
            split = split or was_split
            starts.append(position)
        treated = [index_ for index_, start in enumerate(starts) if start is not None]
        controls = [row for row, start in enumerate(starts) if start is None]
        # With comparison units the shared ups and downs of each period come from them, and a changed
        # unit needs only enough of its own history for its level; alone, a series needs its trend too.
        needed = MIN_PRE_PERIODS_PANEL if len(controls) >= MIN_CONTROL_UNITS else MIN_PRE_PERIODS
        enough_before = [row for row in treated if starts[row] - int(split) >= needed]
        if not enough_before:
            return f"{measure}: fewer than {needed} {grain}s before the change."
        enough_before = [row for row in enough_before if starts[row] < len(index)]
        if not enough_before:
            return f"{measure}: no complete {grain} after the change yet."
        keep_rows = sorted(enough_before + controls)
        if len(controls) >= MIN_CONTROL_UNITS:
            return self._panel_effect(values[keep_rows], [starts[row] for row in keep_rows], [labels[row] for row in keep_rows], index, grain, split)
        # Everything changed together: one series, judged against its own history.
        rows = values[enough_before]
        with np.errstate(invalid="ignore"):
            series = np.nansum(rows, axis=0) if aggregation == "sum" else np.nanmean(rows, axis=0)
        series = np.where(np.isfinite(rows).any(axis=0), series, np.nan)
        start = min(starts[row] for row in enough_before)
        changed = [str(labels[row]) for row in enough_before if labels[row] != "all"]
        after_count = int(np.isfinite(series[start:]).sum())
        if after_count < MIN_WIDTH[grain]:
            return (f"{measure}: only {after_count} {grain}(s) after the change so far; at least {MIN_WIDTH[grain]} "
                    "are needed to tell its effect from the usual ups and downs.")
        try:
            model = interrupted_series(series, grain, start, split=split)
        except (ValueError, np.linalg.LinAlgError):
            model = None
        result = before_after(series, grain, start, split=split)
        if model and model["moved_before"]:
            # The series moved before the change date: the date cannot explain the move.
            return {
                "design": "single_series",
                "method": (
                    f"Segmented regression (trend, season, AR(1) errors) around the change; a single step fits best "
                    f"{model['moved_before']} {grain}(s) before the change date, not at it"
                ),
                "effect": model["effect"], "baseline": model["baseline"],
                "relative_effect": _relative(model["effect"], model["baseline"]),
                "p_value": model["p_value"], "interval": list(model["interval"]),
                "interval_kind": "95% interval from simulated series with the same trend, season and correlation but no change",
                "moved_before": model["moved_before"],
                "seasonal_adjustment": model["seasonal_adjustment"],
                "periods_before": int(start), "periods_after": model["periods_after"],
                "changed_units": changed, "control_units": 0, "event_profile": self._profile(result),
            }
        usable = (
            model is not None and model["periods_after"] >= MIN_WIDTH[grain] and model["plain_change_agrees"]
            and (model["lead_p_value"] is None or model["lead_p_value"] >= LEAD_ALPHA)
        )
        if usable:
            return {
                "design": "single_series",
                "method": (
                    f"Segmented regression on {start} {grain}s before and {model['periods_after']} after the change: trend"
                    + (", season" if model["seasonal_adjustment"] else "")
                    + f" and AR(1) errors (correlation {model['autocorrelation']:.2f}); the level and the slope may both "
                    "change; the effect is their average after the change"
                    + (" on the log scale (a relative effect)" if model["log_scale"] else "")
                    + f"; p-value from {model['simulations']} simulated series with no change"
                ),
                "effect": model["effect"],
                "baseline": model["baseline"],
                "relative_effect": _relative(model["effect"], model["baseline"]),
                "p_value": model["p_value"],
                "interval": list(model["interval"]),
                "interval_kind": "95% interval from simulated series with the same trend, season and correlation but no change",
                "detectable_effect": model["interval"][1] - model["effect"],
                "seasonal_adjustment": model["seasonal_adjustment"],
                "lead_check": {"periods": model["lead_periods"], "p_value": model["lead_p_value"]},
                "simple_check": ({"effect": result["effect"], "p_value": result.get("p_value")} if result else None),
                "periods_before": int(start),
                "periods_after": model["periods_after"],
                "changed_units": changed,
                "control_units": 0,
                "event_profile": self._profile(result),
            }
        if result is None:
            return f"{measure}: the history around the change is too short to compare."
        skipped = (
            None if model is None else
            "too few periods after the change for a trend model" if model["periods_after"] < MIN_WIDTH[grain] else
            "the series already moved in the periods just before the change" if (model["lead_p_value"] or 1.0) < LEAD_ALPHA else
            "the trend model and the plain before/after change point different ways"
        )
        return {
            "design": "single_series",
            "method": (
                f"Level change over {result['width']} {grain}s after vs before the change, compared with the same change at "
                f"{result['placebo_dates']} other dates" + (" after removing the yearly season (same period a year earlier)" if result["seasonal_adjustment"] else "")
            ),
            "model_skipped": skipped,
            "effect": result["effect"],
            "baseline": result["baseline"],
            "relative_effect": _relative(result["effect"], result["baseline"]),
            "p_value": result.get("p_value"),
            "interval": list(result["interval"]) if result.get("interval") else None,
            "interval_kind": "95% interval from the spread of level changes at other dates",
            "detectable_effect": (result["interval"][1] - result["effect"]) if result.get("interval") else None,
            "seasonal_adjustment": result["seasonal_adjustment"],
            "drift": result["drift"],
            "raw_jump": result["raw_jump"],
            "periods_before": int(start),
            "periods_after": int(result["width"]),
            "changed_units": changed,
            "control_units": 0,
            "event_profile": self._profile(result),
        }

    @staticmethod
    def _profile(result: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        if not result:
            return []
        return [{"offset": key, "gap": value} for key, value in sorted(result["event_effects"].items())]

    def _panel_effect(
        self,
        values: np.ndarray,
        starts: List[Optional[int]],
        labels: List[Any],
        index: pd.PeriodIndex,
        grain: str,
        split: bool,
    ) -> Dict[str, Any] | str:
        horizon = HORIZON_CAP[grain]
        # Each reassignment refits the panel, so large panels get fewer
        # random draws (never fewer than MIN_DRAWS) instead of minutes of work.
        budget = CELL_BUDGET // max(1, values.size)
        draws = int(min(self.draws, max(MIN_DRAWS, budget)))
        exact_limit = int(min(EXACT_LIMIT, max(draws, budget)))
        test = permutation_test(values, starts, horizon=horizon, split=split, draws=draws, exact_limit=exact_limit)
        if test is None:
            return "The comparison units do not cover the periods after the change."
        from src.change_effect import imputation_effect, split_cells

        estimate = imputation_effect(values, starts, horizon=horizon, skip=split_cells(starts, values.shape[1]) if split else None)
        earliest = min(start for start in starts if start is not None)
        leads = min(PRETREND_LEADS[grain], earliest - int(split) - MIN_PRE_PERIODS_PANEL)
        pretrend = pretrend_check(values, starts, leads, draws=draws, exact_limit=exact_limit,
                                  min_pre=MIN_PRE_PERIODS_PANEL) if leads >= 1 else None
        changed = [str(label) for label, start in zip(labels, starts) if start is not None]
        controls = [str(label) for label, start in zip(labels, starts) if start is None]
        after = [min(horizon, len(index) - start) for start in starts if start is not None]
        dates = sorted({start for start in starts if start is not None})
        return {
            "design": "comparison_units",
            "method": (
                "Imputation difference-in-differences: unit level plus a shared value per "
                f"{grain} fitted on cells without the change; p-value from {test.draws} "
                f"{'enumerated' if test.exact else 'random'} reassignments of the change to other units"
            ),
            "effect": test.effect,
            "baseline": estimate.baseline if estimate else None,
            "relative_effect": _relative(test.effect, estimate.baseline if estimate else None),
            "p_value": test.p_value,
            "smallest_possible_p": test.smallest_p,
            "interval": [test.effect - test.placebo_quantile, test.effect + test.placebo_quantile],
            "interval_kind": "effect ± the 95th percentile of placebo effects (reassigned units)",
            "detectable_effect": test.placebo_quantile,
            "pretrend": pretrend,
            "staggered": len(dates) > 1,
            "periods_before": int(min(start for start in starts if start is not None)),
            "periods_after": int(max(after)) if after else 0,
            "changed_units": changed,
            "control_units": len(controls),
            "control_examples": controls[:5],
            "event_profile": (
                [{"offset": key, "gap": value} for key, value in sorted((estimate.pre_effects if estimate else {}).items())]
                + [{"offset": key, "gap": value} for key, value in sorted((estimate.event_effects if estimate else {}).items())]
            ),
        }

    # ---------------------------------------------------------------- wording

    def _verdict(self, item: Mapping[str, Any]) -> str:
        if item.get("moved_before"):
            return "moved_before"
        pretrend = item.get("pretrend") or {}
        if (
            pretrend and pretrend.get("p_value") is not None and pretrend["p_value"] <= PRETREND_ALPHA
            and abs(pretrend["effect"]) >= PRETREND_SHARE * abs(item.get("effect") or 0.0)
        ):
            return "pretrend_violation"
        if item.get("p_value") is None:
            return "too_short"
        if (item.get("smallest_possible_p") or 0.0) > self.alpha:
            return "too_few_units"
        if item.get("adjusted_p_value", item["p_value"]) <= self.alpha:
            return "increase" if item["effect"] > 0 else "decrease"
        return "no_detectable_effect"

    def _summary(self, results: List[Mapping[str, Any]], request: Mapping[str, Any]) -> str:
        parts = []
        for item in results:
            verdict = item["verdict"]
            relative = item.get("relative_effect")
            share = f" ({relative:+.1%})" if relative is not None else ""
            if verdict in {"increase", "decrease"}:
                parts.append(f"{item['measure']} {'rose' if verdict == 'increase' else 'fell'} by {abs(item['effect']):.4g}{share} after the change")
            elif verdict == "pretrend_violation":
                parts.append(f"{item['measure']}: changed units were already drifting from the others before the change, so no effect is claimed")
            elif verdict == "too_few_units":
                parts.append(f"{item['measure']}: too few comparison units to tell an effect from chance")
            elif verdict == "moved_before":
                parts.append(f"{item['measure']}: the series moved {item['moved_before']} period(s) before the change date, "
                             "so the change cannot explain it")
            elif verdict == "too_short":
                parts.append(f"{item['measure']}: the history is too short to judge the change")
            else:
                interval = item.get("interval")
                spread = f", 95% interval {interval[0]:.4g} to {interval[1]:.4g}" if interval else ""
                parts.append(f"{item['measure']}: no reliable effect (estimate {item['effect']:+.4g}{share}{spread})")
        return "; ".join(parts) + "."

    def _notes(self, design: str, request: Mapping[str, Any]) -> List[str]:
        notes = []
        if request.get("source") == "question" and request.get("read_as"):
            notes.append(f"The change date was read from the question as {request['date'].date()} ({request['read_as']}).")
        if request.get("source") == "column":
            notes.append(
                f"The change was taken from {request['flag_column']}: it switches to {request['after_level']} once and stays on."
            )
            if request.get("always_on"):
                notes.append(f"{len(request['always_on'])} unit(s) had the change from their first row and were left out (no 'before').")
        if design == "comparison_units":
            notes.extend([
                "Comparison units are those without the change; the effect is measured against what they did in the same periods, "
                "so growth, the season and shocks shared by all units cancel out.",
                "The estimate assumes the changed units would have moved in parallel with the comparison units; this is checked by "
                "pretending the change happened a few periods earlier.",
                "If units were chosen for the change because they were doing unusually well or badly, the estimate can still be biased.",
            ])
        else:
            notes.extend([
                "No unit kept the old way, so there is no comparison group: the change is judged only against the series' own history.",
                "Anything else that happened at the same date (a holiday, a competitor, a price change elsewhere) is mixed into the estimate.",
            ])
        return notes


def _relative(effect: float, baseline: Optional[float]) -> Optional[float]:
    if baseline is None or not np.isfinite(baseline) or abs(baseline) < 1e-12:
        return None
    if baseline < 0:
        return None
    return float(effect / baseline)


def _public_request(request: Mapping[str, Any], time_column: Any) -> Dict[str, Any]:
    starts = request.get("starts") or {}
    dates = sorted({moment for moment in starts.values() if moment is not None})
    return {
        "source": request.get("source"),
        "time_column": str(time_column),
        "date": str(dates[0].date()) if dates else None,
        "last_date": str(dates[-1].date()) if dates else None,
        "read_as": request.get("read_as"),
        "flag_column": None if request.get("flag_column") is None else str(request["flag_column"]),
        "after_level": None if request.get("after_level") is None else str(request["after_level"]),
        "unit_column": None if request.get("unit_column") is None else str(request["unit_column"]),
        "changed_units": [str(unit) for unit, moment in starts.items() if moment is not None and unit != "all"][:20],
        "changed_count": sum(1 for moment in starts.values() if moment is not None),
        "comparison_count": sum(1 for moment in starts.values() if moment is None),
    }
