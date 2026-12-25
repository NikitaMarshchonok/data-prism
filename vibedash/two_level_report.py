"""Two levels of one report: plain words for a decision maker, full detail for an expert.

Both levels are rendered from the same findings (``src.core.contract``), so they
cannot disagree.  The expert level shows a finding as it is: verdict, evidence
level, effect with its interval, the reference it was compared with, checks,
limitations and where the full engine report is.  The plain level only
translates the finding's verdict, evidence level, effect and subject into
everyday words; it adds no conclusion of its own.

Every plain text is checked before it is shown (:func:`plain_problems`):

* no statistical jargon (p-values, intervals, test names, model terms);
* every number can be traced to the finding it describes;
* no words of cause ("caused", "because of") unless the finding comes from a
  design that supports a cause: a randomised A/B test, or a dated change
  measured against units without the change;
* no words of certainty ("proves", "definitely");
* the direction matches the verdict, and "no reliable difference" is said so.

The plain level is written in English or Russian (``language``); the Russian texts and word lists
are in :mod:`vibedash.two_level_report_ru` and pass the same checks.  The expert level is the same
in both languages.

A plain text that fails a check is not shown; the engine's own sentence is
shown instead and marked as technical.  The same checks are the gate for any
future rewriter (a language model included): it may change words, never facts.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.core.catalog import PASSPORTS
from src.core.contract import CLAIMS, Effect, Finding
from src.core.domain_pack import directions as _directions

from . import two_level_report_ru as _ru
from .question_gate import describe as describe_gate
from .direct_answers import change_table, direct_finding, filter_note, scenario_view, wording

REPORT_CONTRACT = "two-level-report-v1"
LANGUAGES = ("en", "ru")
MAX_ANSWER = 3
MAX_HIGHLIGHTS = 4
MAX_NAME_LENGTH = 60

_PASSPORTS = {passport.name: passport for passport in PASSPORTS}
_TASK_ORDER = {passport.task: index for index, passport in enumerate(PASSPORTS)}

# How sure, in words a decision maker uses.  One entry per evidence level of the contract.
CERTAINTY = {
    "strong": ("Solid", "The data was collected in a way that can answer this, and the result holds after checks."),
    "moderate": ("Likely", "It holds after checks for chance, but the data was not collected to prove it."),
    "weak": ("Early signal", "It could still be chance; treat it as a lead to check."),
    "exact": ("Counted", "Counted directly from your data, with no estimation."),
    "none": ("Nothing found", "Nothing here stands out from normal ups and downs."),
}
NOT_ANSWERED = ("Not answered", "There is no result to rely on here.")


def _certainty(finding: Finding, language: str = "en") -> Tuple[str, str]:
    if finding.source == "question_check.direct_answer.scenario":
        return (("Сценарий", "Расчёт при заданных условиях. Остальные независимые показатели остаются прежними.")
                if language == "ru" else ("Scenario", "Conditional estimate. Other independent factors stay fixed."))
    if language == "ru":
        return _ru.CERTAINTY[finding.evidence] if finding.status == "answered" else _ru.NOT_ANSWERED
    return CERTAINTY[finding.evidence] if finding.status == "answered" else NOT_ANSWERED

# What each task is about, as a plain noun phrase and as items for "we also checked ...".
TASK_WORDS = {
    "data_readiness": ("Data quality check", ("data check", "data checks")),
    "describe": ("Overview of the data", ("fact", "facts")),
    "associations": ("Links between columns", ("link between columns", "links between columns")),
    "trends": ("Trends over time", ("pattern over time", "patterns over time")),
    "change_drivers": ("Latest change", ("recent change", "recent changes")),
    "group_gaps": ("Gaps between segments", ("gap between segments", "gaps between segments")),
    "change_effect": ("Effect of the change", ("effect of the change", "effects of the change")),
    "experiment": ("A/B test", ("A/B test metric", "A/B test metrics")),
    "anomalies": ("Unusual rows", ("search for unusual rows", "searches for unusual rows")),
    "forecast_series": ("Forecast", ("forecast", "forecasts")),
    "forecast_panel": ("Forecast for every series", ("forecast", "forecasts")),
    "predict": ("Prediction", ("prediction", "predictions")),
}

_UNANSWERED = {
    "not_applicable": ("not possible with this data", "Your data does not have what this needs."),
    "insufficient_data": ("not enough data yet", "There are too few rows or periods to tell anything yet."),
    "withheld": ("not tested, on purpose",
                 "The rows are not independent enough for a fair test, so any result could mislead."),
    "blocked": ("waiting for a fix or a choice", "Something has to be fixed or chosen before this can run."),
    "error": ("failed to run", "This part of the analysis failed; the rest of the report is not affected."),
}

_ACTIONS = {
    "association": "Treat it as a lead: test it with a planned change before acting on it.",
    "detected": "Have someone who knows the data look at these cases.",
    "increase": "Find out what changed in that period.",
    "decrease": "Find out what changed in that period.",
    "better": "Use it, and keep comparing it with actual results.",
    "worse": "Keep what you have.",
    "mixed": "Weigh the gain against the loss before deciding.",
    "keep_collecting": "Collect more data before deciding.",
    "invalid_design": "Fix how the data was collected before reading any result.",
    "no_reliable_difference": "No action is needed on this point.",
}

# ----------------------------------------------------------------- checks

_JARGON = [re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\bp\s*[-=<>]", r"\br\s*=", r"\bp-values?\b", r"\bfdr\b", r"\bfalse discovery\b", r"\bhedges\b", r"\bpearson\b",
    r"\bspearman\b", r"\bkendall\b", r"\bcram[eé]r\b", r"\bomega\b", r"\bintervals?\b", r"\b\d+% (ci|interval)\b",
    r"\bci\b", r"\bhold-?out\b", r"\bheld-out\b", r"\bmase\b", r"\bmae\b", r"\brmse\b", r"\bconformal\b",
    r"\bcalibrat\w*", r"\biqr\b", r"\bregression\b", r"\bpermutation\b", r"\bsignifican\w*", r"\bhypothes\w*",
    r"\bstandard error\b", r"\blog loss\b", r"\bbrier\b", r"\bauc\b", r"\bdifference-in-differences\b",
    r"\bbaseline\b", r"\binferen\w*", r"\bnull\b", r"\bvariance\b", r"\bquantile\w*", r"\bbootstrap\w*",
    r"\bcoefficient\w*", r"\bcorrelat\w*", r"\bstratif\w*", r"\bz-score\w*", r"\bsrm\b", r"\bsample ratio\b",
    r"\bpre-trend\b", r"\bgradient\b", r"\bridge\b", r"\blogistic\b", r"\bisotonic\b", r"\bplatt\b",
    r"\bstatistic\w*", r"\bmagnitude\b", r"\beffect size\b", r"\bfeatures?\b", r"\bfolds?\b",
)]
_CAUSAL = re.compile(r"\b(caused?|causes|causing|because of|due to|led to|leads? to|drives|driven by|thanks to"
                     r"|results? in)\b", re.IGNORECASE)
_OVERCLAIM = re.compile(r"\b(proves?|proven|proof|definitely|certainly|guarantee[sd]?|for sure|undeniabl\w*)\b",
                        re.IGNORECASE)
_NEGATION = re.compile(r"\b(not|no|never|cannot|without|nor)\b|n't\b", re.IGNORECASE)
_UP = re.compile(r"\b(rose|rising|risen|up|higher|grew|growing|increased?|above|more)\b", re.IGNORECASE)
_DOWN = re.compile(r"\b(fell|falling|fallen|down|lower|dropped|decreased?|below|less|fewer)\b", re.IGNORECASE)
_BETTER = re.compile(r"\b(better|beats?|wins?|more accurate)\b", re.IGNORECASE)
_WORSE = re.compile(r"\b(worse|loses?|less accurate)\b", re.IGNORECASE)
_NO_EFFECT = re.compile(r"\b(no reliable|no clear|no consistent|not reliably|within its usual|no unusual|no stable"
                        r"|no model|no better|too early)\b", re.IGNORECASE)
_NAME = re.compile(r"“[^”]*”")
_NUMBER = re.compile(r"(?<![\w.])[-+−]?(\d[\d,]*(?:\.\d+)?)(%?)")


def _causal_design(finding: Finding) -> bool:
    """A design that supports a cause: randomised test, or a change measured against unchanged units."""
    return (finding.task in {"experiment", "change_effect"} and finding.evidence == "strong"
            and finding.verdict in {"better", "worse", "increase", "decrease", "mixed"})


def _negated(text: str, start: int, negation: re.Pattern = _NEGATION) -> bool:
    sentence = re.split(r"[.;:!?]", text[:start])[-1]
    return bool(negation.search(sentence[-40:]))


def _allowed_numbers(finding: Finding) -> set:
    """Every spelling of every number the finding states, its effect and its counts."""
    values: List[float] = []
    effect = finding.effect
    if effect is not None:
        for value in (effect.estimate, effect.low, effect.high):
            if value is not None:
                values.append(value)
                if effect.scale == "ratio":
                    values.append(1 - value)  # "errors about 20% smaller" from a ratio of 0.8
    values.extend([len(finding.checks), sum(check.status == "warning" for check in finding.checks),
                   sum(check.status == "failed" for check in finding.checks)])
    texts = [finding.headline, finding.action, *finding.limitations,
             *(check.detail for check in finding.checks), *(check.name for check in finding.checks)]
    spellings = set()
    for text in texts:
        for match in _NUMBER.finditer(_NAME.sub("", text or "")):
            spellings.add(match.group(1) + match.group(2))
            try:
                values.append(float(match.group(1).replace(",", "")))
            except ValueError:
                pass
    for value in values:
        for number in (abs(value), abs(value) * 100):
            for pattern in ("{:.0f}", "{:.1f}", "{:.2f}", "{:.3f}", "{:,.0f}", "{:,.1f}", "{:,.2f}", "{:.3g}"):
                text = pattern.format(number)
                spellings.update({text, text + "%"})
    return spellings


def plain_problems(finding: Finding, plain: Mapping[str, str], language: str = "en") -> List[str]:
    """Why a plain text may not stand for this finding; empty when it may."""
    problems = []
    russian = language == "ru"
    name, negation = (_ru.NAME, _ru.NEGATION) if russian else (_NAME, _NEGATION)
    jargon = _ru.JARGON + _JARGON if russian else _JARGON
    overclaim, causal = (_ru.OVERCLAIM, _ru.CAUSAL) if russian else (_OVERCLAIM, _CAUSAL)
    up, down, better, worse, no_effect = ((_ru.UP, _ru.DOWN, _ru.BETTER, _ru.WORSE, _ru.NO_EFFECT) if russian else
                                          (_UP, _DOWN, _BETTER, _WORSE, _NO_EFFECT))
    text = " ".join(str(plain.get(key) or "") for key in ("headline", "meaning", "action", "caveat"))
    words = name.sub("", text)  # column names are quoted and may contain anything
    for pattern in jargon:
        match = pattern.search(words)
        if match:
            problems.append(f"jargon: {match.group(0)!r}")
    for match in overclaim.finditer(words):
        if not _negated(words, match.start(), negation):
            problems.append(f"certainty the data cannot give: {match.group(0)!r}")
    if not _causal_design(finding):
        for match in causal.finditer(words):
            if not _negated(words, match.start(), negation):
                problems.append(f"cause claimed without a design that supports it: {match.group(0)!r}")
    if russian:
        words = _ru.normalize_numbers(words)
    allowed = _allowed_numbers(finding)
    for match in _NUMBER.finditer(words):
        if match.group(1) + match.group(2) not in allowed:
            problems.append(f"number not in the finding: {match.group(0)!r}")
    headline = name.sub("", str(plain.get("headline") or ""))
    verdict = finding.verdict
    if verdict == "increase" and (not up.search(headline) or down.search(headline)):
        problems.append("the headline does not say the measure went up")
    if verdict == "decrease" and (not down.search(headline) or up.search(headline)):
        problems.append("the headline does not say the measure went down")
    if verdict == "better" and (not better.search(headline) or worse.search(headline)):
        problems.append("the headline does not say it is better")
    if verdict == "worse" and (not worse.search(headline) or better.search(headline)):
        problems.append("the headline does not say it is worse")
    if verdict == "no_reliable_difference" and not no_effect.search(headline):
        problems.append("the headline does not say that nothing reliable was found")
    label = _certainty(finding, language)[0]
    if plain.get("certainty") != label:
        problems.append(f"certainty {plain.get('certainty')!r} does not match evidence {finding.evidence!r}")
    return problems


# --------------------------------------------------------------- wording

def _quote(value: Any) -> str:
    text = " ".join(str(value).split())
    if len(text) > MAX_NAME_LENGTH:
        text = text[: MAX_NAME_LENGTH - 1].rstrip() + "…"
    return f"“{text}”"


def _subject(finding: Finding, index: int = 0, fallback: str = "this measure") -> str:
    return _quote(finding.subject[index]) if len(finding.subject) > index else fallback


def _percent(value: Optional[float], signed: bool = False) -> str:
    number = abs(value or 0.0) * 100
    text = f"{number:.0f}%" if number >= 10 else f"{number:.1f}%"
    if signed and value:
        text = ("+" if value > 0 else "-") + text
    return text


def _amount(value: Optional[float], signed: bool = False) -> str:
    number = abs(value or 0.0)
    text = f"{number:,.0f}" if number >= 100 else f"{number:.1f}" if number >= 10 else f"{number:.2f}"
    if signed and value:
        text = ("+" if value > 0 else "-") + text
    return text


def _range(effect: Optional[Effect], form: Callable[..., str]) -> Optional[str]:
    if effect is None or effect.low is None:
        return None
    return f"{form(effect.low, signed=True)} and {form(effect.high, signed=True)}"


def _clean(text: str, finding: Finding) -> bool:
    """An engine sentence that may stand in the plain level as it is."""
    plain = {"headline": text, "certainty": _certainty(finding)[0]}
    return not [problem for problem in plain_problems(finding, plain) if not problem.startswith("the headline")]


_SIZE = {"negligible": "tiny", "small": "small", "medium": "medium-sized", "large": "large"}
_LINK = {"negligible": "very weak", "small": "weak", "medium": "moderate", "large": "strong"}


def _readiness(finding: Finding) -> Tuple[str, str]:
    if finding.engine == "privacy":  # its own sentences are plain; the risk of re-identification is the meaning
        risk = next((check.detail for check in finding.checks if check.name.startswith("rows that can point")), "")
        meaning = risk if risk and _clean(risk, finding) and risk not in finding.headline else ""
        return (finding.headline if _clean(finding.headline, finding) else "Personal data was found in the table.",
                meaning)
    if finding.engine == "domain_checks":  # the pack writes its checks in plain words
        problem = next((check for check in finding.checks if check.status != "passed"), None)
        meaning = problem.detail if problem is not None and _clean(problem.detail, finding) else ""
        return (finding.headline if _clean(finding.headline, finding) else "A check of the field needs attention.",
                meaning)
    if finding.verdict == "passed":
        return "Your data passed the quality checks.", "Nothing in its size, columns, gaps or duplicates stops the analysis."
    warnings = sum(check.status == "warning" for check in finding.checks)
    if finding.verdict == "passed_with_warnings" and warnings:
        return (f"Your data can be used, with {warnings} point{'s' if warnings != 1 else ''} to review.",
                "None of them stops the analysis, but each can bend a result if it is ignored.")
    return "Your data can be used, with points to review.", "None of them stops the analysis."


def _describe(finding: Finding) -> Tuple[str, str]:
    if _clean(finding.headline, finding):
        return finding.headline, ""
    if finding.kind == "distribution":
        where = f" in {_subject(finding)}" if finding.subject else ""
        return (f"Some values{where} sit far from the rest.",
                "They may be real extremes or entry mistakes; check a few against the source.")
    if finding.kind == "relationship":
        return ("Two columns move together.", "It shows that they move together, not that one changes the other.")
    return "A fact about your data worth knowing.", "The expert detail gives the numbers."


def _associations(finding: Finding) -> Tuple[str, str]:
    first, second = _subject(finding, 0), _subject(finding, 1, "another column")
    effect = finding.effect
    size = effect.magnitude if effect is not None else None
    verdict, kind = finding.verdict, finding.kind
    if verdict == "observed":
        return (f"{first} and {second} are tied by a formula.",
                "One is calculated from the other, so their link says nothing about behaviour.")
    if kind == "correlation":
        if verdict == "no_reliable_difference":
            return (f"No reliable link between {first} and {second}.",
                    "Any pattern between them is within what chance alone produces.")
        direction = "higher" if effect is not None and effect.estimate > 0 else "lower"
        strength = f"The link is {_LINK[size]}. " if size in _LINK else ""
        return (f"{first} and {second} move together: when {first} is higher, {second} tends to be {direction}.",
                strength + "It shows that they move together, not that one changes the other.")
    if kind == "rate-comparison":
        if verdict == "no_reliable_difference":
            return (f"No reliable difference in how often {first} happens by {second}.",
                    "The differences between the groups are within what chance alone produces.")
        return (f"How often {first} happens differs by {second}.",
                (f"The difference is {_SIZE[size]}. " if size in _SIZE else "")
                + "It is a difference between groups, not a sign that the group itself is the reason.")
    if verdict == "no_reliable_difference":
        return (f"No reliable difference in {first} by {second}.",
                "The differences between the groups are within what chance alone produces.")
    return (f"{first} differs by {second}.",
            (f"The difference is {_SIZE[size]}. " if size in _SIZE else "")
            + "It is a difference between groups, not a sign that the group itself is the reason.")


def _trends(finding: Finding) -> Tuple[str, str]:
    name, effect, kind = _subject(finding), finding.effect, finding.kind
    up = finding.verdict == "increase"
    if finding.verdict == "no_reliable_difference":
        drift = effect.estimate if effect is not None else None
        if drift and any(check.name == "values independent of their neighbours"
                                                for check in finding.checks):
            return (f"No clear trend in {name}, although it ended about {_percent(abs(drift))} "
                    f"{'higher' if drift > 0 else 'lower'} than it began.",
                    "Each value stays close to the ones before it for long stretches, so a slow drift of this "
                    "size also happens by chance; more years of data would tell.")
        return f"No clear trend in {name}.", "Its ups and downs over the period are within normal variation."
    if kind == "seasonality":
        return (f"{name} follows a regular cycle.",
                "It goes up and down on a repeating schedule; compare like with like (the same day or month) "
                "when you judge a change.")
    size = _percent(effect.estimate) if effect is not None else None
    if kind == "trend":
        span = _range(effect, _percent)
        return (f"{name} has been {'rising' if up else 'falling'}" + (f": {'up' if up else 'down'} about {size} "
                                                                       "over the period." if size else "."),
                (f"Allowing for normal ups and downs, the change is likely between {span}. " if span else "")
                + "A past trend is not a forecast.")
    if kind == "latest_period":
        return (f"The latest period of {name} is {size} {'above' if up else 'below'} its recent average.",
                "That is more than its usual ups and downs.")
    if kind == "level_shift":
        return (f"{name} moved to a {'higher' if up else 'lower'} level, about {size} {'above' if up else 'below'} "
                "where it was.", "The step is too large to be normal ups and downs: something changed around then.")
    return (f"{name} went {'up' if up else 'down'}.", "")


def _drivers(finding: Finding) -> Tuple[str, str]:
    name, effect = _subject(finding), finding.effect
    if finding.verdict == "no_reliable_difference":
        change = f" ({_percent(effect.estimate, signed=True)})" if effect is not None else ""
        return (f"The latest change in {name}{change} is within its usual range.",
                "It moves this much in most periods.")
    up = finding.verdict == "increase"
    size = f" {_percent(effect.estimate)}" if effect is not None else ""
    return (f"{name} {'rose' if up else 'fell'}{size} in the latest period, more than it usually moves.",
            "Something changed recently; the expert detail shows where the change came from.")


def _gaps(finding: Finding) -> Tuple[str, str]:
    measure, column = _subject(finding, 0), _subject(finding, 1, "segment")
    if finding.verdict == "no_reliable_difference":
        return (f"No consistent gap in {measure} between {column} segments.",
                "The segments trade places from period to period.")
    effect = finding.effect
    match = re.search(r"per (\w+): (.+) minus (.+)$", effect.label) if effect is not None else None
    if match is None:
        return (f"One {column} segment is consistently ahead on {measure}.",
                "The gap holds period after period; it does not say why.")
    grain, high, low = match.groups()
    return (f"{measure} is consistently higher in {_quote(high)} than in {_quote(low)}.",
            f"By about {_amount(effect.estimate)} per {grain}, period after period. It does not say why.")


def _moved_before(finding: Finding) -> Optional[str]:
    """How many periods before the change date the series moved, when the engine found that."""
    for check in finding.checks:
        if check.name == "no move before the change date" and check.status == "failed":
            match = re.search(r"(\d+) period", check.detail or "")
            return match.group(1) if match else "a few"
    return None


def _change_effect(finding: Finding) -> Tuple[str, str]:
    name, effect, verdict = _subject(finding), finding.effect, finding.verdict
    if verdict == "invalid_design":
        return (f"The effect of the change on {name} cannot be measured fairly.",
                "The changed and unchanged units were already moving apart before the change.")
    span = _range(effect, _amount)
    moved = _moved_before(finding)
    if verdict == "no_reliable_difference" and moved:
        return (f"{name[0].upper() + name[1:]} had already moved before the change, so the change does not explain it.",
                f"The move came about {moved} period(s) before the date of the change. Check that date, or what "
                "happened at the time of the move.")
    if verdict == "no_reliable_difference":
        return (f"No reliable effect of the change on {name}.",
                f"The data is consistent with anything between {span}." if span else
                "The data cannot tell an effect from normal ups and downs.")
    up = verdict == "increase"
    size = f" by about {_amount(effect.estimate)}" if effect is not None else ""
    if finding.evidence == "strong":
        meaning = "Units without the change are the comparison, so the change most likely caused this."
    else:
        meaning = "This compares before with after; anything else that changed at the same time is included."
    return (f"After the change, {name} went {'up' if up else 'down'}{size}.",
            (f"The likely size is between {span}. " if span else "") + meaning)


def _experiment(finding: Finding) -> Tuple[str, str]:
    name, effect, verdict = _subject(finding), finding.effect, finding.verdict
    match = re.search(r", (.+) vs (.+)$", effect.label) if effect is not None else None
    variant, control = (_quote(match.group(1)), _quote(match.group(2))) if match else ("the new version", "the control")
    span = _range(effect, _percent)
    if verdict == "invalid_design":
        return ("The A/B test split looks broken, so no result can be trusted yet.",
                "The groups do not have the sizes that were planned; fix how users are assigned first.")
    if verdict == "keep_collecting":
        return (f"Too early to call {variant} against {control} on {name}.",
                "The difference so far could still be chance; keep the test running.")
    if verdict == "no_reliable_difference":
        return (f"No reliable difference between {variant} and {control} on {name}.",
                f"The true difference could be anywhere between {span}." if span else
                "The difference is within what chance alone produces.")
    direction = ("higher" if effect.estimate > 0 else "lower") if effect is not None else ""
    size = f": about {_percent(effect.estimate)} {direction}" if effect is not None else ""
    randomised = "Users were split at random, so the difference is caused by the change."
    likely = f" The likely size is between {span}." if span else ""
    if verdict == "better":
        return f"{variant} beats {control} on {name}{size}.", randomised + likely
    if verdict == "worse":
        return f"{variant} does worse than {control} on {name}{size}.", randomised + likely
    return (f"{variant} helps {name} but hurts another metric.",
            "The gain comes with a loss elsewhere; the expert detail names the harmed metric.")


def _anomalies(finding: Finding) -> Tuple[str, str]:
    clusters = finding.kind == "clusters"
    if finding.verdict == "no_reliable_difference":
        return (("No stable natural groups in the rows." if clusters else "No unusual rows stand out."), "")
    if clusters:
        return ("The rows fall into a few natural groups.", "The groups are a starting point for exploring, nothing more.")
    return ("Some rows look unusual and are worth a look.", "Unusual is not the same as wrong.")


def _forecast(finding: Finding) -> Tuple[str, str]:
    name, effect, verdict = _subject(finding, 0, "the measure"), finding.effect, finding.verdict
    if verdict == "observed" and finding.task == "forecast_series":
        return (f"Forecast of {name}, with a likely range.", "Plan with the range, not with the single number.")
    if verdict == "observed":
        return (f"Forecast of {name} for every series, with a likely range.",
                "Plan with the range, not with the single number.")
    if finding.task == "forecast_series":
        if verdict == "better":
            size = f": about {_percent(effect.estimate)} smaller errors" if effect is not None else ""
            return (f"The forecast was more accurate than a simple rule{size} on past days it had not seen.",
                    "It was checked on one stretch of past days only, so treat it as an early sign.")
        return ("The forecast is no better than a simple rule, such as repeating recent values.",
                "Plan with the simple rule.")
    smaller = f" Its errors are about {_percent(1 - effect.estimate)} smaller on a typical series." \
        if effect is not None and effect.estimate < 1 else ""
    if verdict == "better":
        return f"One shared model forecasts {name} better than the best simple rule.", smaller.strip()
    if verdict == "worse":
        return (f"One shared model forecasts {name} less accurately than the best simple rule.",
                "Keep the simple rule.")
    if verdict == "mixed":
        return ("One shared model is better for most series, but not on every measure of error.",
                "Look at the series where it loses before switching.")
    return (f"One shared model is not reliably better than the best simple rule for {name}.",
            "Keep the simpler method.")


def _predict(finding: Finding) -> Tuple[str, str]:
    name, effect = _subject(finding, 0, "the outcome"), finding.effect
    if finding.verdict == "no_reliable_difference":
        return (f"No model predicts {name} better than a simple guess.",
                "On rows it had not seen, no model did reliably better than guessing the usual value.")
    if effect is not None and effect.scale == "relative":
        headline = (f"A model predicts {name} better than a simple guess: about {_percent(effect.estimate)} smaller "
                    "errors on rows it had not seen.")
        if effect.low is None:
            return headline, "It was checked the way it will be used, on rows it never saw while learning."
        low = "almost none" if effect.low <= 0.005 else _percent(effect.low)
        return headline, (f"It was checked on rows it never saw while learning; with other such rows the gain is "
                          f"likely between {low} and {_percent(effect.high)}.")
    return (f"A model predicts {name} better than a simple guess.",
            "It was checked on rows it never saw while learning.")


_RENDERERS: Dict[str, Callable[[Finding], Tuple[str, str]]] = {
    "data_readiness": _readiness, "describe": _describe, "associations": _associations, "trends": _trends,
    "change_drivers": _drivers, "group_gaps": _gaps, "change_effect": _change_effect, "experiment": _experiment,
    "anomalies": _anomalies, "forecast_series": _forecast, "forecast_panel": _forecast, "predict": _predict,
}

_CAVEATS = {
    "association": "A link between columns is not a lever: changing one may not move the other.",
    "detected": "Candidates to look at, not confirmed problems.",
}


def _caveat(finding: Finding) -> str:
    if finding.verdict in _CAVEATS:
        return _CAVEATS[finding.verdict]
    if finding.task == "predict" and finding.verdict == "better":
        return "A model that predicts well does not show what to change."
    if finding.task == "change_effect" and finding.verdict in {"increase", "decrease"} and finding.evidence != "strong":
        return "Without units the change did not reach, other changes at the same time are mixed in."
    return ""


_GOOD = "That is good for the business."
_BAD = "That needs attention."


def _plain_view_ru(finding: Finding, direction: Optional[str]) -> Dict[str, str]:
    label, note = _certainty(finding, "ru")
    if finding.status != "answered":
        headline, meaning = _ru.unanswered(finding)
        return {"headline": headline, "meaning": meaning, "certainty": label, "certainty_note": note,
                "action": "", "caveat": ""}
    renderer = _ru.RENDERERS.get(finding.task)
    headline, meaning = renderer(finding) if renderer else (finding.headline, "")
    if direction in {"up", "down"} and finding.verdict in {"increase", "decrease"}:
        good = (finding.verdict == "increase") == (direction == "up")
        meaning = f"{meaning} {_ru.GOOD if good else _ru.BAD}".strip()
    return {"headline": headline, "meaning": meaning, "certainty": label, "certainty_note": note,
            "action": _ru.action(finding), "caveat": _ru.caveat(finding)}


def plain_view(finding: Finding, direction: Optional[str] = None, language: str = "en") -> Dict[str, str]:
    """The finding in everyday words (not yet checked).

    ``direction`` is the good direction of the finding's measure from the domain pack ('up' or 'down'):
    with it, a rise or a fall is also called good or worrying.  ``language`` is 'en' or 'ru'.
    """
    if language == "ru":
        return _plain_view_ru(finding, direction)
    label, note = _certainty(finding)
    if finding.status != "answered":
        phrase = TASK_WORDS.get(finding.task, ("This part",))[0]
        state, meaning = _UNANSWERED[finding.status]
        if _clean(finding.headline, finding):
            meaning = finding.headline
        return {"headline": f"{phrase}: {state}.", "meaning": meaning, "certainty": label, "certainty_note": note,
                "action": finding.action if finding.action and _clean(finding.action, finding) else "", "caveat": ""}
    renderer = _RENDERERS.get(finding.task)
    headline, meaning = renderer(finding) if renderer else (finding.headline, "")
    if direction in {"up", "down"} and finding.verdict in {"increase", "decrease"}:
        good = (finding.verdict == "increase") == (direction == "up")
        meaning = f"{meaning} {_GOOD if good else _BAD}".strip()
    action = finding.action if finding.action and _clean(finding.action, finding) else _ACTIONS.get(finding.verdict, "")
    return {"headline": headline, "meaning": meaning, "certainty": label, "certainty_note": note,
            "action": action, "caveat": _caveat(finding)}


def _number_text(value: Optional[float], scale: str) -> str:
    if value is None:
        return "n/a"
    if scale == "relative":
        return f"{value:+.1%}"
    if scale in {"correlation", "effect_size", "ratio", "score_difference"}:
        return f"{value:.3f}"
    return f"{value:,.4g}"


def _effect_text(effect: Optional[Effect]) -> str:
    if effect is None:
        return ""
    text = f"{effect.label}: {_number_text(effect.estimate, effect.scale)}"
    if effect.low is not None:
        level = f"{effect.level:.0%} " if effect.level else ""
        text += (f" ({level}interval {_number_text(effect.low, effect.scale)} to "
                 f"{_number_text(effect.high, effect.scale)})")
    if effect.magnitude:
        text += f", {effect.magnitude}"
    return text


def expert_view(finding: Finding) -> Dict[str, Any]:
    """The finding as it is, with the method behind it."""
    passport = _PASSPORTS.get(finding.engine)
    return {
        "engine": passport.title if passport else finding.engine,
        "reference": passport.reference if passport else "",
        "task": finding.task, "kind": finding.kind, "status": finding.status, "verdict": finding.verdict,
        "evidence": finding.evidence, "headline": finding.headline, "subject": list(finding.subject),
        "effect": _effect_text(finding.effect), "baseline": finding.baseline,
        "checks": [{"name": check.name, "status": check.status, "detail": check.detail} for check in finding.checks],
        "limitations": list(finding.limitations), "action": finding.action, "source": finding.source,
    }


def two_levels(finding: Finding, ref: str = "", direction: Optional[str] = None,
               language: str = "en", *, direct: Optional[dict] = None) -> Dict[str, Any]:
    """Plain and expert views of one finding; the plain view only if it passes :func:`plain_problems`."""
    plain = plain_view(finding, direction, language)
    if direct and finding.kind == "direct_answer":
        plain["headline"], plain["meaning"] = wording(direct, language)
        if direct["operation"] == "revenue_change":
            plain["caveat"] = ("Разбивка показывает, где изменилась выручка. Причину нужно проверить отдельно."
                               if language == "ru" else "The breakdown shows where revenue changed. It cannot establish why.")
        if direct["operation"] == "revenue_scenario":
            plain["caveat"] = plain["certainty_note"]
    problems = plain_problems(finding, plain, language)
    if problems:
        label, note = _certainty(finding, language)
        plain = {"headline": finding.headline, "meaning": "", "certainty": label, "certainty_note": note,
                 "action": "", "caveat": ""}
    return {"ref": ref, "engine": finding.engine, "task": finding.task, "status": finding.status,
            "verdict": finding.verdict, "evidence": finding.evidence, "verified": not problems,
            "problems": problems, "plain": plain, "expert": expert_view(finding)}


# ----------------------------------------------------------------- report

_EVIDENCE_RANK = {"strong": 0, "moderate": 1, "weak": 2, "exact": 3, "none": 4}
_SIZE_RANK = {"large": 0, "medium": 1, "small": 2, "negligible": 3}


def _rank(finding: Finding) -> Tuple:
    effect = finding.effect
    size = abs(effect.estimate) if effect is not None and effect.scale == "relative" else 0.0
    return (finding.kind != "recommendation", finding.status != "answered", finding.verdict not in CLAIMS,
            finding.verdict == "no_reliable_difference", _EVIDENCE_RANK[finding.evidence],
            _SIZE_RANK.get(effect.magnitude if effect is not None else None, 4), -size)


def _question_task(route: Optional[Mapping[str, Any]]) -> Optional[str]:
    route = route or {}
    if route.get("source") in {"question", "explicit"} and route.get("status") == "routed" and route.get("task"):
        return str(route["task"])
    return None


def _items(counts: Mapping[str, int]) -> str:
    parts = []
    for task, count in counts.items():
        one, many = TASK_WORDS.get(task, ("", ("check", "checks")))[1]
        parts.append(f"{count} {one if count == 1 else many}")
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _findings(bundle: Mapping[str, Any]) -> List[Finding]:
    findings = []
    for item in (bundle or {}).get("findings") or []:
        try:
            findings.append(Finding.from_dict(item))
        except (TypeError, ValueError):
            continue  # a stored finding that no longer follows the contract is left to the expert JSON
    return findings


# Questions about how one measure moves; a named column is then meant as a measure.
_MEASURE_TASKS = {"change_drivers", "trends", "forecast_series", "anomalies"}


def _question_columns(context: Optional[Mapping[str, Any]], task: Optional[str]) -> Tuple[List[str], List[str]]:
    """What the question asks about: (columns the answer must be about, named groups).

    The measures the question names come first (or the confirmed target). A question about how
    something moves (``_MEASURE_TASKS``) also means a named column that holds numbers but was read as a
    category ("goals"); other questions without a named measure ("do teams differ?") are about the
    named categories themselves.
    """
    context = context or {}
    if context.get("source") not in {"explicit_columns", "confirmed_target"}:
        return [], []
    groups = [str(column) for column in context.get("group_columns") or []]
    measures = [str(column) for column in context.get("focus_columns") or [] if str(column) not in groups]
    if task in _MEASURE_TASKS:
        numbers = [str(column) for column in context.get("numeric_group_columns") or []]
        return measures + [column for column in numbers if column not in measures], groups
    return (measures or groups), groups


def _names(columns: Sequence[str]) -> str:
    quoted = [f"\u201c{column}\u201d" for column in columns]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " and " + quoted[-1]


def _scope_note(asked: Sequence[str], answer: Sequence[Finding], numeric_groups: Sequence[str],
                named_groups: Sequence[str] = (), language: str = "en") -> str:
    """Say so when the answer leaves out a column the question names, and why when we know."""
    if not asked:
        return ""
    missing = [column for column in asked if not any(column in finding.subject for finding in answer)]
    groups = [column for column in named_groups if column not in asked
              and not any(column in finding.subject for finding in answer)]
    if not missing and not groups:
        return ""
    if language == "ru":
        return _ru.scope_note(asked, missing, groups, [column for column in missing if column in set(numeric_groups)])
    if not missing:
        one = len(groups) == 1
        return (f"The question names {_names(groups)}, but no result here compares {'its' if one else 'their'} "
                f"groups (a column with too many groups or too few rows per group is not compared); the answer "
                f"below is about {_names(asked)} and other columns.")
    one = len(missing) == 1
    if len(missing) == len(asked):
        text = (f"The question asks about {_names(missing)}, but this check has no result about "
                f"{'it' if one else 'them'}.")
    else:
        text = f"This check has no result about {_names(missing)}."
    numbers = [column for column in missing if column in set(numeric_groups)]
    if numbers:
        alone = len(numbers) == 1
        text += (f" {_names(numbers)} {'holds' if alone else 'hold'} numbers but {'was' if alone else 'were'} read as "
                 f"a category; mark {'it' if alone else 'them'} as a measure in the data check to analyse "
                 f"{'it' if alone else 'them'}.")
    return text


def build_two_level_report(bundle: Mapping[str, Any], route: Optional[Mapping[str, Any]] = None,
                           domain: Optional[Mapping[str, Any]] = None,
                           context: Optional[Mapping[str, Any]] = None, language: str = "en", *,
                           gate: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The answer to the question, what else stands out, what was checked and what could not be checked.

    Every finding appears once in the expert appendix (``appendix``); the plain sections point to
    appendix entries by ``ref``.  ``domain`` (the recognised domain pack) says which direction of each
    measure is good.  ``context`` (the analysis focus) names the measures the question asks about: the
    answer holds findings about them, and the other measures of the same check move to the rest of the
    report, so "why did revenue change?" is never answered with another column.  ``language`` ('en' or
    'ru') is the language of the plain level; the choice of findings does not depend on it.  ``gate`` is
    the question check (``src.question_check``): when it asks or stops, the report leads with that, gives no
    answer to the question, and keeps the rest of the report as an overview that says it is not the answer.
    """
    language = language if language in LANGUAGES else "en"
    russian = language == "ru"
    findings = _findings(bundle)
    good = {column: direction for column, direction in _directions(domain or {}).items()}
    task = _question_task(route)
    held = gate if isinstance(gate, Mapping) and gate.get("status") in {"ask", "stop"} else None
    if held:
        task = None
    order = sorted(range(len(findings)), key=lambda index: (_rank(findings[index]), index))

    plain = {index: plain_view(findings[index])["headline"] for index in order}
    asked, named_groups = _question_columns(context, task)
    candidates = [index for index in order if task and findings[index].task == task
                  and findings[index].kind != "direct_answer"]
    if asked:
        about = [index for index in candidates if set(asked) & set(findings[index].subject)]
        # Most of what the question names first (revenue by channel before revenue alone), then the
        # order the question names it in, then the usual rank (``order`` is stable underneath).
        position = {column: rank for rank, column in enumerate(asked)}

        def closeness(index: int) -> Tuple[int, int, int]:
            subject = set(findings[index].subject)
            return (-len(subject & set(asked)), -len(subject & set(named_groups)),
                    min(position.get(column, len(asked)) for column in subject))

        candidates = sorted(about, key=closeness)
    direct = None if held else (gate or {}).get("direct_answer")
    plan = (gate or {}).get("calculation") or {}
    if direct:
        # Compare against the bound plan, whose field names and filters have
        # already been resolved. The raw question may still contain aliases.
        # A result for a subset must also fail when the request has no filters.
        matches = (not (route or {}).get("calculation") or bool(plan)) and all(
            direct.get(key) == plan.get(key) for key in (*plan, "filters", "predicate")
        )
        expected = direct_finding(direct) if matches else None
        candidates = [index for index in order if findings[index] == expected]
        asked = [direct["measure"]]
        named_groups = [direct["group"]] if direct["group"] and direct["operation"] != "revenue_scenario" else []
    elif (route or {}).get("calculation") or (route or {}).get("revenue_scenario") or plan:
        # Even a finding on the same column cannot stand in for a missing calculation.
        candidates = []
    answer: List[int] = []
    for index in candidates:  # the same sentence twice (a readout and its primary metric) is shown once
        if len(answer) < MAX_ANSWER and plain[index] not in {plain[i] for i in answer}:
            answer.append(index)
    scope_note = _scope_note(asked, answer and [findings[i] for i in answer],
                             [str(column) for column in (context or {}).get("numeric_group_columns") or []],
                             named_groups, language)
    readiness = [i for i in order if findings[i].task == "data_readiness"]
    data = next((i for i in readiness if findings[i].engine == "readiness"), readiness[0] if readiness else None)
    # Problems found by the field's own checks are shown, not only counted.
    data_checks = [i for i in readiness if i != data and i not in answer
                   and findings[i].verdict in {"passed_with_warnings", "failed"}]
    used = set(answer) | ({data} if data is not None else set()) | set(data_checks)
    # A general test of a column the question's own design already answered would repeat it, less precisely.
    answered_columns = {column for index in answer for column in findings[index].subject}
    highlights = [i for i in order if i not in used and findings[i].status == "answered"
                  and findings[i].kind != "direct_answer"
                  and findings[i].verdict in CLAIMS and not answered_columns & set(findings[i].subject)][:MAX_HIGHLIGHTS]
    used |= set(highlights)
    blocked = [i for i in order if i not in used and findings[i].status in {"withheld", "blocked", "error"}]
    used |= set(blocked)
    quiet = [i for i in order if i not in used and findings[i].verdict == "no_reliable_difference"]
    used |= set(quiet)
    rest = [i for i in order if i not in used]

    # A problem of the data comes before the answer that stands on it.
    sequence = data_checks + answer + ([data] if data is not None else []) + highlights + blocked + quiet + rest
    refs = {index: f"E{position + 1}" for position, index in enumerate(sequence)}
    views = {index: two_levels(findings[index], refs[index],
                               good.get(findings[index].subject[0]) if findings[index].subject else None, language,
                               direct=direct if index in answer else None)
             for index in sequence}

    counts: Dict[str, int] = {}
    for index in sorted(quiet, key=lambda i: (_TASK_ORDER.get(findings[i].task, 99), i)):
        counts[findings[index].task] = counts.get(findings[index].task, 0) + 1
    quiet_text = (f"We also checked {_items(counts)}: none stands out from normal ups and downs."
                  if counts else "")
    if russian:
        quiet_text = _ru.quiet_text(counts)

    if held:
        headline = ""
    elif task:
        first = views[answer[0]]["plain"]["headline"] if answer else ""
        headline = first or (_ru.no_answer(task) if russian else
                             f"{TASK_WORDS.get(task, ('This question',))[0]}: no result.")
    elif russian:
        headline = _ru.overview_headline(len(highlights))
    elif highlights:
        count = len(highlights)
        headline = ("One thing stands out in this data." if count == 1 else
                    f"{('Two', 'Three', 'Four')[count - 2]} things stand out in this data.")
    else:
        headline = "Nothing in this data stands out from normal ups and downs."

    failed = [i for i in data_checks if findings[i].verdict == "failed"]
    caution = "" if held else scope_note
    if failed:
        first_problem = views[failed[0]]["plain"]["headline"]
        caution = _ru.check_first(first_problem) if russian else f"Check the data first: {first_problem}"
    titles = _ru.TASK_WORDS if russian else TASK_WORDS
    monthly = direct and answer and direct.get("operation") == "revenue_change"
    title = titles.get(task, (None,))[0] if task else None
    if monthly:
        title = "Изменение выручки" if russian else "Monthly revenue change"
    if direct and answer and direct.get("filters"):
        title = "Ответ с фильтрами" if russian else "Filtered answer"
    if direct and answer and direct["operation"] == "revenue_scenario":
        title = "Сценарий выручки" if russian else "Revenue scenario"
    shown = [views[i] for i in data_checks + answer + highlights + blocked + ([data] if data is not None else [])]
    gate_view = _gate_view(gate, language)
    if not answer:
        gate_view.pop("rechecked", None)
    if held:
        headline = gate_view.get("headline") or headline
    elif gate_view.get("status") == "limit":
        # The limit stands next to the answer; when the answer would mislead without it, it is the headline.
        headline = gate_view.get("headline") or headline
        caution = " ".join(note for note in [*gate_view.get("notes", []), caution] if note)
    return {
        "contract": REPORT_CONTRACT,
        "language": language,
        "gate": gate_view,
        "question_task": task,
        "question_task_title": title,
        "question_columns": asked,
        "filter_note": filter_note(direct, language) if answer else "",
        "revenue_change": change_table(direct, language) if monthly else None,
        "scenario": scenario_view(direct, language) if direct and answer else None,
        "headline": headline,
        "caution": caution,
        "answer": [views[i] for i in answer],
        "data": views[data] if data is not None else None,
        "data_checks": [views[i] for i in data_checks],
        "domain": ({"pack": domain.get("pack"), "title": domain.get("title"), "metrics": list(domain.get("metrics") or []),
                    "notes": list(domain.get("notes") or []), "suggestions": list(domain.get("suggestions") or [])} if domain and domain.get("pack") else None),
        "highlights": [views[i] for i in highlights],
        "not_checked": [views[i] for i in blocked],
        "also_checked": {"text": quiet_text, "refs": [refs[i] for i in quiet], "count": len(quiet)},
        "appendix": [views[i] for i in sequence],
        "counts": {"findings": len(findings), "plain_cards": len(shown),
                   "unverified": sum(not view["verified"] for view in views.values())},
    }


def _gate_view(gate: Optional[Mapping[str, Any]], language: str) -> Dict[str, Any]:
    return describe_gate(gate if isinstance(gate, Mapping) else {"status": "answer"}, language)


def safe_build_two_level_report(bundle: Mapping[str, Any], route: Optional[Mapping[str, Any]] = None,
                                domain: Optional[Mapping[str, Any]] = None,
                                context: Optional[Mapping[str, Any]] = None, language: str = "en", *,
                                gate: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """:func:`build_two_level_report` for the dashboard: a failure gives an empty report, not a broken upload."""
    try:
        return build_two_level_report(bundle, route, domain, context, language, gate=gate)
    except Exception as error:  # noqa: BLE001 - the dashboard must still render
        return {"contract": REPORT_CONTRACT, "language": "en", "error": f"{type(error).__name__}: {error}", "headline": "", "caution": "",
                "answer": [], "data": None, "data_checks": [], "domain": None, "highlights": [], "not_checked": [],
                "also_checked": {"text": "", "refs": [], "count": 0}, "appendix": [],
                "counts": {"findings": 0, "plain_cards": 0, "unverified": 0}}


def report_in(dashboard: Mapping[str, Any], language: str) -> Dict[str, Any]:
    """The stored two-level report of an analysis, written again from its findings in ``language``.

    The report is stored in English when the analysis runs; showing it in another language only
    rewrites the plain level from the same findings, so the choice of results stays the same.
    """
    stored = dashboard.get("two_level_report") if isinstance(dashboard, Mapping) else None
    stored = stored if isinstance(stored, Mapping) else {}
    if language not in LANGUAGES or stored.get("language", "en") == language or not dashboard.get("findings"):
        return dict(stored)
    report = safe_build_two_level_report(dashboard.get("findings"), dashboard.get("task_route"),
                                         dashboard.get("domain"), dashboard.get("analysis_context"), language,
                                         gate=dashboard.get("question_check"))
    return report if report.get("appendix") or not stored.get("appendix") else dict(stored)
