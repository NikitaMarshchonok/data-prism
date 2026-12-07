"""One result format for every analysis engine.

Each engine keeps its own detailed report.  A *finding* is the part of that
report a person acts on, written in a fixed vocabulary so the decision brief,
the plain-language text, the expert report and a future task router can read
any engine the same way:

* ``status``: did the engine answer at all, and if not, why;
* ``verdict``: what it concluded, from a closed list;
* ``evidence``: how strongly the data supports that conclusion;
* ``effect``: the size of the effect with its interval and scale;
* ``checks`` and ``limitations``: what was verified and what the result does
  not say.

Findings are built by adapters from the existing engine reports; they never
recompute a statistic, so an adapter cannot change a conclusion.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


CONTRACT = "finding-v1"
BUNDLE_CONTRACT = "findings-v1"

# Did the engine answer?
STATUSES = (
    "answered",           # the engine ran and reached a verdict
    "not_applicable",     # the data or the question does not call for this engine
    "insufficient_data",  # it applies, but there is too little data to conclude
    "withheld",           # a guardrail refused inference (for example, too few independent units)
    "blocked",            # the data failed a blocking readiness check
    "error",              # the engine failed
)

# What did it conclude?  Comparisons against a reference (control, baseline)
# are better / worse; changes of one measure are increase / decrease.
VERDICTS = (
    "better",                  # beats its reference (control, simple baseline)
    "worse",                   # loses to its reference
    "increase",                # a measure went up (trend, change, latest period)
    "decrease",                # a measure went down
    "association",             # a reliable relationship or group difference, not a cause
    "detected",                # candidates found for review (anomalies, clusters)
    "observed",                # a computed fact or description, no inference made
    "mixed",                   # evidence points in opposite directions or there is a trade-off
    "no_reliable_difference",  # checked; nothing beyond noise
    "keep_collecting",         # not decided yet; more data is needed
    "invalid_design",          # the comparison itself is broken (split mismatch, pre-trend)
    "passed",                  # data checks passed
    "passed_with_warnings",    # data checks passed with documented warnings
    "failed",                  # a data check blocks the analysis
    "not_answered",            # only with a status other than answered
)

# How strongly does the data support the verdict?
EVIDENCE = (
    "exact",     # a computed fact with no sampling uncertainty (counts, sums, data checks)
    "strong",    # a design that supports the claim, with error control and an interval
    "moderate",  # error-controlled but observational, or one held-out evaluation with a test
    "weak",      # exploratory, untested, or a single comparison without a test
    "none",      # nothing to support (no reliable difference, not answered)
)

CHECK_STATUSES = ("passed", "warning", "failed")

# Size class of an effect, as the engine judged it against its measure's usual cut-offs.
MAGNITUDES = ("negligible", "small", "medium", "large")

# Verdicts that claim something happened; they need some evidence.
CLAIMS = frozenset({"better", "worse", "increase", "decrease", "association", "detected", "mixed"})
CHECK_VERDICTS = frozenset({"passed", "passed_with_warnings", "failed"})


class ContractError(ValueError):
    """A finding does not follow the result contract."""


def _number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


@dataclass(frozen=True)
class Effect:
    """Size of an effect: point estimate, interval (if any) and what the number means."""

    estimate: float
    scale: str  # relative, absolute, correlation, ratio, score_difference, effect_size, share
    label: str
    low: Optional[float] = None
    high: Optional[float] = None
    level: Optional[float] = None  # interval coverage, such as 0.95
    magnitude: Optional[str] = None  # negligible, small, medium or large, when the engine classified it

    @classmethod
    def build(cls, estimate: Any, scale: str, label: str, interval: Any = None, level: Any = 0.95,
              magnitude: Any = None) -> Optional["Effect"]:
        """An effect from raw report values, or None when the estimate is missing or not finite.

        The interval must be an interval of this estimate: an engine that reports an interval of
        another quantity (a mean difference next to a standardized effect) passes none.
        """
        point = _number(estimate)
        if point is None:
            return None
        low = high = None
        if isinstance(interval, Mapping):
            low, high = _number(interval.get("lower")), _number(interval.get("upper"))
        elif isinstance(interval, Sequence) and not isinstance(interval, str) and len(interval) == 2:
            low, high = _number(interval[0]), _number(interval[1])
        if low is None or high is None:
            low = high = None
        size = str(magnitude) if magnitude in MAGNITUDES else None
        return cls(point, scale, label, low, high, _number(level) if low is not None else None, size)


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # passed, warning, failed
    detail: str = ""


@dataclass(frozen=True)
class Finding:
    engine: str
    task: str
    status: str
    verdict: str
    evidence: str
    headline: str
    kind: str = ""
    subject: Tuple[str, ...] = ()
    effect: Optional[Effect] = None
    baseline: str = ""
    checks: Tuple[Check, ...] = ()
    limitations: Tuple[str, ...] = ()
    action: str = ""
    source: str = ""  # where the full engine report is, such as "ab_test" or "ab_test.results[2]"
    contract: str = field(default=CONTRACT)

    def __post_init__(self) -> None:
        validate(self)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Finding":
        """The finding back from :meth:`to_dict` (as stored in the dashboard data), validated again."""
        values = dict(data)
        effect = values.get("effect")
        values["effect"] = Effect(**effect) if isinstance(effect, Mapping) else None
        values["checks"] = tuple(Check(**check) for check in values.get("checks") or ())
        values["subject"] = tuple(values.get("subject") or ())
        values["limitations"] = tuple(values.get("limitations") or ())
        return cls(**values)


def validate(finding: Finding) -> None:
    """Raise ContractError when a finding breaks the contract."""
    if finding.status not in STATUSES:
        raise ContractError(f"unknown status {finding.status!r}")
    if finding.verdict not in VERDICTS:
        raise ContractError(f"unknown verdict {finding.verdict!r}")
    if finding.evidence not in EVIDENCE:
        raise ContractError(f"unknown evidence level {finding.evidence!r}")
    if not finding.engine or not finding.task:
        raise ContractError("a finding names its engine and task")
    if not isinstance(finding.headline, str) or not finding.headline.strip():
        raise ContractError("a finding has a headline")
    if (finding.status == "answered") == (finding.verdict == "not_answered"):
        raise ContractError("only an unanswered finding has the verdict not_answered, and it always does")
    if finding.status != "answered" and finding.evidence != "none":
        raise ContractError("an unanswered finding carries no evidence")
    if finding.verdict in CLAIMS and finding.evidence == "none":
        raise ContractError(f"the verdict {finding.verdict!r} needs evidence")
    if finding.verdict == "no_reliable_difference" and finding.evidence != "none":
        raise ContractError("no reliable difference carries no evidence of an effect")
    if finding.verdict in CHECK_VERDICTS and finding.evidence != "exact":
        raise ContractError("data-check verdicts are exact")
    effect = finding.effect
    if effect is not None:
        if _number(effect.estimate) is None:
            raise ContractError("an effect estimate is a finite number")
        if (effect.low is None) != (effect.high is None):
            raise ContractError("an interval has both ends or neither")
        if effect.low is not None and not (effect.low <= effect.high):
            raise ContractError("an interval runs from low to high")
        if effect.magnitude is not None and effect.magnitude not in MAGNITUDES:
            raise ContractError(f"unknown effect magnitude {effect.magnitude!r}")
    for check in finding.checks:
        if check.status not in CHECK_STATUSES:
            raise ContractError(f"unknown check status {check.status!r}")
    if not all(isinstance(item, str) for item in (*finding.subject, *finding.limitations)):
        raise ContractError("subjects and limitations are text")


def unanswered(engine: str, task: str, status: str, headline: str, *, source: str = "", kind: str = "") -> Finding:
    """A finding for an engine that did not answer, with the engine's own reason."""
    return Finding(engine=engine, task=task, status=status, verdict="not_answered", evidence="none",
                   headline=headline or f"{engine} did not run.", kind=kind, source=source or engine)


def data_fingerprint(frame: Optional[pd.DataFrame]) -> Optional[str]:
    """SHA-256 of the analysed table (column names, types and every value), for reproducibility."""
    if frame is None:
        return None
    digest = hashlib.sha256()
    digest.update(repr([(str(name), str(dtype)) for name, dtype in frame.dtypes.items()]).encode("utf-8"))
    if len(frame):
        values = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64)
        digest.update(values.tobytes())
    return digest.hexdigest()


def bundle(findings: Sequence[Finding], *, provenance: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Findings in the order given, ready for JSON, with counts by status and verdict."""
    items = [finding.to_dict() for finding in findings]
    answered = [item for item in items if item["status"] == "answered"]
    return {
        "contract": BUNDLE_CONTRACT,
        "provenance": dict(provenance or {}),
        "count": len(items),
        "answered": len(answered),
        "claims": sum(item["verdict"] in CLAIMS for item in answered),
        "findings": items,
    }
