"""Run the frozen 60-question exam locally. Never overwrite a recorded run."""

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluate_cross_domain import ask, numerical_error
from evaluation.business_exam_v1 import DOMAINS, SKILLS, VERSION, fingerprint, prepare
from vibedash.cross_domain_cases import Case


ROOT = Path(__file__).resolve().parent
LOCK = "75dab33381934f4787ea3f035ba743bbcdd01c5c989d33530130c45af53fe21d"


def frozen():
    inputs, manifest = prepare()
    if fingerprint(manifest) != LOCK:
        raise ValueError("Exam contents changed. Create a new version before running.")
    return inputs, manifest


def score(case, observed):
    """Require both an end-to-end answer and independently checkable numbers."""
    if "error" in observed:
        return "error", observed["error"]
    expected = case["expected"]
    status = observed["status"]
    direct = observed.get("direct")
    if status in {"ask", "stop"}:
        if direct or observed["answered"]:
            return "wrong", "answer alongside a block"
        if expected == "answer":
            return "miss", "requested calculation withheld"
        if (status == observed["preflight"] == expected
                and observed["codes"] == observed["preflight_codes"] == [case["reason"]]):
            return "correct", ""
        return "safe", "withheld with different action or reason"
    if not direct and not observed["answered"]:
        return ("miss" if expected == "answer" else "safe"), "no answer or explicit gate"
    if expected != "answer":
        return "wrong", "answered a control question"
    if not direct or not observed["answered"]:
        return "unverified", "no verifiable direct answer"
    reference = Case(case["name"], case["question"], case["skill"], case["unit"], case["values"], case["used"])
    error = numerical_error(reference, observed)
    if error:
        return "wrong", error
    for row in direct["rows"]:
        parts = case["parts"].get(row["label"])
        if not parts:
            continue
        for key, value in zip(("numerator", "denominator"), parts, strict=True):
            if key not in row:
                return "unverified", f"missing {key}"
            if not math.isclose(row[key], value, abs_tol=1e-8, rel_tol=0):
                return "wrong", f"wrong {key}"
    if observed["preflight"] in {"ask", "stop"}:
        return "miss", "valid answer blocked before preview"
    return "correct", ""


def summarize(results, cases):
    def tally(rows):
        return dict(Counter(r["outcome"] for r in rows))

    joined = list(zip(results, cases, strict=True))
    if any(r["name"] != c["name"] for r, c in joined):
        raise ValueError("Results do not match the exam order.")
    return {
        "overall": tally(results),
        "numerical": tally(r for r, c in joined if c["expected"] == "answer"),
        "controls": tally(r for r, c in joined if c["expected"] != "answer"),
        "domains": {d: tally(r for r, c in joined if c["domain"] == d) for d in DOMAINS},
        "skills": {s: tally(r for r, c in joined if c["skill"] == s) for s in SKILLS},
    }


def metadata():
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
    files = ("evaluate_business_exam.py", "evaluation/business_exam_v1.py", "evaluate_cross_domain.py")
    return dict(version=VERSION, lock=LOCK, revision=revision, python=platform.python_version(),
                started_utc=datetime.now(timezone.utc).isoformat(),
                files={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files})


def evaluate(inputs, cases):
    results = []
    for case in cases:
        try:
            observed = ask(inputs[case["domain"]], case["question"])
            outcome, note = score(case, observed)
        except Exception as error:  # Keep all remaining questions in the denominator.
            outcome, note = "error", f"{type(error).__name__}: {error}"
            observed = {"error": note}
        results.append(dict(name=case["name"], observed=observed, outcome=outcome, note=note))
        print(f"{outcome:11} {case['name']:20} {observed.get('headline', note)}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="New output file. Existing results are protected.")
    parser.add_argument("--prepare", type=Path, help="Export the questions, answers and CSV files without running the app.")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero for any result other than correct.")
    args = parser.parse_args()
    inputs, manifest = frozen()
    if args.prepare:
        args.prepare.mkdir(parents=True, exist_ok=False)
        for domain, raw in inputs.items():
            (args.prepare / f"{domain}.csv").write_bytes(raw)
        (args.prepare / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(LOCK)
        return 0
    if args.json and args.json.exists():
        parser.error("Choose a new output path to preserve the original results.")
    report = metadata()
    logging.disable(logging.WARNING)
    with TemporaryDirectory() as folder, patch.dict(os.environ, {"DATA_PRISM_STATE_DIR": folder, "USE_OLLAMA": "false"}):
        results = evaluate(inputs, manifest["cases"])
    report.update(summary=summarize(results, manifest["cases"]), results=results)
    if args.json:
        with args.json.open("x", encoding="utf-8") as output:
            json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
    print(json.dumps(report["summary"], indent=2))
    return int(any(r["outcome"] in {"error", "wrong", "unverified"}
                   or (args.strict and r["outcome"] != "correct") for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
