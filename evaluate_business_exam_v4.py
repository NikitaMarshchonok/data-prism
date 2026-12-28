"""Prepare or replay the 200 first-turn questions. Never overwrite an earlier run."""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluate_business_exam_v2 import summarize, write_new
from evaluate_business_exam_v3 import grade, run
from evaluation.business_exam_v1 import fingerprint
from evaluation.business_exam_v4 import VERSION, prepare


ORIGINAL_LOCK = "9eafbb8813214ef4f3867f3d58fae0601c1e44e1b0228bde26b7f9fe5301250e"
LOCK = "2a916fd35ce2c79d2d0b833ce94767203e3b5da0c145efbbcfe5e54c2687343c"
ROOT = Path(__file__).resolve().parent


def frozen(*, original=False):
    inputs, manifest = prepare(original=original)
    if fingerprint(manifest) != (ORIGINAL_LOCK if original else LOCK):
        raise ValueError("The v4 exam changed. Use a new version.")
    return inputs, manifest


def rescore_first():
    """Regrade the exact same observations, without running the product again."""
    path = ROOT / "evaluation" / "business_exam_v4_first.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["lock"] != ORIGINAL_LOCK or not report["source_unchanged"]:
        raise ValueError("Invalid first-run record.")
    cases = frozen()[1]["cases"]
    results = []
    for case, row in zip(cases, report["results"], strict=True):
        outcome, note = grade(case, row["observed"])
        results.append(dict(row, outcome=outcome, note=note))
    return summarize(results, cases)


def product_files():
    # Include uncommitted modules as well as the revision recorded by metadata().
    paths = [ROOT / "web_app.py"]
    for directory in ("src", "vibedash"):
        paths.extend(sorted((ROOT / directory).rglob("*.py")))
    paths.extend(sorted((ROOT / "templates").glob("*.html")))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def failed(stats, strict):
    allowed = {"correct"} if strict else {"correct", "miss", "safe"}
    return not set(stats["overall"]).issubset(allowed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument("--prepare", type=Path, help="Export the inputs and independent key without loading the app.")
    paths.add_argument("--json", type=Path, help="Write a new report with all 200 observations.")
    paths.add_argument("--rescore-first", action="store_true", help="Audit the archived answers with the corrected key.")
    parser.add_argument("--strict", action="store_true", help="Also fail on withheld answers and partial controls.")
    args = parser.parse_args()
    if args.rescore_first:
        stats = rescore_first()
        print(json.dumps(stats, indent=2))
        return int(failed(stats, args.strict))
    inputs, manifest = frozen()
    if args.prepare:
        args.prepare.mkdir(parents=True, exist_ok=False)
        for domain, raw in inputs.items():
            (args.prepare / f"{domain}.csv").write_bytes(raw)
        write_new(args.prepare / "manifest.json", manifest)
        print(LOCK)
        return 0
    if args.json.exists():
        parser.error("Choose a new output path to protect earlier observations.")
    logging.disable(logging.WARNING)
    cases = manifest["cases"]
    before = product_files()
    with TemporaryDirectory() as state, patch.dict(os.environ, DATA_PRISM_STATE_DIR=state, USE_OLLAMA="false"):
        from evaluate_business_exam import metadata

        report = metadata()
        report.update(version=VERSION, lock=LOCK, product_files=before)
        for v in (2, 3, 4):
            for name in (f"evaluate_business_exam_v{v}.py", f"evaluation/business_exam_v{v}.py"):
                report["files"][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        results = run(inputs, cases, "primary")
    report.update(results=results, summary=summarize(results, cases), source_unchanged=before == product_files())
    write_new(args.json, report)
    print(json.dumps(report["summary"], indent=2))
    return int(not report["source_unchanged"] or failed(report["summary"], args.strict))


if __name__ == "__main__":
    raise SystemExit(main())
