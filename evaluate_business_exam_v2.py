"""Run 100 frozen business questions through the local readiness and preview handlers."""

import argparse
import hashlib
import json
import logging
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation.business_exam_v1 import fingerprint
from evaluation.business_exam_v2 import VERSION, prepare


LOCK = "6755d3d06df8ff7ccaaa4f7f3b5ce156bcba0c2e1097ee242654512c9ce7111a"
ROOT = Path(__file__).resolve().parent


def frozen():
    inputs, manifest = prepare()
    if fingerprint(manifest) != LOCK:
        raise ValueError("The frozen inputs or answers changed. Use a new exam version.")
    return inputs, manifest


def summarize(results, cases):
    pairs = list(zip(results, cases, strict=True))
    if any(r["name"] != c["name"] for r, c in pairs):
        raise ValueError("The run does not match the frozen case order.")

    def tally(key=None, value=None):
        return dict(Counter(r["outcome"] for r, c in pairs if key is None or c[key] == value))

    summary = {"overall": tally(), "numerical": tally("expected", "answer"), "controls": tally("style", "control")}
    for key in ("domain", "skill", "style", "language"):
        summary[key] = {value: tally(key, value) for value in dict.fromkeys(c[key] for c in cases)}
    return summary


def write_new(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument("--prepare", type=Path, help="Export CSVs and references without importing the application.")
    paths.add_argument("--json", type=Path, help="Write observations to a new file.")
    parser.add_argument("--strict", action="store_true", help="Also fail on withheld answers and partial controls.")
    args = parser.parse_args()
    inputs, manifest = frozen()
    if args.prepare:
        args.prepare.mkdir(parents=True, exist_ok=False)
        for domain, raw in inputs.items():
            (args.prepare / f"{domain}.csv").write_bytes(raw)
        write_new(args.prepare / "manifest.json", manifest)
        print(LOCK)
        return 0
    if args.json.exists():
        parser.error("Existing results are protected. Specify a new file.")

    # Keep the same web path, default role proposals and rubric as the v1 exam.
    logging.disable(logging.WARNING)
    with TemporaryDirectory() as folder, patch.dict(os.environ, {"DATA_PRISM_STATE_DIR": folder, "USE_OLLAMA": "false"}):
        from evaluate_business_exam import evaluate, metadata

        report = metadata()
        report.update(version=VERSION, lock=LOCK)
        for name in ("evaluate_business_exam_v2.py", "evaluation/business_exam_v2.py"):
            report["files"][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        results = evaluate(inputs, manifest["cases"])
    report.update(summary=summarize(results, manifest["cases"]), results=results)
    write_new(args.json, report)
    print(json.dumps(report["summary"], indent=2))
    failures = {"error", "unverified", "wrong"}
    return int(any(r["outcome"] != "correct" if args.strict else r["outcome"] in failures for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
