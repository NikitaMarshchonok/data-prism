"""Run the real-data questions through the web app as a user would, and score every answer.

    python evaluate_real_data.py                 # all questions, files cached in .cache/real-data
    python evaluate_real_data.py --only titanic  # questions about one dataset
    python evaluate_real_data.py --overview      # also an overview of every dataset (crash check)
    python evaluate_real_data.py --events        # the change-effect exam (real events and synthetic traps)

Each file is downloaded once (``vibedash.real_data_cases.DATASETS``), its SHA-256 is compared with
the manifest, and messy exports are built from it.  Every question goes through the same requests a
browser makes: the data check (``/vibedash/readiness``), the confirmed column roles and the dashboard
(``/vibedash/preview``).  The saved dashboard is read back and scored (``score``): correct, an honest
miss (no answer, and the product says why) or wrong.  The exit code is 1 when any answer is wrong or
fewer than ``--min-correct`` are correct, so the command can gate a release.

Needs network access to raw.githubusercontent.com; nothing is uploaded anywhere.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import sys
import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional
from unittest import mock

import requests

from vibedash import event_cases, holdout_cases
from vibedash.real_data_cases import CASES, DATASETS, VARIANTS, Case, report, score, summarize_dashboard

DEFAULT_CACHE = Path(".cache") / "real-data"
OVERVIEW = "Give me an overview of this data"


def fetch(name: str, cache: Path, session: Optional[requests.Session] = None) -> Dict[str, Any]:
    """The dataset's bytes from the cache or the web, and whether they still match the manifest."""
    if name in event_cases.SYNTHETIC:
        return {"raw": event_cases.SYNTHETIC[name](), "sha256": "", "changed": False}
    dataset = DATASETS.get(name) or holdout_cases.DATASETS.get(name) or event_cases.DATASETS[name]
    path = cache / f"{name}.csv"
    if not path.exists():
        response = (session or requests).get(dataset.url, timeout=60)
        response.raise_for_status()
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    return {"raw": raw, "sha256": digest, "changed": digest != dataset.sha256}


def ask(raw: bytes, filename: str, question: str) -> Dict[str, Any]:
    """Upload, confirm the proposed column roles and build the dashboard, as the browser does."""
    import web_app  # imported here so that ``--help`` works without the app's settings

    started = time.perf_counter()
    with TemporaryDirectory() as folder, \
            mock.patch.dict(web_app.app.config, {"UPLOAD_FOLDER": folder}), \
            mock.patch("vibedash.routes.save_session_data") as save:
        client = web_app.app.test_client()
        ready = client.post("/vibedash/readiness", content_type="multipart/form-data",
                            data={"datafile": (io.BytesIO(raw), filename)})
        contract = (ready.get_json(silent=True) or {}).get("semantic_contract")
        if ready.status_code != 200 or not contract:
            return {"error": f"data check failed ({ready.status_code})", "seconds": time.perf_counter() - started}
        preview = client.post("/vibedash/preview", content_type="multipart/form-data", data={
            "prompt": question, "semantic_contract": json.dumps(dict(contract, confirmed=True)),
            "datafile": (io.BytesIO(raw), filename)})
        if not save.called:
            return {"error": f"no dashboard ({preview.status_code})", "seconds": time.perf_counter() - started}
        dashboard = save.call_args.args[1]["dashboard_data"]
    return {**summarize_dashboard(dashboard), "seconds": round(time.perf_counter() - started, 1)}


def run(cases: List[Case], cache: Path, overview: bool = False) -> Dict[str, Any]:
    files: Dict[str, Dict[str, Any]] = {}
    results: List[Dict[str, Any]] = []
    for case in cases:
        source = files.setdefault(case.dataset, fetch(case.dataset, cache))
        filename, raw = (VARIANTS[case.variant](source["raw"]) if case.variant
                         else (f"{case.dataset}.csv", source["raw"]))
        try:
            summary = ask(raw, filename, case.question)
        except Exception as error:  # noqa: BLE001 - a crash is a result to report
            summary = {"error": f"{type(error).__name__}: {error}"}
        outcome = "wrong" if summary.get("error") else score(case, summary)
        results.append({"dataset": case.dataset, "variant": case.variant, "question": case.question,
                        "expected": {"task": case.task, "column": case.column, "also": case.also},
                        "outcome": outcome, **summary})
        print(f"{outcome:12s} {filename:28s} {case.question[:60]:60s} -> {summary.get('task')}: "
              f"{str(summary.get('headline') or summary.get('error'))[:90]}", flush=True)
    crashes = []
    if overview:
        for name in DATASETS:
            source = files.setdefault(name, fetch(name, cache))
            try:
                summary = ask(source["raw"], f"{name}.csv", OVERVIEW)
            except Exception as error:  # noqa: BLE001
                summary = {"error": f"{type(error).__name__}: {error}"}
            if summary.get("error"):
                crashes.append({"dataset": name, "error": summary["error"]})
            print(f"{'overview':12s} {name:28s} {summary.get('seconds')}s {summary.get('error') or ''}", flush=True)
    return {"counts": report(results), "results": results, "overview_failures": crashes,
            "changed_files": sorted(name for name, item in files.items() if item["changed"])}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="folder for downloaded files")
    parser.add_argument("--only", action="append", default=[], help="dataset name; repeat for several")
    parser.add_argument("--overview", action="store_true", help="also run an overview of every dataset")
    parser.add_argument("--min-correct", type=float, default=0.8, help="share of questions that must be correct")
    parser.add_argument("--json", type=Path, help="write the full results to this file")
    parser.add_argument("--holdout", action="store_true",
                        help="the blind exam (vibedash/holdout_cases.py) instead of the development set")
    parser.add_argument("--events", action="store_true",
                        help="the change-effect exam (vibedash/event_cases.py) instead of the development set")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    logging.disable(logging.CRITICAL)
    pool = event_cases.CASES if args.events else holdout_cases.CASES if args.holdout else CASES
    cases = [case for case in pool if not args.only or case.dataset in args.only]
    result = run(cases, args.cache, overview=args.overview)
    counts = result["counts"]
    print(f"\n{counts['correct']} of {len(cases)} correct, {counts['honest_miss']} honest misses, "
          f"{counts['wrong']} wrong; {len(result['overview_failures'])} overview failures.")
    if result["changed_files"]:
        print("Changed upstream since the manifest: " + ", ".join(result["changed_files"]))
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    good = counts["wrong"] == 0 and not result["overview_failures"] and counts["correct"] >= args.min_correct * len(cases)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
