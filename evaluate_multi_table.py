"""Run questions about several related files through the web app, and score every answer.

    python evaluate_multi_table.py          # planted cases (vibedash/multi_table_cases.py)
    python evaluate_multi_table.py --real   # also the Lahman baseball tables (links and grain only)

Each case goes through the requests a browser makes: the data check with all files and the
question (``/vibedash/readiness``), the confirmed column roles, the chosen row ("table_grain")
and the dashboard (``/vibedash/preview``).  Exit code 1 when any answer is wrong.
Real files are downloaded once into .cache/multi-table and checked against their SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

from vibedash.multi_table_cases import CASES, MultiCase, score
from vibedash.real_data_cases import summarize_dashboard

CACHE = Path(".cache") / "multi-table"
_R = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/Lahman"
REAL_FILES = {
    "people.csv": (f"{_R}/People.csv", "33aacfdea45b8e19166e4d725191ac6b874b334260584d2999107b42cc746a81"),
    "salaries.csv": (f"{_R}/Salaries.csv", "d54690e39429c70745258e00ce844d91c7a17edcbbd43eb38b69fbcbeae0473c"),
    "teams.csv": (f"{_R}/Teams.csv", "9d1c390df5d2a422175f6bcfb56d099cfb9c5805586ba5e3f8c895a9952423ad"),
}
# Links and grain only: the real tables carry no planted answer.
REAL_CASES = [
    ("Does salary differ by bats?", "salaries",
     ("salaries.playerID = people.playerID", "salaries.yearID + teamID = teams.yearID + teamID")),
    ("How does W relate to the total salary of each team?", "teams",
     ("salaries.yearID + teamID = teams.yearID + teamID",)),
]


def ask(files: Sequence[Tuple[str, bytes]], question: str, grain: Optional[str] = None,
        *, cutoff: Optional[str] = None) -> Dict[str, Any]:
    """Upload all files with the question, confirm the column roles and build the dashboard."""
    import web_app  # imported here so that ``--help`` works without the app's settings

    started = time.perf_counter()
    with TemporaryDirectory() as folder, \
            mock.patch.dict(web_app.app.config, {"UPLOAD_FOLDER": folder}), \
            mock.patch("vibedash.routes.save_session_data") as save:
        client = web_app.app.test_client()
        data = {"datafile": [(io.BytesIO(raw), name) for name, raw in files], "prompt": question}
        if grain:
            data["table_grain"] = grain
        if cutoff:
            data["prediction_cutoff"] = cutoff
        ready = client.post("/vibedash/readiness", content_type="multipart/form-data", data=data)
        body = ready.get_json(silent=True) or {}
        if ready.status_code != 200:
            return {"status": ready.status_code, "error": body.get("error"), "seconds": time.perf_counter() - started}
        assembly = body["input"].get("assembly") or {}
        found = {"base": assembly.get("base"), "links": [item["link"] for item in assembly.get("relations", [])],
                 "assembly": assembly.get("summary")}
        contract = body.get("semantic_contract")
        if not contract:
            return {**found, "error": "data check blocked the analysis", "seconds": time.perf_counter() - started}
        data = {"datafile": [(io.BytesIO(raw), name) for name, raw in files], "prompt": question,
                "semantic_contract": json.dumps(dict(contract, confirmed=True)), "table_grain": assembly.get("base")}
        if cutoff:
            data.update(prediction_cutoff=cutoff, table_review=assembly["review"], snapshot_confirmed="yes")
        preview = client.post("/vibedash/preview", content_type="multipart/form-data", data=data)
        if not save.called:
            return {**found, "error": f"no dashboard ({preview.status_code})", "seconds": time.perf_counter() - started}
        dashboard = save.call_args.args[1]["dashboard_data"]
    return {**found, **summarize_dashboard(dashboard), "seconds": round(time.perf_counter() - started, 1)}


def case_files(case: MultiCase) -> List[Tuple[str, bytes]]:
    tables = case.build(np.random.default_rng(case.seed))
    return [(f"{name}.csv", frame.to_csv(index=False).encode("utf-8")) for name, frame in tables.items()]


def run(cases: Sequence[MultiCase] = CASES, *, echo: bool = True) -> List[Dict[str, Any]]:
    results = []
    for case in cases:
        try:
            result = ask(case_files(case), case.question, case.base if case.cutoff else None, cutoff=case.cutoff)
        except Exception as error:  # noqa: BLE001 - a crash is a result to report
            result = {"error": f"{type(error).__name__}: {error}"}
        outcome = score(case, result)
        results.append({"case": case.name, "outcome": outcome, **result})
        if echo:
            print(f"{outcome:12s} {case.name:22s} base={result.get('base')} task={result.get('task')} "
                  f"-> {str(result.get('headline') or result.get('error'))[:90]}", flush=True)
    return results


def _real_files() -> List[Tuple[str, bytes]]:
    import requests

    files = []
    for name, (url, digest) in REAL_FILES.items():
        path = CACHE / name
        if not path.exists():
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            CACHE.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
        raw = path.read_bytes()
        if digest and hashlib.sha256(raw).hexdigest() != digest:
            print(f"note: {name} changed upstream", flush=True)
        files.append((name, raw))
    return files


def run_real(*, echo: bool = True) -> List[Dict[str, Any]]:
    files = _real_files()
    results = []
    for question, base, links in REAL_CASES:
        result = ask(files, question)
        ok = result.get("base") == base and set(links) <= set(result.get("links", ())) and not result.get("error")
        results.append({"question": question, "outcome": "correct" if ok else "wrong", **result})
        if echo:
            print(f"{'correct' if ok else 'wrong':12s} lahman {question[:50]:50s} base={result.get('base')} "
                  f"{result.get('seconds')}s -> {str(result.get('headline') or result.get('error'))[:80]}", flush=True)
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--real", action="store_true", help="also run the Lahman baseball tables")
    args = parser.parse_args(argv)
    results = run()
    if args.real:
        results += run_real()
    counts = {key: sum(item["outcome"] == key for item in results) for key in ("correct", "honest_miss", "wrong")}
    print(f"\n{counts['correct']} of {len(results)} correct, {counts['honest_miss']} honest misses, {counts['wrong']} wrong.")
    return 1 if counts["wrong"] else 0


if __name__ == "__main__":
    sys.exit(main())
