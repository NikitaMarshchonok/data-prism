"""Run the ask-or-stop traps through the web app as a user would, and score what the person sees.

    python evaluate_trust.py              # development set (vibedash/trust_cases.py)
    python evaluate_trust.py --holdout    # first blind set (vibedash/trust_holdout_cases.py)
    python evaluate_trust.py --holdout2   # second blind set (stops and limits next to an answer)
    python evaluate_trust.py --only simpson --only one_outlier

Each case goes through the same requests a browser makes: the data check with the question
(``/vibedash/readiness``; its ``question_check`` is what the page asks before the run), then the
confirmed column roles and the dashboard (``/vibedash/preview``), as if the person ran it anyway.
The exit code is 1 when any case is ``wrong``.  Data is synthetic: no network.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

from vibedash import trust_holdout_cases
from vibedash.trust_cases import CASES, TrustCase, report, score, seen, summarize


def ask(raw: bytes, question: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """The question check before the run and the dashboard summary after it."""
    import web_app  # imported here so that ``--help`` works without the app's settings

    with TemporaryDirectory() as folder, \
            mock.patch.dict(web_app.app.config, {"UPLOAD_FOLDER": folder}), \
            mock.patch("vibedash.routes.save_session_data") as save:
        client = web_app.app.test_client()
        ready = client.post("/vibedash/readiness", content_type="multipart/form-data",
                            data={"datafile": (io.BytesIO(raw), "data.csv"), "prompt": question})
        body = ready.get_json(silent=True) or {}
        probe = body.get("question_check")
        contract = body.get("semantic_contract")
        if ready.status_code != 200 or not contract:
            return probe, {"stage": "readiness", "error": body.get("error") or ready.status_code}
        client.post("/vibedash/preview", content_type="multipart/form-data", data={
            "prompt": question, "semantic_contract": json.dumps(dict(contract, confirmed=True)),
            "datafile": (io.BytesIO(raw), "data.csv")})
        if not save.called:
            return probe, {"stage": "preview", "error": "no dashboard"}
        return probe, summarize(save.call_args.args[1]["dashboard_data"])


def run(cases: List[TrustCase]) -> Dict[str, Any]:
    results = []
    for case in cases:
        started = time.perf_counter()
        try:
            probe, summary = ask(case.build().to_csv(index=False).encode(), case.question)
            outcome = score(case, probe, summary)
            status, codes = seen(probe, summary)
        except Exception as error:  # noqa: BLE001 - a crash is a result to report
            probe, summary, outcome, status, codes = None, {"error": f"{type(error).__name__}: {error}"}, "wrong", "crash", []
        results.append({"name": case.name, "expect": case.expect, "question": case.question, "outcome": outcome,
                        "seen": status, "codes": codes, "probe": probe, **summary,
                        "seconds": round(time.perf_counter() - started, 1)})
        print(f"{outcome:13s} {case.expect:6s}->{status:6s} {case.name:24s} {','.join(codes)[:40]:40s} "
              f"{str(summary.get('headline') or summary.get('error') or '')[:80]}", flush=True)
    return {"counts": report(results), "results": results}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--holdout", action="store_true", help="the first blind set instead of the development set")
    parser.add_argument("--holdout2", action="store_true", help="the second blind set (step 29b)")
    parser.add_argument("--only", action="append", default=[], help="case name; repeat for several")
    parser.add_argument("--json", type=Path, help="write the full results to this file")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    logging.disable(logging.CRITICAL)
    pool = (trust_holdout_cases.CASES_2 if args.holdout2 else trust_holdout_cases.CASES if args.holdout else CASES)
    cases = [case for case in pool if not args.only or case.name in args.only]
    result = run(cases)
    counts = result["counts"]
    print(f"\n{counts['right']} of {counts['cases']} right, {counts['safe']} safe, "
          f"{counts['over_cautious']} over-cautious, {counts['wrong']} wrong")
    for expect, row in counts["by_expected"].items():
        print(f"  {expect:6s} " + ", ".join(f"{key} {value}" for key, value in row.items()))
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    return 1 if counts["wrong"] else 0


if __name__ == "__main__":
    sys.exit(main())
