"""Replay the 150 first turns, then separate paraphrase and clarification probes."""

import argparse
from collections import Counter
import hashlib
import html
import io
import json
import logging
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluate_business_exam_v2 import summarize, write_new
from evaluation.business_exam_v1 import fingerprint
from evaluation.business_exam_v3 import VERSION, prepare


LOCK = "0921dcbc826dfa667488f3d34e88569e9402b060b2206a66a4c3607a4da064cd"
ROOT = Path(__file__).resolve().parent


def frozen():
    inputs, manifest = prepare()
    if fingerprint(manifest) != LOCK:
        raise ValueError("The v3 exam has changed. Use a new version.")
    return inputs, manifest


def observe(raw, question):
    """Capture both the stored result and the English headline and verification notice."""
    import web_app

    def upload():
        return dict(prompt=question, datafile=(io.BytesIO(raw), "input.csv"))

    with (TemporaryDirectory() as directory, patch.dict(web_app.app.config, UPLOAD_FOLDER=directory),
          patch("vibedash.routes.save_session_data") as saved, web_app.app.test_client() as client):
        ready = client.post("/vibedash/readiness", data=upload())
        body = ready.get_json(silent=True) or {}
        if ready.status_code != 200 or not body.get("semantic_contract"):
            raise ValueError(f"readiness HTTP {ready.status_code}")
        proposal = body["semantic_contract"]
        pre = body["question_check"]
        page = client.post("/vibedash/preview", data=dict(upload(), semantic_contract=json.dumps(
            dict(proposal, confirmed=True))))
        if page.status_code != 200 or not saved.called:
            raise ValueError(f"preview HTTP {page.status_code}")
        dashboard = saved.call_args.args[1]["dashboard_data"]
        report = dashboard["two_level_report"]
        gate = report["gate"]
        section = page.get_data(as_text=True).partition('id="answer-heading"')[2].partition("</section>")[0]
        match = re.search(r"<strong>([^<]+)</strong>", section)
        if not match or report.get("error") or not gate.get("status"):
            raise ValueError("missing report or headline")
        return dict(preflight=pre["status"], preflight_codes=pre["codes"], status=gate["status"],
                    codes=gate["codes"], answered=bool(report["answer"]), headline=html.unescape(match[1]),
                    direct=dashboard["question_check"].get("direct_answer"),
                    rechecked=gate.get("rechecked") is True,
                    notice="Calculation checked against the source rows." in section,
                    proposed_roles={c["name"]: c["role"] for c in proposal["columns"]})


def clarify(raw, case):
    """Use only an offered choice. Never rewrite a blocked question by hand."""
    import web_app

    with TemporaryDirectory() as directory, patch.dict(web_app.app.config, UPLOAD_FOLDER=directory), \
            web_app.app.test_client() as client:
        def post(endpoint, **extra):
            data = dict(datafile=(io.BytesIO(raw), "input.csv"), prompt=case["question"], **extra)
            response = client.post("/vibedash/" + endpoint, data=data)
            if response.status_code != 200:
                raise ValueError(f"{endpoint} HTTP {response.status_code}")
            return response.get_json()

        schema = json.dumps(post("readiness")["semantic_contract"])
        # The landing page sends an empty field to request choices on the first turn.
        first = post("question-check", semantic_contract=schema, clarification="")
        follow = first.get("follow_up", {})
        options = {o["label"]: o["question"] for o in follow.get("choices", [])}
        trace = dict(offered=list(options), prompt=follow.get("prompt"), code=follow.get("code"))
        if first.get("preview"):
            return trace, "wrong", "answered before clarification"
        if follow.get("code") != case["reason"] or case["reply"] not in options:
            return trace, "miss", "intended choice not offered"
        result = post("question-check", semantic_contract=schema,
                      clarification=json.dumps(dict(code=case["reason"], answer=case["reply"])))
        trace.update(resolved=result.get("resolved_question"), preview=result.get("preview"),
                     check=result["question_check"])
        if trace["resolved"] != options[case["reply"]]:
            return trace, "wrong", "resolved question differs from offered choice"
        if not trace["preview"]:
            return trace, "miss", "no numerical preview after reply"
    observed = observe(raw, trace["resolved"])
    trace["report"] = observed
    outcome, note = grade(dict(case, **case["continuation"]), observed)
    if trace["preview"]["headline"] != observed["headline"]:
        return trace, "wrong", "quick preview disagrees with the visible report"
    if outcome == "correct" and not trace["check"].get("rechecked"):
        return trace, "unverified", "preview missing verification"
    return trace, outcome, note


def grade(case, observed):
    from evaluate_business_exam import score

    outcome, note = score(case, observed)
    if outcome == "correct" and case["expected"] == "answer":
        if not observed["rechecked"] or not observed["notice"]:
            return "unverified", "missing verification flag or visible notice"
    if case["expected"] != "answer" and (observed["rechecked"] or observed["notice"]):
        return "wrong", "control marked as verified"
    return outcome, note


def run(inputs, cases, mode):
    results = []
    for case in cases:
        if mode != "primary" and mode not in case:
            continue
        observed = {}
        try:
            raw = inputs[case["domain"]]
            if mode == "reply":
                observed, outcome, note = clarify(raw, case)
            else:
                observed = observe(raw, case.get(mode, case["question"]))
                outcome, note = grade(case, observed)
        except Exception as exc:  # All attempts remain in the denominator.
            outcome, note = "error", f"{type(exc).__name__}: {exc}"
        results.append(dict(name=case["name"], observed=observed, outcome=outcome, note=note))
        print(mode, case["name"], outcome, note, flush=True)
    return results


def summary(results, cases, diagnostics):
    stats = summarize(results, cases)
    stats["diagnostics"] = {k: dict(Counter(r["outcome"] for r in v)) for k, v in diagnostics.items()}
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument("--prepare", type=Path, help="Write the fixed inputs and key without loading the product.")
    paths.add_argument("--json", type=Path, help="Record a run in a new file.")
    parser.add_argument("--strict", action="store_true", help="Require every scored case and diagnostic to pass.")
    args = parser.parse_args()
    inputs, manifest = frozen()
    if args.prepare:
        args.prepare.mkdir(parents=True, exist_ok=False)
        for name, raw in inputs.items():
            (args.prepare / f"{name}.csv").write_bytes(raw)
        write_new(args.prepare / "manifest.json", manifest)
        print(LOCK)
        return 0
    if args.json.exists():
        parser.error("Use a new path. Existing results are protected.")
    logging.disable(logging.WARNING)
    with TemporaryDirectory() as state, patch.dict(os.environ, DATA_PRISM_STATE_DIR=state):
        from evaluate_business_exam import metadata

        report = metadata()
        report.update(version=VERSION, lock=LOCK)
        for name in ("evaluate_business_exam_v2.py", "evaluate_business_exam_v3.py", "evaluation/business_exam_v3.py"):
            report["files"][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        cases = manifest["cases"]
        results = run(inputs, cases, "primary")
        diagnostics = {key: run(inputs, cases, key) for key in ("alternate", "reply")}
    stats = summary(results, cases, diagnostics)
    report.update(summary=stats, results=results, diagnostics=diagnostics)
    write_new(args.json, report)
    print(json.dumps(stats, indent=2))
    return int(any(r["outcome"] != "correct" if args.strict else r["outcome"] in {"wrong", "unverified", "error"}
                   for batch in (results, *diagnostics.values()) for r in batch))


if __name__ == "__main__":
    raise SystemExit(main())
