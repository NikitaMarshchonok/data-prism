"""Run the 40 open cross-domain questions through the local upload and report handlers."""

import argparse
import hashlib
import html
import io
import json
import logging
import math
import os
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vibedash.cross_domain_cases import Case, cases, csv_bytes, tables

VERSION = "cross-domain-v1"


def ask(raw: bytes, question: str, *, review_counts=False) -> dict:
    import web_app

    def upload():
        return {"datafile": (io.BytesIO(raw), "input.csv"), "prompt": question}

    with (TemporaryDirectory() as folder,
          patch.dict(web_app.app.config, {"UPLOAD_FOLDER": folder}),
          patch("vibedash.routes.save_session_data") as saved,
          web_app.app.test_client() as client):
        ready = client.post("/vibedash/readiness", data=upload())
        body = ready.get_json(silent=True) or {}
        if ready.status_code != 200 or not body.get("semantic_contract"):
            raise ValueError(f"readiness HTTP {ready.status_code}: no column proposal")
        probe = body["question_check"]
        confirmed = dict(body["semantic_contract"], confirmed=True)
        roles = {c["name"]: c["role"] for c in confirmed["columns"]}
        if review_counts:
            for column in confirmed["columns"]:
                if column["name"] in {"Parcels", "Defects"}:
                    column.update(role="measure", unit="count")
        response = client.post("/vibedash/preview", data=dict(upload(), semantic_contract=json.dumps(confirmed)))
        if response.status_code != 200 or not saved.called:
            raise ValueError(f"preview HTTP {response.status_code}: no report")
        dashboard = saved.call_args.args[1]["dashboard_data"]
        report = dashboard["two_level_report"]
        if report.get("error"):
            raise ValueError("report generation failed")
        route, gate = dashboard["task_route"], report["gate"]
        # Check the visible lead, never a number buried in a chart, appendix or script.
        section = response.get_data(as_text=True).partition('id="answer-heading"')[2].partition("</section>")[0]
        match = re.search(r"<strong>([^<]+)</strong>", section)
        if not match or not gate.get("status"):
            raise ValueError("missing report headline or gate")
        return {
            "proposed_roles": roles, "reviewed": review_counts,
            "preflight": probe["status"], "preflight_codes": probe["codes"],
            "task": route.get("task"), "route_status": route["status"],
            "status": gate["status"], "codes": gate["codes"], "headline": html.unescape(match[1]),
            "answered": bool(report["answer"]),
            "direct": dashboard["question_check"].get("direct_answer"),
        }


def numerical_error(case: Case, result: dict) -> str:
    direct = result.get("direct")
    if not direct or not result["answered"]:
        return "missing direct result"
    rows = direct.get("rows", [])
    labels = [r["label"] for r in rows]
    if len(labels) != len(case.values) or set(labels) != case.values.keys():
        return "group or winner mismatch"
    if direct.get("used") != case.used:
        return "row count mismatch"
    headline = result["headline"]
    percent = case.unit == "%"
    if (direct.get("unit") == "currency") != (case.unit == "USD"):
        return "currency mismatch"
    if (direct.get("unit") in {"ratio", "percent"}) != percent:
        return "scale mismatch"
    for row in rows:
        label = row["label"]
        value = row["value"] * (100 if direct.get("unit") == "ratio" else 1)
        if not math.isclose(value, case.values[label], rel_tol=0, abs_tol=1e-8):
            return "wrong value"
        # The default report locale is English, even for Russian input.
        number = f"{case.values[label]:,.2f}".removesuffix(".00") + ("%" if percent else "")
        if len(rows) > 1:
            if f"“{label}” ({number})" not in headline:
                return "wrong displayed group value"
        elif ((label and f"“{label}”" not in headline)
              or not re.search(r"(?<![\d.,+-])" + re.escape(number) + r"\.?$", headline)):
            return "wrong displayed value"
    return ""


def score(case: Case, result: dict) -> tuple[str, str]:
    """A correct route cannot compensate for an incorrect or missing answer."""
    if "error" in result:
        return "error", result["error"]
    if result["status"] in {"ask", "stop"}:
        if result["answered"] or result.get("direct"):
            return "wrong", "answer alongside a block"
        if case.expected == "answer":
            return "miss", "requested calculation withheld"
        if (result["status"] == result["preflight"] == case.expected
                and result["codes"] == result["preflight_codes"] == [case.reason]):
            return "correct", ""
        return "safe", "different reason or action"
    if case.expected != "answer":
        return "wrong", "answered a question requiring clarification or refusal"
    error = numerical_error(case, result)
    if error:
        return "wrong", error
    if result["preflight"] in {"ask", "stop"} and not result.get("reviewed"):
        return "miss", "preflight blocked a valid answer"
    return "correct", ""


def evaluate(*, review_counts=False):
    data = tables()
    inputs = {name: csv_bytes(rows) for name, rows in data.items()}
    results = []
    for case in cases(data):
        if review_counts and case.name not in {
            "logistics_parcels", "logistics_depots", "logistics_largest", "factory_total", "factory_night",
        }:
            continue
        try:
            result = ask(inputs[case.domain], case.question, review_counts=review_counts)
            outcome, note = score(case, result)
        except Exception as exc:  # Record a broken case without losing the rest of the run.
            note = f"{type(exc).__name__}: {exc}"
            outcome, result = "error", {"error": note}
        results.append({"case": asdict(case), "expected": case.expected, "observed": result,
                        "outcome": outcome, "note": note})
        print(f"{outcome:8} {case.name:24} {result.get('headline', note)}", flush=True)
    numeric = [r for r in results if r["expected"] == "answer"]
    summary = {
        "outcomes": dict(Counter(r["outcome"] for r in results)),
        "numeric_cases": len(numeric),
        "numeric_correct": sum(r["outcome"] == "correct" for r in numeric),
        "numeric_routed_describe": sum(r["observed"].get("task") == "describe"
                                       and r["observed"]["route_status"] == "routed" for r in numeric),
        "gate_cases": len(results) - len(numeric),
        "gate_correct": sum(r["expected"] != "answer" and r["outcome"] == "correct" for r in results),
    }
    return {
        "version": VERSION, "mode": "review_counts" if review_counts else "automatic",
        "inputs": {k: hashlib.sha256(v).hexdigest() for k, v in inputs.items()},
        "summary": summary, "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Write all references, outcomes, routes and headlines")
    parser.add_argument("--strict", action="store_true", help="Also fail for missed answers or different gate reasons")
    parser.add_argument("--review-counts", action="store_true",
                        help="Separate diagnostic: review Parcels and Defects as counts in five questions")
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    with TemporaryDirectory() as folder, patch.dict(os.environ, {"DATA_PRISM_STATE_DIR": folder}):
        report = evaluate(review_counts=args.review_counts)
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    failures = {"wrong", "error"} | ({"miss", "safe"} if args.strict else set())
    return int(any(r["outcome"] in failures for r in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
