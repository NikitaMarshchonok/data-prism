"""Audit every frozen reference independently. CI does not replay the 200 web requests."""

from collections import Counter, defaultdict
from copy import deepcopy
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from statistics import mean, median, quantiles
from tempfile import TemporaryDirectory
import unittest

from evaluate_business_exam_v3 import grade
from evaluate_business_exam_v4 import LOCK, ORIGINAL_LOCK, failed, frozen, rescore_first, summarize, write_new
from evaluation import business_exam_v1, business_exam_v2, business_exam_v3
from evaluation.business_exam_v4 import CAPACITY, DOMAINS, EVENTS, FLOWS, LIMITS, SERVICES, VERSION
from vibedash.cross_domain_cases import cases as development_cases, tables as development_tables


def split(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key] if key else ""].append(r)
    return groups


def calc(rows, fn=len, group=None):
    values, parts = {}, {}
    for label, bucket in split(rows, group).items():
        result = fn(bucket)
        if isinstance(result, tuple):
            n, d, factor = result
            parts[label] = [n, d]
            result = factor * n / d
        values[label] = result
    return values, parts, len(rows)


def total(rows, key):
    return sum(r[key] for r in rows)


def pct(rows, column, p):
    return quantiles([r[column] for r in rows], n=100, method="inclusive")[p - 1]


def answers(domain, rows):
    if domain in FLOWS:
        key, group, levels, kind, kinds, _, _, qty = FLOWS[domain]
        a, b, c = levels.split()
        _, y, z = kinds.split()
        yield calc(rows, lambda g: total(g, qty), group)
        yield calc([r for r in rows if r[group] == a and r[kind] == y], lambda g: total(g, "Revenue"))
        yield calc([r for r in rows if r[qty] >= 80 and r["Revenue"] < 350])
        yield calc([r for r in rows if r[kind] == z], lambda g: len({r[key] for r in g}))
        yield calc([r for r in rows if r[group] == b], lambda g: pct(g, qty, 90))
        yield calc(rows, lambda g: (total([r for r in g if r[group] == c], "Revenue"), total(g, "Revenue"), 100))
        yield calc(rows, lambda g: total(g, "Revenue") - total(g, "Cost"), kind)
        yield calc(rows, lambda g: sum(total(h, qty) > 300 for h in split(g, key).values()))
    elif domain in CAPACITY:
        key, group, levels, a, b, hits, size = CAPACITY[domain]
        x, y, z = levels.split()
        yield calc(rows, lambda g: mean(r[b] for r in g), group)
        yield calc([r for r in rows if r[group] == x and r["Date"].startswith("2026-08")], lambda g: total(g, a))
        yield calc(rows, lambda g: len(split(g, key)), group)
        yield calc([r for r in rows if r[group] == z], lambda g: pct(g, hits, 75))
        yield calc(rows, lambda g: total(g, a) + total(g, b), group)
        yield calc(rows, lambda g: (total(g, hits), total(g, size), 100), group)
        yield calc(rows, lambda g: sum(total(h, hits) / total(h, size) > .5 for h in split(g, key).values()))
        yield calc([r for r in rows if r[group] == y and r[hits] / r[size] > .5])
    elif domain in SERVICES:
        key, group, levels, kind, kinds, qty = SERVICES[domain]
        limit = LIMITS[domain]
        yield calc(rows, lambda g: max(r[qty] for r in g), kind)
        yield calc([r for r in rows if r[kind] == kinds.split()[1]], lambda g: median(r["Cost"] for r in g))
        yield calc(rows, lambda g: (sum(r[qty] > 120 for r in g), len(g), 100), group)
        yield calc(rows, lambda g: (total(g, "Cost"), total(g, qty), 1))
        yield calc([r for r in rows if r[group] == levels.split()[2]], lambda g: total(g, "Amount") - total(g, "Cost"))
        bills = [[r["Amount"] for r in h] for h in split(rows, key).values()]
        yield calc(rows, lambda _: sum(sum(v > limit for v in b) >= 2 for b in bills))
        yield calc(rows, lambda _: sum(sum(b) > 2 * limit for b in bills))
        yield calc(rows, lambda _: sum(mean(b) > limit for b in bills))
    else:
        key, entry, action, reversal, group, levels = EVENTS[domain]
        starts = [r for r in rows if r["EventType"] == entry]
        actions = [r for r in rows if r["EventType"] == action]
        august = [r for r in actions if r["EventDate"].startswith("2026-08")]
        yield calc(starts, len, group)
        yield calc(august, lambda g: len({r[key] for r in g}))
        yield calc([r for r in actions if r[group] == levels.split()[1]], lambda g: total(g, "Amount"))

        def conversion(base, success):
            fractions, parts = {}, {}
            for label, ids in base.items():
                parts[label] = [len(ids & success), len(ids)]
                fractions[label] = 100 * len(ids & success) / len(ids)
            eligible = set.union(*base.values())
            return fractions, parts, sum(r[key] in eligible for r in rows)

        july = [r for r in starts if r["EventDate"].startswith("2026-07")]
        converted = {r[key] for r in august}
        yield conversion({"": {r[key] for r in july}}, converted)
        yield conversion({k: {r[key] for r in h} for k, h in split(july, group).items()}, converted)
        buyers = split(actions, key)
        repeat = {k for k, h in buyers.items() if len(h) >= 2}
        yield conversion({"": {r[key] for r in rows}}, repeat)
        if action == "Purchase":
            yield conversion({"": set(buyers)}, repeat)
            returned = {r[key] for r in rows if r["EventType"] == reversal
                        and any(p["EventDate"] < r["EventDate"] and p["ProductID"] == r["ProductID"]
                                for p in buyers.get(r[key], []))}
            yield calc(rows, lambda _: len(returned))
        else:
            yield calc(rows, lambda _: len(repeat))
            yield calc(actions, lambda _: sum(total(h, "Amount") > 700 for h in buyers.values()))


class BusinessExamV4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs, manifest = frozen()
        cls.cases = manifest["cases"]
        cls.digests = manifest["inputs"]

    def test_fresh_questions_and_balanced_design(self):
        def normalize(s):
            return re.sub(r"\W+", "", s.casefold())

        prior = {normalize(c.question) for c in development_cases(development_tables())}
        for previous in (business_exam_v1, business_exam_v2, business_exam_v3):
            self.assertTrue(set(DOMAINS).isdisjoint(previous.DOMAINS))
            old, manifest = previous.prepare()
            self.assertTrue(set(self.inputs.values()).isdisjoint(old.values()))
            prior.update(normalize(c[k]) for c in manifest["cases"] for k in ("question", "alternate") if k in c)
        self.assertEqual(len(set(DOMAINS)), 20)
        self.assertEqual(len(self.cases), 200)
        self.assertEqual(len({c["name"] for c in self.cases}), 200)
        self.assertEqual(len({normalize(c["question"]) for c in self.cases} - prior), 200)
        for d in DOMAINS:
            cases = [c for c in self.cases if c["domain"] == d]
            self.assertEqual(Counter(c["style"] for c in cases), dict(direct=4, natural=4, control=2))
            self.assertEqual(Counter(c["language"] for c in cases), dict(en=8, ru=2))
            self.assertEqual(Counter(c["expected"] for c in cases), dict(answer=8, ask=1, stop=1))
            self.assertEqual(hashlib.sha256(self.inputs[d]).hexdigest(), self.digests[d])

    def test_sql_against_independent_calculations_on_exported_csv(self):
        for d, raw in self.inputs.items():
            rows = [{k: int(v) if v.isdigit() else v for k, v in r.items()}
                    for r in csv.DictReader(io.StringIO(raw.decode()))]
            cases = [c for c in self.cases if c["domain"] == d and c["expected"] == "answer"]
            for case, (values, parts, used) in zip(cases, answers(d, rows), strict=True):
                with self.subTest(name=case["name"]):
                    self.assertEqual(case["used"], used)
                    self.assertGreater(used, 0)
                    self.assertEqual(case["parts"], parts)
                    self.assertEqual(case["values"].keys(), values.keys())
                    for k, v in values.items():
                        self.assertAlmostEqual(case["values"][k], v, places=9)
            if d in SERVICES:
                self.assertEqual(len({c["values"][""] for c in cases[-3:]}), 3)
            if d in ("floristry", "sportswear"):
                self.assertGreater(cases[5]["parts"][""][1], cases[6]["parts"][""][1])
                self.assertEqual(cases[5]["parts"][""][0], cases[6]["parts"][""][0])

    def test_recorded_run_can_be_regraded(self):
        path = Path(__file__).resolve().parents[1] / "evaluation" / "business_exam_v4_first.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((report["version"], report["lock"]), (VERSION, ORIGINAL_LOCK))
        self.assertTrue(report["source_unchanged"])
        self.assertIn("src/audience_questions.py", report["product_files"])
        inputs, original = frozen(original=True)
        self.assertEqual(inputs, self.inputs)
        before = original["cases"]
        self.assertEqual(report["summary"], summarize(report["results"], before))
        self.assertEqual(report["summary"]["overall"], dict(correct=100, miss=99, wrong=1))
        self.assertTrue(failed(report["summary"], strict=False))
        changed = {}
        for case, revised, record in zip(before, self.cases, report["results"], strict=True):
            with self.subTest(name=case["name"]):
                self.assertEqual(grade(case, record["observed"]), (record["outcome"], record["note"]))
                if case != revised:
                    changed[case["name"]] = (case["used"], revised["used"])
                    self.assertEqual(dict(case, used=revised["used"], sql=revised["sql"]), revised)
        self.assertEqual(changed, dict(music_streaming_08=(189, 120), real_estate_08=(196, 128),
                                       clinical_research_08=(168, 99)))
        stats = rescore_first()
        self.assertEqual(stats["overall"], dict(correct=101, miss=99))
        self.assertEqual(stats["style"]["natural"], dict(correct=3, miss=77))
        self.assertFalse(failed(stats, strict=False))
        self.assertTrue(failed(stats, strict=True))

    def test_population_and_verification_are_required_even_if_the_headline_matches(self):
        path = Path(__file__).resolve().parents[1] / "evaluation" / "business_exam_v4_first.json"
        results = json.loads(path.read_text(encoding="utf-8"))["results"]
        case, record = next((c, r) for c, r in zip(self.cases, results, strict=True) if c["name"] == "floristry_04")
        observed = record["observed"]
        self.assertEqual(grade(case, observed), ("correct", ""))
        damaged = deepcopy(observed)
        damaged["direct"]["rows"][0]["denominator"] += 1
        self.assertEqual(grade(case, damaged)[0], "wrong")
        self.assertEqual(grade(case, dict(observed, notice=False))[0], "unverified")
        self.assertEqual(grade(case, dict(observed, rechecked=False))[0], "unverified")
        self.assertEqual(grade(case, dict(observed, headline="Other finding: 42."))[0], "wrong")

    def test_separate_wording_probes_use_identical_targets(self):
        folder = Path(__file__).resolve().parents[1] / "evaluation"
        report = json.loads((folder / "business_exam_v4_wording.json").read_text(encoding="utf-8"))
        first = json.loads((folder / "business_exam_v4_first.json").read_text(encoding="utf-8"))
        original = {r["name"]: r["outcome"] for r in first["results"]}
        self.assertEqual(report["lock"], LOCK)
        self.assertTrue(report["same_sources"])
        self.assertEqual(Counter(r["outcome"] for r in report["results"]), dict(correct=18, miss=2))
        for d, r in zip(DOMAINS, report["results"], strict=True):
            c = next(c for c in self.cases if c["domain"] == d and c["style"] == "natural")
            self.assertEqual((r["name"], r["prompt"]), (c["name"], c["question"]))
            self.assertEqual(r["original"], original[c["name"]])
            self.assertEqual(r["original"], "miss")
            self.assertNotEqual(r["explicit"], r["prompt"])
            self.assertEqual(grade(dict(c, question=r["explicit"]), r["observed"]), (r["outcome"], r["note"]))

    def test_existing_reports_cannot_be_overwritten(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "exam.json"
            write_new(path, {"original": True})
            with self.assertRaises(FileExistsError):
                write_new(path, {})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"original": True})
