"""Validate the unseen exam and its answer key without running the 100 web uploads in CI."""

import hashlib
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, quantiles
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluate_business_exam import score
from evaluate_business_exam_v2 import LOCK, frozen, summarize, write_new
from evaluation.business_exam_v1 import SKILLS, fingerprint, prepare as prepare_v1
from evaluation.business_exam_v2 import DOMAINS, VERSION, tables
from vibedash.cross_domain_cases import cases as development_cases, tables as development_tables


def grouped(rows, key, reduce):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return {name: reduce(group) for name, group in groups.items()}


def highest(values, *, lowest=False):
    boundary = (min if lowest else max)(values.values())
    return {name: v for name, v in values.items() if v == boundary}


def total(rows, key):
    return sum(r[key] for r in rows)


def distinct(rows, key):
    return len({r[key] for r in rows})


def pct(rows, key, p):
    return quantiles([r[key] for r in rows if r[key] is not None], n=100, method="inclusive")[p - 1]


class BusinessExamV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs, cls.manifest = frozen()
        cls.cases = cls.manifest["cases"]
        cls.records = tables()
        cls.lookup = {c["name"]: c for c in cls.cases}

    def test_locked_sources_and_new_population(self):
        self.assertEqual(LOCK, "6755d3d06df8ff7ccaaa4f7f3b5ce156bcba0c2e1097ee242654512c9ce7111a")
        self.assertEqual(fingerprint(self.manifest), LOCK)
        self.assertEqual(len(self.lookup), 100)
        self.assertEqual(sum(map(len, self.records.values())), 1767)
        prior = {c["question"].casefold() for c in prepare_v1()[1]["cases"]}
        prior |= {c.question.casefold() for c in development_cases(development_tables())}
        self.assertEqual(len({c["question"].casefold() for c in self.cases} - prior), 100)
        for sector in DOMAINS:
            rows = [c for c in self.cases if c["domain"] == sector]
            self.assertEqual(Counter(c["skill"] for c in rows), Counter(SKILLS))
            self.assertEqual(Counter(c["style"] for c in rows), {"direct": 4, "natural": 4, "control": 2})
            self.assertEqual(Counter(c["language"] for c in rows), {"en": 8, "ru": 2})
            self.assertEqual(Counter(c["expected"] for c in rows), {"answer": 8, "ask": 1, "stop": 1})
            self.assertEqual(hashlib.sha256(self.inputs[sector]).hexdigest(), self.manifest["inputs"][sector])

    def compare(self, domain, *answers):
        self.assertEqual(len(answers), 8)
        for index, expected in enumerate(answers, 1):
            key = f"{domain}_{index:02}"
            with self.subTest(case=key):
                expected = expected if isinstance(expected, dict) else {"": expected}
                reference = self.lookup[key]
                self.assertEqual(reference["values"].keys(), expected.keys())
                for label, number in expected.items():
                    self.assertAlmostEqual(reference["values"][label], number, delta=1e-8)
                for label, (num, den) in reference["parts"].items():
                    self.assertGreater(den, 0)
                    self.assertAlmostEqual(expected[label], num / den * 100)

    def test_check_every_sql_result_against_python_arithmetic(self):
        h = self.records["hotels"]
        self.compare("hotels",
                     grouped(h, "Hotel", lambda g: total(g, "RoomRevenue")),
                     sum(r["RoomRevenue"] for r in h if r["Hotel"] == "Port" and r["CheckIn"][5:7] == "10"),
                     sum(r["Source"] == "Direct" and r["Nights"] >= 5 for r in h),
                     distinct([r for r in h if r["Hotel"] == "Dune"], "GuestID"),
                     grouped(h, "Source", lambda g: pct(g, "Nights", 90)),
                     100 * sum(r["RoomRevenue"] for r in h if r["Source"] == "Agency") / total(h, "RoomRevenue"),
                     grouped(h, "Hotel", lambda g: total(g, "RoomRevenue") - total(g, "Commission")),
                     highest(grouped(h, "Hotel", lambda g: total(g, "RoomRevenue") / total(g, "Nights"))))
        t = self.records["telecom"]
        towers = grouped([r for r in t if r["Date"][5:7] == "10"], "TowerID", lambda g: total(g, "Calls"))
        self.compare("telecom",
                     highest(grouped(t, "District", lambda g: total(g, "Calls"))),
                     median(r["LatencyMs"] for r in t if r["Network"] == "LTE" and r["Date"][5:7] == "09"),
                     sum(r["Dropped"] >= 5 and r["LatencyMs"] < 50 for r in t),
                     grouped([r for r in t if r["Network"] == "NR"], "District", lambda g: distinct(g, "TowerID")),
                     pct([r for r in t if r["District"] == "Pier"], "LatencyMs", 95),
                     100 * mean(r["DropRate"] >= .05 for r in t),
                     100 * total(t, "Dropped") / total(t, "Calls"),
                     sum(v > 1200 for v in towers.values()))
        e = self.records["energy"]
        self.compare("energy",
                     grouped(e, "Site", lambda g: max(r["GeneratedKWh"] for r in g)),
                     sum(r["ExportedKWh"] for r in e if r["Site"] == "Mesa" and r["Date"][5:7] == "10"),
                     sum(r["OutageMinutes"] > 0 and r["Site"] == "Ridge" for r in e),
                     distinct([r for r in e if r["OutageMinutes"] > 30], "MeterID"),
                     pct([r for r in e if r["Site"] == "Cliff"], "ExportedKWh", 75),
                     grouped(e, "Site", lambda g: 100 * mean(r["GeneratedKWh"] < r["TargetKWh"] for r in g)),
                     total(e, "GeneratedKWh") - total(e, "ExportedKWh"),
                     highest(grouped(e, "Site", lambda g: 100 * total(g, "ExportedKWh") / total(g, "GeneratedKWh"))))
        exams = self.records["education"]
        grades = [r for r in exams if r["Score"] is not None]
        passes = Counter(r["StudentID"] for r in grades if r["Score"] >= r["PassMark"])
        self.compare("education",
                     grouped(grades, "Subject", lambda g: mean(r["Score"] for r in g)),
                     sum(r["StudyHours"] for r in exams if r["Campus"] == "Valley" and r["Subject"] == "Math"),
                     len(exams) - len(grades),
                     distinct([r for r in exams if r["ExamDate"][5:7] == "10"], "StudentID"),
                     grouped(grades, "Campus", lambda g: pct(g, "Score", 25)),
                     100 * sum(passes.values()) / len(grades),
                     grouped(grades, "Subject", lambda g: mean(r["Score"] - r["PassMark"] for r in g)),
                     sum(n >= 2 for n in passes.values()))
        claims = self.records["insurance"]
        paid = [r for r in claims if r["Status"] == "Paid"]
        unique = list({r["ClaimID"]: r for r in paid}.values())
        self.assertLess(len(unique), len(paid))
        self.compare("insurance",
                     grouped(claims, "Line", lambda g: median(r["Reserve"] for r in g)),
                     mean(r["Payout"] for r in paid if r["Line"] == "Auto" and r["FiledDate"][5:7] == "09"),
                     sum(r["DelayDays"] > 42 and r["Status"] == "Open" for r in claims),
                     distinct([r for r in claims if r["Line"] == "Home" and r["Status"] == "Open"], "PolicyID"),
                     pct(paid, "DelayDays", 80),
                     100 * mean(r["Status"] == "Open" for r in claims if r["Line"] == "Travel"),
                     total(unique, "Payout"), grouped(unique, "Line", lambda g: median(r["Payout"] for r in g)))
        flights = self.records["aviation"]
        local = [r for r in flights if r["Service"] == "Local"]
        self.compare("aviation",
                     highest(grouped(flights, "Hub", lambda g: total(g, "Boarded"))),
                     median(r["TaxiMinutes"] for r in flights if r["Hub"] == "ATH" and r["Date"][5:7] == "10"),
                     sum(r["Service"] == "International" and r["DelayMinutes"] >= 15 and r["Hub"] == "LIS" for r in flights),
                     grouped(local, "Hub", lambda g: distinct(g, "AircraftID")), pct(local, "TaxiMinutes", 90),
                     100 * mean(r["DelayMinutes"] < 0 for r in flights),
                     total(flights, "Seats") - total(flights, "Boarded"),
                     highest(grouped(flights, "Hub", lambda g: 100 * total(g, "Boarded") / total(g, "Seats")), lowest=True))
        books = self.records["publishing"]
        leaf = [r for r in books if r["Imprint"] == "Leaf"]
        self.compare("publishing",
                     grouped(books, "Imprint", lambda g: total(g, "GrossRevenue")),
                     sum(r["Royalty"] for r in books if r["Imprint"] == "Ink" and r["Format"] == "Paperback"),
                     sum(r["Returns"] / r["Printed"] > .15 for r in books),
                     distinct([r for r in books if r["Format"] == "Hardback"], "TitleID"),
                     grouped(books, "Format", lambda g: pct(g, "Printed", 60)),
                     100 * total(leaf, "Returns") / total(leaf, "Printed"),
                     grouped(books, "Imprint", lambda g: total(g, "Printed") - total(g, "Returns")),
                     highest(grouped(books, "TitleID", lambda g: total(g, "GrossRevenue"))))
        work = self.records["construction"]
        september = [r for r in work if r["Date"][5:7] == "09"]
        ruby = [r for r in work if r["Crew"] == "Ruby"]
        balances = grouped(work, "ProjectID", lambda g: total(g, "Cost") - total(g, "Budget"))
        self.compare("construction",
                     highest(grouped(work, "Phase", lambda g: mean(r["Cost"] for r in g))),
                     sum(r["LaborHours"] for r in ruby if r["Date"][5:7] == "10"),
                     grouped(work, "Phase", lambda g: sum(r["Cost"] > r["Budget"] for r in g)),
                     distinct([r for r in work if r["Crew"] == "Slate" and r["Phase"] == "Build"], "ProjectID"),
                     pct(ruby, "Cost", 95),
                     100 * sum(r["Cost"] for r in september if r["Phase"] == "Finish") / total(september, "Cost"),
                     mean(r["Cost"] - r["Budget"] for r in work if r["Cost"] > r["Budget"]),
                     sum(x > 0 for x in balances.values()))
        orders = self.records["restaurants"]
        dinner = [r for r in orders if r["Shift"] == "Dinner"]
        self.compare("restaurants",
                     grouped(orders, "Dish", lambda g: mean(r["FoodCost"] for r in g)),
                     sum(r["Sales"] for r in dinner if r["Branch"] == "Lime" and r["Date"][5:7] == "09"),
                     sum(r["Dish"] in {"Pasta", "Pizza"} and r["Quantity"] >= 4 for r in orders),
                     distinct([r for r in orders if r["Branch"] == "Oak" and r["Dish"] == "Soup"], "CheckID"),
                     median(r["Sales"] for r in dinner),
                     grouped(orders, "Shift", lambda g: 100 * mean(r["Quantity"] >= 5 for r in g)),
                     grouped(orders, "Dish", lambda g: total(g, "Sales") - total(g, "FoodCost")),
                     grouped(orders, "Branch", lambda g: mean(grouped(g, "CheckID", lambda v: total(v, "Sales")).values())))
        shows = self.records["cinema"]
        sept = [r for r in shows if r["Date"][5:7] == "09"]
        self.assertEqual(max(grouped(shows, "ShowID", lambda g: distinct(g, "TicketRevenue")).values()), 2)
        self.compare("cinema",
                     grouped(shows, "Genre", lambda g: max(r["ScreenMinutes"] for r in g)),
                     sum(r["SnackRevenue"] for r in sept if r["Theater"] == "West"),
                     sum(r["Genre"] == "Comedy" and r["Sold"] >= 100 for r in shows),
                     grouped(shows, "Theater", lambda g: distinct(g, "FilmID")),
                     pct([r for r in shows if r["Genre"] == "Drama"], "Sold", 85),
                     100 * mean(r["Sold"] < r["Seats"] / 2 for r in shows if r["Date"][5:7] == "10"),
                     grouped(shows, "Genre", lambda g: 100 * total(g, "Sold") / total(g, "Seats")),
                     highest(grouped(sept, "Theater", lambda g: total(g, "SnackRevenue") / total(g, "Sold"))))

    def test_fingerprint_order_and_exclusive_output(self):
        with patch("evaluate_business_exam_v2.prepare", return_value=(self.inputs, dict(self.manifest, cases=[]))):
            with self.assertRaises(ValueError):
                frozen()
        with self.assertRaises(ValueError):
            summarize([], self.cases)
        with self.assertRaises(ValueError):
            summarize([{"name": "other"}], self.cases[:1])
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "run.json"
            write_new(output, {"test": True})
            with self.assertRaises(FileExistsError):
                write_new(output, {})
            self.assertEqual(json.loads(output.read_text()), {"test": True})

    def test_original_observation_can_be_rescored_offline(self):
        raw = (Path(__file__).resolve().parents[1] / "evaluation" / "business_exam_v2_first.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "425d4a54dc8d0cc095b59bc39e70af9ece8d2334a8a110a2554058cb41e6b92f")
        report = json.loads(raw)
        self.assertEqual((report["version"], report["lock"]), (VERSION, LOCK))
        self.assertEqual(summarize(report["results"], self.cases), report["summary"])
        for case, row in zip(self.cases, report["results"], strict=True):
            with self.subTest(case=case["name"]):
                observed = row["observed"]
                self.assertFalse(observed["reviewed"])
                self.assertEqual(score(case, observed), (row["outcome"], row["note"]))
                if row["note"] == "currency mismatch":
                    # Verify that no additional arithmetic error is hidden by the first failed check.
                    self.assertEqual(observed["direct"]["unit"], "number")
                    check = dict(observed, direct=dict(observed["direct"], unit="currency"))
                    self.assertEqual(score(case, check), ("correct", ""))
