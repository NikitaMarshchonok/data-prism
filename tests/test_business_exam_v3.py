"""Verify the frozen questions, SQL keys and recorded first run without replaying HTTP in CI."""

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from statistics import mean, median, quantiles
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from evaluate_business_exam_v3 import LOCK, clarify, frozen, grade, summary, write_new
from evaluation import business_exam_v1, business_exam_v2
from evaluation.business_exam_v3 import DOMAINS, VERSION, tables
from vibedash.cross_domain_cases import cases as development_cases, tables as development_tables


def split(rows, field):
    groups = defaultdict(list)
    for record in rows:
        groups[getattr(record, field) if field else ""].append(record)
    return groups


def calc(rows, metric=len, group=None, rank=None):
    values, parts = {}, {}
    for name, bucket in split(rows, group).items():
        value = metric(bucket)
        if isinstance(value, tuple):
            num, den, scale = value
            parts[name] = [num, den]
            value = num / den * scale
        values[name] = value
    if rank:
        best = rank(values.values())
        values = {k: v for k, v in values.items() if v == best}
        parts = {k: v for k, v in parts.items() if k in values}
    return values, parts, len(rows)


def count_ids(rows, key, qualifies):
    return sum(qualifies(g) for g in split(rows, key).values())


def percentile(xs, level):
    return quantiles(list(xs), n=100, method="inclusive")[level - 1]


class BusinessExamV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs, cls.manifest = frozen()
        cls.cases = cls.manifest["cases"]
        cls.data = {d: [SimpleNamespace(**row) for row in rows] for d, rows in tables().items()}

    def test_new_and_balanced(self):
        self.assertEqual(LOCK, "0921dcbc826dfa667488f3d34e88569e9402b060b2206a66a4c3607a4da064cd")
        self.assertEqual(len(DOMAINS), 15)
        prior = {case.question.casefold() for case in development_cases(development_tables())}
        for previous in (business_exam_v1, business_exam_v2):
            self.assertTrue(set(DOMAINS).isdisjoint(previous.DOMAINS))
            old, manifest = previous.prepare()
            self.assertTrue(set(self.inputs.values()).isdisjoint(old.values()))
            prior.update(c["question"].casefold() for c in manifest["cases"])
        self.assertEqual(len({c["name"] for c in self.cases}), 150)
        self.assertEqual(len({c["question"].casefold() for c in self.cases} - prior), 150)
        for domain in DOMAINS:
            cases = [c for c in self.cases if c["domain"] == domain]
            self.assertEqual(len(self.data[domain]), 156)
            self.assertEqual([c["skill"] for c in cases], list(business_exam_v1.SKILLS))
            self.assertEqual(Counter(c["style"] for c in cases), dict(direct=4, natural=4, control=2))
            self.assertEqual(Counter(c["language"] for c in cases), dict(en=8, ru=2))
            self.assertEqual(Counter(c["expected"] for c in cases), dict(answer=8, ask=1, stop=1))
            self.assertEqual(hashlib.sha256(self.inputs[domain]).hexdigest(), self.manifest["inputs"][domain])

    def test_untouched_baseline_and_separate_diagnostics(self):
        path = Path(__file__).resolve().parents[1] / "evaluation" / "business_exam_v3_first.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((report["version"], report["lock"]), (VERSION, LOCK))
        results, probes = report["results"], report["diagnostics"]
        self.assertEqual(report["summary"], summary(results, self.cases, probes))
        self.assertEqual(report["summary"]["overall"], dict(correct=88, miss=60, unverified=2))
        self.assertEqual(report["summary"]["numerical"], dict(correct=58, miss=60, unverified=2))
        self.assertEqual(report["summary"]["controls"], dict(correct=30))
        self.assertEqual(report["summary"]["diagnostics"],
                         dict(alternate=dict(correct=6, miss=9), reply=dict(correct=15)))
        for key in ("alternate", "reply"):
            self.assertEqual([r["name"] for r in probes[key]], [c["name"] for c in self.cases if key in c])
            self.assertEqual(len(probes[key]), 15)
        lookup = {c["name"]: c for c in self.cases}
        for record in results + probes["alternate"]:
            case = lookup[record["name"]]
            self.assertEqual(grade(case, record["observed"]), (record["outcome"], record["note"]))
        for record in probes["reply"]:
            case, trace = lookup[record["name"]], record["observed"]
            if record["outcome"] == "correct":
                self.assertIn(case["reply"], trace["offered"])
                self.assertEqual(trace["code"], case["reason"])
                self.assertTrue(trace["check"]["rechecked"])
                self.assertEqual(trace["preview"]["headline"], trace["report"]["headline"])
                self.assertEqual(grade(dict(case, **case["continuation"]), trace["report"]), ("correct", ""))

        # A plausible headline cannot override damaged evidence or a missing recheck.
        changed = deepcopy(results[0]["observed"])
        changed["notice"] = False
        self.assertEqual(grade(self.cases[0], changed)[0], "unverified")
        changed["notice"] = True
        changed["direct"]["rows"][0]["value"] += 1
        self.assertEqual(grade(self.cases[0], changed)[0], "wrong")
        with TemporaryDirectory() as folder:
            target = Path(folder) / "run.json"
            write_new(target, report)
            with self.assertRaises(FileExistsError):
                write_new(target, {})

    def test_web_probe_offers_and_uses_a_real_choice(self):
        case = self.cases[8]
        trace, outcome, note = clarify(self.inputs[case["domain"]], case)
        self.assertIn(case["reply"], trace["offered"])
        self.assertEqual((outcome, note), ("correct", ""), trace)

    def check(self, domain, *calculations):
        cases = [c for c in self.cases if c["domain"] == domain and c["expected"] != "stop"]
        for case, (values, parts, count) in zip(cases, calculations, strict=True):
            with self.subTest(name=case["name"]):
                key = case.get("continuation", case)
                self.assertEqual(key["values"].keys(), values.keys())
                self.assertEqual(key["used"], count)
                self.assertEqual(key["parts"], parts)
                for label, value in values.items():
                    self.assertAlmostEqual(key["values"][label], value, delta=1e-8)

    def test_two_date_tables(self):
        a = self.data["agriculture"]
        self.check("agriculture",
            calc(a, lambda g: sum(x.HarvestKg for x in g), "Farm"),
            calc([x for x in a if x.Farm == "Vale" and x.Crop == "Pear"], lambda g: sum(x.Revenue for x in g)),
            calc([x for x in a if x.HarvestKg >= 500 and x.RejectedKg < 30]),
            calc([x for x in a if x.Farm == "Cedar" and x.Crop == "Apple"], lambda g: len({x.GrowerID for x in g})),
            calc(a, lambda g: percentile((x.RejectedKg for x in g), 90), "Crop"),
            calc(a, lambda g: (sum(x.HarvestKg for x in g if x.Farm == "Orchard"), sum(x.HarvestKg for x in g), 100)),
            calc(a, lambda g: sum(x.HarvestKg for x in g) - sum(x.RejectedKg for x in g), "Crop"),
            calc(a, lambda g: count_ids(g, "GrowerID", lambda b: sum(x.HarvestKg for x in b) > 1500)),
            calc([x for x in a if x.SaleDate[5:7] == "04"], lambda g: sum(x.Revenue for x in g)))
        a = self.data["repair"]
        self.check("repair",
            calc(a, lambda g: sum(x.Revenue for x in g), "Garage", max),
            calc([x for x in a if x.Service == "Engine"], lambda g: median(x.PartsCost for x in g)),
            calc([x for x in a if x.Service == "Brakes" and x.LaborMinutes > 120 and x.WaitMinutes >= 20]),
            calc(a, lambda g: len({x.VehicleID for x in g}), "Garage"),
            calc([x for x in a if x.Garage == "Hill"], lambda g: percentile((x.WaitMinutes for x in g), 95)),
            calc(a, lambda g: (sum(x.LaborMinutes > 180 for x in g), len(g), 100), "Service"),
            calc(a, lambda g: sum(x.Revenue - x.PartsCost for x in g), "Garage"),
            calc([x for x in a if x.Garage == "Bay"], lambda g: count_ids(g, "VehicleID", lambda b: sum(x.Revenue for x in b) > 1200)),
            calc([x for x in a if x.ClosedDate[5:7] == "05"], lambda g: mean(x.LaborMinutes for x in g)))
        a = self.data["coworking"]
        self.check("coworking",
            calc(a, lambda g: mean(x.Hours for x in g), "Plan"),
            calc([x for x in a if x.Plan == "Team" and x.Site == "Tower"], lambda g: sum(x.Revenue for x in g)),
            calc([x for x in a if x.Hours >= 6 and x.Site == "Quay"]),
            calc([x for x in a if x.Plan == "Flex"], lambda g: len({x.CompanyID for x in g})),
            calc(a, lambda g: percentile((x.UsedSeats for x in g), 75), "Site"),
            calc(a, lambda g: (sum(x.Revenue for x in g if x.Plan == "Solo"), sum(x.Revenue for x in g), 100)),
            calc(a, lambda g: (sum(x.UsedSeats for x in g), sum(x.Seats for x in g), 100), "Site"),
            calc(a, lambda g: count_ids(g, "CompanyID", lambda b: sum(x.UsedSeats for x in b) / sum(x.Seats for x in b) > .6)),
            calc([x for x in a if x.BookingDate[5:7] == "04"], lambda g: median(x.Hours for x in g)))
        a = self.data["museums"]
        self.check("museums",
            calc(a, lambda g: sum(x.Visitors for x in g), "Museum"),
            calc([x for x in a if x.Museum == "Art" and x.Audience == "School"], lambda g: sum(x.TicketRevenue for x in g)),
            calc([x for x in a if x.Visitors < x.Tickets]),
            calc(a, lambda g: len({x.OrganizerID for x in g}), "Audience"),
            calc([x for x in a if x.Museum == "Science"], lambda g: percentile((x.Visitors for x in g), 80)),
            calc(a, lambda g: (sum(x.Visitors >= 100 for x in g), len(g), 100)),
            calc(a, lambda g: (sum(x.Cost for x in g), sum(x.Visitors for x in g), 1), "Museum"),
            calc(a, lambda g: count_ids(g, "OrganizerID", lambda b: sum(x.Visitors for x in b) > 300), "Museum"),
            calc([x for x in a if x.VisitDate[5:7] == "05"], lambda g: sum(x.Visitors for x in g)))
        a = self.data["recycling"]
        self.check("recycling",
            calc(a, lambda g: median(x.LoadKg for x in g), "Material"),
            calc([x for x in a if x.Material == "Glass" and x.Yard == "Mill"], lambda g: sum(x.Cost for x in g)),
            calc([x for x in a if x.RecoveredKg < 400 and x.Yard != "Cliff"]),
            calc([x for x in a if x.LoadKg > 1200], lambda g: len({x.HaulerID for x in g})),
            calc([x for x in a if x.Material == "Paper"], lambda g: percentile((x.RecoveredKg for x in g), 95)),
            calc(a, lambda g: (sum(x.Revenue for x in g if x.Material == "Metal"), sum(x.Revenue for x in g), 100)),
            calc(a, lambda g: sum(x.Revenue - x.Cost for x in g), "Yard"),
            calc(a, lambda g: (sum(x.RecoveredKg for x in g), sum(x.LoadKg for x in g), 100), "Yard", max),
            calc([x for x in a if x.ProcessDate[5:7] == "05"], lambda g: sum(x.RecoveredKg for x in g)))

    def test_separate_revenue_streams(self):
        a = self.data["veterinary"]
        self.check("veterinary",
            calc(a, lambda g: mean(x.WaitMinutes for x in g), "Clinic", min),
            calc([x for x in a if x.VisitType == "Urgent" and x.Date[5:7] == "05"], lambda g: sum(x.MedicineRevenue for x in g)),
            calc([x for x in a if x.VisitType == "Urgent" and x.WaitMinutes > 30]),
            calc([x for x in a if x.Clinic == "Ash"], lambda g: len({x.PetID for x in g})),
            calc([x for x in a if x.VisitType == "Dental"], lambda g: percentile((x.Cost for x in g), 90)),
            calc(a, lambda g: (sum(x.WaitMinutes <= 15 for x in g), len(g), 100), "Clinic"),
            calc(a, lambda g: sum(x.ExamRevenue + x.MedicineRevenue for x in g), "Clinic"),
            calc(a, lambda g: count_ids(g, "PetID", lambda b: sum(x.ExamRevenue for x in b) > 400)),
            calc(a, lambda g: sum(x.ExamRevenue for x in g), "Clinic"))
        a = self.data["transit"]
        self.check("transit",
            calc(a, lambda g: max(x.DelayMinutes for x in g), "Route"),
            calc([x for x in a if x.Shift == "Late" and x.Route == "Loop"], lambda g: sum(x.FareRevenue for x in g)),
            calc([x for x in a if x.DelayMinutes >= 10 and x.Boarded > 25]),
            calc([x for x in a if x.Route == "Express" and x.Date[5:7] == "04"], lambda g: len({x.DriverID for x in g})),
            calc(a, lambda g: percentile((x.Boarded for x in g), 85), "Shift"),
            calc(a, lambda g: (sum(x.Route == "Coast" for x in g), len(g), 100)),
            calc(a, lambda g: (sum(x.Boarded for x in g), sum(x.Seats for x in g), 100), "Route"),
            calc(a, lambda g: count_ids(g, "DriverID", lambda b: sum(x.DelayMinutes > 15 for x in b) >= 2)),
            calc(a, lambda g: mean(x.FareRevenue for x in g), "Route"))
        a = self.data["legal"]
        self.check("legal",
            calc(a, lambda g: sum(x.BillableHours for x in g), "Team"),
            calc([x for x in a if x.Matter == "Lease" and x.Date[5:7] == "04"], lambda g: median(x.HourlyRevenue for x in g)),
            calc([x for x in a if x.LoggedHours > x.BillableHours]),
            calc([x for x in a if x.Matter == "Patent"], lambda g: len({x.ClientID for x in g}), "Team"),
            calc([x for x in a if x.Matter == "Dispute"], lambda g: percentile((x.FixedRevenue for x in g), 75)),
            calc(a, lambda g: (sum(x.Cost > 500 for x in g), len(g), 100), "Team"),
            calc(a, lambda g: sum(x.LoggedHours - x.BillableHours for x in g), "Team"),
            calc(a, lambda g: count_ids(g, "ClientID", lambda b: sum(x.HourlyRevenue - x.Cost for x in b) > 0)),
            calc(a, lambda g: sum(x.FixedRevenue for x in g), "Matter"))
        a = self.data["laundry"]
        self.check("laundry",
            calc(a, lambda g: mean(x.CycleMinutes for x in g), "Mode"),
            calc([x for x in a if x.Outlet == "Plaza" and x.Date[5:7] == "05"], lambda g: sum(x.WeightKg for x in g)),
            calc([x for x in a if x.PressRevenue == 0 and x.Mode == "Regular"]),
            calc([x for x in a if x.Mode == "Express" and x.Outlet == "Park"], lambda g: len({x.ClientID for x in g})),
            calc(a, lambda g: percentile((x.WeightKg for x in g), 90), "Outlet"),
            calc(a, lambda g: (sum(x.WashRevenue for x in g if x.Mode == "Express"), sum(x.WashRevenue for x in g), 100)),
            calc(a, lambda g: median(x.WashRevenue + x.PressRevenue for x in g), "Outlet"),
            calc(a, lambda g: (sum(x.Cost for x in g), sum(x.WeightKg for x in g), 1), "Outlet", min),
            calc(a, lambda g: median(x.PressRevenue for x in g), "Outlet"))
        a = self.data["recruitment"]
        self.check("recruitment",
            calc(a, lambda g: sum(x.Hires for x in g), "Office", max),
            calc([x for x in a if x.Sector == "Design"], lambda g: sum(x.Applicants for x in g)),
            calc([x for x in a if x.Applicants >= 50 and x.Hires == 1]),
            calc([x for x in a if x.Date[5:7] == "05"], lambda g: len({x.EmployerID for x in g}), "Sector"),
            calc([x for x in a if x.Office == "Pond"], lambda g: percentile((x.DaysOpen for x in g), 95)),
            calc(a, lambda g: (sum(x.PlacementRevenue for x in g if x.Sector == "IT"), sum(x.PlacementRevenue for x in g), 100)),
            calc(a, lambda g: (sum(x.Hires for x in g), sum(x.Applicants for x in g), 100), "Sector"),
            calc(a, lambda g: count_ids(g, "EmployerID", lambda b: sum(x.Hires for x in b) > 10), "Office"),
            calc([x for x in a if x.Sector == "Sales"], lambda g: sum(x.PlacementRevenue for x in g)))

    def test_category_collisions(self):
        a = self.data["fitness"]
        self.check("fitness",
            calc(a, lambda g: median(x.DurationMinutes for x in g), "Club"),
            calc([x for x in a if x.Tier == "Basic" and x.Date[5:7] == "04"], lambda g: sum(x.Revenue for x in g)),
            calc([x for x in a if x.DiscountRate >= .2 and x.DurationMinutes >= 60]),
            calc([x for x in a if x.Club == "Flow"], lambda g: len({x.MemberID for x in g})),
            calc(a, lambda g: percentile((x.Revenue for x in g), 80), "Tier"),
            calc(a, lambda g: (sum(x.DurationMinutes >= 60 for x in g), len(g), 100)),
            calc(a, lambda g: mean(x.Revenue - x.Cost for x in g), "Club"),
            calc([x for x in a if x.Date[5:7] == "05"], lambda g: count_ids(g, "MemberID", lambda b: sum(x.DurationMinutes for x in b) > 180)),
            calc([x for x in a if x.Tier == "Elite"], lambda g: sum(x.Revenue for x in g)))
        a = self.data["parking"]
        self.check("parking",
            calc(a, lambda g: mean(x.Minutes for x in g), "Zone", max),
            calc([x for x in a if x.Zone == "South" and x.Minutes > 120], lambda g: sum(x.Revenue for x in g)),
            calc([x for x in a if x.Date[5:7] == "05" and x.Minutes < 30]),
            calc(a, lambda g: len({x.PermitID for x in g}), "Zone"),
            calc([x for x in a if x.Zone == "South"], lambda g: percentile((x.Revenue for x in g), 90)),
            calc(a, lambda g: (sum(x.Minutes > 240 for x in g), len(g), 100), "Zone"),
            calc(a, lambda g: sum(x.Revenue - x.Cost for x in g), "Zone"),
            calc(a, lambda g: count_ids(g, "PermitID", lambda b: sum(x.Minutes for x in b) > 600)),
            calc([x for x in a if x.Zone == "Central"], lambda g: mean(x.Minutes for x in g)))
        a = self.data["water"]
        self.check("water",
            calc(a, lambda g: sum(x.BilledLiters for x in g), "District"),
            calc([x for x in a if x.District == "Delta" and x.Date[5:7] == "04"], lambda g: sum(x.SuppliedLiters for x in g)),
            calc([x for x in a if x.LossRate > .15], len, "District"),
            calc([x for x in a if x.Tariff == "Standard" and x.BilledLiters > 3000], lambda g: len({x.MeterID for x in g})),
            calc(a, lambda g: percentile((x.Cost for x in g), 95), "Tariff"),
            calc(a, lambda g: (sum(x.BilledLiters for x in g), sum(x.SuppliedLiters for x in g), 100)),
            calc(a, lambda g: sum(x.SuppliedLiters - x.BilledLiters for x in g), "District"),
            calc(a, lambda g: count_ids(g, "MeterID", lambda b: sum(x.SuppliedLiters - x.BilledLiters for x in b) > 1000)),
            calc([x for x in a if x.Tariff == "Rural"], lambda g: sum(x.Cost for x in g)))
        a = self.data["rentals"]
        self.check("rentals",
            calc(a, lambda g: sum(x.Revenue for x in g), "Branch", max),
            calc([x for x in a if x.ReturnBranch == "Sand"], lambda g: mean(x.Cost for x in g)),
            calc([x for x in a if x.RentalDays >= 7 and x.DiscountRate >= .1]),
            calc(a, lambda g: len({x.AssetID for x in g}), "ReturnBranch"),
            calc([x for x in a if x.Branch == "Pearl"], lambda g: percentile((x.RentalDays for x in g), 90)),
            calc(a, lambda g: (sum(x.RentalDays > 10 for x in g), len(g), 100)),
            calc(a, lambda g: (sum(x.Cost for x in g), sum(x.RentalDays for x in g), 1)),
            calc([x for x in a if x.Date[5:7] == "04"], lambda g: count_ids(g, "AssetID", lambda b: sum(x.Revenue for x in b) > 900)),
            calc([x for x in a if x.ReturnBranch == "Lime"], lambda g: median(x.RentalDays for x in g)))
        a = self.data["fundraising"]
        self.check("fundraising",
            calc(a, lambda g: sum(x.Amount for x in g), "Campaign"),
            calc([x for x in a if x.Campaign == "Books" and x.Channel == "Mail"], lambda g: sum(x.Amount for x in g)),
            calc([x for x in a if x.Amount >= 300 and x.Channel == "Phone"]),
            calc([x for x in a if x.Campaign == "Trees" and x.Date[5:7] == "05"], lambda g: len({x.DonorID for x in g})),
            calc(a, lambda g: percentile((x.Amount for x in g), 75), "Channel"),
            calc(a, lambda g: (sum(x.Amount for x in g if x.Channel == "Phone"), sum(x.Amount for x in g), 100)),
            calc(a, lambda g: sum(x.Amount - x.ProcessingCost for x in g), "Campaign"),
            calc(a, lambda g: count_ids(g, "DonorID", lambda b: sum(x.Amount for x in b) > 1000)),
            calc([x for x in a if x.Channel == "Online"], lambda g: sum(x.Amount for x in g)))
