"""Business exam v1. Standard library only. No application imports or observed answers."""

import csv
import hashlib
import io
import json
import sqlite3
from datetime import date, timedelta
from random import Random


VERSION = "business-exam-v1"
DOMAINS = ("retail", "finance", "marketing", "manufacturing", "logistics", "saas")
SKILLS = ("aggregate", "filtered", "count", "distinct", "percentile", "share", "derived", "multi_step",
          "ask", "stop")


def tables():
    """Reproducible source records. All monetary amounts are USD."""
    rng = Random(81462)
    pick, number = rng.choice, rng.randint

    def day(offset):
        return (date(2024, 3, 1) + timedelta(days=offset)).isoformat()

    data = {name: [] for name in DOMAINS}
    # A receipt can contain several lines. Returns carry a negative amount.
    for i in range(115):
        store = pick(["Bay", "Bay", "Hill", "Lake"])
        shopper = f"C{number(101, 144)}"
        for _ in range(number(1, 3)):
            kind = "Return" if number(0, 8) == 0 else "Sale"
            amount = number(5, 149) * (-1 if kind == "Return" else 1)
            data["retail"].append(dict(Date=day(i // 2), ReceiptID=f"R{2100+i}", ShopperID=shopper,
                                       Store=store, Kind=kind, Amount=amount, Units=number(1, 6)))

    # Ledger exports contain exact retries. The transfer key is stable across retries.
    for i in range(153):
        row = dict(BookedDate=day(i // 3), TransferID=f"T{6000+i}", ClientID=f"K{number(110, 159)}",
                   Rail=pick(["Card", "Card", "Wire", "ACH"]), Status=pick(["Posted", "Posted", "Pending"]),
                   Amount=number(25, 2050), Fee=number(0, 24), SettlementHours=number(1, 77))
        data["finance"].append(row)
        if i % 13 == 0:
            data["finance"].append(row.copy())

    # One campaign-day per row. Traffic varies across campaigns.
    for i in range(54):
        for campaign, channel, scale in [("A", "Email", 2), ("B", "Search", 9), ("C", "Search", 3),
                                         ("D", "Social", 5)]:
            views = number(35, 220) * scale
            clicks = number(1, views // 6)
            data["marketing"].append(dict(Date=day(i), Campaign=campaign, Channel=channel,
                                          Impressions=views, Clicks=clicks, Spend=number(6, 165),
                                          Signups=number(0, clicks // 2), ClickRate=round(clicks / views, 6)))

    # One completed run. Missing cycle measurements are unobserved, not zero.
    for i in range(182):
        inspected = number(35, 519)
        data["manufacturing"].append(dict(Date=day(i // 4), RunID=f"J{8700+i}", Plant=pick(["Pine", "Elm"]),
                                          Shift=pick(["Early", "Late"]), Inspected=inspected,
                                          Rejected=number(0, inspected // 9),
                                          CycleMinutes=None if i % 11 == 0 else number(8, 91),
                                          SetupMinutes=number(3, 52)))

    # Two date axes. Shipment windows and delivery windows have different populations.
    for i in range(179):
        hours = number(9, 126)
        data["logistics"].append(dict(ShipDate=day(i // 3), ArrivalDate=day(i // 3 + hours // 24),
                                      ShipmentID=f"S{9400+i}", Carrier=pick(["Swift", "Swift", "Link", "Go"]),
                                      Zone=pick(["Metro", "Remote"]), TransitHours=hours,
                                      PromisedHours=pick([48, 72, 96]), Cost=number(7, 120)))

    # Weekly account observations. The last week has only part of its normal population.
    for week in range(10):
        for i in range(37 if week < 9 else 11):
            if (i + week) % 11 == 0:
                continue
            tier = ("Core", "Plus", "Max")[(i + week // 6) % 3]
            seats = number(2, 18)
            data["saas"].append(dict(WeekDate=day(week * 7), AccountID=f"O{310+i}", Tier=tier,
                                     Region=pick(["EMEA", "APAC"]), Seats=seats, ActiveSeats=number(0, seats),
                                     Revenue=seats * {"Core": 4, "Plus": 9, "Max": 14}[tier]))
    return data


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


# SQL projects (label, result, contributing rows[, numerator, denominator]).
# NULL labels mark a scalar. Control cases specify the required reason instead of SQL.
QUESTIONS = {
    "retail": [
        ("Total Amount by Store", "USD",
         "SELECT Store, SUM(Amount), COUNT(*) FROM t GROUP BY Store"),
        ("Сумма Amount для Bay в апреле 2024", "USD",
         "SELECT NULL, SUM(Amount), COUNT(*) FROM t WHERE Store='Bay' AND Date LIKE '2024-04-%'"),
        ("How many rows where Kind = Return and Units >= 3?", "rows",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE Kind='Return' AND Units>=3"),
        ("How many different shoppers bought something at Hill in March 2024?", "shoppers",
         "SELECT NULL, COUNT(DISTINCT ShopperID), COUNT(*) FROM t WHERE Store='Hill' AND Kind='Sale' AND Date LIKE '2024-03-%'"),
        ("P75 Amount for Sale by Store", "USD",
         "SELECT Store, pct(Amount,75), COUNT(*) FROM t WHERE Kind='Sale' GROUP BY Store"),
        ("What percentage of rows in March 2024 were returns?", "%",
         "SELECT NULL, 100.0*SUM(Kind='Return')/COUNT(*), COUNT(*), SUM(Kind='Return'), COUNT(*) FROM t WHERE Date LIKE '2024-03-%'"),
        ("What is the average net receipt value, including returns? Combine lines with the same ReceiptID.", "USD",
         "SELECT NULL, 1.0*SUM(Amount)/COUNT(DISTINCT ReceiptID), COUNT(*) FROM t"),
        ("How many shoppers spent more than $400 net across all their receipts?", "shoppers",
         "SELECT NULL, COUNT(*), (SELECT COUNT(*) FROM t) FROM (SELECT ShopperID FROM t GROUP BY ShopperID HAVING SUM(Amount)>400)"),
        ("Среднее значение Profit по Store", "ask", "unknown_measure"),
        ("Median Amount in November 2023", "stop", "period_outside"),
    ],
    "finance": [
        ("Median SettlementHours by Rail", "hours",
         "SELECT Rail, pct(SettlementHours,50), COUNT(*) FROM t GROUP BY Rail"),
        ("Total Amount where Rail = Wire and Status = Posted from 2024-03-09 to 2024-03-31", "USD",
         "SELECT NULL, SUM(Amount), COUNT(*) FROM t WHERE Rail='Wire' AND Status='Posted' AND BookedDate BETWEEN '2024-03-09' AND '2024-03-31'"),
        ("Сколько строк где Amount больше 1500 и Status = Pending?", "rows",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE Amount>1500 AND Status='Pending'"),
        ("Count distinct TransferID where Status = Posted", "transfers",
         "SELECT NULL, COUNT(DISTINCT TransferID), COUNT(*) FROM t WHERE Status='Posted'"),
        ("What is the 80th percentile of SettlementHours for ACH?", "hours",
         "SELECT NULL, pct(SettlementHours,80), COUNT(*) FROM t WHERE Rail='ACH'"),
        ("What share of total Amount came from Wire in April 2024?", "%",
         "SELECT NULL, 100.0*SUM(Amount*(Rail='Wire'))/SUM(Amount), COUNT(*), SUM(Amount*(Rail='Wire')), SUM(Amount) FROM t WHERE BookedDate LIKE '2024-04-%'"),
        ("Total Amount for posted transfers after removing repeat copies of the same TransferID", "USD",
         "SELECT NULL, SUM(Amount), COUNT(*) FROM (SELECT DISTINCT TransferID, Amount FROM t WHERE Status='Posted')"),
        ("Which rail collected the most fees on posted transfers after deduplication by TransferID?", "USD",
         "WITH d AS (SELECT DISTINCT TransferID,Rail,Fee FROM t WHERE Status='Posted') SELECT Rail, SUM(Fee), (SELECT COUNT(*) FROM d) FROM d GROUP BY Rail ORDER BY 2 DESC LIMIT 1"),
        ("Total Amount by Branch", "ask", "group_column"),
        ("Среднее TransferID", "stop", "identifier_measure"),
    ],
    "marketing": [
        ("Which Channel had the highest total Spend?", "USD",
         "SELECT Channel, SUM(Spend), (SELECT COUNT(*) FROM t) FROM t GROUP BY Channel ORDER BY 2 DESC LIMIT 1"),
        ("Average Clicks by Campaign where Spend >= 80 in March 2024", "clicks",
         "SELECT Campaign, AVG(Clicks), COUNT(*) FROM t WHERE Spend>=80 AND Date LIKE '2024-03-%' GROUP BY Campaign"),
        ("Count rows where ClickRate >= 10% and Signups > 2", "rows",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE ClickRate>=0.10 AND Signups>2"),
        ("Сколько уникальных дат где Signups больше 25?", "days",
         "SELECT NULL, COUNT(DISTINCT Date), COUNT(*) FROM t WHERE Signups>25"),
        ("P90 Spend by Channel", "USD",
         "SELECT Channel, pct(Spend,90), COUNT(*) FROM t GROUP BY Channel"),
        ("Share of total Clicks by Channel in April 2024", "%",
         "WITH d AS (SELECT * FROM t WHERE Date LIKE '2024-04-%') SELECT Channel, 100.0*SUM(Clicks)/(SELECT SUM(Clicks) FROM d), COUNT(*), SUM(Clicks), (SELECT SUM(Clicks) FROM d) FROM d GROUP BY Channel"),
        ("What was the overall click-through rate? Divide all clicks by all impressions.", "%",
         "SELECT NULL, 100.0*SUM(Clicks)/SUM(Impressions), COUNT(*), SUM(Clicks), SUM(Impressions) FROM t"),
        ("Which channel had the lowest cost per signup in March? Use total spend divided by total signups.", "USD",
         "WITH d AS (SELECT * FROM t WHERE Date LIKE '2024-03-%') SELECT Channel, 1.0*SUM(Spend)/SUM(Signups), (SELECT COUNT(*) FROM d) FROM d GROUP BY Channel ORDER BY 2 LIMIT 1"),
        ("Average AcquisitionCost by Campaign", "ask", "unknown_measure"),
        ("Сумма ClickRate по Channel", "stop", "sum_rate"),
    ],
    "manufacturing": [
        ("Медиана CycleMinutes по Plant", "minutes",
         "SELECT Plant, pct(CycleMinutes,50), COUNT(CycleMinutes) FROM t GROUP BY Plant"),
        ("Total Rejected by Plant for Late in March 2024", "units",
         "SELECT Plant, SUM(Rejected), COUNT(*) FROM t WHERE Shift='Late' AND Date LIKE '2024-03-%' GROUP BY Plant"),
        ("How many rows had at most 5 Rejected?", "runs",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE Rejected<=5"),
        ("How many distinct days had at least one batch with SetupMinutes above 40?", "days",
         "SELECT NULL, COUNT(DISTINCT Date), COUNT(*) FROM t WHERE SetupMinutes>40"),
        ("What is the 85th percentile of CycleMinutes for Elm?", "minutes",
         "SELECT NULL, pct(CycleMinutes,85), COUNT(CycleMinutes) FROM t WHERE Plant='Elm'"),
        ("Percentage of total Rejected divided by total Inspected by Shift", "%",
         "SELECT Shift, 100.0*SUM(Rejected)/SUM(Inspected), COUNT(*), SUM(Rejected), SUM(Inspected) FROM t GROUP BY Shift"),
        ("Сколько единиц прошли контроль на заводе Pine? Вычти Rejected из Inspected.", "units",
         "SELECT NULL, SUM(Inspected-Rejected), COUNT(*) FROM t WHERE Plant='Pine'"),
        ("Which plant has the smaller median total run time? Add cycle and setup minutes, skipping incomplete runs.", "minutes",
         "SELECT Plant, pct(CycleMinutes+SetupMinutes,50), (SELECT COUNT(CycleMinutes) FROM t) FROM t WHERE CycleMinutes IS NOT NULL GROUP BY Plant ORDER BY 2 LIMIT 1"),
        ("How many rows took longer than 40 minutes?", "ask", "metric_column"),
        ("Total Inspected in December 2024", "stop", "period_outside"),
    ],
    "logistics": [
        ("Average TransitHours by Zone", "hours",
         "SELECT Zone, AVG(TransitHours), COUNT(*) FROM t GROUP BY Zone"),
        ("Total Cost by Carrier where ArrivalDate = 2024-04 and Zone = Remote", "USD",
         "SELECT Carrier, SUM(Cost), COUNT(*) FROM t WHERE ArrivalDate LIKE '2024-04-%' AND Zone='Remote' GROUP BY Carrier"),
        ("How many shipments had TransitHours > 200?", "shipments",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE TransitHours>200"),
        ("Count distinct ShipmentID where ShipDate = 2024-03 and TransitHours >= 72", "shipments",
         "SELECT NULL, COUNT(DISTINCT ShipmentID), COUNT(*) FROM t WHERE ShipDate LIKE '2024-03-%' AND TransitHours>=72"),
        ("90-й перцентиль TransitHours по Carrier", "hours",
         "SELECT Carrier, pct(TransitHours,90), COUNT(*) FROM t GROUP BY Carrier"),
        ("What percentage of shipments arrived after the promised time, i.e. TransitHours > PromisedHours?", "%",
         "SELECT NULL, 100.0*SUM(TransitHours>PromisedHours)/COUNT(*), COUNT(*), SUM(TransitHours>PromisedHours), COUNT(*) FROM t"),
        ("На сколько часов в среднем опоздали только просроченные отправления? Сравни TransitHours с PromisedHours.", "hours",
         "SELECT NULL, AVG(TransitHours-PromisedHours), COUNT(*) FROM t WHERE TransitHours>PromisedHours"),
        ("Rank the two carriers with the most late arrivals in April by ArrivalDate. Late means TransitHours exceeds PromisedHours.", "shipments",
         "WITH d AS (SELECT * FROM t WHERE ArrivalDate LIKE '2024-04-%' AND TransitHours>PromisedHours) SELECT Carrier, COUNT(*), (SELECT COUNT(*) FROM d) FROM d GROUP BY Carrier ORDER BY 2 DESC LIMIT 2"),
        ("Total Cost in March 2024", "ask", "filter_date"),
        ("Average ShipmentID for Metro", "stop", "identifier_measure"),
    ],
    "saas": [
        ("Total Revenue by Tier", "USD",
         "SELECT Tier, SUM(Revenue), COUNT(*) FROM t GROUP BY Tier"),
        ("Медиана Seats для EMEA за апрель 2024", "seats",
         "SELECT NULL, pct(Seats,50), COUNT(*) FROM t WHERE Region='EMEA' AND WeekDate LIKE '2024-04-%'"),
        ("Count rows where (Tier = Plus or Max) and ActiveSeats between 5 and 10", "rows",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE Tier IN ('Plus','Max') AND ActiveSeats BETWEEN 5 AND 10"),
        ("Count distinct AccountID by Tier in April 2024", "accounts",
         "SELECT Tier, COUNT(DISTINCT AccountID), COUNT(*) FROM t WHERE WeekDate LIKE '2024-04-%' GROUP BY Tier"),
        ("For Max accounts, what weekly Revenue was exceeded by only 5% of observations? Use P95.", "USD",
         "SELECT NULL, pct(Revenue,95), COUNT(*) FROM t WHERE Tier='Max'"),
        ("What percentage of rows in April 2024 had ActiveSeats = 0 by Region?", "%",
         "SELECT Region, 100.0*SUM(ActiveSeats=0)/COUNT(*), COUNT(*), SUM(ActiveSeats=0), COUNT(*) FROM t WHERE WeekDate LIKE '2024-04-%' GROUP BY Region"),
        ("What percentage of paid seats were active overall? Weight each account-week by its number of seats.", "%",
         "SELECT NULL, 100.0*SUM(ActiveSeats)/SUM(Seats), COUNT(*), SUM(ActiveSeats), SUM(Seats) FROM t"),
        ("Сколько аккаунтов принесли больше 400 долларов суммарно за апрель 2024? Считай каждый AccountID один раз.", "accounts",
         "WITH d AS (SELECT * FROM t WHERE WeekDate LIKE '2024-04-%') SELECT NULL, COUNT(*), (SELECT COUNT(*) FROM d) FROM (SELECT AccountID FROM d GROUP BY AccountID HAVING SUM(Revenue)>400)"),
        ("How many accounts with Revenue above 100?", "ask", "metric_grain"),
        ("Total Revenue in June 2024", "stop", "period_outside"),
    ],
}


class Percentile:
    def __init__(self):
        self.values = []

    def step(self, value, level):
        if value is not None:
            self.values.append(value)
            self.level = level

    def finalize(self):
        if self.values:
            ordered = sorted(self.values)
            i, remainder = divmod((len(ordered) - 1) * self.level, 100)
            return ordered[i] + (ordered[min(i + 1, len(ordered) - 1)] - ordered[i]) * remainder / 100


def references(domain, raw):
    """Run repository-owned SQL only, on the exact CSV read back from bytes."""
    reader = csv.reader(io.StringIO(raw.decode("utf-8")))
    names, records = next(reader), list(reader)
    db = sqlite3.connect(":memory:")
    try:
        db.create_aggregate("pct", 2, Percentile)
        db.execute("CREATE TABLE t (" + ", ".join(f'"{name}" NUMERIC' for name in names) + ")")
        db.executemany("INSERT INTO t VALUES (" + ",".join("?" for _ in names) + ")",
                       [[cell or None for cell in record] for record in records])
        for i, (skill, (question, unit, query)) in enumerate(zip(SKILLS, QUESTIONS[domain], strict=True), 1):
            info = dict(name=f"{domain}_{i:02d}", domain=domain, question=question, skill=skill)
            if skill in {"ask", "stop"}:
                yield dict(info, expected=skill, reason=query)
                continue
            results = list(db.execute(query))
            cells = {label or "": value for label, value, *_ in results}
            assert results and len(cells) == len(results)
            parts = {label or "": fraction for label, _, _, *fraction in results if fraction}
            yield dict(info, expected="answer", unit=unit, values=cells, parts=parts,
                       used=results[0][2] if " LIMIT " in query else sum(row[2] for row in results), sql=query)
    finally:
        db.close()


def prepare():
    inputs = {name: csv_bytes(rows) for name, rows in tables().items()}
    manifest = dict(version=VERSION, inputs={name: hashlib.sha256(raw).hexdigest() for name, raw in inputs.items()},
                    cases=[case for name in DOMAINS for case in references(name, inputs[name])])
    return inputs, manifest


def fingerprint(manifest):
    raw = json.dumps(manifest, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
