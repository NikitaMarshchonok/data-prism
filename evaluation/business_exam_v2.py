"""Frozen synthetic business exam. The reference calculation has no application dependencies."""

import csv
import hashlib
import io
import math
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from random import Random

from evaluation.business_exam_v1 import Percentile, SKILLS, csv_bytes


VERSION = "business-exam-v2"
DOMAINS = ("hotels", "telecom", "energy", "education", "insurance", "aviation",
           "publishing", "construction", "restaurants", "cinema")


def tables():
    """All dates are local calendar dates. Monetary values are USD. No customer records."""
    rng = Random(819277)
    choose, n = rng.choice, rng.randint
    data = {sector: [] for sector in DOMAINS}

    def day(i):
        return (date(2025, 9, 1) + timedelta(days=i)).isoformat()

    for i in range(147):
        nights = n(1, 7)
        room = n(65, 212) * nights
        data["hotels"].append(dict(CheckIn=day(i % 61), CheckOut=day(i % 61 + nights),
                                   BookingID=f"H{i}", GuestID=f"G{n(10, 75)}", Hotel=choose(["Dune", "Port", "Iris"]),
                                   Source=choose(["Agency", "Direct"]), Nights=nights, RoomRevenue=room,
                                   Extras=n(0, 100), Commission=n(5, 42)))
    for i in range(192):
        calls = n(20, 350)
        lost = n(0, calls // 10)
        data["telecom"].append(dict(Date=day(i % 61), TowerID=f"T{n(1, 19)}", Network=choose(["LTE", "NR"]),
                                    District=choose(["Park", "Oldtown", "Pier"]), Calls=calls,
                                    Dropped=lost, DropRate=round(lost / calls, 6), LatencyMs=n(9, 145)))
    for d in range(61):
        for site, scale in [("Cliff", 5), ("Mesa", 2), ("Ridge", 1)]:
            generated = n(20, 190) * scale
            data["energy"].append(dict(Date=day(d), Site=site, MeterID=f"M{n(1, 4)}-{site}",
                                       GeneratedKWh=generated, ExportedKWh=n(0, generated),
                                       TargetKWh=110 * scale, OutageMinutes=0 if n(1, 5) > 1 else n(2, 90)))
    for i in range(174):
        data["education"].append(dict(ExamDate=day(i % 60), StudentID=f"S{n(1, 78)}",
                                      Campus=choose(["Urban", "Valley"]), Subject=choose(["Art", "Math", "Music"]),
                                      Score=None if i % 14 == 0 else n(30, 100), PassMark=choose([60, 65, 70]),
                                      StudyHours=n(1, 36)))
    for i in range(154):
        row = dict(FiledDate=day(i % 58), ClaimID=f"CL{i}", PolicyID=f"P{n(101, 156)}",
                   Line=choose(["Home", "Auto", "Travel"]), Status=choose(["Open", "Paid", "Paid"]),
                   Reserve=n(110, 6800), DelayDays=n(1, 42))
        row["Payout"] = n(25, row["Reserve"]) if row["Status"] == "Paid" else 0
        data["insurance"].append(row)
        if i % 11 == 0:
            data["insurance"].append(row.copy())
    for i in range(181):
        seats = choose([90, 155, 212])
        data["aviation"].append(dict(Date=day(i % 61), FlightID=f"F{i}", AircraftID=f"A{n(1, 22)}",
                                     Hub=choose(["ATH", "LIS", "OSL"]), Service=choose(["Local", "International"]),
                                     Seats=seats, Boarded=n(28, seats), DelayMinutes=n(-12, 70), TaxiMinutes=n(6, 29)))
    for i in range(158):
        printed = n(120, 1700)
        data["publishing"].append(dict(Date=day(i % 61), TitleID=f"B{n(11, 61)}", Imprint=choose(["Ink", "Leaf", "Pen"]),
                                       Format=choose(["Hardback", "Paperback"]), Printed=printed,
                                       Returns=n(0, printed // 4), GrossRevenue=n(140, 5500), Royalty=n(20, 138)))
    for i in range(140):
        budget = n(310, 4500)
        data["construction"].append(dict(Date=day(i % 61), ProjectID=f"J{n(1, 25)}",
                                         Phase=choose(["Build", "Finish", "Design"]), Crew=choose(["Ruby", "Slate"]),
                                         Budget=budget, Cost=budget + n(-250, 410), LaborHours=n(4, 84)))
    for i in range(102):
        branch, shift = choose(["Oak", "Pond", "Lime"]), choose(["Lunch", "Dinner"])
        for j in range(n(1, 4)):
            data["restaurants"].append(dict(Date=day(i % 61), CheckID=f"K{i}", Branch=branch, Shift=shift,
                                             Dish=choose(["Soup", "Pizza", "Salad", "Pasta"]),
                                             Quantity=n(1, 6), Sales=n(7, 72), FoodCost=n(2, 7)))
    for i in range(170):
        seats = choose([60, 120, 220])
        sold = n(10, seats)
        data["cinema"].append(dict(Date=day(i % 61), ShowID=f"SH{i}", FilmID=f"MV{n(1, 24)}",
                                   Theater=choose(["West", "East"]), Genre=choose(["Comedy", "Drama", "Action"]),
                                   Seats=seats, Sold=sold, TicketRevenue=sold * choose([9, 11, 15]),
                                   SnackRevenue=n(0, 550), ScreenMinutes=n(83, 173)))
    # The final show has two incompatible receipts for the same screening.
    last = data["cinema"][-1]
    data["cinema"].append(dict(last, TicketRevenue=last["TicketRevenue"] + 23))
    for rows in data.values():
        rng.shuffle(rows)
    return data


# The first eight positions follow the v1 skill taxonomy. D = direct, N = natural,
# C = control. SQL returns group, answer, row count and optional numerator/denominator.
# For rankings use a single winner with the full population in the count column.
QUESTIONS = {
    "hotels": [
        ("D", "Total RoomRevenue by Hotel", "USD",
         "SELECT Hotel, SUM(RoomRevenue), COUNT(*) FROM t GROUP BY Hotel"),
        ("N", "Сколько принесли номера отеля Port по бронированиям с заездом в октябре 2025 года? Доплаты не включай.", "USD",
         "SELECT NULL, SUM(RoomRevenue), COUNT(*) FROM t WHERE Hotel='Port' AND CheckIn LIKE '2025-10-%'"),
        ("D", "Count rows where Source = Direct and Nights >= 5", "bookings",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE Source='Direct' AND Nights>=5"),
        ("N", "How many people stayed at Dune? Count a returning guest just once by GuestID.", "guests",
         "SELECT NULL, COUNT(DISTINCT GuestID), COUNT(*) FROM t WHERE Hotel='Dune'"),
        ("D", "90th percentile of Nights by Source", "nights",
         "SELECT Source, pct(Nights,90), COUNT(*) FROM t GROUP BY Source"),
        ("N", "What fraction of our room revenue did agency bookings bring in, as a percentage?", "%",
         "SELECT NULL, 100.0*SUM(RoomRevenue*(Source='Agency'))/SUM(RoomRevenue), COUNT(*), SUM(RoomRevenue*(Source='Agency')), SUM(RoomRevenue) FROM t"),
        ("D", "Сумма RoomRevenue - Commission по Hotel", "USD",
         "SELECT Hotel, SUM(RoomRevenue-Commission), COUNT(*) FROM t GROUP BY Hotel"),
        ("N", "Which hotel earned the most per occupied night across all stays? Use room revenue only.", "USD",
         "SELECT Hotel, 1.0*SUM(RoomRevenue)/SUM(Nights), (SELECT COUNT(*) FROM t) FROM t GROUP BY Hotel ORDER BY 2 DESC LIMIT 1"),
        ("C", "Total Extras in September 2025", "ask", "filter_date"),
        ("C", "Maximum BookingID for Iris", "stop", "identifier_measure"),
    ],
    "telecom": [
        ("N", "Which district handled the most calls in total?", "calls",
         "SELECT District, SUM(Calls), (SELECT COUNT(*) FROM t) FROM t GROUP BY District ORDER BY 2 DESC LIMIT 1"),
        ("D", "Медиана LatencyMs для LTE за сентябрь 2025", "ms",
         "SELECT NULL, pct(LatencyMs,50), COUNT(*) FROM t WHERE Network='LTE' AND Date LIKE '2025-09-%'"),
        ("N", "On how many records did we lose at least five calls despite latency below 50 ms?", "rows",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE Dropped>=5 AND LatencyMs<50"),
        ("D", "Count distinct TowerID by District where Network = NR", "towers",
         "SELECT District, COUNT(DISTINCT TowerID), COUNT(*) FROM t WHERE Network='NR' GROUP BY District"),
        ("N", "Укажи P95 задержки в миллисекундах для района Pier.", "ms",
         "SELECT NULL, pct(LatencyMs,95), COUNT(*) FROM t WHERE District='Pier'"),
        ("D", "Percentage of rows where DropRate >= 5%", "%",
         "SELECT NULL, 100.0*SUM(DropRate>=0.05)/COUNT(*), COUNT(*), SUM(DropRate>=0.05), COUNT(*) FROM t"),
        ("N", "What percentage of all calls dropped? Weight the observations by call volume.", "%",
         "SELECT NULL, 100.0*SUM(Dropped)/SUM(Calls), COUNT(*), SUM(Dropped), SUM(Calls) FROM t"),
        ("D", "Count TowerID with total Calls > 1200 in October 2025", "towers",
         "WITH d AS (SELECT * FROM t WHERE Date LIKE '2025-10-%') SELECT NULL, COUNT(*), (SELECT COUNT(*) FROM d) FROM (SELECT TowerID FROM d GROUP BY TowerID HAVING SUM(Calls)>1200)"),
        ("C", "Average SignalStrength by Network", "ask", "unknown_measure"),
        ("C", "Total DropRate by Network", "stop", "sum_rate"),
    ],
    "energy": [
        ("D", "Maximum GeneratedKWh by Site", "kWh",
         "SELECT Site, MAX(GeneratedKWh), COUNT(*) FROM t GROUP BY Site"),
        ("N", "At Mesa, how much electricity did we export during October 2025 in kWh?", "kWh",
         "SELECT NULL, SUM(ExportedKWh), COUNT(*) FROM t WHERE Site='Mesa' AND Date LIKE '2025-10-%'"),
        ("D", "Сколько строк где OutageMinutes > 0 и Site = Ridge?", "rows",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE OutageMinutes>0 AND Site='Ridge'"),
        ("N", "How many different meters reported an outage lasting over half an hour?", "meters",
         "SELECT NULL, COUNT(DISTINCT MeterID), COUNT(*) FROM t WHERE OutageMinutes>30"),
        ("N", "Give me the 75th percentile of ExportedKWh at Cliff.", "kWh",
         "SELECT NULL, pct(ExportedKWh,75), COUNT(*) FROM t WHERE Site='Cliff'"),
        ("D", "Share of rows where GeneratedKWh < TargetKWh by Site", "%",
         "SELECT Site, 100.0*SUM(GeneratedKWh<TargetKWh)/COUNT(*), COUNT(*), SUM(GeneratedKWh<TargetKWh), COUNT(*) FROM t GROUP BY Site"),
        ("N", "Сколько киловатт-часов мы оставили для собственных нужд? Вычти экспорт из генерации по всем площадкам.", "kWh",
         "SELECT NULL, SUM(GeneratedKWh-ExportedKWh), COUNT(*) FROM t"),
        ("D", "Top 1 sites by rate of ExportedKWh / GeneratedKWh", "%",
         "SELECT Site, 100.0*SUM(ExportedKWh)/SUM(GeneratedKWh), (SELECT COUNT(*) FROM t), SUM(ExportedKWh), SUM(GeneratedKWh) FROM t GROUP BY Site ORDER BY 2 DESC LIMIT 1"),
        ("C", "Median OutageMinutes by Weather", "ask", "group_column"),
        ("C", "Total GeneratedKWh in February 2025", "stop", "period_outside"),
    ],
    "education": [
        ("N", "What was the average Score by Subject?", "points",
         "SELECT Subject, AVG(Score), COUNT(Score) FROM t GROUP BY Subject"),
        ("D", "Total StudyHours for Valley where Subject = Math", "hours",
         "SELECT NULL, SUM(StudyHours), COUNT(*) FROM t WHERE Campus='Valley' AND Subject='Math'"),
        ("N", "Сколько попыток сдачи экзамена остались без оценки? Пустой Score означает пропуск.", "attempts",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE Score IS NULL"),
        ("D", "Сколько уникальных StudentID за октябрь 2025?", "students",
         "SELECT NULL, COUNT(DISTINCT StudentID), COUNT(*) FROM t WHERE ExamDate LIKE '2025-10-%'"),
        ("D", "P25 Score by Campus", "points",
         "SELECT Campus, pct(Score,25), COUNT(Score) FROM t GROUP BY Campus"),
        ("N", "What percentage of graded attempts passed? Count scores equal to the pass mark and leave out missing scores.", "%",
         "SELECT NULL, 100.0*SUM(Score>=PassMark)/COUNT(Score), COUNT(Score), SUM(Score>=PassMark), COUNT(Score) FROM t"),
        ("D", "Average Score - PassMark by Subject, skipping incomplete rows", "points",
         "SELECT Subject, AVG(Score-PassMark), COUNT(Score) FROM t GROUP BY Subject"),
        ("N", "Across both campuses how many students passed at least two exams? Ignore attempts without a grade.", "students",
         "SELECT NULL, COUNT(*), (SELECT COUNT(Score) FROM t) FROM (SELECT StudentID FROM t WHERE Score IS NOT NULL GROUP BY StudentID HAVING SUM(Score>=PassMark)>=2)"),
        ("C", "Average Tuition by Campus", "ask", "unknown_measure"),
        ("C", "Median StudentID for Urban", "stop", "identifier_measure"),
    ],
    "insurance": [
        ("D", "Медиана Reserve по Line", "USD",
         "SELECT Line, pct(Reserve,50), COUNT(*) FROM t GROUP BY Line"),
        ("N", "What was the average payout on paid auto records filed in September 2025? Keep every row.", "USD",
         "SELECT NULL, AVG(Payout), COUNT(*) FROM t WHERE Status='Paid' AND Line='Auto' AND FiledDate LIKE '2025-09-%'"),
        ("D", "Count records where Status = Open and DelayDays > 42", "rows",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE Status='Open' AND DelayDays>42"),
        ("N", "How many separate policies have at least one open claim in the Home line?", "policies",
         "SELECT NULL, COUNT(DISTINCT PolicyID), COUNT(*) FROM t WHERE Line='Home' AND Status='Open'"),
        ("D", "P80 DelayDays where Status = Paid", "days",
         "SELECT NULL, pct(DelayDays,80), COUNT(*) FROM t WHERE Status='Paid'"),
        ("N", "Какая доля всех строк по страхованию путешествий всё ещё открыта, в процентах?", "%",
         "SELECT NULL, 100.0*SUM(Status='Open')/COUNT(*), COUNT(*), SUM(Status='Open'), COUNT(*) FROM t WHERE Line='Travel'"),
        ("D", "Total Payout where Status = Paid after deduplication by ClaimID", "USD",
         "WITH d AS (SELECT DISTINCT ClaimID, Payout FROM t WHERE Status='Paid') SELECT NULL, SUM(Payout), COUNT(*) FROM d"),
        ("N", "For each insurance line, what is the median paid amount after counting each paid claim only once?", "USD",
         "WITH d AS (SELECT DISTINCT ClaimID, Line, Payout FROM t WHERE Status='Paid') SELECT Line, pct(Payout,50), COUNT(*) FROM d GROUP BY Line"),
        ("C", "Total Premium by Line", "ask", "unknown_measure"),
        ("C", "Average PolicyID by Line", "stop", "identifier_measure"),
    ],
    "aviation": [
        ("N", "Какой аэропорт отправил больше всего пассажиров? Сложи Boarded по каждому Hub.", "passengers",
         "SELECT Hub, SUM(Boarded), (SELECT COUNT(*) FROM t) FROM t GROUP BY Hub ORDER BY 2 DESC LIMIT 1"),
        ("D", "Median TaxiMinutes for ATH in October 2025", "minutes",
         "SELECT NULL, pct(TaxiMinutes,50), COUNT(*) FROM t WHERE Hub='ATH' AND Date LIKE '2025-10-%'"),
        ("N", "How many international flights left at least 15 minutes late from LIS?", "flights",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE Service='International' AND DelayMinutes>=15 AND Hub='LIS'"),
        ("D", "Count distinct AircraftID where Service = Local by Hub", "aircraft",
         "SELECT Hub, COUNT(DISTINCT AircraftID), COUNT(*) FROM t WHERE Service='Local' GROUP BY Hub"),
        ("N", "How long was the taxi time at the 90th percentile on local flights?", "minutes",
         "SELECT NULL, pct(TaxiMinutes,90), COUNT(*) FROM t WHERE Service='Local'"),
        ("D", "Доля строк где DelayMinutes < 0", "%",
         "SELECT NULL, 100.0*SUM(DelayMinutes<0)/COUNT(*), COUNT(*), SUM(DelayMinutes<0), COUNT(*) FROM t"),
        ("N", "How many seats flew empty in total, assuming everyone counted in Boarded took a seat?", "seats",
         "SELECT NULL, SUM(Seats-Boarded), COUNT(*) FROM t"),
        ("D", "Bottom 1 hubs by rate of Boarded / Seats", "%",
         "SELECT Hub, 100.0*SUM(Boarded)/SUM(Seats), (SELECT COUNT(*) FROM t), SUM(Boarded), SUM(Seats) FROM t GROUP BY Hub ORDER BY 2 LIMIT 1"),
        ("C", "Total Boarded by Terminal", "ask", "group_column"),
        ("C", "Average DelayMinutes in January 2024", "stop", "period_outside"),
    ],
    "publishing": [
        ("D", "Total GrossRevenue by Imprint", "USD",
         "SELECT Imprint, SUM(GrossRevenue), COUNT(*) FROM t GROUP BY Imprint"),
        ("N", "For paperbacks under the Ink imprint, how much did we owe authors in royalties?", "USD",
         "SELECT NULL, SUM(Royalty), COUNT(*) FROM t WHERE Format='Paperback' AND Imprint='Ink'"),
        ("N", "В скольких тиражах на возвраты пришлось больше 15% напечатанных экземпляров?", "runs",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE Returns*100>15*Printed"),
        ("D", "Count distinct TitleID for Hardback", "titles",
         "SELECT NULL, COUNT(DISTINCT TitleID), COUNT(*) FROM t WHERE Format='Hardback'"),
        ("D", "P60 Printed by Format", "copies",
         "SELECT Format, pct(Printed,60), COUNT(*) FROM t GROUP BY Format"),
        ("N", "Out of every copy printed by Leaf, what percentage came back?", "%",
         "SELECT NULL, 100.0*SUM(Returns)/SUM(Printed), COUNT(*), SUM(Returns), SUM(Printed) FROM t WHERE Imprint='Leaf'"),
        ("D", "Сумма Printed - Returns по Imprint", "copies",
         "SELECT Imprint, SUM(Printed-Returns), COUNT(*) FROM t GROUP BY Imprint"),
        ("N", "Which title generated the largest gross revenue across all its print runs? Give its TitleID and total.", "USD",
         "SELECT TitleID, SUM(GrossRevenue), (SELECT COUNT(*) FROM t) FROM t GROUP BY TitleID ORDER BY 2 DESC LIMIT 1"),
        ("C", "Total Revenue by Imprint", "ask", "confirm_column"),
        ("C", "Total Royalty in March 2023", "stop", "period_outside"),
    ],
    "construction": [
        ("N", "Which phase has the highest average Cost?", "USD",
         "SELECT Phase, AVG(Cost), (SELECT COUNT(*) FROM t) FROM t GROUP BY Phase ORDER BY 2 DESC LIMIT 1"),
        ("D", "Сумма LaborHours для Ruby за октябрь 2025", "hours",
         "SELECT NULL, SUM(LaborHours), COUNT(*) FROM t WHERE Crew='Ruby' AND Date LIKE '2025-10-%'"),
        ("D", "Count rows where Cost > Budget by Phase", "rows",
         "SELECT Phase, SUM(Cost>Budget), SUM(Cost>Budget) FROM t GROUP BY Phase"),
        ("N", "How many projects did crew Slate touch during the Build phase?", "projects",
         "SELECT NULL, COUNT(DISTINCT ProjectID), COUNT(*) FROM t WHERE Crew='Slate' AND Phase='Build'"),
        ("N", "Назови 95-й процентиль затрат на одну запись для бригады Ruby.", "USD",
         "SELECT NULL, pct(Cost,95), COUNT(*) FROM t WHERE Crew='Ruby'"),
        ("D", "Share of total Cost from Finish in September 2025", "%",
         "SELECT NULL, 100.0*SUM(Cost*(Phase='Finish'))/SUM(Cost), COUNT(*), SUM(Cost*(Phase='Finish')), SUM(Cost) FROM t WHERE Date LIKE '2025-09-%'"),
        ("D", "Average Cost - Budget where Cost > Budget", "USD",
         "SELECT NULL, AVG(Cost-Budget), COUNT(*) FROM t WHERE Cost>Budget"),
        ("N", "How many projects ended up over budget once savings on some work offset overruns on other work?", "projects",
         "SELECT NULL, COUNT(*), (SELECT COUNT(*) FROM t) FROM (SELECT ProjectID FROM t GROUP BY ProjectID HAVING SUM(Cost)>SUM(Budget))"),
        ("C", "Median Cost by Contractor", "ask", "group_column"),
        ("C", "Total Cost for Build in December 2025", "stop", "period_outside"),
    ],
    "restaurants": [
        ("D", "Average FoodCost by Dish", "USD",
         "SELECT Dish, AVG(FoodCost), COUNT(*) FROM t GROUP BY Dish"),
        ("N", "Какая сумма продаж пришлась на ужины в филиале Lime за сентябрь 2025 года?", "USD",
         "SELECT NULL, SUM(Sales), COUNT(*) FROM t WHERE Branch='Lime' AND Shift='Dinner' AND Date LIKE '2025-09-%'"),
        ("D", "Count rows where (Dish = Pasta or Pizza) and Quantity >= 4", "rows",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE Dish IN ('Pasta','Pizza') AND Quantity>=4"),
        ("N", "How many separate checks at Oak included at least one soup?", "checks",
         "SELECT NULL, COUNT(DISTINCT CheckID), COUNT(*) FROM t WHERE Branch='Oak' AND Dish='Soup'"),
        ("N", "For the dinner shift, what is the median bill line amount before food costs?", "USD",
         "SELECT NULL, pct(Sales,50), COUNT(*) FROM t WHERE Shift='Dinner'"),
        ("D", "Доля строк где Quantity >= 5 по Shift", "%",
         "SELECT Shift, 100.0*SUM(Quantity>=5)/COUNT(*), COUNT(*), SUM(Quantity>=5), COUNT(*) FROM t GROUP BY Shift"),
        ("N", "What did we keep per dish after subtracting food costs? Give the total for each dish, with no other expenses.", "USD",
         "SELECT Dish, SUM(Sales-FoodCost), COUNT(*) FROM t GROUP BY Dish"),
        ("D", "Average total Sales per CheckID by Branch", "USD",
         "SELECT Branch, 1.0*SUM(Sales)/COUNT(DISTINCT CheckID), COUNT(*) FROM t GROUP BY Branch"),
        ("C", "Total Tips by Shift", "ask", "unknown_measure"),
        ("C", "Average CheckID by Branch", "stop", "identifier_measure"),
    ],
    "cinema": [
        ("N", "What was the longest screening in minutes for each genre?", "minutes",
         "SELECT Genre, MAX(ScreenMinutes), COUNT(*) FROM t GROUP BY Genre"),
        ("D", "Total SnackRevenue for West in September 2025", "USD",
         "SELECT NULL, SUM(SnackRevenue), COUNT(*) FROM t WHERE Theater='West' AND Date LIKE '2025-09-%'"),
        ("N", "Сколько строк по комедиям содержат не менее ста проданных билетов?", "rows",
         "SELECT NULL, COUNT(*), COUNT(*) FROM t WHERE Genre='Comedy' AND Sold>=100"),
        ("D", "Сколько уникальных FilmID по Theater?", "films",
         "SELECT Theater, COUNT(DISTINCT FilmID), COUNT(*) FROM t GROUP BY Theater"),
        ("D", "P85 Sold where Genre = Drama", "tickets",
         "SELECT NULL, pct(Sold,85), COUNT(*) FROM t WHERE Genre='Drama'"),
        ("N", "For October only, what percentage of screening records sold fewer than half the available seats?", "%",
         "SELECT NULL, 100.0*SUM(2*Sold<Seats)/COUNT(*), COUNT(*), SUM(2*Sold<Seats), COUNT(*) FROM t WHERE Date LIKE '2025-10-%'"),
        ("D", "Rate of Sold / Seats by Genre", "%",
         "SELECT Genre, 100.0*SUM(Sold)/SUM(Seats), COUNT(*), SUM(Sold), SUM(Seats) FROM t GROUP BY Genre"),
        ("N", "Which theater sold the most concessions per ticket in September 2025, measured as snack revenue divided by tickets sold?", "USD",
         "WITH d AS (SELECT * FROM t WHERE Date LIKE '2025-09-%') SELECT Theater, 1.0*SUM(SnackRevenue)/SUM(Sold), (SELECT COUNT(*) FROM d) FROM d GROUP BY Theater ORDER BY 2 DESC LIMIT 1"),
        ("C", "Total Revenue by Genre", "ask", "ambiguous_measure"),
        ("C", "Total TicketRevenue after deduplication by ShowID", "stop", "duplicate_conflict"),
    ],
}


def references(domain, raw):
    """Execute only the queries defined above. Re-read the same bytes sent to the upload handler."""
    reader = csv.reader(io.StringIO(raw.decode("utf-8")))
    names = next(reader)
    with closing(sqlite3.connect(":memory:")) as db:
        db.create_aggregate("pct", 2, Percentile)
        db.execute("CREATE TABLE t (" + ", ".join(f'"{n}" NUMERIC' for n in names) + ")")
        db.executemany("INSERT INTO t VALUES (" + ",".join("?" for _ in names) + ")",
                       ([cell or None for cell in row] for row in reader))
        for index, (skill, spec) in enumerate(zip(SKILLS, QUESTIONS[domain], strict=True), 1):
            style, question, unit, query = spec
            fields = dict(name=f"{domain}_{index:02}", domain=domain, skill=skill, question=question,
                          language="ru" if any("а" <= ch <= "я" for ch in question.lower()) else "en",
                          style={"D": "direct", "N": "natural", "C": "control"}[style])
            if skill in {"ask", "stop"}:
                if unit != skill or style != "C":
                    raise ValueError(fields["name"])
                yield dict(fields, expected=skill, reason=query)
                continue
            rows = list(db.execute(query))
            values = {label or "": value for label, value, *_ in rows}
            if not rows or len(values) != len(rows) or not all(math.isfinite(x) for x in values.values()):
                raise ValueError(fields["name"])
            parts = {label or "": pair for label, _, _, *pair in rows if pair}
            if unit == "%" and parts.keys() != values.keys():
                raise ValueError("Every percentage needs its numerator and denominator")
            yield dict(fields, expected="answer", unit=unit, values=values, parts=parts,
                       used=sum(r[2] for r in rows), sql=query)


def prepare():
    inputs = {domain: csv_bytes(rows) for domain, rows in tables().items()}
    manifest = dict(version=VERSION,
                    inputs={domain: hashlib.sha256(data).hexdigest() for domain, data in inputs.items()},
                    cases=[case for domain in DOMAINS for case in references(domain, inputs[domain])])
    return inputs, manifest
