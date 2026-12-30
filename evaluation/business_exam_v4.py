"""Stage 19. Fixed synthetic records, first-turn prompts and SQLite answer keys."""

import csv
import hashlib
import io
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from random import Random

from evaluation.business_exam_v1 import Percentile, csv_bytes
from evaluation.business_exam_v3 import _key


VERSION = "business-exam-v4"
# Entity, dimension, dimension levels, second dimension, levels, two dates, volume.
FLOWS = {
    "mining": ("PitID", "Mine", "Slate Ridge Basin", "Ore", "Iron Zinc Gold", "BlastDate", "MillDate", "Tonnes"),
    "forestry": ("PlotID", "Forest", "Moss Vale Birch", "Species", "Fir Elm Oak", "CutDate", "ShipDate", "Logs"),
    "brewing": ("VatID", "Brewery", "Frost Mesa Dale", "Style", "Ale Stout Porter", "BrewDate", "PackDate", "Liters"),
    "printing": ("PressID", "Plant", "Gate Dock Crest", "Format", "Booklet Poster Card", "OrderDate", "PrintDate", "Sheets"),
    "aquaculture": ("PondID", "Hatchery", "Fen Delta Cove", "Fish", "Carp Trout Bass", "CatchDate", "SaleDate", "CatchKg"),
}
# Entity, dimension, levels, two streams of revenue, completed units, offered units.
CAPACITY = {
    "theatre": ("ShowID", "Stage", "Rose Arch Pearl", "SeatRevenue", "BarRevenue", "SoldSeats", "Seats"),
    "cruises": ("ShipID", "Port", "Riga Oslo Cork", "CabinRevenue", "TourRevenue", "BookedCabins", "Cabins"),
    "childcare": ("ClassID", "Center", "Acorn Leaf Cloud", "CareRevenue", "MealRevenue", "Attendance", "Places"),
    "gaming": ("GameID", "Platform", "Mobile Desktop Console", "PassRevenue", "ItemRevenue", "Wins", "Matches"),
    "self_storage": ("FacilityID", "Zone", "Outer Inner Middle", "RentRevenue", "LockRevenue", "LeasedUnits", "Units"),
}
LIMITS = {"security": 275, "translation": 250, "catering": 350, "towing": 300, "photography": 325}
# A name in both dimensions deliberately leaves one filter underspecified.
SERVICES = {
    "security": ("GuardID", "District", "West South North", "Patrol", "West Mall Park", "PatrolMinutes"),
    "translation": ("TranslatorID", "Office", "Lima Rome Bonn", "Team", "Lima Red Blue", "Words"),
    "catering": ("VenueID", "Kitchen", "Mint Plum Fig", "Menu", "Mint Banquet Picnic", "Guests"),
    "towing": ("TruckID", "Depot", "River Pine Grove", "Route", "River City Rural", "DistanceKm"),
    "photography": ("StudioID", "Branch", "Amber Slate Snow", "Package", "Amber Wedding Portrait", "Images"),
}
# One row per event. Segments may change after entry.
EVENTS = {
    "music_streaming": ("ListenerID", "Trial", "Subscribe", "Cancel", "Device", "Phone Tablet Laptop"),
    "real_estate": ("LeadID", "Viewing", "Offer", "Withdrawal", "Agency", "Reef Rock Fern"),
    "clinical_research": ("SubjectID", "Screening", "Enrollment", "Exit", "Site", "Ocean Brook Hill"),
    "floristry": ("CustomerID", "Signup", "Purchase", "Return", "Region", "East North South"),
    "sportswear": ("CustomerID", "Signup", "Purchase", "Return", "Channel", "App Store Web"),
}
DOMAINS = (*FLOWS, *CAPACITY, *SERVICES, *EVENTS)


def tables():
    rng = Random(190482)
    n, pick = rng.randint, rng.choice
    data = {name: [] for name in DOMAINS}

    def day(i):
        return (date(2026, 7, 1) + timedelta(days=i)).isoformat()

    def key():
        return f"K-{n(101, 138)}"

    for _ in range(140):
        for name, (entity, group, levels, kind, kinds, start, end, qty) in FLOWS.items():
            i = n(0, 56)
            data[name].append({entity: key(), group: pick(levels.split()), kind: pick(kinds.split()),
                               start: day(i), end: day(i + n(1, 11)), qty: n(15, 145),
                               "Revenue": n(125, 575), "Cost": n(75, 290)})
        for name, (entity, group, levels, a, b, hits, total) in CAPACITY.items():
            size = n(15, 160)
            data[name].append({"Date": day(n(0, 61)), entity: key(), group: pick(levels.split()),
                               a: n(200, 980), b: n(20, 240), hits: n(1, size), total: size})
        for name, (entity, group, levels, kind, kinds, qty) in SERVICES.items():
            data[name].append({"Date": day(n(0, 61)), entity: key(), group: pick(levels.split()),
                               kind: pick(kinds.split()), qty: n(15, 255), "Amount": n(80, 480),
                               "Cost": n(30, 240), "TaxRate": n(1, 12) / 100})
    for name, (entity, entry, action, reversal, group, levels) in EVENTS.items():
        rows = data[name]
        for i in range(54):
            def add(event, offset, item="", value=0):
                rows.append({"EventID": f"E-{len(rows)+101}", entity: f"Q-{i+101}", "EventType": event,
                             "EventDate": day(offset), group: pick(levels.split()),
                             "Source": pick([levels.split()[0], "Direct", "Referral"]), "ProductID": item,
                             "Amount": value, "FeeRate": n(1, 9) / 100})

            start = n(0, 42)
            add(entry, start)
            for j, offset in enumerate(sorted(rng.sample(range(start + 1, 60), n(0, 4)))):
                item = pick(["A", "B", "C"])
                value = n(80, 640)
                add(action, offset, item, value)
                if j == 0 and i % 3 == 0:
                    add(reversal, offset + 1, item, value)
            if name in {"floristry", "sportswear"} and i % 5 == 0:
                # Returns on older items whose purchases predate this log.
                add(reversal, start + 2, "D", 110)
        rng.shuffle(rows)
    return data


# Numerical rows use a scalar NULL or a group, value, input count and optional ratio parts.
def metric(expression, group="NULL", where="", parts=""):
    return (f"SELECT {group},{expression},COUNT(*){parts} FROM t"
            + (f" WHERE {where}" if where else "") + (f" GROUP BY {group}" if group != "NULL" else ""))


def ratio(num, den, group="NULL", scale=100):
    return metric(f"{scale}.0*({num})/({den})", group, parts=f",{num},{den}")


def entities(entity, condition):
    return (f"SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM t) FROM "
            f"(SELECT {entity} FROM t GROUP BY {entity} HAVING {condition})")


def cohort(entity, anchor, hit, group="NULL", share=True):
    # Anchor labels are unique per eligible ID for these fixtures.
    parts = "100.0*SUM(ok)/COUNT(*),SUM(n),SUM(ok),COUNT(*)" if share else "SUM(ok),SUM(n)"
    return (f"WITH base AS (SELECT DISTINCT {entity},{group} AS segment FROM t WHERE {anchor}), "
            f"scored AS (SELECT segment,({hit}) AS ok, COUNT(*) AS n FROM base JOIN t USING({entity}) "
            f"GROUP BY segment,{entity}) SELECT segment,{parts} FROM scored GROUP BY segment")


def queries(domain, *, original=False):
    if domain in FLOWS:
        entity, group, levels, kind, kinds, _, _, qty = FLOWS[domain]
        a, b, c = levels.split()
        _, y, z = kinds.split()
        return [
            ("aggregate", "units", metric(f"SUM({qty})", group)),
            ("filtered", "USD", metric("SUM(Revenue)", where=f"{group}='{a}' AND {kind}='{y}'")),
            ("count", "rows", metric("COUNT(*)", where=f"{qty}>=80 AND Revenue<350")),
            ("distinct", "entities", metric(f"COUNT(DISTINCT {entity})", where=f"{kind}='{z}'")),
            ("percentile", "units", metric(f"pct({qty},90)", where=f"{group}='{b}'")),
            ("share", "%", ratio(f"SUM(Revenue*({group}='{c}'))", "SUM(Revenue)")),
            ("derived", "USD", metric("SUM(Revenue-Cost)", kind)),
            ("entity_total", "entities", entities(entity, f"SUM({qty})>300")),
        ]
    if domain in CAPACITY:
        entity, group, levels, a, b, hits, total = CAPACITY[domain]
        x, y, z = levels.split()
        return [
            ("aggregate", "USD", metric(f"AVG({b})", group)),
            ("filtered", "USD", metric(f"SUM({a})", where=f"{group}='{x}' AND Date LIKE '2026-08-%'")),
            ("distinct", "entities", metric(f"COUNT(DISTINCT {entity})", group)),
            ("percentile", "units", metric(f"pct({hits},75)", where=f"{group}='{z}'")),
            ("derived", "USD", metric(f"SUM({a}+{b})", group)),
            ("weighted_rate", "%", ratio(f"SUM({hits})", f"SUM({total})", group)),
            ("entity_rate", "entities", entities(entity, f"2*SUM({hits})>SUM({total})")),
            ("count", "rows", metric("COUNT(*)", where=f"{group}='{y}' AND 2*{hits}>{total}")),
        ]
    if domain in SERVICES:
        entity, group, levels, kind, kinds, qty = SERVICES[domain]
        c = levels.split()[2]
        y = kinds.split()[1]
        limit = LIMITS[domain]
        return [
            ("aggregate", "units", metric(f"MAX({qty})", kind)),
            ("filtered", "USD", metric("pct(Cost,50)", where=f"{kind}='{y}'")),
            ("share", "%", ratio(f"SUM({qty}>120)", "COUNT(*)", group)),
            ("unit_cost", "USD", ratio("SUM(Cost)", f"SUM({qty})", scale=1)),
            ("derived", "USD", metric("SUM(Amount-Cost)", where=f"{group}='{c}'")),
            ("entity_events", "entities", entities(entity, f"SUM(Amount>{limit})>=2")),
            ("entity_total", "entities", entities(entity, f"SUM(Amount)>{2 * limit}")),
            ("entity_mean", "entities", entities(entity, f"AVG(Amount)>{limit}")),
        ]
    entity, entry, action, reversal, group, levels = EVENTS[domain]
    first = f"EventType='{entry}' AND EventDate LIKE '2026-07-%'"
    target = f"EventType='{action}'"
    second = f"{target} AND EventDate LIKE '2026-08-%'"
    repeat = f"SUM({target})>=2"
    if domain in {"floristry", "sportswear"}:
        extra = [
            ("buyers", "%", cohort(entity, target, repeat)),
            ("sequence", "entities", cohort(entity, "1",
                "EXISTS(SELECT 1 FROM t p JOIN t r USING(CustomerID,ProductID) "
                "WHERE p.CustomerID=base.CustomerID AND p.EventType='Purchase' "
                "AND r.EventType='Return' AND p.EventDate<r.EventDate)", share=False)),
        ]
    else:
        # The original key counted all source rows, including non-billable events.
        # Retain that query only to reconstruct the sealed first-run manifest.
        billable = (f"WITH billed AS (SELECT * FROM t WHERE {target}) "
                    "SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM billed) FROM "
                    f"(SELECT {entity} FROM billed GROUP BY {entity} HAVING SUM(Amount)>700)")
        if original:
            billable = entities(entity, f"SUM(Amount*({target}))>700")
        extra = [
            ("entity_events", "entities", entities(entity, repeat)),
            ("entity_total", "entities", billable),
        ]
    return [
        ("aggregate", "rows", metric("COUNT(*)", group, f"EventType='{entry}'")),
        ("distinct", "entities", metric(f"COUNT(DISTINCT {entity})", where=second)),
        ("filtered", "USD", metric("SUM(Amount)", where=f"{target} AND {group}='{levels.split()[1]}'")),
        ("conversion", "%", cohort(entity, first, f"MAX({second})")),
        ("entry_segment", "%", cohort(entity, first, f"MAX({second})", group)),
        ("all_observed", "%", cohort(entity, "1", repeat)),
        *extra,
    ]


# The first eight prompts map to the queries above. D = direct, N = natural.
# Last two prompts require clarification and refusal respectively.
PROMPTS = {
    "mining": (
        "DNDNDNDN",
        "Total Tonnes by Mine",
        "Сколько выручки принесла цинковая руда (Zinc) с рудника Slate?",
        "Count rows where Tonnes >= 80 and Revenue < 350",
        "How many different pits produced gold?",
        "P90 Tonnes for Mine = Ridge",
        "What fraction of our revenue came from Basin, in percent?",
        "Сумма Revenue минус Cost по Ore",
        "How many pits supplied more than 300 tonnes each in total?",
        "Total Tonnes in August 2026",
        "Average PitID by Mine",
    ),
    "forestry": (
        "NDNDNDND",
        "How many logs came out of each forest in all?",
        "Total Revenue for Forest = Moss and Species = Elm",
        "В скольких партиях было хотя бы 80 брёвен при выручке меньше 350 долларов?",
        "Count distinct PlotID for Species = Oak",
        "In Vale, what was the 90th percentile of logs per shipment?",
        "Share of total Revenue for Forest = Birch",
        "Сколько осталось от выручки после вычета затрат по каждой породе дерева?",
        "Count PlotID with total Logs > 300",
        "Median Logs in July 2026",
        "Sum PlotID for Forest = Moss",
    ),
    "brewing": (
        "DNNDDNND",
        "Сумма Liters по Brewery",
        "What did Frost earn in stout revenue?",
        "How many batches yielded at least 80 liters but brought in under $350?",
        "Count distinct VatID where Style = Porter",
        "90-й перцентиль Liters для Brewery = Mesa",
        "What percentage of all sales revenue did Dale generate?",
        "Break down the total revenue net of costs by beer style.",
        "Count VatID with total Liters > 300",
        "Average Liters in August 2026",
        "Maximum VatID by Style",
    ),
    "printing": (
        "NDDNNDDN",
        "Give me the number of sheets printed at each plant, summed over orders.",
        "Сумма Revenue для Plant = Gate и Format = Poster",
        "Count rows with Sheets >= 80 and Revenue < 350",
        "How many separate presses handled card orders?",
        "На каком уровне находится 90-й процентиль размера тиража в листах у Dock?",
        "Percentage of total Revenue for Plant = Crest",
        "Total Revenue - Cost by Format",
        "How many presses printed over 300 sheets apiece across all jobs?",
        "Total Cost in July 2026",
        "Median PressID by Plant",
    ),
    "aquaculture": (
        "DNDNDNDN",
        "Sum CatchKg by Hatchery",
        "How much revenue did Fen earn from trout?",
        "Число строк где CatchKg >= 80 и Revenue < 350",
        "How many ponds did we get bass from, counting each pond once?",
        "P90 CatchKg where Hatchery = Delta",
        "Какой процент всей выручки обеспечил питомник Cove?",
        "Sum Revenue minus Cost by Fish",
        "How many ponds yielded over 300 kg of fish in total per pond?",
        "Average CatchKg in July 2026",
        "Average PondID for Trout",
    ),
    "theatre": (
        "DNDNDNDN",
        "Average BarRevenue by Stage",
        "How much did seat sales at Rose bring in during August 2026?",
        "Число уникальных ShowID по Stage",
        "What's the 75th percentile for tickets sold per performance at Pearl?",
        "Total SeatRevenue + BarRevenue by Stage",
        "Across performances, what percentage of available seats sold on each stage? Weight by capacity.",
        "Count ShowID with overall SoldSeats / Seats above 50%",
        "На скольких представлениях на сцене Arch продали больше половины мест?",
        "Median Revenue by Stage",
        "Total Seats in March 2025",
    ),
    "cruises": (
        "NDNDNDND",
        "How much tour revenue did the average sailing generate at each port?",
        "Сумма CabinRevenue для Port = Riga в августе 2026",
        "Count the different ships calling at each port.",
        "P75 BookedCabins for Port = Cork",
        "What were combined receipts from tours and cabins at each port?",
        "Rate of BookedCabins / Cabins by Port",
        "У скольких судов за все рейсы вместе забронировали больше половины доступных кают?",
        "Count rows where Port = Oslo and BookedCabins > 0.5 * Cabins",
        "Total Revenue for Port = Cork",
        "Average BookedCabins in December 2025",
    ),
    "childcare": (
        "DNNDNDDN",
        "Среднее MealRevenue по Center",
        "What was Acorn's total childcare revenue excluding meals during August 2026?",
        "How many distinct classes appear at each center?",
        "P75 Attendance for Center = Cloud",
        "По каждому центру сложи выручку за питание и присмотр за весь период.",
        "Overall Attendance / Places as a percentage by Center",
        "Count ClassID where sum Attendance divided by sum Places > 50%",
        "On how many class days at Leaf did attendance exceed half the available places?",
        "Average Revenue by Center",
        "Median Places in June 2026",
    ),
    "gaming": (
        "NDDNDNND",
        "How much did in-game items earn on average per record on each platform?",
        "Total PassRevenue where Platform = Mobile in August 2026",
        "Count distinct GameID by Platform",
        "Чему равен 75-й процентиль числа побед в записях по консолям (Console)?",
        "Total ItemRevenue + PassRevenue by Platform",
        "What percent of all matches were wins on each platform? Give every match equal weight.",
        "В скольких играх по итогам всех матчей доля побед превысила 50%?",
        "Count rows where Platform = Desktop and Wins > Matches / 2",
        "Total Revenue by Platform",
        "Total Wins in January 2025",
    ),
    "self_storage": (
        "DNDNNDDN",
        "Mean LockRevenue by Zone",
        "Сколько за аренду в сумме получили во внешней зоне Outer в августе 2026 года?",
        "Count unique FacilityID by Zone",
        "For Middle, what's the upper quartile of the number of leased units per observation?",
        "How much did each zone earn from rent and locks together?",
        "Rate of LeasedUnits / Units by Zone",
        "Число FacilityID с отношением суммы LeasedUnits к сумме Units больше 50%",
        "How many records for Inner had over half of their units leased?",
        "Average Revenue for Zone = Middle",
        "Total LeasedUnits in May 2026",
    ),
    "security": (
        "DNDNDNND",
        "Maximum PatrolMinutes by Patrol",
        "What was the median cost of patrolling the mall?",
        "Percentage of rows with PatrolMinutes > 120 by District",
        "Сколько стоила минута патрулирования, если поделить все расходы на все минуты?",
        "Total Amount - Cost for District = North",
        "How many guards worked at least two patrols billed above $275 each?",
        "За работу скольких охранников суммарно выставили больше 550 долларов на человека?",
        "Count GuardID with average Amount > 275",
        "Average PatrolMinutes for West",
        "Sum TaxRate by Patrol",
    ),
    "translation": (
        "NDNDDNND",
        "How many words were in the largest assignment for each team?",
        "Медиана Cost для Team = Red",
        "In each office, what percent of jobs ran longer than 120 words?",
        "Total Cost / total Words",
        "Total Amount minus Cost for Office = Bonn",
        "Сколько переводчиков получили как минимум два задания со счётом свыше 250 долларов за каждое?",
        "For how many translators did the sum of billed amounts exceed $500 per person?",
        "Count TranslatorID with mean Amount > 250",
        "Total Words for Lima",
        "Total TaxRate by Office",
    ),
    "catering": (
        "DNDNNDDN",
        "Max Guests by Menu",
        "Какова медианная себестоимость банкета (Banquet)?",
        "Share of rows where Guests > 120 by Kitchen",
        "How much did we spend per guest if we spread total costs across all guests?",
        "For Fig, how much was left of the total billed after costs?",
        "Count VenueID with at least 2 rows where Amount > 350",
        "Число VenueID с суммой Amount > 700",
        "At how many venues was the average invoice over $350?",
        "Median Guests for Mint",
        "Sum TaxRate for Kitchen = Fig",
    ),
    "towing": (
        "NDNDDNDN",
        "What was the longest tow in kilometers on each route?",
        "Median Cost where Route = City",
        "Какая доля выездов в каждом депо была длиннее 120 км, в процентах?",
        "Sum Cost / sum DistanceKm",
        "Total Amount - Cost where Depot = Grove",
        "How many trucks each handled two or more jobs worth over $300 per job?",
        "Число TruckID с суммой Amount больше 600",
        "How many trucks averaged more than $300 in billings per tow?",
        "Total DistanceKm for River",
        "Total TaxRate by Route",
    ),
    "photography": (
        "DNDNNDDN",
        "Максимум Images по Package",
        "How much did a wedding shoot cost us at the median?",
        "Percentage of rows where Images > 120 by Branch",
        "What's the cost per delivered image using all costs and all images?",
        "Сколько осталось по филиалу Snow после вычета затрат из выставленных счетов?",
        "Count StudioID with at least two rows where Amount > 325",
        "Count StudioID with total Amount > 650",
        "How many studios billed over $325 per shoot on average?",
        "Average Images for Amber",
        "Sum TaxRate by Package",
    ),
    "music_streaming": (
        "DNDNDNND",
        "Count rows where EventType = Trial by Device",
        "Сколько разных слушателей оформили подписку (Subscribe) в августе 2026 года?",
        "Total Amount where EventType = Subscribe and Device = Tablet",
        "Of the listeners who started a trial in July, what percentage subscribed in August?",
        "What percentage of ListenerID with a Trial event in July had a Subscribe event in August by Device?",
        "Including trial-only users, what percent of all listeners subscribed at least twice?",
        "Сколько слушателей оформили подписку минимум два раза за весь период?",
        "Count ListenerID with total Amount > 700 for EventType = Subscribe",
        "Total Amount for Phone",
        "Sum FeeRate by Device",
    ),
    "real_estate": (
        "NDNDNDDN",
        "How many viewings did each agency handle?",
        "Число уникальных LeadID для EventType = Offer в августе 2026",
        "How much were all the offers through Rock worth together?",
        "Among LeadID with a Viewing event in July, what share had an Offer event in August?",
        "By the agency of their July viewing, what percentage of those leads made an offer in August?",
        "Percentage of all LeadID with at least two Offer events",
        "Count LeadID with at least 2 events where EventType = Offer",
        "У скольких клиентов общая сумма предложений (Offer) превысила 700 долларов на человека?",
        "Average Amount for Reef",
        "Total FeeRate by Agency",
    ),
    "clinical_research": (
        "DNDNDNDN",
        "Число строк с EventType = Screening по Site",
        "How many different subjects enrolled in August 2026?",
        "Total Amount for EventType = Enrollment and Site = Brook",
        "Какой процент участников июльского скрининга включили в исследования в августе?",
        "What share of SubjectID with a Screening event in July had an Enrollment event in August by Site?",
        "What percentage of all screened subjects enrolled in at least two studies? Each enrollment represents one study.",
        "Count SubjectID with at least two Enrollment events",
        "How many participants received more than $700 in enrollment payments in total?",
        "Median Amount for Ocean",
        "Sum FeeRate by Site",
    ),
    "floristry": (
        "DNDNDNDN",
        "Count rows for EventType = Signup by Region",
        "Сколько разных клиентов покупали цветы в августе 2026 года?",
        "Sum Amount for Region = North and EventType = Purchase",
        "What percentage of customers who registered in July 2026 made a purchase in August 2026?",
        "Percentage of CustomerID with Signup in July and a subsequent Purchase in August among July signups by Region",
        "Среди всех клиентов цветочного магазина какой процент сделал хотя бы две покупки?",
        "Percentage of buyers with at least two Purchase events",
        "How many customers bought a product and later returned that same product?",
        "Total Amount for East",
        "Total FeeRate by Region",
    ),
    "sportswear": (
        "NDDNDNND",
        "How many people signed up through each channel?",
        "Count distinct CustomerID for EventType = Purchase in August 2026",
        "Сумма Amount для Channel = Store и EventType = Purchase",
        "Какая доля клиентов, зарегистрированных в июле, совершила покупку в августе?",
        "What percentage of CustomerID with a Signup event in July had a Purchase event in August by Channel?",
        "What percentage of all customers purchased at least twice during the entire period?",
        "Among customers who bought anything, what percent came back for a second purchase?",
        "Count distinct CustomerID with a Purchase followed by a Return for the same ProductID",
        "Average Amount for App",
        "Sum FeeRate by Channel",
    ),
}


def references(domain, raw, *, original=False):
    reader = csv.reader(io.StringIO(raw.decode()))
    fields = next(reader)
    styles, *questions, ask, stop = PROMPTS[domain]

    def make(index, question, style, skill, **args):
        language = "ru" if any("а" <= c <= "я" for c in question.lower()) else "en"
        return dict(name=f"{domain}_{index:02}", domain=domain, question=question, language=language,
                    style=style, skill=skill, **args)

    with closing(sqlite3.connect(":memory:")) as db:
        db.create_aggregate("pct", 2, Percentile)
        db.execute("CREATE TABLE t (" + ", ".join(f'"{field}" NUMERIC' for field in fields) + ")")
        db.executemany("INSERT INTO t VALUES (" + ",".join("?" for _ in fields) + ")", reader)
        specs = zip(questions, styles, queries(domain, original=original), strict=True)
        for i, (question, style, (skill, unit, sql)) in enumerate(specs, 1):
            yield make(i, question, {"D": "direct", "N": "natural"}[style], skill, **_key(db, unit, sql))
    if domain in FLOWS:
        reasons = "filter_date", "identifier_measure"
    elif domain in CAPACITY:
        reasons = "ambiguous_measure", "period_outside"
    else:
        reasons = "filter_ambiguous", "sum_rate"
    yield make(9, ask, "control", "ask", expected="ask", reason=reasons[0])
    yield make(10, stop, "control", "stop", expected="stop", reason=reasons[1])


def prepare(*, original=False):
    inputs = {name: csv_bytes(rows) for name, rows in tables().items()}
    manifest = dict(version=VERSION, inputs={d: hashlib.sha256(raw).hexdigest() for d, raw in inputs.items()},
                    cases=[case for d in DOMAINS for case in references(d, inputs[d], original=original)])
    return inputs, manifest
