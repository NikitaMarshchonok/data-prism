"""Frozen v3 inputs and SQLite references. No application code or observed outputs."""

import csv
import hashlib
import io
import math
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from random import Random

from evaluation.business_exam_v1 import Percentile, SKILLS, csv_bytes


VERSION = "business-exam-v3"
DOMAINS = ("agriculture", "repair", "coworking", "museums", "recycling",
           "veterinary", "transit", "legal", "laundry", "recruitment",
           "fitness", "parking", "water", "rentals", "fundraising")


def tables():
    """One synthetic record per activity, repeated entities. Money is in whole USD."""
    rng = Random(140631)
    n, pick = rng.randint, rng.choice
    data = {name: [] for name in DOMAINS}

    def day(offset):
        return (date(2026, 4, 1) + timedelta(days=offset)).isoformat()

    def key(prefix):
        return f"{prefix}-{n(101, 148)}"

    for i in range(156):
        d = n(0, 60)
        start, end = day(d), day(d + n(1, 12))
        kg = n(120, 760)
        data["agriculture"].append(dict(HarvestDate=start, SaleDate=end, GrowerID=key("G"),
            Farm=pick(["Cedar", "Vale", "Orchard"]), Crop=pick(["Pear", "Apple", "Plum"]),
            HarvestKg=kg, RejectedKg=n(0, kg // 6), Revenue=kg * n(2, 4), Cost=n(80, 220)))
        data["repair"].append(dict(OpenDate=start, ClosedDate=end, VehicleID=key("V"),
            Garage=pick(["Hill", "Bay", "Grove"]), Service=pick(["Engine", "Tires", "Brakes"]),
            LaborMinutes=n(30, 315), PartsCost=n(15, 240), Revenue=n(220, 690), WaitMinutes=n(2, 60)))
        seats = n(4, 30)
        data["coworking"].append(dict(BookingDate=start, VisitDate=end, CompanyID=key("C"),
            Site=pick(["Quay", "Tower", "Atrium"]), Plan=pick(["Flex", "Team", "Solo"]),
            Hours=n(1, 9), Seats=seats, UsedSeats=n(1, seats), Revenue=n(30, 260)))
        visitors = n(12, 160)
        data["museums"].append(dict(SaleDate=start, VisitDate=end, OrganizerID=key("O"),
            Museum=pick(["Art", "Science", "History"]), Audience=pick(["School", "Tour", "Club"]),
            Visitors=visitors, Tickets=visitors + n(0, 14), TicketRevenue=visitors * n(4, 16), Cost=n(50, 290)))
        load = n(300, 1500)
        data["recycling"].append(dict(PickupDate=start, ProcessDate=end, HaulerID=key("H"),
            Yard=pick(["Cliff", "Brook", "Mill"]), Material=pick(["Glass", "Paper", "Metal"]),
            LoadKg=load, RecoveredKg=n(load // 3, load), Cost=n(50, 260), Revenue=n(120, 500)))
        data["veterinary"].append(dict(Date=start, PetID=key("P"), Clinic=pick(["Oak", "Ash", "Elm"]),
            VisitType=pick(["Checkup", "Urgent", "Dental"]), ExamRevenue=n(50, 250),
            MedicineRevenue=n(0, 95), WaitMinutes=n(2, 75), Cost=n(10, 95)))
        seats = n(24, 65)
        data["transit"].append(dict(Date=start, DriverID=key("D"), Route=pick(["Loop", "Express", "Coast"]),
            Shift=pick(["Early", "Late"]), FareRevenue=n(50, 170), AdRevenue=n(8, 40),
            Seats=seats, Boarded=n(10, seats), DelayMinutes=n(0, 27)))
        hours = n(2, 10)
        data["legal"].append(dict(Date=start, ClientID=key("L"), Team=pick(["Atlas", "Pine", "Ivy"]),
            Matter=pick(["Patent", "Lease", "Dispute"]), FixedRevenue=n(120, 540),
            HourlyRevenue=n(90, 210) * hours, BillableHours=hours, LoggedHours=hours + n(0, 3), Cost=n(80, 850)))
        data["laundry"].append(dict(Date=start, ClientID=key("U"), Outlet=pick(["Park", "Pier", "Plaza"]),
            Mode=pick(["Express", "Regular"]), WashRevenue=n(12, 90), PressRevenue=n(0, 22),
            WeightKg=n(3, 36), CycleMinutes=n(22, 95), Cost=n(4, 30)))
        applicants = n(10, 90)
        data["recruitment"].append(dict(Date=start, EmployerID=key("E"),
            Office=pick(["Field", "Pond", "Lake"]), Sector=pick(["Design", "Sales", "IT"]),
            PlacementRevenue=n(240, 1500), RetainerRevenue=n(50, 450), Applicants=applicants,
            Hires=n(1, 6), DaysOpen=n(7, 85)))
        data["fitness"].append(dict(Date=start, MemberID=key("M"), Club=pick(["Elite", "Core", "Flow"]),
            Tier=pick(["Elite", "Basic"]), DurationMinutes=pick([30, 45, 60, 90]),
            Revenue=n(20, 65), Cost=n(9, 35), DiscountRate=n(0, 25) / 100))
        data["parking"].append(dict(Date=start, PermitID=key("B"), Zone=pick(["Central", "East", "South"]),
            HomeZone=pick(["Central", "East", "North"]), Minutes=n(10, 400),
            Revenue=n(4, 48), Cost=n(1, 10), TaxRate=pick([0.06, 0.08, 0.11])))
        volume = n(500, 5000)
        loss = n(0, volume // 4)
        data["water"].append(dict(Date=start, MeterID=key("W"), District=pick(["Rural", "Delta", "West"]),
            Tariff=pick(["Rural", "Standard"]), SuppliedLiters=volume, BilledLiters=volume - loss,
            Cost=n(10, 64), LossRate=round(loss / volume, 6)))
        data["rentals"].append(dict(Date=start, AssetID=key("A"), Branch=pick(["Lime", "Pearl", "Sand"]),
            ReturnBranch=pick(["Lime", "Pearl", "Sand"]), RentalDays=n(1, 15),
            Revenue=n(150, 700), Cost=n(30, 200), DiscountRate=n(1, 18) / 100))
        data["fundraising"].append(dict(Date=start, DonorID=key("F"), Campaign=pick(["Online", "Trees", "Books"]),
            Channel=pick(["Online", "Mail", "Phone"]), Amount=n(20, 600), ProcessingCost=n(1, 15),
            MatchRate=pick([0.1, 0.25, 0.5])))
    return data


# Each industry has eight distinct calculations in SKILLS order. Each SQL query
# returns label, answer, rows used and optionally the two terms of a ratio.
# The ninth prompt has a fixed reply and SQL for a separate continuation test.
# A second wording of the first question is a diagnostic outside the 150.
QUESTIONS = {
    "agriculture": [
        ("D", "Total HarvestKg by Farm", "kg", "SELECT Farm,SUM(HarvestKg),COUNT(*) FROM t GROUP BY Farm"),
        ("N", "Сколько выручки принесли партии груш (Pear), собранные на ферме Vale?", "USD",
         "SELECT NULL,SUM(Revenue),COUNT(*) FROM t WHERE Farm='Vale' AND Crop='Pear'"),
        ("D", "Count rows where HarvestKg >= 500 and RejectedKg < 30", "loads",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE HarvestKg>=500 AND RejectedKg<30"),
        ("N", "How many different growers supplied apples (Apple) to Cedar?", "growers",
         "SELECT NULL,COUNT(DISTINCT GrowerID),COUNT(*) FROM t WHERE Farm='Cedar' AND Crop='Apple'"),
        ("D", "90-й перцентиль RejectedKg по Crop", "kg", "SELECT Crop,pct(RejectedKg,90),COUNT(*) FROM t GROUP BY Crop"),
        ("N", "What percentage of the harvested weight came from Orchard?", "%",
         "SELECT NULL,100.0*SUM(HarvestKg*(Farm='Orchard'))/SUM(HarvestKg),COUNT(*),SUM(HarvestKg*(Farm='Orchard')),SUM(HarvestKg) FROM t"),
        ("D", "Total HarvestKg - RejectedKg by Crop", "kg", "SELECT Crop,SUM(HarvestKg-RejectedKg),COUNT(*) FROM t GROUP BY Crop"),
        ("N", "How many growers delivered more than 1,500 kg of harvest in total across all their loads?", "growers",
         "SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM t) FROM (SELECT GrowerID FROM t GROUP BY GrowerID HAVING SUM(HarvestKg)>1500)"),
        ("Total Revenue in April 2026", "filter_date", "SaleDate", "USD",
         "SELECT NULL,SUM(Revenue),COUNT(*) FROM t WHERE SaleDate LIKE '2026-04-%'"),
        ("Maximum GrowerID by Crop", "identifier_measure"),
        "How many kilograms did each farm harvest altogether?",
    ],
    "repair": [
        ("N", "Which garage generated the most revenue overall?", "USD",
         "SELECT Garage,SUM(Revenue),(SELECT COUNT(*) FROM t) FROM t GROUP BY Garage ORDER BY 2 DESC LIMIT 1"),
        ("D", "Медиана PartsCost для Service = Engine", "USD", "SELECT NULL,pct(PartsCost,50),COUNT(*) FROM t WHERE Service='Engine'"),
        ("N", "How many brake jobs took over two hours of labor and had a wait of at least 20 minutes?", "jobs",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE Service='Brakes' AND LaborMinutes>120 AND WaitMinutes>=20"),
        ("D", "Count distinct VehicleID by Garage", "vehicles", "SELECT Garage,COUNT(DISTINCT VehicleID),COUNT(*) FROM t GROUP BY Garage"),
        ("N", "Какой порог ожидания в минутах соответствует 95-му процентилю в гараже Hill?", "minutes",
         "SELECT NULL,pct(WaitMinutes,95),COUNT(*) FROM t WHERE Garage='Hill'"),
        ("D", "Percentage of rows where LaborMinutes > 180 by Service", "%",
         "SELECT Service,100.0*SUM(LaborMinutes>180)/COUNT(*),COUNT(*),SUM(LaborMinutes>180),COUNT(*) FROM t GROUP BY Service"),
        ("N", "How much revenue was left after deducting parts costs for each garage?", "USD",
         "SELECT Garage,SUM(Revenue-PartsCost),COUNT(*) FROM t GROUP BY Garage"),
        ("D", "Count VehicleID with total Revenue > 1200 for Garage = Bay", "vehicles",
         "WITH b AS (SELECT * FROM t WHERE Garage='Bay') SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM b) FROM (SELECT VehicleID FROM b GROUP BY VehicleID HAVING SUM(Revenue)>1200)"),
        ("Average LaborMinutes in May 2026", "filter_date", "ClosedDate", "minutes",
         "SELECT NULL,AVG(LaborMinutes),COUNT(*) FROM t WHERE ClosedDate LIKE '2026-05-%'"),
        ("Average VehicleID for Tires", "identifier_measure"),
        "Top 1 Garage by total Revenue",
    ],
    "coworking": [
        ("D", "Average Hours by Plan", "hours", "SELECT Plan,AVG(Hours),COUNT(*) FROM t GROUP BY Plan"),
        ("N", "What did Team bookings at Tower bring in altogether?", "USD",
         "SELECT NULL,SUM(Revenue),COUNT(*) FROM t WHERE Plan='Team' AND Site='Tower'"),
        ("D", "Сколько строк где Hours >= 6 и Site = Quay?", "bookings",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE Hours>=6 AND Site='Quay'"),
        ("N", "How many companies used the Flex plan at least once?", "companies",
         "SELECT NULL,COUNT(DISTINCT CompanyID),COUNT(*) FROM t WHERE Plan='Flex'"),
        ("D", "P75 UsedSeats by Site", "seats", "SELECT Site,pct(UsedSeats,75),COUNT(*) FROM t GROUP BY Site"),
        ("N", "Какую долю всей выручки принёс тариф Solo в процентах?", "%",
         "SELECT NULL,100.0*SUM(Revenue*(Plan='Solo'))/SUM(Revenue),COUNT(*),SUM(Revenue*(Plan='Solo')),SUM(Revenue) FROM t"),
        ("D", "Rate of UsedSeats / Seats by Site", "%",
         "SELECT Site,100.0*SUM(UsedSeats)/SUM(Seats),COUNT(*),SUM(UsedSeats),SUM(Seats) FROM t GROUP BY Site"),
        ("N", "How many companies used over 60% of their booked seats when pooling all their bookings?", "companies",
         "SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM t) FROM (SELECT CompanyID FROM t GROUP BY CompanyID HAVING 100*SUM(UsedSeats)>60*SUM(Seats))"),
        ("Median Hours in April 2026", "filter_date", "BookingDate", "hours",
         "SELECT NULL,pct(Hours,50),COUNT(*) FROM t WHERE BookingDate LIKE '2026-04-%'"),
        ("Total CompanyID by Site", "identifier_measure"),
        "How long was a booking on average in hours for each plan?",
    ],
    "museums": [
        ("N", "Сколько посетителей принял каждый музей за весь период?", "visitors",
         "SELECT Museum,SUM(Visitors),COUNT(*) FROM t GROUP BY Museum"),
        ("D", "Total TicketRevenue for Museum = Art and Audience = School", "USD",
         "SELECT NULL,SUM(TicketRevenue),COUNT(*) FROM t WHERE Museum='Art' AND Audience='School'"),
        ("N", "How often did fewer people turn up than the number of tickets booked?", "visits",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE Visitors<Tickets"),
        ("D", "Count distinct OrganizerID by Audience", "organizers",
         "SELECT Audience,COUNT(DISTINCT OrganizerID),COUNT(*) FROM t GROUP BY Audience"),
        ("N", "What was the 80th percentile of group size in visitors at Science?", "visitors",
         "SELECT NULL,pct(Visitors,80),COUNT(*) FROM t WHERE Museum='Science'"),
        ("D", "Доля строк где Visitors >= 100", "%",
         "SELECT NULL,100.0*SUM(Visitors>=100)/COUNT(*),COUNT(*),SUM(Visitors>=100),COUNT(*) FROM t"),
        ("N", "What did it cost per actual visitor at each museum across all visits?", "USD",
         "SELECT Museum,1.0*SUM(Cost)/SUM(Visitors),COUNT(*),SUM(Cost),SUM(Visitors) FROM t GROUP BY Museum"),
        ("D", "Count OrganizerID with total Visitors > 300 by Museum", "organizers",
         "WITH s AS (SELECT Museum,OrganizerID,SUM(Visitors) v,COUNT(*) n FROM t GROUP BY Museum,OrganizerID) SELECT Museum,SUM(v>300),SUM(n) FROM s GROUP BY Museum"),
        ("Total Visitors in May 2026", "filter_date", "VisitDate", "visitors",
         "SELECT NULL,SUM(Visitors),COUNT(*) FROM t WHERE VisitDate LIKE '2026-05-%'"),
        ("Median OrganizerID for School", "identifier_measure"),
        "Total Visitors by Museum",
    ],
    "recycling": [
        ("D", "Median LoadKg by Material", "kg", "SELECT Material,pct(LoadKg,50),COUNT(*) FROM t GROUP BY Material"),
        ("N", "Какова суммарная стоимость обработки (Cost) стекла Glass на площадке Mill?", "USD",
         "SELECT NULL,SUM(Cost),COUNT(*) FROM t WHERE Material='Glass' AND Yard='Mill'"),
        ("D", "Count rows where RecoveredKg < 400 and Yard != Cliff", "loads",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE RecoveredKg<400 AND Yard<>'Cliff'"),
        ("N", "How many distinct haulers delivered at least one load heavier than 1,200 kg?", "haulers",
         "SELECT NULL,COUNT(DISTINCT HaulerID),COUNT(*) FROM t WHERE LoadKg>1200"),
        ("D", "P95 RecoveredKg for Paper", "kg", "SELECT NULL,pct(RecoveredKg,95),COUNT(*) FROM t WHERE Material='Paper'"),
        ("N", "What percentage of total recycling revenue came from metal loads?", "%",
         "SELECT NULL,100.0*SUM(Revenue*(Material='Metal'))/SUM(Revenue),COUNT(*),SUM(Revenue*(Material='Metal')),SUM(Revenue) FROM t"),
        ("D", "Сумма Revenue - Cost по Yard", "USD", "SELECT Yard,SUM(Revenue-Cost),COUNT(*) FROM t GROUP BY Yard"),
        ("N", "Which yard recovered the largest percentage of its incoming weight? Pool loads by yard.", "%",
         "SELECT Yard,100.0*SUM(RecoveredKg)/SUM(LoadKg),(SELECT COUNT(*) FROM t),SUM(RecoveredKg),SUM(LoadKg) FROM t GROUP BY Yard ORDER BY 2 DESC LIMIT 1"),
        ("Total RecoveredKg in May 2026", "filter_date", "ProcessDate", "kg",
         "SELECT NULL,SUM(RecoveredKg),COUNT(*) FROM t WHERE ProcessDate LIKE '2026-05-%'"),
        ("Average HaulerID by Yard", "identifier_measure"),
        "For each material, what was the median weight of a load in kilograms?",
    ],
    "veterinary": [
        ("N", "Which clinic had the shortest average wait in minutes?", "minutes",
         "SELECT Clinic,AVG(WaitMinutes),(SELECT COUNT(*) FROM t) FROM t GROUP BY Clinic ORDER BY 2 LIMIT 1"),
        ("D", "Total MedicineRevenue for Urgent in May 2026", "USD",
         "SELECT NULL,SUM(MedicineRevenue),COUNT(*) FROM t WHERE VisitType='Urgent' AND Date LIKE '2026-05-%'"),
        ("N", "Сколько срочных визитов (Urgent) сопровождалось ожиданием дольше получаса?", "visits",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE VisitType='Urgent' AND WaitMinutes>30"),
        ("D", "Count distinct PetID for Clinic = Ash", "pets", "SELECT NULL,COUNT(DISTINCT PetID),COUNT(*) FROM t WHERE Clinic='Ash'"),
        ("N", "How high was the 90th percentile of costs for dental visits?", "USD",
         "SELECT NULL,pct(Cost,90),COUNT(*) FROM t WHERE VisitType='Dental'"),
        ("D", "Percentage of rows where WaitMinutes <= 15 by Clinic", "%",
         "SELECT Clinic,100.0*SUM(WaitMinutes<=15)/COUNT(*),COUNT(*),SUM(WaitMinutes<=15),COUNT(*) FROM t GROUP BY Clinic"),
        ("N", "Сколько всего заработала каждая клиника на осмотрах и лекарствах вместе до вычета затрат?", "USD",
         "SELECT Clinic,SUM(ExamRevenue+MedicineRevenue),COUNT(*) FROM t GROUP BY Clinic"),
        ("D", "Count PetID with total ExamRevenue > 400", "pets",
         "SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM t) FROM (SELECT PetID FROM t GROUP BY PetID HAVING SUM(ExamRevenue)>400)"),
        ("Total Revenue by Clinic", "ambiguous_measure", "ExamRevenue", "USD",
         "SELECT Clinic,SUM(ExamRevenue),COUNT(*) FROM t GROUP BY Clinic"),
        ("Average Cost in December 2024", "period_outside"),
        "Bottom 1 Clinic by average WaitMinutes",
    ],
    "transit": [
        ("D", "Maximum DelayMinutes by Route", "minutes", "SELECT Route,MAX(DelayMinutes),COUNT(*) FROM t GROUP BY Route"),
        ("N", "How much fare revenue did the Late shift earn on the Loop route?", "USD",
         "SELECT NULL,SUM(FareRevenue),COUNT(*) FROM t WHERE Shift='Late' AND Route='Loop'"),
        ("D", "Сколько строк где DelayMinutes >= 10 и Boarded > 25?", "trips",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE DelayMinutes>=10 AND Boarded>25"),
        ("N", "How many different drivers ran an Express trip in April 2026?", "drivers",
         "SELECT NULL,COUNT(DISTINCT DriverID),COUNT(*) FROM t WHERE Route='Express' AND Date LIKE '2026-04-%'"),
        ("D", "P85 Boarded by Shift", "people", "SELECT Shift,pct(Boarded,85),COUNT(*) FROM t GROUP BY Shift"),
        ("N", "Какой процент всех рейсов пришёлся на маршрут Coast?", "%",
         "SELECT NULL,100.0*SUM(Route='Coast')/COUNT(*),COUNT(*),SUM(Route='Coast'),COUNT(*) FROM t"),
        ("D", "Rate of Boarded / Seats by Route", "%",
         "SELECT Route,100.0*SUM(Boarded)/SUM(Seats),COUNT(*),SUM(Boarded),SUM(Seats) FROM t GROUP BY Route"),
        ("N", "How many drivers had at least two trips delayed by more than 15 minutes?", "drivers",
         "SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM t) FROM (SELECT DriverID FROM t GROUP BY DriverID HAVING SUM(DelayMinutes>15)>=2)"),
        ("Average Revenue by Route", "ambiguous_measure", "FareRevenue", "USD",
         "SELECT Route,AVG(FareRevenue),COUNT(*) FROM t GROUP BY Route"),
        ("Total Boarded in March 2026", "period_outside"),
        "What was the longest delay in minutes on each route?",
    ],
    "legal": [
        ("N", "Сколько часов выставила клиентам каждая команда по полю BillableHours?", "hours",
         "SELECT Team,SUM(BillableHours),COUNT(*) FROM t GROUP BY Team"),
        ("D", "Median HourlyRevenue where Matter = Lease in April 2026", "USD",
         "SELECT NULL,pct(HourlyRevenue,50),COUNT(*) FROM t WHERE Matter='Lease' AND Date LIKE '2026-04-%'"),
        ("N", "How many entries logged more hours than we could bill?", "entries",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE LoggedHours>BillableHours"),
        ("D", "Count distinct ClientID by Team for Patent", "clients",
         "SELECT Team,COUNT(DISTINCT ClientID),COUNT(*) FROM t WHERE Matter='Patent' GROUP BY Team"),
        ("N", "What is the 75th percentile of fixed fees on dispute entries?", "USD",
         "SELECT NULL,pct(FixedRevenue,75),COUNT(*) FROM t WHERE Matter='Dispute'"),
        ("D", "Доля строк где Cost > 500 по Team", "%",
         "SELECT Team,100.0*SUM(Cost>500)/COUNT(*),COUNT(*),SUM(Cost>500),COUNT(*) FROM t GROUP BY Team"),
        ("N", "How many unbilled hours did each team record in total? Subtract billed hours from logged hours.", "hours",
         "SELECT Team,SUM(LoggedHours-BillableHours),COUNT(*) FROM t GROUP BY Team"),
        ("D", "Count ClientID with total HourlyRevenue > total Cost", "clients",
         "SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM t) FROM (SELECT ClientID FROM t GROUP BY ClientID HAVING SUM(HourlyRevenue)>SUM(Cost))"),
        ("Total Revenue by Matter", "ambiguous_measure", "FixedRevenue", "USD",
         "SELECT Matter,SUM(FixedRevenue),COUNT(*) FROM t GROUP BY Matter"),
        ("Median LoggedHours in January 2027", "period_outside"),
        "Total BillableHours by Team",
    ],
    "laundry": [
        ("D", "Average CycleMinutes by Mode", "minutes", "SELECT Mode,AVG(CycleMinutes),COUNT(*) FROM t GROUP BY Mode"),
        ("N", "Какой общий вес в кг приняли в пункте Plaza за май 2026 года?", "kg",
         "SELECT NULL,SUM(WeightKg),COUNT(*) FROM t WHERE Outlet='Plaza' AND Date LIKE '2026-05-%'"),
        ("D", "Count rows where PressRevenue = 0 and Mode = Regular", "orders",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE PressRevenue=0 AND Mode='Regular'"),
        ("N", "How many individual clients used express laundry at Park?", "clients",
         "SELECT NULL,COUNT(DISTINCT ClientID),COUNT(*) FROM t WHERE Mode='Express' AND Outlet='Park'"),
        ("D", "P90 WeightKg by Outlet", "kg", "SELECT Outlet,pct(WeightKg,90),COUNT(*) FROM t GROUP BY Outlet"),
        ("N", "What percentage of wash revenue was generated by Express orders?", "%",
         "SELECT NULL,100.0*SUM(WashRevenue*(Mode='Express'))/SUM(WashRevenue),COUNT(*),SUM(WashRevenue*(Mode='Express')),SUM(WashRevenue) FROM t"),
        ("D", "Медиана WashRevenue + PressRevenue по Outlet", "USD",
         "SELECT Outlet,pct(WashRevenue+PressRevenue,50),COUNT(*) FROM t GROUP BY Outlet"),
        ("N", "Which outlet had the lowest expense per kilogram across all orders combined?", "USD",
         "SELECT Outlet,1.0*SUM(Cost)/SUM(WeightKg),(SELECT COUNT(*) FROM t),SUM(Cost),SUM(WeightKg) FROM t GROUP BY Outlet ORDER BY 2 LIMIT 1"),
        ("Median Revenue by Outlet", "ambiguous_measure", "PressRevenue", "USD",
         "SELECT Outlet,pct(PressRevenue,50),COUNT(*) FROM t GROUP BY Outlet"),
        ("Total WashRevenue in July 2025", "period_outside"),
        "How many minutes does the typical cycle take in each mode, using the mean?",
    ],
    "recruitment": [
        ("N", "Which office made the most hires in total?", "hires",
         "SELECT Office,SUM(Hires),(SELECT COUNT(*) FROM t) FROM t GROUP BY Office ORDER BY 2 DESC LIMIT 1"),
        ("D", "Сумма Applicants для Sector = Design", "applicants",
         "SELECT NULL,SUM(Applicants),COUNT(*) FROM t WHERE Sector='Design'"),
        ("N", "How many openings attracted 50 or more applicants but only one hire?", "openings",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE Applicants>=50 AND Hires=1"),
        ("D", "Count distinct EmployerID by Sector in May 2026", "employers",
         "SELECT Sector,COUNT(DISTINCT EmployerID),COUNT(*) FROM t WHERE Date LIKE '2026-05-%' GROUP BY Sector"),
        ("N", "Каков 95-й процентиль числа дней до закрытия вакансии в офисе Pond?", "days",
         "SELECT NULL,pct(DaysOpen,95),COUNT(*) FROM t WHERE Office='Pond'"),
        ("D", "Share of total PlacementRevenue from IT", "%",
         "SELECT NULL,100.0*SUM(PlacementRevenue*(Sector='IT'))/SUM(PlacementRevenue),COUNT(*),SUM(PlacementRevenue*(Sector='IT')),SUM(PlacementRevenue) FROM t"),
        ("N", "What percentage of applicants were hired overall by sector? Pool applicants across openings.", "%",
         "SELECT Sector,100.0*SUM(Hires)/SUM(Applicants),COUNT(*),SUM(Hires),SUM(Applicants) FROM t GROUP BY Sector"),
        ("D", "Count EmployerID with total Hires > 10 by Office", "employers",
         "WITH x AS (SELECT Office,EmployerID,SUM(Hires) h,COUNT(*) n FROM t GROUP BY Office,EmployerID) SELECT Office,SUM(h>10),SUM(n) FROM x GROUP BY Office"),
        ("Total Revenue for Sector = Sales", "ambiguous_measure", "PlacementRevenue", "USD",
         "SELECT NULL,SUM(PlacementRevenue),COUNT(*) FROM t WHERE Sector='Sales'"),
        ("Average DaysOpen in June 2026", "period_outside"),
        "Top 1 Office by total Hires",
    ],
    "fitness": [
        ("D", "Median DurationMinutes by Club", "minutes", "SELECT Club,pct(DurationMinutes,50),COUNT(*) FROM t GROUP BY Club"),
        ("N", "What was the total revenue from Basic members in April 2026?", "USD",
         "SELECT NULL,SUM(Revenue),COUNT(*) FROM t WHERE Tier='Basic' AND Date LIKE '2026-04-%'"),
        ("D", "Count rows where DiscountRate >= 20% and DurationMinutes >= 60", "sessions",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE DiscountRate>=0.20 AND DurationMinutes>=60"),
        ("N", "Сколько разных клиентов хотя бы раз посетили клуб Flow?", "members",
         "SELECT NULL,COUNT(DISTINCT MemberID),COUNT(*) FROM t WHERE Club='Flow'"),
        ("D", "P80 Revenue by Tier", "USD", "SELECT Tier,pct(Revenue,80),COUNT(*) FROM t GROUP BY Tier"),
        ("N", "What proportion of sessions lasted at least an hour, in percent?", "%",
         "SELECT NULL,100.0*SUM(DurationMinutes>=60)/COUNT(*),COUNT(*),SUM(DurationMinutes>=60),COUNT(*) FROM t"),
        ("D", "Среднее Revenue - Cost по Club", "USD", "SELECT Club,AVG(Revenue-Cost),COUNT(*) FROM t GROUP BY Club"),
        ("N", "How many members spent over three hours training in total during May 2026?", "members",
         "WITH x AS (SELECT * FROM t WHERE Date LIKE '2026-05-%') SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM x) FROM (SELECT MemberID FROM x GROUP BY MemberID HAVING SUM(DurationMinutes)>180)"),
        ("Total Revenue for Elite", "filter_ambiguous", "Tier", "USD",
         "SELECT NULL,SUM(Revenue),COUNT(*) FROM t WHERE Tier='Elite'"),
        ("Total DiscountRate by Club", "sum_rate"),
        "For each club, what is the median session length in minutes?",
    ],
    "parking": [
        ("N", "В какой зоне средняя длительность парковки в минутах самая большая?", "minutes",
         "SELECT Zone,AVG(Minutes),(SELECT COUNT(*) FROM t) FROM t GROUP BY Zone ORDER BY 2 DESC LIMIT 1"),
        ("D", "Total Revenue where Zone = South and Minutes > 120", "USD",
         "SELECT NULL,SUM(Revenue),COUNT(*) FROM t WHERE Zone='South' AND Minutes>120"),
        ("N", "How many parking stays in May 2026 were shorter than half an hour?", "stays",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE Date LIKE '2026-05-%' AND Minutes<30"),
        ("D", "Count distinct PermitID by Zone", "permits", "SELECT Zone,COUNT(DISTINCT PermitID),COUNT(*) FROM t GROUP BY Zone"),
        ("N", "For the South zone, what was the 90th percentile of parking revenue per stay?", "USD",
         "SELECT NULL,pct(Revenue,90),COUNT(*) FROM t WHERE Zone='South'"),
        ("D", "Доля строк где Minutes > 240 по Zone", "%",
         "SELECT Zone,100.0*SUM(Minutes>240)/COUNT(*),COUNT(*),SUM(Minutes>240),COUNT(*) FROM t GROUP BY Zone"),
        ("N", "How much did each zone retain in total after subtracting Cost from Revenue?", "USD",
         "SELECT Zone,SUM(Revenue-Cost),COUNT(*) FROM t GROUP BY Zone"),
        ("D", "Count PermitID with total Minutes > 600", "permits",
         "SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM t) FROM (SELECT PermitID FROM t GROUP BY PermitID HAVING SUM(Minutes)>600)"),
        ("Average Minutes for Central", "filter_ambiguous", "Zone", "minutes",
         "SELECT NULL,AVG(Minutes),COUNT(*) FROM t WHERE Zone='Central'"),
        ("Sum TaxRate by HomeZone", "sum_rate"),
        "Top 1 Zone by average Minutes",
    ],
    "water": [
        ("D", "Total BilledLiters by District", "liters", "SELECT District,SUM(BilledLiters),COUNT(*) FROM t GROUP BY District"),
        ("N", "Сколько литров подали в район Delta в апреле 2026 года?", "liters",
         "SELECT NULL,SUM(SuppliedLiters),COUNT(*) FROM t WHERE District='Delta' AND Date LIKE '2026-04-%'"),
        ("D", "Count rows where LossRate > 15% by District", "readings",
         "SELECT District,SUM(LossRate>0.15),SUM(LossRate>0.15) FROM t GROUP BY District"),
        ("N", "How many meters on the Standard tariff recorded more than 3,000 billed liters at least once?", "meters",
         "SELECT NULL,COUNT(DISTINCT MeterID),COUNT(*) FROM t WHERE Tariff='Standard' AND BilledLiters>3000"),
        ("D", "95-й перцентиль Cost по Tariff", "USD", "SELECT Tariff,pct(Cost,95),COUNT(*) FROM t GROUP BY Tariff"),
        ("N", "What percentage of all supplied liters was billed across the entire network?", "%",
         "SELECT NULL,100.0*SUM(BilledLiters)/SUM(SuppliedLiters),COUNT(*),SUM(BilledLiters),SUM(SuppliedLiters) FROM t"),
        ("D", "Total SuppliedLiters - BilledLiters by District", "liters",
         "SELECT District,SUM(SuppliedLiters-BilledLiters),COUNT(*) FROM t GROUP BY District"),
        ("N", "How many meters lost more than 1,000 liters in total, measured as supply minus billed volume?", "meters",
         "SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM t) FROM (SELECT MeterID FROM t GROUP BY MeterID HAVING SUM(SuppliedLiters)-SUM(BilledLiters)>1000)"),
        ("Total Cost for Rural", "filter_ambiguous", "Tariff", "USD",
         "SELECT NULL,SUM(Cost),COUNT(*) FROM t WHERE Tariff='Rural'"),
        ("Total LossRate by District", "sum_rate"),
        "How many liters were billed in each district altogether?",
    ],
    "rentals": [
        ("N", "Which pickup branch earned the highest total revenue?", "USD",
         "SELECT Branch,SUM(Revenue),(SELECT COUNT(*) FROM t) FROM t GROUP BY Branch ORDER BY 2 DESC LIMIT 1"),
        ("D", "Среднее Cost для ReturnBranch = Sand", "USD", "SELECT NULL,AVG(Cost),COUNT(*) FROM t WHERE ReturnBranch='Sand'"),
        ("N", "How many rentals lasted a week or more with a discount of at least ten percent?", "rentals",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE RentalDays>=7 AND DiscountRate>=0.10"),
        ("D", "Count distinct AssetID by ReturnBranch", "assets", "SELECT ReturnBranch,COUNT(DISTINCT AssetID),COUNT(*) FROM t GROUP BY ReturnBranch"),
        ("N", "Чему равен 90-й процентиль длительности аренды в днях для выдач в Pearl?", "days",
         "SELECT NULL,pct(RentalDays,90),COUNT(*) FROM t WHERE Branch='Pearl'"),
        ("D", "Percentage of rows where RentalDays > 10", "%",
         "SELECT NULL,100.0*SUM(RentalDays>10)/COUNT(*),COUNT(*),SUM(RentalDays>10),COUNT(*) FROM t"),
        ("N", "How much does each rental day cost us on average across the fleet? Divide total cost by total rental days.", "USD",
         "SELECT NULL,1.0*SUM(Cost)/SUM(RentalDays),COUNT(*),SUM(Cost),SUM(RentalDays) FROM t"),
        ("D", "Count AssetID with total Revenue > 900 in April 2026", "assets",
         "WITH x AS (SELECT * FROM t WHERE Date LIKE '2026-04-%') SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM x) FROM (SELECT AssetID FROM x GROUP BY AssetID HAVING SUM(Revenue)>900)"),
        ("Median RentalDays for Lime", "filter_ambiguous", "ReturnBranch", "days",
         "SELECT NULL,pct(RentalDays,50),COUNT(*) FROM t WHERE ReturnBranch='Lime'"),
        ("Sum DiscountRate by ReturnBranch", "sum_rate"),
        "Top 1 Branch by total Revenue",
    ],
    "fundraising": [
        ("D", "Total Amount by Campaign", "USD", "SELECT Campaign,SUM(Amount),COUNT(*) FROM t GROUP BY Campaign"),
        ("N", "How much money did the Books campaign receive by mail?", "USD",
         "SELECT NULL,SUM(Amount),COUNT(*) FROM t WHERE Campaign='Books' AND Channel='Mail'"),
        ("D", "Сколько строк где Amount >= 300 и Channel = Phone?", "gifts",
         "SELECT NULL,COUNT(*),COUNT(*) FROM t WHERE Amount>=300 AND Channel='Phone'"),
        ("N", "How many different donors supported the Trees campaign during May 2026?", "donors",
         "SELECT NULL,COUNT(DISTINCT DonorID),COUNT(*) FROM t WHERE Campaign='Trees' AND Date LIKE '2026-05-%'"),
        ("D", "P75 Amount by Channel", "USD", "SELECT Channel,pct(Amount,75),COUNT(*) FROM t GROUP BY Channel"),
        ("N", "Какой процент общей суммы пожертвований поступил по телефону (Phone)?", "%",
         "SELECT NULL,100.0*SUM(Amount*(Channel='Phone'))/SUM(Amount),COUNT(*),SUM(Amount*(Channel='Phone')),SUM(Amount) FROM t"),
        ("D", "Total Amount - ProcessingCost by Campaign", "USD",
         "SELECT Campaign,SUM(Amount-ProcessingCost),COUNT(*) FROM t GROUP BY Campaign"),
        ("N", "How many donors gave more than $1,000 in total before processing fees?", "donors",
         "SELECT NULL,COUNT(*),(SELECT COUNT(*) FROM t) FROM (SELECT DonorID FROM t GROUP BY DonorID HAVING SUM(Amount)>1000)"),
        ("Total Amount for Online", "filter_ambiguous", "Channel", "USD",
         "SELECT NULL,SUM(Amount),COUNT(*) FROM t WHERE Channel='Online'"),
        ("Total MatchRate by Campaign", "sum_rate"),
        "How much did each campaign raise in gross donations?",
    ],
}


def _key(db, unit, query):
    rows = list(db.execute(query))
    values = {label or "": value for label, value, *_ in rows}
    if not rows or len(values) != len(rows) or not all(math.isfinite(v) for v in values.values()):
        raise ValueError(query)
    parts = {label or "": pair for label, _, _, *pair in rows if pair}
    if unit == "%" and parts.keys() != values.keys():
        raise ValueError(query)
    return dict(expected="answer", unit=unit, values=values, used=sum(r[2] for r in rows), parts=parts, sql=query)


def references(domain, raw):
    reader = csv.reader(io.StringIO(raw.decode("utf-8")))
    names = next(reader)
    with closing(sqlite3.connect(":memory:")) as db:
        db.create_aggregate("pct", 2, Percentile)
        db.execute("CREATE TABLE t (" + ", ".join(f'"{name}" NUMERIC' for name in names) + ")")
        db.executemany("INSERT INTO t VALUES (" + ",".join("?" for _ in names) + ")", reader)
        *numeric, clarification, refusal, alternate = QUESTIONS[domain]
        for index, (skill, spec) in enumerate(zip(SKILLS[:8], numeric, strict=True), 1):
            style, question, unit, query = spec
            case = dict(name=f"{domain}_{index:02}", domain=domain, skill=skill, question=question,
                        language="ru" if any("а" <= c <= "я" for c in question.lower()) else "en",
                        style={"D": "direct", "N": "natural"}[style], **_key(db, unit, query))
            if index == 1:
                case["alternate"] = alternate
            yield case
        question, code, reply, unit, query = clarification
        yield dict(name=f"{domain}_09", domain=domain, skill="ask", style="control", language="en",
                   question=question, expected="ask", reason=code, reply=reply, continuation=_key(db, unit, query))
        question, code = refusal
        yield dict(name=f"{domain}_10", domain=domain, skill="stop", style="control", language="en",
                   question=question, expected="stop", reason=code)


def prepare():
    inputs = {name: csv_bytes(rows) for name, rows in tables().items()}
    manifest = dict(version=VERSION, inputs={d: hashlib.sha256(raw).hexdigest() for d, raw in inputs.items()},
                    cases=[case for domain in DOMAINS for case in references(domain, inputs[domain])])
    return inputs, manifest
