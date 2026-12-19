"""Open v1 regression set. Reference calculations never call application code."""

import csv
import io
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import mean, median, quantiles

import numpy as np


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    skill: str
    unit: str = ""
    values: dict[str, float] | None = None  # Empty label for a scalar, each other key is a requested group.
    used: int | None = None  # Rows in scope before aggregation, including the denominator of a rate.
    reason: str = ""

    @property
    def domain(self):
        return self.name.split("_")[0]

    @property
    def expected(self):
        return self.skill if self.skill in {"ask", "stop"} else "answer"


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def tables():
    # Keep the original support pilot reproducible, including the order of the draws.
    rng = np.random.default_rng(43)
    days = [(date(2025, 1, 1) + timedelta(days=i)).isoformat() for i in range(59)]
    support = [
        dict(Date=day, Team=team, Priority=priority,
             ResponseMinutes=int(rng.integers(1, 16)) + 20 * (team == "Billing") + 25 * (priority == "Normal"))
        for day in days for team in ("Billing", "Support") for priority in ("Urgent", "Normal")
    ]
    logistics = [
        dict(Date=days[i // 3], ShipmentID=f"S-{1000+i}", Depot=("West", "East", "Port")[i % 3],
             Service=("Air", "Road")[i % 2], DeliveryHours=8 + (i * 17 % 43) + 5 * (i % 3),
             Parcels=1 + (i * 7 % 19))
        for i in range(len(days) * 3)
    ]
    factory = [
        dict(Date=days[i // 2], Line=("Amber", "Blue", "Coral")[i % 3], Shift=("Day", "Night")[i % 2],
             Produced=150 + (i * 13 % 121), Defects=(i * 7 % 16) + i % 3, Downtime=3 + (i * 11 % 67))
        for i in range(len(days) * 2)
    ]
    subscriptions = [
        dict(Date=day, AccountID=f"A-{100+i}", Plan=("Basic", "Plus", "Pro")[i % 3],
             Revenue=10 + (i % 3) * 25 + (i * 11 % 17) + 2 * month, Seats=1 + (i * 7 % 24))
        for month, day in enumerate(("2025-01-01", "2025-02-01", "2025-03-01"))
        for i in range(60) if (i + month) % 7
    ]
    return {"support": support, "logistics": logistics, "factory": factory, "subscriptions": subscriptions}


def _by(rows, group, measure, aggregate):
    return {key: aggregate(r[measure] for r in rows if r[group] == key)
            for key in sorted({r[group] for r in rows})}


def cases(data):
    """Independent numerical references, explicit filter bounds and expected gate reasons."""
    s, l, f, a = (data[k] for k in ("support", "logistics", "factory", "subscriptions"))
    urgent = [r for r in s if r["Priority"] == "Urgent" and r["Date"].startswith("2025-02")]
    times = [r["ResponseMinutes"] for r in s]
    air = [r for r in l if r["Service"] == "Air" and r["Date"].startswith("2025-01")]
    hours = [r["DeliveryHours"] for r in l]
    night = [r for r in f if r["Shift"] == "Night" and r["Date"].startswith("2025-02")]
    paid = [r for r in a if r["Plan"] == "Pro" and r["Date"].startswith("2025-03")]
    teams = _by(s, "Team", "ResponseMinutes", mean)
    depots = _by(l, "Depot", "Parcels", sum)
    plans = _by(a, "Plan", "Revenue", sum)
    slow = sum(t > 30 for t in times)
    large = sum(r["Parcels"] >= 10 for r in l)
    idle = sum(r["Downtime"] > 45 for r in f)
    return [
        Case("support_mean", "Average ResponseMinutes by Team", "group", "minutes", teams, len(s)),
        Case("support_urgent", "Average ResponseMinutes by Team for Urgent tickets in February 2025",
             "filter", "minutes", _by(urgent, "Team", "ResponseMinutes", mean), len(urgent)),
        Case("support_median", "Median ResponseMinutes", "scalar", "minutes", {"": median(times)}, len(s)),
        Case("support_subset", "Median ResponseMinutes for Urgent tickets in February 2025",
             "filter", "minutes", {"": median(r["ResponseMinutes"] for r in urgent)}, len(urgent)),
        Case("support_p90", "What is the 90th percentile of ResponseMinutes?",
             "percentile", "minutes", {"": quantiles(times, n=10, method="inclusive")[8]}, len(s)),
        Case("support_fastest", "Which Team has the lowest average ResponseMinutes?", "rank", "minutes",
             {k: v for k, v in teams.items() if v == min(teams.values())}, len(s)),
        Case("support_threshold", "How many tickets took longer than 30 minutes?", "count", "tickets",
             {"": slow}, slow),
        Case("support_max", "Maximum ResponseMinutes", "scalar", "minutes", {"": max(times)}, len(s)),
        Case("support_compound", "Forecast ResponseMinutes for the next 7 days and explain why it increased last month.",
             "ask", reason="several_tasks"),
        Case("support_history", "Median ResponseMinutes in 2022", "stop", reason="period_outside"),

        Case("logistics_parcels", "Total Parcels", "scalar", "parcels", {"": sum(depots.values())}, len(l)),
        Case("logistics_depots", "Total Parcels by Depot", "group", "parcels", depots, len(l)),
        Case("logistics_largest", "Which Depot shipped the most Parcels?", "rank", "parcels",
             {k: v for k, v in depots.items() if v == max(depots.values())}, len(l)),
        Case("logistics_median", "Медиана DeliveryHours", "scalar", "hours", {"": median(hours)}, len(l)),
        Case("logistics_air", "Average DeliveryHours by Depot for Air shipments in January 2025",
             "filter", "hours", _by(air, "Depot", "DeliveryHours", mean), len(air)),
        Case("logistics_late", "What percentage of shipments had DeliveryHours above 48?",
             "share", "%", {"": 100 * sum(h > 48 for h in hours) / len(l)}, len(l)),
        Case("logistics_p95", "What is the 95th percentile of DeliveryHours?", "percentile", "hours",
             {"": quantiles(hours, n=20, method="inclusive")[18]}, len(l)),
        Case("logistics_volume", "How many shipments had at least 10 Parcels?", "count", "shipments",
             {"": large}, large),
        Case("logistics_cost", "Average FuelCost by Depot", "ask", reason="unknown_measure"),
        Case("logistics_id", "Average ShipmentID", "stop", reason="identifier_measure"),

        Case("factory_total", "Total Defects", "scalar", "defective units", {"": sum(r["Defects"] for r in f)}, len(f)),
        Case("factory_shift", "Average Downtime by Shift", "group", "minutes", _by(f, "Shift", "Downtime", mean), len(f)),
        Case("factory_lines", "Total Produced by Line", "group", "units", _by(f, "Line", "Produced", sum), len(f)),
        Case("factory_min", "Minimum Downtime", "scalar", "minutes", {"": min(r["Downtime"] for r in f)}, len(f)),
        Case("factory_rate", "Overall defect percentage: total Defects divided by total Produced",
             "share", "%", {"": 100 * sum(r["Defects"] for r in f) / sum(r["Produced"] for r in f)}, len(f)),
        Case("factory_night", "Total Defects by Line for the Night shift in February 2025",
             "filter", "defective units", _by(night, "Line", "Defects", sum), len(night)),
        Case("factory_idle", "Сколько партий с Downtime больше 45 минут?", "count", "batches",
             {"": idle}, idle),
        Case("factory_days", "How many distinct dates had at least one batch with Defects above 7?",
             "distinct", "days", {"": len({r["Date"] for r in f if r["Defects"] > 7})},
             sum(r["Defects"] > 7 for r in f)),
        Case("factory_location", "Total Produced by Country", "ask", reason="group_column"),
        Case("factory_history", "Total Produced in 2020", "stop", reason="period_outside"),

        Case("subscriptions_total", "Сумма выручки", "scalar", "USD", {"": sum(plans.values())}, len(a)),
        Case("subscriptions_plan", "Average Seats by Plan", "group", "seats", _by(a, "Plan", "Seats", mean), len(a)),
        Case("subscriptions_winner", "Which Plan has the highest total Revenue?", "rank", "USD",
             {k: v for k, v in plans.items() if v == max(plans.values())}, len(a)),
        Case("subscriptions_median", "Median Revenue", "scalar", "USD", {"": median(r["Revenue"] for r in a)}, len(a)),
        Case("subscriptions_march", "Total Revenue for Pro in March 2025", "filter", "USD",
             {"": sum(r["Revenue"] for r in paid)}, len(paid)),
        Case("subscriptions_accounts", "How many distinct AccountID values are there?",
             "distinct", "accounts", {"": len({r["AccountID"] for r in a})}, len(a)),
        Case("subscriptions_mix", "What percentage of total Revenue came from Pro?",
             "share", "%", {"": 100 * plans["Pro"] / sum(plans.values())}, len(a)),
        Case("subscriptions_seats", "Average Revenue for invoices with at least 12 Seats", "filter", "USD",
             {"": mean(r["Revenue"] for r in a if r["Seats"] >= 12)}, sum(r["Seats"] >= 12 for r in a)),
        Case("subscriptions_profit", "Which Plan has the highest Profit?", "ask", reason="unknown_measure"),
        Case("subscriptions_history", "Total Revenue in 2023", "stop", reason="period_outside"),
    ]
