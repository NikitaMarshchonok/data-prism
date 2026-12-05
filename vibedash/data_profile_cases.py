"""Tables from many fields with a known answer to "what kind of data is this?".

Each case builds a small, realistic table (retail, SaaS, banking, medicine,
sport, education, physics, astronomy, industry) and states its primary shape
and the facts the profiler must find (time step, entity, split, change).
Column names follow each field's habits, including Russian names, so the
profiler is not tuned to one kind of business table.  The task router reuses
these cases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Case:
    name: str
    domain: str
    build: Callable[[np.random.Generator], pd.DataFrame]
    primary: str
    expect: Dict[str, object] = field(default_factory=dict)
    prompt: str = ""


def _retail_panel(rng):
    weeks = pd.date_range("2024-01-07", periods=60, freq="W")
    rows = []
    for store in range(1, 13):
        level = rng.lognormal(9, 0.5)
        for index, week in enumerate(weeks):
            rows.append({"Store": f"S{store:02d}", "Week": week.date().isoformat(),
                         "Weekly_Sales": round(level * (1 + 0.2 * np.sin(index / 8)) * rng.lognormal(0, 0.1), 2),
                         "Holiday": int(index % 13 == 0)})
    return pd.DataFrame(rows)


def _saas_daily(rng):
    days = pd.date_range("2025-01-01", periods=200, freq="D")
    return pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "signups": rng.poisson(120, 200),
                         "revenue": np.round(rng.normal(5000, 400, 200), 2)})


def _ab_users(rng):
    users = 4000
    group = rng.choice(["control", "treatment"], users)
    return pd.DataFrame({"user_id": np.arange(100000, 100000 + users), "group": group,
                         "converted": (rng.random(users) < np.where(group == "treatment", 0.11, 0.10)).astype(int),
                         "revenue": np.round(rng.exponential(20, users), 2)})


def _clinical_trial(rng):
    patients = 600
    arm = rng.choice(["placebo", "treatment"], patients)
    return pd.DataFrame({"patient_id": [f"P{i:04d}" for i in range(patients)], "arm": arm,
                         "age": rng.integers(30, 80, patients), "baseline_bp": np.round(rng.normal(150, 12, patients), 1),
                         "bp_after_12w": np.round(rng.normal(140, 12, patients), 1)})


def _bank_loans(rng):
    clients = 1500
    income = np.round(rng.lognormal(10.5, 0.4, clients), 0)
    return pd.DataFrame({"client_id": np.arange(1, clients + 1) * 7 + 1000, "income": income,
                         "loan_amount": np.round(income * rng.uniform(0.2, 2.0, clients), 0),
                         "employment_years": rng.integers(0, 30, clients),
                         "region": rng.choice(["North", "South", "East", "West"], clients),
                         "default": rng.choice(["no", "yes"], clients, p=[0.9, 0.1])})


def _sport_players(rng):
    rows = []
    matches = pd.date_range("2024-08-10", periods=30, freq="7D")
    for player in range(25):
        for match in matches:
            rows.append({"player": f"Player {player:02d}", "match_date": match.date().isoformat(),
                         "minutes": int(rng.integers(0, 91)), "distance_km": round(float(rng.normal(9, 1.5)), 2),
                         "sprints": int(rng.poisson(20))})
    return pd.DataFrame(rows)


def _school_program(rng):
    rows = []
    months = pd.date_range("2022-09-01", periods=24, freq="MS")
    for school in range(16):
        start = 12 if school < 6 else None
        for index, month in enumerate(months):
            rows.append({"school": f"School {school:02d}", "month": month.date().isoformat(),
                         "tutoring": "yes" if start is not None and index >= start else "no",
                         "avg_score": round(float(rng.normal(70, 5)), 1)})
    return pd.DataFrame(rows)


def _physics_lab(rng):
    runs = 300
    voltage = rng.uniform(0.5, 12, runs)
    return pd.DataFrame({"run": np.arange(1, runs + 1), "voltage_V": np.round(voltage, 3),
                         "current_mA": np.round(voltage / 0.47 + rng.normal(0, 0.3, runs), 3),
                         "temperature_C": np.round(rng.normal(22, 0.5, runs), 2),
                         "sigma_current": np.round(rng.uniform(0.2, 0.4, runs), 3)})


def _light_curve(rng):
    points = 400
    mjd = np.sort(58000 + rng.uniform(0, 300, points))
    return pd.DataFrame({"mjd": np.round(mjd, 5), "flux": np.round(1 + 0.05 * np.sin(mjd / 3.2) + rng.normal(0, 0.01, points), 5),
                         "flux_err": np.round(rng.uniform(0.008, 0.012, points), 5), "band": rng.choice(["g", "r"], points)})


def _sensors_hourly(rng):
    hours = pd.date_range("2025-03-01", periods=24 * 14, freq="h")
    rows = []
    for sensor in range(8):
        for hour in hours:
            rows.append({"sensor_id": f"T{sensor}", "timestamp": hour.isoformat(),
                         "temperature": round(float(20 + 5 * np.sin(hour.hour / 24 * 2 * np.pi) + rng.normal(0, 0.5)), 2)})
    return pd.DataFrame(rows)


def _russian_shops(rng):
    days = pd.date_range("2025-01-01", periods=90, freq="D")
    rows = []
    for shop in ["Москва", "Казань", "Самара", "Пермь", "Тула"]:
        for day in days:
            rows.append({"магазин": shop, "дата": day.strftime("%Y-%m-%d"), "продажи": int(rng.poisson(300)),
                         "чеки": int(rng.poisson(80))})
    return pd.DataFrame(rows)


def _survey(rng):
    people = 800
    return pd.DataFrame({"respondent": np.arange(1, people + 1), "age_group": rng.choice(["18-24", "25-34", "35-54", "55+"], people),
                         "satisfaction": rng.integers(1, 6, people), "would_recommend": rng.choice(["yes", "no"], people)})


def _promo_question(rng):
    days = pd.date_range("2025-03-01", periods=120, freq="D")
    return pd.DataFrame({"Date": days.strftime("%Y-%m-%d"), "Orders": rng.poisson(200, 120)})


CASES = (
    Case("retail_store_weeks", "retail", _retail_panel, "panel",
         {"time.resolution": "weekly", "entity.column": "Store", "entity.count": 12}),
    Case("saas_daily_metrics", "saas", _saas_daily, "time_series", {"time.resolution": "daily", "time.periods": 200}),
    Case("ab_test_users", "product", _ab_users, "experiment", {"experiment.column": "group", "experiment.control": "control"}),
    Case("clinical_trial", "medicine", _clinical_trial, "experiment", {"experiment.column": "arm"},
         prompt="Did the treatment arm lower blood pressure compared with placebo?"),
    Case("bank_loans", "banking", _bank_loans, "table", {"time": None}),
    Case("football_players", "sport", _sport_players, "panel",
         {"time.resolution": "weekly", "entity.column": "player", "entity.count": 25}),
    Case("tutoring_program", "education", _school_program, "before_after",
         {"change.column": "tutoring", "change.switched_units": 6, "change.comparison_units": 10,
          "time.resolution": "monthly"}),
    Case("ohm_law_lab", "physics", _physics_lab, "table", {"time": None}),
    Case("variable_star_light_curve", "astronomy", _light_curve, "time_series",
         {"time.kind": "number", "time.column": "mjd", "time.regular": False}),
    Case("factory_sensors", "industry", _sensors_hourly, "panel",
         {"time.resolution": "hourly", "entity.column": "sensor_id", "entity.count": 8}),
    Case("russian_shop_sales", "retail (Russian names)", _russian_shops, "panel",
         {"time.resolution": "daily", "entity.column": "магазин", "entity.count": 5}),
    Case("customer_survey", "research", _survey, "table", {"time": None, "experiment": None}),
    Case("promotion_question", "retail", _promo_question, "before_after", {"change.source": "question"},
         prompt="Did the promotion launched on 2025-05-01 increase orders?"),
)


def lookup(profile: Dict[str, object], path: str) -> Optional[object]:
    value: object = profile
    for part in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value
