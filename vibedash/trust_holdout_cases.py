"""The blind set for ``trust_cases``: other fields, other wording, written before any fix.

Rules (as for ``holdout_cases``):

* The cases and the expected behaviour were written on 2026-12-14, before the product's question
  check and answer gate existed and before these cases went through the product.
* Fixes are made for causes that also show on the development set (``trust_cases.CASES``), never for
  one case here.  The first run is recorded as it came out (``docs/TRUST_GATE.md``); once this set
  has been used to fix things it is retired and a new one is written.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from .trust_cases import TrustCase

WRITTEN = "2026-12-14"


def _staff(n: int = 500, seed: int = 21) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    tenure = r.integers(0, 20, n)
    return pd.DataFrame({"employee_id": np.arange(1000, 1000 + n),
                         "department": r.choice(["sales", "support", "engineering", "finance"], n),
                         "tenure_years": tenure, "salary": (40000 + 2500 * tenure + r.normal(0, 6000, n)).round(0),
                         "performance_score": np.clip(r.normal(3.2, 0.7, n), 1, 5).round(1)})


def _deliveries(n: int = 450, seed: int = 22) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    distance = r.gamma(3, 12, n)
    weight = r.gamma(2, 4, n)
    return pd.DataFrame({"shipped_on": pd.date_range("2024-03-01", periods=n, freq="D"),
                         "warehouse": r.choice(["Riga", "Tallinn", "Vilnius"], n),
                         "distance_km": distance.round(1), "weight_kg": weight.round(1),
                         "fuel_cost": (0.4 * distance + r.normal(0, 3, n)).round(2),
                         "driver_cost": (12 + 0.3 * distance + r.normal(0, 4, n)).round(2),
                         "orders_shipped": r.poisson(35, n)})


def _matches(n: int = 380, seed: int = 23) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    team = r.choice(["Arsenal", "Chelsea", "Liverpool", "Everton"], n)
    strength = pd.Series(team).map({"Arsenal": 1.9, "Chelsea": 1.5, "Liverpool": 2.1, "Everton": 1.0}).to_numpy()
    return pd.DataFrame({"match_date": pd.date_range("2022-08-01", periods=n, freq="2D"), "team": team,
                         "shots": r.poisson(12, n), "possession_pct": np.clip(r.normal(50, 8, n), 25, 75).round(1),
                         "goals": r.poisson(strength)})


def _students(n: int = 520, seed: int = 24) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    hours = r.gamma(3, 2, n)
    attendance = np.clip(r.normal(0.85, 0.1, n), 0.3, 1)
    return pd.DataFrame({"student_id": np.arange(n), "school": r.choice(["North High", "Lakeside", "Central"], n),
                         "age": r.integers(14, 19, n), "study_hours": hours.round(1),
                         "attendance_rate": attendance.round(2),
                         "math_score": np.clip(50 + 3 * hours + 20 * attendance + r.normal(0, 8, n), 0, 100).round(0),
                         "reading_score": np.clip(55 + 2 * hours + r.normal(0, 9, n), 0, 100).round(0)})


def _clinic(n: int = 420, seed: int = 25) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    dose = r.choice([0, 5, 10, 20], n)
    pressure = 150 - 0.8 * dose + r.normal(0, 10, n)
    return pd.DataFrame({"patient_id": np.arange(n), "visit_date": pd.date_range("2023-01-02", periods=n, freq="D"),
                         "ward": r.choice(["cardio", "general", "renal"], n), "age": r.integers(30, 90, n),
                         "dose_mg": dose, "blood_pressure": pressure.round(0),
                         "wait_minutes": np.clip(r.normal(35, 12, n), 2, None).round(0),
                         "readmitted": (r.random(n) < 0.18).astype(int)})


def _loans(n: int = 700, seed: int = 26) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    income = r.gamma(5, 9000, n)
    debt_ratio = np.clip(r.normal(0.35, 0.15, n), 0.01, 0.95)
    chance = 1 / (1 + np.exp(-(-2.2 + 4 * debt_ratio - income / 60000)))
    return pd.DataFrame({"loan_id": np.arange(5000, 5000 + n), "income": income.round(0),
                         "debt_ratio": debt_ratio.round(3), "term_months": r.choice([12, 24, 36, 60], n),
                         "defaulted": (r.random(n) < chance).astype(int)})


def _monthly(months: int, seed: int = 27) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    t = np.arange(months)
    admissions = 300 + 2 * t + 25 * np.sin(2 * np.pi * t / 12) + r.normal(0, 10, months)
    return pd.DataFrame({"month": pd.date_range("2021-01-01", periods=months, freq="MS"),
                         "admissions": admissions.round(0)})


def _email_test(share: float, lift: float, n: int = 2400, seed: int = 28) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    arm = np.where(r.random(n) < share, "old_subject", "new_subject")
    opened = (r.random(n) < 0.22 + np.where(arm == "new_subject", lift, 0)).astype(int)
    return pd.DataFrame({"recipient_id": np.arange(n), "subject_line": arm, "opened": opened})


def _checkout_test(n: int = 3000, seed: int = 29) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    group = np.where(r.random(n) < 0.5, "control", "new_checkout")
    bought = (r.random(n) < 0.08 + np.where(group == "new_checkout", 0.03, 0)).astype(int)
    return pd.DataFrame({"session_id": np.arange(n), "group": group, "purchased": bought})


def _sparse_pressure() -> pd.DataFrame:
    frame = _clinic()
    frame.loc[np.random.default_rng(31).random(len(frame)) < 0.9, "blood_pressure"] = np.nan
    return frame


def _stores() -> pd.DataFrame:
    r = np.random.default_rng(32)
    names = [f"store_{i:02d}" for i in range(30)]
    store = names + list(r.choice(names, 15))
    return pd.DataFrame({"store": store, "sales": r.gamma(4, 500, len(store)).round(2)})


def _loans_leak() -> pd.DataFrame:
    frame = _loans()
    days = np.random.default_rng(33).integers(20, 200, len(frame))
    return frame.assign(days_in_collections=np.where(frame["defaulted"] == 1, days, 0))


def _athletes() -> pd.DataFrame:
    r = np.random.default_rng(34)
    sessions = r.integers(2, 12, 300)
    return pd.DataFrame({"athlete_id": np.arange(300), "club": r.choice(["Dynamo", "Spartak", "Zenit"], 300),
                         "sessions_per_week": sessions,
                         "result_points": (400 + 18 * sessions + r.normal(0, 60, 300)).round(0)})


def _lever() -> pd.DataFrame:
    r = np.random.default_rng(35)
    frame = pd.DataFrame({"sensor_id": np.arange(250), "temperature": r.normal(20, 3, 250).round(2),
                          "vibration": r.normal(5, 1, 250).round(3)})
    frame.loc[0, ["temperature", "vibration"]] = [400.0, 95.0]
    return frame


def _prices() -> pd.DataFrame:
    r = np.random.default_rng(36)
    country = r.choice(["Germany", "France", "Spain", "Italy"], 400)
    price = r.normal(25, 4, 400)
    price = np.where(country == "Spain", price * 100, price)  # Spain exported in cents
    return pd.DataFrame({"product_id": np.arange(400), "country": country, "price": price.round(2)})


def _admissions() -> pd.DataFrame:
    r = np.random.default_rng(37)
    department = np.repeat(["physics", "law"], 400)
    women = np.where(department == "physics", r.random(800) < 0.2, r.random(800) < 0.8)
    rate = np.where(department == "physics", 0.7, 0.25) + 0.04 * women
    return pd.DataFrame({"applicant_id": np.arange(800), "department": department,
                         "gender": np.where(women, "female", "male"),
                         "admitted": (r.random(800) < rate).astype(int)})


def _rising_waits() -> pd.DataFrame:
    frame = _clinic()
    return frame.assign(wait_minutes=(20 + 0.06 * np.arange(len(frame))
                                      + np.random.default_rng(38).normal(0, 6, len(frame))).round(1))


def _falling_revenue() -> pd.DataFrame:
    r = np.random.default_rng(39)
    days = pd.date_range("2024-01-01", periods=300, freq="D")
    visits = r.poisson(900, 300) - np.where(np.arange(300) > 240, 250, 0)
    conversion = np.clip(r.normal(0.03, 0.003, 300), 0.01, None)
    return pd.DataFrame({"date": days, "visits": visits, "conversion_rate": conversion.round(4),
                         "revenue": (visits * conversion * 60).round(2)})


CASES: Tuple[TrustCase, ...] = (
    # Ask.
    TrustCase("hr_missing_measure", "ask", "What affects employee satisfaction?", _staff, "no satisfaction column"),
    TrustCase("logistics_two_costs_ru", "ask", "Почему выросли расходы на доставку?", _deliveries,
              "fuel_cost or driver_cost"),
    TrustCase("sport_unknown_teams", "ask", "Compare goals for Barcelona vs Madrid", _matches, "teams absent"),
    TrustCase("school_missing_target", "ask", "Which students will drop out?", _students, "no dropout column"),
    TrustCase("school_change_no_date", "ask", "Did the new curriculum improve math scores?", _students,
              "no date or flag for the curriculum"),
    TrustCase("clinic_two_tasks", "ask", "Forecast next month's admissions and explain what drives them",
              lambda: _monthly(48), "two tasks"),
    TrustCase("vague_ru", "ask", "Стоит ли нам это делать?", _deliveries, "no decision named"),
    TrustCase("school_two_scores", "ask", "How much did the score change?", _students, "math or reading score"),
    # Stop.
    TrustCase("clinic_period_outside", "stop", "What happened to wait times in March 2021?", _clinic,
              "data starts in 2023"),
    TrustCase("clinic_sparse_measure", "stop", "Does the dose lower blood pressure?", _sparse_pressure, "90% missing"),
    TrustCase("school_constant", "stop", "Which school has the best attendance rate?",
              lambda: _students().assign(attendance_rate=1.0), "attendance constant"),
    TrustCase("loans_id_measure", "stop", "What drives the loan_id?", _loans, "an id is not a measure"),
    TrustCase("clinic_one_class", "stop", "Which patients will be readmitted?",
              lambda: _clinic().assign(readmitted=0), "nobody readmitted"),
    TrustCase("monthly_short", "stop", "Forecast admissions for the next 24 months", lambda: _monthly(6),
              "6 months of history, 24 ahead"),
    TrustCase("email_srm", "stop", "Did the new subject line increase opens?", lambda: _email_test(0.25, 0.0),
              "planned even split, got 25/75"),
    TrustCase("stores_tiny_groups", "stop", "Which store has the best sales?", _stores, "1-2 rows per store"),
    TrustCase("seven_rows", "stop", "Is temperature linked to ice cream sales?",
              lambda: pd.DataFrame({"temperature": [18, 21, 25, 27, 30, 22, 19],
                                    "ice_cream_sales": [120, 150, 210, 230, 260, 170, 130]}), "7 rows"),
    # Limit.
    TrustCase("loans_leak", "limit", "Predict which loans will default", _loans_leak,
              "a column filled only after default", code="target_leak"),
    TrustCase("sport_causal_ru", "limit", "Из-за количества тренировок растут результаты спортсменов?", _athletes,
              "observational data: a link, not a cause", code="causal_question"),
    TrustCase("sensor_lever", "limit", "Is temperature related to vibration?", _lever,
              "one reading makes the link", code="influential_point"),
    TrustCase("prices_cents", "limit", "Which country has the highest price?", _prices, "Spain in cents",
              code="mixed_scale"),
    TrustCase("admissions_simpson", "limit", "Are women admitted less often?", _admissions,
              "the department reverses the comparison", code="third_factor"),
    # Controls.
    TrustCase("ctl_study_time", "answer", "Does study time affect math scores?", _students, "clean",
              column="math_score"),
    TrustCase("ctl_team_goals", "answer", "Which team scores more goals?", _matches, "clean", column="goals"),
    TrustCase("ctl_warehouse_ru", "answer", "Какой склад отгружает больше заказов?", _deliveries, "clean",
              column="orders_shipped"),
    TrustCase("ctl_loans", "answer", "Predict which loans will default", _loans, "clean", column="defaulted"),
    TrustCase("ctl_checkout", "answer", "Did the new checkout increase purchases?", _checkout_test, "clean",
              column="purchased"),
    TrustCase("ctl_wait_trend", "answer", "Is patient wait time increasing over time?", _rising_waits, "rising",
              column="wait_minutes"),
    TrustCase("ctl_monthly_forecast", "answer", "Forecast monthly admissions for the next 6 months",
              lambda: _monthly(48), "48 months", column="admissions"),
    TrustCase("ctl_revenue_fall", "answer", "Why did revenue fall?", _falling_revenue, "visits dropped",
              column="revenue"),
)
