"""Questions about several related files, with the answer planted in the data (step 28).

Each case builds its files from a fixed seed, so the truth is known: which table one row must
be (the grain), which links must be found, which task answers the question and what it must
conclude.  ``evaluate_multi_table.py`` runs them through the web app as a browser does;
``tests/test_multi_table.py`` gates on them.  Six fields, plus two honest cases: files with no
common key, and an outcome that the orders do not predict.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

Files = Dict[str, pd.DataFrame]


@dataclass(frozen=True)
class MultiCase:
    name: str
    build: Callable[[np.random.Generator], Files]
    question: str
    base: Optional[str]                     # None: the files must be refused (no common key)
    links: Tuple[str, ...] = ()             # "child.column = parent.column", as the report writes them
    task: Optional[str] = None
    verdict: Optional[str] = None           # must be among the answers
    subject: Tuple[str, ...] = ()           # ... in an answer about these columns
    seed: int = 28
    cutoff: Optional[str] = None


def _shop(rng: np.random.Generator, *, effect: bool = True) -> Files:
    n = 400
    customers = pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(n)],
        "region_id": rng.integers(1, 4, n),
        "plan": rng.choice(["basic", "pro"], n),
    })
    orders_per_customer = rng.poisson(np.where(rng.random(n) < 0.5, 1.5, 6))
    if effect:
        p_churn = 1 / (1 + np.exp(-(1.5 - 0.45 * orders_per_customer)))
    else:
        p_churn = np.full(n, 0.35)
    customers["churned"] = np.where(rng.random(n) < p_churn, "Yes", "No")
    rows = np.repeat(np.arange(n), orders_per_customer)
    region = customers["region_id"].to_numpy()[rows]
    orders = pd.DataFrame({
        "order_id": np.arange(len(rows)),
        "customer_id": customers["customer_id"].to_numpy()[rows],
        "amount": (rng.gamma(2, 30, len(rows)) * np.where(region == 3, 1.6, 1.0)).round(2),
        "order_date": (pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, len(rows)), "D")).strftime("%Y-%m-%d"),
    })
    if not effect:
        # Only customers who stayed placed these later orders. Including them
        # would let the model infer a random outcome from the future.
        later = orders[orders.customer_id.isin(customers.loc[customers.churned == "No", "customer_id"])]
        later = later.assign(order_date="2025-02-01", order_id=later.order_id + len(orders))
        orders = pd.concat([orders, later], ignore_index=True)
    regions = pd.DataFrame({"region_id": [1, 2, 3], "region": ["North", "South", "West"]})
    return {"customers": customers, "orders": orders, "regions": regions}


def _school(rng: np.random.Generator) -> Files:
    n = 240
    students = pd.DataFrame({
        "student_id": [f"S{i:03d}" for i in range(n)],
        "school_type": rng.choice(["public", "private"], n),
        "grade_level": rng.integers(7, 12, n),
    })
    private = (students["school_type"] == "private").to_numpy()
    ability = rng.normal(0, 6, n)
    rows = np.repeat(np.arange(n), 4)
    grades = pd.DataFrame({
        "student_id": students["student_id"].to_numpy()[rows],
        "subject": np.tile(["math", "physics", "history", "biology"], n),
        "score": (65 + 8 * private[rows] + ability[rows] + rng.normal(0, 8, len(rows))).round(1),
    })
    return {"students": students, "grades": grades}


def _clinic(rng: np.random.Generator) -> Files:
    n = 300
    patients = pd.DataFrame({
        "patient_id": np.arange(1000, 1000 + n),
        "age": rng.integers(20, 80, n),
        "smoker": rng.choice(["yes", "no"], n, p=[0.3, 0.7]),
    })
    smoker = (patients["smoker"] == "yes").to_numpy()
    visits_per_patient = rng.poisson(np.where(smoker, 6, 3))
    rows = np.repeat(np.arange(n), visits_per_patient)
    visits = pd.DataFrame({
        "visit_id": np.arange(len(rows)),
        "patient_id": patients["patient_id"].to_numpy()[rows],
        "visit_date": (pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, len(rows)), "D")).strftime("%Y-%m-%d"),
        "cost": rng.gamma(3, 40, len(rows)).round(2),
    })
    return {"patients": patients, "visits": visits}


def _company(rng: np.random.Generator) -> Files:
    # 24 departments in two cities: with only a handful, a city could not be told apart from its departments.
    codes = [f"D{i:02d}" for i in range(24)]
    departments = pd.DataFrame({
        "dept_code": codes,
        "dept_name": [f"Department {i}" for i in range(24)],
        "location": ["Berlin" if i % 2 else "Lisbon" for i in range(24)],
    })
    n = 480
    dept = rng.choice(departments["dept_code"], n)
    berlin = np.isin(dept, codes[1::2])
    employees = pd.DataFrame({
        "employee_id": [f"E{i:04d}" for i in range(n)],
        "dept_code": dept,
        "tenure_years": rng.integers(0, 15, n),
        "salary": (52000 + 9000 * berlin + rng.normal(0, 8000, n)).round(0),
    })
    return {"employees": employees, "departments": departments}


def _league(rng: np.random.Generator) -> Files:
    teams = [f"T{i:02d}" for i in range(16)]
    payroll = pd.DataFrame([(season, team) for season in range(2015, 2023) for team in teams],
                           columns=["season", "team"])
    payroll["payroll_musd"] = rng.gamma(4, 20, len(payroll)).round(1)
    strength = (payroll["payroll_musd"] - payroll["payroll_musd"].mean()) / payroll["payroll_musd"].std()
    rows = np.repeat(np.arange(len(payroll)), 10)
    results = pd.DataFrame({
        "season": payroll["season"].to_numpy()[rows],
        "team": payroll["team"].to_numpy()[rows],
        "match_no": np.tile(np.arange(1, 11), len(payroll)),
        "points": np.clip(np.round(1.4 + 0.5 * strength.to_numpy()[rows] + rng.normal(0, 1.1, len(rows))), 0, 3).astype(int),
    })
    return {"results": results, "payroll": payroll}


def _unrelated(rng: np.random.Generator) -> Files:
    weather = pd.DataFrame({"day": pd.date_range("2024-01-01", periods=60).strftime("%Y-%m-%d"),
                            "temperature": rng.normal(15, 5, 60).round(1)})
    staff = pd.DataFrame({"name": [f"Person {i}" for i in range(40)], "salary": rng.normal(50000, 9000, 40).round(0)})
    return {"weather": weather, "staff": staff}


CASES: List[MultiCase] = [
    MultiCase("shop_churn", _shop, "Which customers will churn?", "customers",
              ("orders.customer_id = customers.customer_id", "customers.region_id = regions.region_id"),
              task="predict", verdict="better", subject=("churned",), cutoff="2025-01-01"),
    MultiCase("shop_amount_region", _shop, "Does amount differ by region?", "orders",
              ("orders.customer_id = customers.customer_id", "customers.region_id = regions.region_id"),
              task="associations", verdict="association", subject=("amount", "region")),
    MultiCase("school_scores", _school, "Does score differ by school_type?", "grades",
              ("grades.student_id = students.student_id",),
              task="associations", verdict="association", subject=("score", "school_type")),
    MultiCase("clinic_visits", _clinic, "How many visits does each patient have, and do smokers come more often?", "patients",
              ("visits.patient_id = patients.patient_id",),
              verdict="association", subject=("smoker",)),
    MultiCase("company_salary", _company, "Does salary differ by location?", "employees",
              ("employees.dept_code = departments.dept_code",),
              task="associations", verdict="association", subject=("salary", "location")),
    MultiCase("league_payroll", _league, "Are points related to payroll_musd?", "results",
              ("results.season + team = payroll.season + team",),
              task="associations", verdict="association", subject=("points", "payroll_musd")),
    MultiCase("unrelated_files", _unrelated, "Does salary depend on temperature?", None),
    MultiCase("shop_churn_no_signal", lambda rng: _shop(rng, effect=False), "Which customers will churn?", "customers",
              ("orders.customer_id = customers.customer_id",), task="predict", verdict="no_reliable_difference",
              subject=("churned",), cutoff="2025-01-01"),
]


def score(case: MultiCase, result: Dict) -> str:
    """"correct", "honest_miss" (refused or no answer, with a reason) or "wrong"."""
    if case.base is None:
        return "correct" if result.get("status") == 422 and result.get("error") else "wrong"
    if result.get("error"):
        return "wrong"
    if result.get("base") != case.base or not set(case.links) <= set(result.get("links", ())):
        return "wrong"
    if case.task and result.get("task") != case.task:
        return "honest_miss" if result.get("route_status") != "routed" else "wrong"
    verdicts = result.get("answer_verdicts") or []
    subjects = [set(item) for item in result.get("answer_subjects") or []]
    for verdict, about in zip(verdicts, subjects):
        if verdict == case.verdict and set(case.subject) <= about:
            return "correct"
    return "honest_miss" if not verdicts else "wrong"
