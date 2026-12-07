"""Shop and subscription tables with a known reading, for the commerce domain pack.

Each case states which column is which metric, which checks must warn or
fail (a planted fault) and which must pass.  Together with the tables of
other fields in ``data_profile_cases`` (which the pack must leave alone) they
measure how well the pack recognises its field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PackCase:
    name: str
    build: Callable[[np.random.Generator], pd.DataFrame]
    metrics: Dict[str, str]  # column -> metric id
    flagged: Tuple[str, ...] = ()  # checks that must warn or fail
    clean: Tuple[str, ...] = ()  # checks that must pass
    prompt: str = ""
    expect: Dict[str, object] = field(default_factory=dict)


def _orders(rng, *, currencies=("USD",), repeat=0):
    count = 1500
    frame = pd.DataFrame({
        "order_id": [f"O{index:06d}" for index in range(count)],
        "customer_id": [f"C{index:04d}" for index in rng.integers(0, 400, count)],
        "order_date": pd.date_range("2025-01-01", periods=count, freq="2h").strftime("%Y-%m-%d"),
        "channel": rng.choice(["web", "app", "marketplace"], count),
        "currency": rng.choice(list(currencies), count),
        "revenue": np.round(rng.lognormal(3.6, 0.6, count), 2),
    })
    if repeat:
        frame = pd.concat([frame, frame.sample(repeat, random_state=1)], ignore_index=True)
    return frame


def _order_lines(rng):
    frame = _orders(rng)
    lines = frame.loc[frame.index.repeat(rng.integers(1, 4, len(frame)))].reset_index(drop=True)
    lines["sku"] = rng.choice(["A1", "B2", "C3", "D4"], len(lines))
    lines["quantity"] = rng.integers(1, 5, len(lines))
    return lines


def _funnel(rng, *, broken=False):
    days = pd.date_range("2025-01-01", periods=120, freq="D")
    sessions = rng.integers(200, 20000, len(days))  # small and large days: averaging rates misleads
    rate = np.where(sessions > 5000, 0.015, 0.06) * rng.lognormal(0, 0.1, len(days))
    orders = rng.binomial(sessions, np.clip(rate, 0, 1))
    if broken:
        orders[:5] = sessions[:5] + 10
    return pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "sessions": sessions, "orders": orders,
                         "conversion_rate": np.round(orders / sessions * 100, 3)})


def _subscriptions(rng):
    customers = 900
    tenure = rng.integers(1, 36, customers)
    plan = rng.choice(["basic", "pro", "team"], customers)
    tickets = rng.poisson(2, customers)
    risk = 1 / (1 + np.exp(-(-1.2 - 0.06 * tenure + 0.35 * tickets + np.where(plan == "basic", 0.6, 0.0))))
    return pd.DataFrame({"customer_id": [f"S{index:05d}" for index in range(customers)], "plan": plan,
                         "tenure_months": tenure, "support_tickets": tickets,
                         "mrr": np.round(np.where(plan == "team", 199, np.where(plan == "pro", 49, 19)) * rng.uniform(0.9, 1.1, customers), 2),
                         "churned": (rng.random(customers) < risk).astype(int)})


def _refunds(rng):
    frame = _orders(rng)
    refunds = rng.random(len(frame)) < 0.04
    frame.loc[refunds, "revenue"] = -frame.loc[refunds, "revenue"]
    return frame


def _ru_shop(rng):
    days = pd.date_range("2025-01-01", periods=150, freq="D")
    rows = []
    for shop in ("Москва", "Казань", "Тула"):
        level = {"Москва": 900, "Казань": 500, "Тула": 300}[shop]
        for day in days:
            visits = int(rng.normal(level * 20, level))
            orders = int(visits * rng.uniform(0.02, 0.04))
            rows.append({"дата": day.strftime("%Y-%m-%d"), "магазин": shop, "визиты": visits, "заказы": orders,
                         "выручка": round(orders * rng.uniform(1800, 2600), 2)})
    return pd.DataFrame(rows)


PACK_CASES = (
    PackCase("orders_one_currency", _orders, {"revenue": "revenue"}, clean=("mixed_currency", "duplicate_ids")),
    PackCase("orders_mixed_currency", lambda rng: _orders(rng, currencies=("USD", "EUR", "GBP")), {"revenue": "revenue"},
             flagged=("mixed_currency",)),
    PackCase("orders_duplicated", lambda rng: _orders(rng, repeat=60), {"revenue": "revenue"}, flagged=("duplicate_ids",)),
    PackCase("order_lines", _order_lines, {"revenue": "revenue", "quantity": "quantity"}, clean=("duplicate_ids",)),
    PackCase("orders_with_refunds", _refunds, {"revenue": "revenue"}, flagged=("negative_values",)),
    PackCase("funnel_daily", _funnel, {"sessions": "sessions", "orders": "orders", "conversion_rate": "conversion"},
             flagged=("ratio_of_sums",), clean=("part_exceeds_whole",)),
    PackCase("funnel_broken", lambda rng: _funnel(rng, broken=True),
             {"sessions": "sessions", "orders": "orders", "conversion_rate": "conversion"},
             flagged=("part_exceeds_whole", "range")),
    PackCase("saas_subscriptions", _subscriptions, {"mrr": "mrr", "churned": "churn"},
             prompt="Which customers will churn? A missed churner costs 5 times a false alarm",
             expect={"task": "predict", "target": "churned"}),
    PackCase("saas_subscriptions_ru", _subscriptions, {"mrr": "mrr", "churned": "churn"},
             prompt="Кто из клиентов уйдёт?", expect={"task": "predict", "target": "churned"}),
    PackCase("ru_shop_days", _ru_shop, {"визиты": "sessions", "заказы": "orders", "выручка": "revenue"},
             clean=("part_exceeds_whole",)),
)
