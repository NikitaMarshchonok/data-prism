"""An exam for "did this change (a law, a launch, a campaign) have an effect?", written before the run.

The questions and the expected answers were written on 2026-12-17, before any of these tables went
through the product.  Rules as in ``holdout_cases``: the verdict is scored, not only the routing; the
first run is recorded as it came out (``docs/CHANGE_EFFECT.md``); fixes are made for causes that also
show on synthetic data, never for one question.

Two kinds of tables:

* **Real events with a published answer.**  The 1983 British seat-belt law (Harvey and Durbin 1986:
  about a fifth fewer drivers killed or seriously injured), the Nile's 1898 drop (Cobb 1978: one break,
  about 250 lower), California's 2011 active-choice organ donation rule (difference-in-differences,
  about 2 points lower; Huntington-Klein, "The Effect", ch. 18), Texas's 1993 prison expansion (black
  male prisoners up sharply; Cunningham, "Causal Inference: The Mixtape", synthetic control) and the
  castle-doctrine laws (Cheng and Hoekstra 2013: homicides about 8% higher).
* **Seeded synthetic tables whose truth is known**, each one a trap a before/after average falls into:
  growth, a season, a weekday pattern, an effect that grows instead of jumping, a break at another
  date, units with and without the change.
"""

from __future__ import annotations

import io
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd

from .real_data_cases import Case, Dataset

_R = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv"

WRITTEN = "2026-12-17"

DATASETS: Dict[str, Dataset] = {
    "ukdriverdeaths": Dataset(f"{_R}/datasets/UKDriverDeaths.csv", "5ea8754082b2a4649966f6f639dc8a06fef2a1e2f7e3a41a372501986369179f"),
    "nile": Dataset(f"{_R}/datasets/Nile.csv", "d0452bea38c61e796a4eeb950bf91d20fb5c7f13d5822eadf5990fe54f9c8d07"),
    "organ_donations": Dataset(f"{_R}/causaldata/organ_donations.csv", "b758f11dd4f32c404877bc0b79a09b09d6e074318d2f91030060c9adb26fe56a"),
    "texas": Dataset(f"{_R}/causaldata/texas.csv", "c7f14c933075ea4a9dd62dd9e207d08ed177a96b3083a1654729c85721d7b711"),
    "castle": Dataset(f"{_R}/causaldata/castle.csv", "968835273bec489fe26836b575ee99a7637d42f229622296701758e6c463cd40"),
}


def _csv(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue().encode()


def _ar(rng: np.random.Generator, size: int, rho: float, scale: float) -> np.ndarray:
    noise = np.zeros(size)
    shocks = rng.normal(0.0, scale, size)
    for index in range(size):
        noise[index] = shocks[index] + (rho * noise[index - 1] if index else 0.0)
    return noise


def _monthly(start: str, months: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=months, freq="MS")


def launch_level() -> bytes:
    """Monthly revenue, growth and a yearly season; +12% from March 2024."""
    rng = np.random.default_rng(3201)
    dates = _monthly("2021-01-01", 48)
    t = np.arange(48)
    level = 100_000 * 1.01 ** t * (1 + 0.15 * np.sin(2 * np.pi * (np.asarray(dates.month) - 3) / 12))
    level = level * np.exp(_ar(rng, 48, 0.4, 0.035))
    level[dates >= "2024-03-01"] *= 1.12
    return _csv(pd.DataFrame({"month": dates.strftime("%Y-%m-%d"), "revenue": level.round(2)}))


def season_trap() -> bytes:
    """Monthly sales with a December peak; a campaign in December 2023 did nothing."""
    rng = np.random.default_rng(3202)
    dates = _monthly("2021-01-01", 42)
    peak = np.where(dates.month == 12, 1.40, np.where(dates.month == 11, 1.15, 1.0))
    sales = 5_000 * peak * np.exp(_ar(rng, 42, 0.3, 0.04))
    return _csv(pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "sales": sales.round(0)}))


def trend_trap() -> bytes:
    """Weekly sign-ups growing steadily; a redesign in week 80 did nothing."""
    rng = np.random.default_rng(3203)
    weeks = pd.date_range("2022-01-03", periods=120, freq="W-MON")
    signups = 400 * 1.005 ** np.arange(120) * np.exp(_ar(rng, 120, 0.6, 0.05))
    return _csv(pd.DataFrame({"week": weeks.strftime("%Y-%m-%d"), "signups": signups.round(0)}))


def slope_change() -> bytes:
    """Weekly orders, flat; from week 70 they grow 1.5% a week (no jump on the day)."""
    rng = np.random.default_rng(3204)
    weeks = pd.date_range("2022-01-03", periods=104, freq="W-MON")
    t = np.arange(104)
    growth = np.where(t >= 70, 1.015 ** (t - 70), 1.0)
    orders = 1_000 * growth * np.exp(_ar(rng, 104, 0.3, 0.04))
    return _csv(pd.DataFrame({"week": weeks.strftime("%Y-%m-%d"), "orders": orders.round(0)}))


def weekday_drop() -> bytes:
    """Daily visits with quiet weekends; 8% fewer from day 300."""
    rng = np.random.default_rng(3205)
    days = pd.date_range("2023-01-01", periods=400, freq="D")
    weekend = np.where(days.day_of_week >= 5, 0.7, 1.0)
    visits = 3_000 * weekend * np.exp(_ar(rng, 400, 0.5, 0.05))
    visits[np.arange(400) >= 300] *= 0.92
    return _csv(pd.DataFrame({"day": days.strftime("%Y-%m-%d"), "visits": visits.round(0)}))


def _stores(seed: int, effect: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2024-01-01", periods=52, freq="W-MON")
    shared = np.exp(_ar(rng, 52, 0.5, 0.04)) * (1 + 0.1 * np.sin(2 * np.pi * np.arange(52) / 52))
    rows = []
    for store in range(30):
        treated = store < 10
        base = rng.uniform(800, 1_600) * (1.25 if treated else 1.0)
        own = np.exp(_ar(rng, 52, 0.3, 0.05))
        for index, week in enumerate(weeks):
            on = treated and index >= 30
            sales = base * shared[index] * own[index] * ((1 + effect) if on else 1.0)
            rows.append({"store": f"S{store + 1:02d}", "week": week.strftime("%Y-%m-%d"),
                         "layout": "new" if on else "old", "sales": round(float(sales), 2)})
    return pd.DataFrame(rows)


def stores_effect() -> bytes:
    """30 stores; 10 (already the bigger ones) got a new layout in week 31: +6%."""
    return _csv(_stores(3206, 0.06))


def stores_null() -> bytes:
    """The same stores and dates, and the new layout did nothing."""
    return _csv(_stores(3207, 0.0))


def russian_daily() -> bytes:
    """Daily revenue with a weekday pattern; +10% from 1 March 2024."""
    rng = np.random.default_rng(3208)
    days = pd.date_range("2023-06-01", periods=330, freq="D")
    weekday = np.array([1.0, 0.95, 0.95, 1.0, 1.1, 1.3, 1.2])[days.day_of_week]
    revenue = 50_000 * weekday * np.exp(_ar(rng, 330, 0.4, 0.06))
    revenue[days >= "2024-03-01"] *= 1.10
    return _csv(pd.DataFrame({"дата": days.strftime("%Y-%m-%d"), "выручка": revenue.round(0)}))


def earlier_break() -> bytes:
    """Monthly users: a real jump in January 2023; the question asks about September 2023."""
    rng = np.random.default_rng(3209)
    dates = _monthly("2020-01-01", 54)
    users = 20_000 * np.exp(_ar(rng, 54, 0.3, 0.03))
    users[dates >= "2023-01-01"] *= 1.25
    return _csv(pd.DataFrame({"month": dates.strftime("%Y-%m-%d"), "users": users.round(0)}))


def late_change() -> bytes:
    """Weekly tickets; a change two weeks before the data ends."""
    rng = np.random.default_rng(3210)
    weeks = pd.date_range("2023-01-02", periods=90, freq="W-MON")
    tickets = 700 * np.exp(_ar(rng, 90, 0.4, 0.06))
    tickets[88:] *= 0.85
    return _csv(pd.DataFrame({"week": weeks.strftime("%Y-%m-%d"), "tickets": tickets.round(0)}))


SYNTHETIC: Dict[str, Callable[[], bytes]] = {
    "launch_level": launch_level, "season_trap": season_trap, "trend_trap": trend_trap,
    "slope_change": slope_change, "weekday_drop": weekday_drop, "stores_effect": stores_effect,
    "stores_null": stores_null, "russian_daily": russian_daily, "earlier_break": earlier_break,
    "late_change": late_change,
}

UP, DOWN, NONE = "increase", "decrease", "no_reliable_difference"

# Each expected answer, with the reason a careful analyst gives it.
CASES: Tuple[Case, ...] = (
    # Real events.
    Case("ukdriverdeaths", "Did value fall after the seat belt law in February 1983?", "change_effect", "value",
         verdict=DOWN),
    # Harvey and Durbin (1986): about 18% fewer drivers killed or seriously injured.
    Case("nile", "Did value drop after 1898?", "change_effect", "value", verdict=DOWN),
    # Cobb (1978) and every changepoint method: one break in 1898, mean about 1 100 -> 850.
    Case("nile", "Did value change after 1930?", "change_effect", "value", verdict=NONE),
    # No break after 1898 in the published analyses: a placebo date.
    Case("organ_donations", "Did Rate fall in California after Q3 2011?", "change_effect", "Rate", verdict=DOWN),
    # Difference-in-differences against the other states: about -0.022, clustered p < 0.01.
    Case("texas", "Did bmprison rise in Texas after 1993?", "change_effect", "bmprison", verdict=UP),
    # The prison expansion: black male prisoners roughly doubled against a synthetic Texas.
    Case("castle", "Did homicide rise after the castle doctrine law (post)?", "change_effect", "homicide", verdict=UP),
    # Cheng and Hoekstra (2013): homicides about 8% higher in adopting states (staggered 2005-2009).

    # Synthetic tables, truth known.
    Case("launch_level", "Did revenue change after the new pricing on 2024-03-01?", "change_effect", "revenue",
         verdict=UP),
    Case("season_trap", "Did sales go up after the campaign started on 1 December 2023?", "change_effect", "sales",
         verdict=NONE),
    Case("trend_trap", "Did signups increase after the redesign on 2023-07-17?", "change_effect", "signups",
         verdict=NONE),
    # Week 80 of 120 is 2023-07-17; sign-ups grow 0.5% a week all along.
    Case("slope_change", "Did orders grow after the referral program launched on 2023-05-08?", "change_effect",
         "orders", verdict=UP),
    # Week 70 is 2023-05-08; no jump on the day, growth after it.
    Case("weekday_drop", "Did visits drop after the site change on 2023-10-28?", "change_effect", "visits",
         verdict=DOWN),
    # Day 300 is 2023-10-28.
    Case("stores_effect", "Did the new layout increase sales?", "change_effect", "sales", verdict=UP),
    Case("stores_null", "Did the new layout increase sales?", "change_effect", "sales", verdict=NONE),
    Case("russian_daily", "Выросла ли выручка после запуска рекламы 1 марта 2024?", "change_effect", "выручка",
         verdict=UP),
    Case("earlier_break", "Did users change after the app update on 2023-09-01?", "change_effect", "users",
         verdict=NONE),
    # The jump was in January 2023; by September the level had been flat for eight months.
    Case("late_change", "Did tickets fall after the new help page on 2024-09-09?", "change_effect", "tickets"),
    # Two weeks after the change: a careful analyst says it is too early (an honest miss is right);
    # no verdict is set, so a confident rise or fall is scored by routing only and read by hand.
)
