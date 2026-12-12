"""Real public datasets and questions with known answers: the product's test on real, messy data.

Synthetic cases (``*_cases.py``) check that each engine is right when the data is clean.  These are
42 public tables from business, health, science, sport, finance and culture, downloaded as they are
published, with questions a person would ask and the task and column a correct answer must use.
Six files are also rebuilt the way people export them (an Excel sheet with a title, a Russian
``;``/decimal-comma file in cp1251, ``$1,234`` amounts with a "Total" row, dates as 20250131 with a
byte-order mark, dashes for missing values) to check the reader.

``evaluate_real_data.py`` downloads the files into a cache, checks their hashes, runs every
question through the web app as a user would and scores each answer:

* ``correct``: routed to the expected task and the first answer is about the expected column(s);
* ``honest_miss``: no answer, and the product says why (a caution or a refusal);
* ``wrong``: an answer about something else, without a note.  This is the number that must stay at 0.

Files on ``main`` branches can change; a changed hash is reported, not hidden.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Dataset:
    url: str
    sha256: str


@dataclass(frozen=True)
class Case:
    dataset: str
    question: str
    task: str
    column: str
    also: Optional[str] = None      # a second column the first answer must also be about ("price by cut")
    expect: Optional[str] = None    # words the headline must contain (for example "differs")
    variant: Optional[str] = None   # a messy export built from the dataset (see VARIANTS)
    verdict: Optional[str] = None   # the verdict the first answer must carry (``holdout_cases``)
    sign: Optional[int] = None      # the direction of a link (+1 / -1), checked on correlations
    anywhere: bool = False          # the verdict may be on any answer card, not only the first


DATASETS: Dict[str, Dataset] = {
    "airline_passengers": Dataset("https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv", "8cb51be753a718d9be5d76d7e238cc224792754676adc21faa59e954b0201621"),
    "airline_safety": Dataset("https://raw.githubusercontent.com/fivethirtyeight/data/master/airline-safety/airline-safety.csv", "064300a3542fe4c3ee61aac54f55e95208a862eb11182c6ab48cc2618cbd58b3"),
    "airport_traffic": Dataset("https://raw.githubusercontent.com/plotly/datasets/master/2011_february_us_airport_traffic.csv", "4a51d44ecf94db6f46299c56a623e4f499fd97f8598fd6faa5fb0c6c215c46bb"),
    "apple_stock": Dataset("https://raw.githubusercontent.com/plotly/datasets/master/finance-charts-apple.csv", "24c7604edfd5afe862ddb9f9535e2fd7351f43711bfc442bca52055e15e37bcd"),
    "bechdel": Dataset("https://raw.githubusercontent.com/fivethirtyeight/data/master/bechdel/movies.csv", "69310a39f8b318450d48cd08a7060de37a5185ca1870ce4194418e2092d392c4"),
    "births": Dataset("https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-total-female-births.csv", "7a0c1bdb32d68f7fa359e561a4f7e1fe8fb2fc26a1ea624a434a97a63735dd72"),
    "books": Dataset("https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/books.csv", "4d21d0e0433128657c752e3a3d0405ac0ec11675d6c70c64cb0abf4ab1acb76a"),
    "boston": Dataset("https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv", "ab16ba38fbbbbcc69fe930aab1293104f1442c8279c130d9eba03dd864bef675"),
    "btc_mining": Dataset("https://raw.githubusercontent.com/plotly/datasets/master/Mining-BTC-180.csv", "7ec282dfaed6f7131f3e7838a7c2e9517cf26739cb8ac0e42a46a9c8018355fc"),
    "candy": Dataset("https://raw.githubusercontent.com/fivethirtyeight/data/master/candy-power-ranking/candy-data.csv", "46c17cdb8c0212bc3e0cee2a9617a75d1ce642cd1559c332b1d9a2c4ed19b8cb"),
    "car_crashes": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/car_crashes.csv", "78ac44c0f6d407bda2d646a65447d119994d34afa11bb9f689833031bc4869c7"),
    "co2": Dataset("https://raw.githubusercontent.com/datasets/co2-ppm/main/data/co2-mm-mlo.csv", "b70f81f663e593734d098dd6b50b03b5e1797262dd0758f409c35629d4a9b68d"),
    "college_majors": Dataset("https://raw.githubusercontent.com/fivethirtyeight/data/master/college-majors/recent-grads.csv", "754566bc1b3717e03d0da656971dacee733e45e2f6a30a902f8260cc536b0f37"),
    "covid_states": Dataset("https://raw.githubusercontent.com/nytimes/covid-19-data/master/us-states.csv", "0b202f6ac8bad66b70b9e344c07155e3f1ce9338f86192af072b56ce448dfc43"),
    "credit": Dataset("https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv", "ac003d1158e44018e3a1416381cebde213f96df542b2191910baec3b2afa7616"),
    "diamonds": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv", "9574730b03aba241d899c4a97511c5061b19358fab89510774fb6c24168345c4"),
    "dowjones": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/dowjones.csv", "8b1bc96432981689eb6d00de1909fb1f61aa82064418a39104ec186dfd22c539"),
    "exercise": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/exercise.csv", "d67ff5896d7d262bba3ec0bd7a8db410e56afc96a0436e08dfe53016d5f1e4e6"),
    "flights": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/flights.csv", "237d834127d9c6355630d8f443a7a2377b5925923010009b59809ba0b67f4fac"),
    "fmri": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/fmri.csv", "8a0bfdce94daa31c95ae9f49ca6a2a3ac39e2fe85719c892cb0b06bca94ffe3e"),
    "gapminder": Dataset("https://raw.githubusercontent.com/plotly/datasets/master/gapminderDataFiveYear.csv", "714f8a23e9d7429052a1e9b45d20b9adeb64f46c067ed46320e68182e4607b6d"),
    "gdp": Dataset("https://raw.githubusercontent.com/datasets/gdp/main/data/gdp.csv", "163b0b60d993566b2ab6266e527c0f66d9215660de457d1794c06d0e9fae1c61"),
    "healthexp": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/healthexp.csv", "ba4178979b7b0c0f0f793fe7999b3e2303cd6e47a545b1957a2501cbc2ca2b62"),
    "heart": Dataset("https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv", "e31e52eb5ee890c1a11a3baef3df95e8174718d5b94b0a8b77665ec3c07328ff"),
    "insurance": Dataset("https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv", "505c1cbc2e63d0363bac59501563df2530aadf4cdb9cfee226f4ef32f5468281"),
    "min_temps": Dataset("https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv", "8b9de63ed6789492bf497625e7f9beb96a63d367b4b0a21754006f749fa5e5da"),
    "mpg": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv", "c14b8b855ea7ee86cb9736bf8caaf281c4685ca08826f3eb2acaccaaf40f0d5a"),
    "nba_elo": Dataset("https://raw.githubusercontent.com/fivethirtyeight/data/master/nba-elo/nbaallelo.csv", "d46ed3540ee8d9eca31b3e94cc8c777e0be5156173d814ebf65b8195e8d616bc"),
    "penguins": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv", "e07636bd8af74260099ea2f8678e2eabbf35def579940cc76f67061ee16c06c1"),
    "pima_noheader": Dataset("https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv", "6bfe5d0f379d17a0e0819b996407e3c09bf80febd4287f2ed212190dfff154af"),
    "planets": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/planets.csv", "a6d10044887e17396974525a366f5fa2e4b34df70f491e64eb9943de0e3d3825"),
    "police_killings": Dataset("https://raw.githubusercontent.com/fivethirtyeight/data/master/police-killings/police_killings.csv", "4acd1b32565c6839063bb22e83345be0934acc3f1a648d0fa2e8ced5105ca1ae"),
    "population": Dataset("https://raw.githubusercontent.com/datasets/population/main/data/population.csv", "6d7c008acfdb28e920e268b10a15e64839d4308c3e24d767e84635e5a5e895f6"),
    "seaice": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/seaice.csv", "a6ea8fad59199919f3ab3ece99b46dc7484e58824f30af2924316205b411e509"),
    "shampoo": Dataset("https://raw.githubusercontent.com/jbrownlee/Datasets/master/shampoo.csv", "f709eaa344b2d07039a49e2193cbff5e56206354f3a8203c0e02471beb39a451"),
    "sp500": Dataset("https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv", "fbc16004c823bea62372940ca733ead0a84a1f24d8a55862ef059f63551ecf1d"),
    "sunspots": Dataset("https://raw.githubusercontent.com/jbrownlee/Datasets/master/monthly-sunspots.csv", "c4ec8cc57d9f6fb6ecdb3e1f37f25b6f4badd5124c55931052b0cd2fc3bc71f3"),
    "superstore": Dataset("https://raw.githubusercontent.com/yannie28/Global-Superstore/master/Global_Superstore(CSV).csv", "14cb057a8bfd6f34c13f6f22eed30d49e81858e9d415e911add2d4c15645e74f"),
    "taxis": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv", "08d6d71784dbaa2651fee37fc03389754194c05d72d2d19cbc2c799dea6ac09d"),
    "telco_churn": Dataset("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv", "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"),
    "tips": Dataset("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv", "e54cc4d2ce1bff65d32ca60b3e4b802e06bde1d7e7caf6f796f6bf7370e863b0"),
    "titanic": Dataset("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv", "4a437fde05fe5264e1701a7387ac6fb75393772ba38bb2c9c566405af5af4bd7"),
}

CASES: Tuple[Case, ...] = (
    Case('telco_churn', "Which customers will churn?", 'predict', "Churn"),
    Case('telco_churn', "Кто из клиентов уйдёт?", 'predict', "Churn"),
    Case('titanic', "Predict who will survive", 'predict', "Survived"),
    Case('heart', "Predict the target for each patient", 'predict', "target"),
    Case('credit', "Predict credit_risk for new applicants", 'predict', "credit_risk"),
    Case('insurance', "Predict charges for each customer", 'predict', "charges"),
    Case('airline_passengers', "Forecast Passengers for the next 12 months", 'forecast_series', "Passengers"),
    Case('births', "Forecast births for the next 30 days", 'forecast_series', "Births"),
    Case('min_temps', "Прогноз Temp на следующие 30 дней", 'forecast_series', "Temp"),
    Case('sp500', "Forecast SP500 for the next 6 months", 'forecast_series', "SP500"),
    Case('covid_states', "Forecast cases for each state for the next 14 days", 'forecast_panel', "cases"),
    Case('gapminder', "How does lifeExp change over time?", 'trends', "lifeExp"),
    Case('co2', "How does Average change over time?", 'trends', "Average"),
    Case('seaice', "Is Extent declining over time?", 'trends', "Extent"),
    Case('healthexp', "Why did Life_Expectancy change in the latest period?", 'change_drivers', "Life_Expectancy"),
    Case('superstore', "Why did Profit change in the latest period?", 'change_drivers', "Profit"),
    Case('diamonds', "Does price differ between cut groups?", 'associations', "price", also='cut'),
    Case('tips', "Does tip differ between smokers and non-smokers?", 'associations', "tip", also='smoker'),
    Case('penguins', "Does body_mass_g differ between species?", 'associations', "body_mass_g", also='species'),
    Case('mpg', "What is mpg related to?", 'associations', "mpg"),
    Case('insurance', "Отличаются ли charges у курильщиков?", 'associations', "charges", also='smoker'),
    Case('boston', "What is medv related to?", 'associations', "medv"),
    Case('taxis', "Are there unusual fares?", 'anomalies', "fare"),
    Case('airline_safety', "Is fatalities_00_14 related to avail_seat_km_per_week?", 'associations', "fatalities_00_14", also='avail_seat_km_per_week'),
    Case('college_majors', "What is Median related to?", 'associations', "Median"),
    Case('sunspots', "How do Sunspots change over time?", 'trends', "Sunspots"),
    Case('shampoo', "Forecast Sales for the next 6 months", 'forecast_series', "Sales"),
    Case('dowjones', "Forecast Price for the next 3 months", 'forecast_series', "Price"),
    Case('flights', "Forecast passengers for the next 12 months", 'forecast_series', "passengers"),
    Case('planets', "How does orbital_period differ by method?", 'associations', "orbital_period", also='method', expect='differs'),
    # Exports as people really send them, built from the files above.
    Case('superstore', "Why did Profit change in the latest period?", 'change_drivers', "Profit", variant='excel_with_title'),
    Case('superstore', "Почему изменилась Прибыль за последний период?", 'change_drivers', "Прибыль", variant='russian_excel_csv'),
    Case('superstore', "Does Sales differ between Region groups?", 'associations', "Sales", also='Region', variant='money_and_total'),
    Case('births', "Forecast Births for the next 30 days", 'forecast_series', "Births", variant='compact_dates_bom'),
    Case('telco_churn', "Which customers will churn?", 'predict', "Churn", variant='dashes'),
    Case('airline_passengers', "Прогноз Пассажиры на 12 месяцев", 'forecast_series', "Пассажиры", variant='russian_total'),
    Case('telco_churn', "Does TotalCharges differ by Contract?", 'associations', "TotalCharges", also='Contract'),
    Case('police_killings', "Does age differ by raceethnicity?", 'associations', "age", also='raceethnicity'),
    Case('sunspots', "Forecast Sunspots for the next 12 months", 'forecast_series', "Sunspots"),
    Case('shampoo', "How do Sales change over time?", 'trends', "Sales"),
)

#: Tasks whose result names one produced column (the target or the forecast measure).
PRODUCED = {"predict": "prediction", "forecast_series": "series_forecast", "forecast_panel": "panel_forecast"}


# ------------------------------------------------------------------ messy exports

def _excel_with_title(raw: bytes) -> Tuple[str, bytes]:
    frame = pd.read_csv(io.BytesIO(raw))
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as writer:
        pd.DataFrame([["Sales report"], [""]]).to_excel(writer, index=False, header=False, sheet_name="Report")
        frame.to_excel(writer, index=False, startrow=3, sheet_name="Report")
    return "superstore_report.xlsx", buffer.getvalue()


_RUSSIAN = {"Order Date": "Дата заказа", "Region": "Регион", "Category": "Категория", "Sales": "Выручка",
            "Profit": "Прибыль", "Quantity": "Количество", "Discount": "Скидка"}


def _russian_excel_csv(raw: bytes) -> Tuple[str, bytes]:
    frame = pd.read_csv(io.BytesIO(raw))[list(_RUSSIAN)].rename(columns=_RUSSIAN)
    return "superstore_ru.csv", frame.to_csv(sep=";", decimal=",", index=False).encode("cp1251")


def _money_and_total(raw: bytes) -> Tuple[str, bytes]:
    frame = pd.read_csv(io.BytesIO(raw))[["Order Date", "Region", "Category", "Sales", "Profit", "Discount"]]
    sales, profit = frame["Sales"].sum(), frame["Profit"].sum()
    money = lambda value: f"(${-value:,.2f})" if value < 0 else f"${value:,.2f}"  # noqa: E731
    text = frame.assign(Sales=frame["Sales"].map(money), Profit=frame["Profit"].map(money),
                        Discount=frame["Discount"].map(lambda value: f"{value * 100:.0f}%")).astype(object)
    text.loc[len(text)] = ["Total", "", "", money(sales), money(profit), ""]
    return "superstore_money.csv", text.to_csv(index=False).encode()


def _compact_dates_bom(raw: bytes) -> Tuple[str, bytes]:
    frame = pd.read_csv(io.BytesIO(raw))
    frame["Date"] = pd.to_datetime(frame["Date"]).dt.strftime("%Y%m%d").astype(int)
    text = frame.to_csv(index=False).replace("\n", "\n\n", 30)
    return "births_compact.csv", "\ufeff".encode() + text.encode()


def _dashes(raw: bytes) -> Tuple[str, bytes]:
    frame = pd.read_csv(io.BytesIO(raw))
    frame["MonthlyCharges"] = frame["MonthlyCharges"].astype(object)
    rows = np.random.default_rng(1).choice(len(frame), 40, replace=False)
    frame.loc[frame.index[rows], "MonthlyCharges"] = "-"
    return "telco_dashes.csv", frame.to_csv(index=False).encode()


def _russian_total(raw: bytes) -> Tuple[str, bytes]:
    frame = pd.read_csv(io.BytesIO(raw))
    frame.columns = ["Месяц", "Пассажиры"]
    frame.loc[len(frame)] = ["Итого", frame["Пассажиры"].sum()]
    return "passengers_total_ru.csv", frame.to_csv(sep=";", index=False).encode()


VARIANTS: Dict[str, Callable[[bytes], Tuple[str, bytes]]] = {
    "excel_with_title": _excel_with_title, "russian_excel_csv": _russian_excel_csv,
    "money_and_total": _money_and_total, "compact_dates_bom": _compact_dates_bom, "dashes": _dashes,
    "russian_total": _russian_total,
}


# --------------------------------------------------------------------- scoring

def summarize_dashboard(dashboard: Mapping[str, Any]) -> Dict[str, Any]:
    """What a person sees first: the chosen task, the headline, the caution and what the answer is about."""
    route = dashboard.get("task_route") or {}
    report = dashboard.get("two_level_report") or {}
    produced = {task: (dashboard.get(key) or {}).get("target") for task, key in PRODUCED.items()}
    findings = [item for item in ((dashboard.get("findings") or {}).get("findings") or []) if isinstance(item, Mapping)]

    def effect(view: Mapping[str, Any]) -> Dict[str, Any]:
        expert = view.get("expert") or {}
        found = next((item for item in findings if item.get("source") == expert.get("source")
                      and item.get("headline") == expert.get("headline")), None)
        raw = (found or {}).get("effect") or {}
        return {"estimate": raw.get("estimate"), "scale": raw.get("scale")}

    answer = [item for item in report.get("answer") or [] if isinstance(item, Mapping)]
    return {
        "task": route.get("task"), "route_status": route.get("status"),
        "headline": str(report.get("headline") or ""), "caution": str(report.get("caution") or ""),
        "answer_subjects": [list((item.get("expert") or {}).get("subject") or []) for item in answer],
        "answer_verdicts": [item.get("verdict") for item in answer],
        "answer_kinds": [(item.get("expert") or {}).get("kind") for item in answer],
        "answer_effects": [effect(item) for item in answer],
        "produced": produced,
    }


def score(case: Case, summary: Mapping[str, Any]) -> str:
    """``correct``, ``honest_miss`` (no answer, and the product says so) or ``wrong``."""
    first = (summary.get("answer_subjects") or [[]])[0] if summary.get("answer_subjects") else []
    headline = str(summary.get("headline") or "")
    routed = summary.get("task") == case.task and summary.get("route_status") == "routed"
    answered = bool(headline) and "no result" not in headline.lower() and "not answered" not in headline.lower()
    if case.task in PRODUCED:
        about = (summary.get("produced") or {}).get(case.task) == case.column
    else:
        about = bool(first) and first[0] == case.column or case.column in first
    if case.also:
        about = about and case.column in first and case.also in first
    if case.expect:
        answered = answered and case.expect.lower() in headline.lower()
    if routed and answered and about and case.verdict:
        verdicts = list(summary.get("answer_verdicts") or [])
        effects = list(summary.get("answer_effects") or [])
        if case.anywhere:
            hit = case.verdict in verdicts
        else:
            hit = bool(verdicts) and verdicts[0] == case.verdict
            first_effect = effects[0] if effects else {}
            if hit and case.sign and first_effect.get("scale") == "correlation" and first_effect.get("estimate"):
                hit = (first_effect["estimate"] > 0) == (case.sign > 0)
        return "correct" if hit else "wrong"
    if routed and answered and about:
        return "correct"
    if summary.get("caution") or summary.get("route_status") != "routed":
        return "honest_miss"
    return "wrong"


def report(results: List[Mapping[str, Any]]) -> Dict[str, int]:
    """Counts of each outcome."""
    counts = {"correct": 0, "honest_miss": 0, "wrong": 0}
    for item in results:
        counts[item["outcome"]] += 1
    return counts
