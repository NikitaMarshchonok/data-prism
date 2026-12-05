"""Questions with a known route: the evaluation set of the task router.

Each case pairs a question (English or Russian, as people write them) with a
table from ``data_profile_cases`` and states the task the router must choose
and its status: ``routed``, ``needs_clarification``, ``not_supported_by_data``
or ``unknown_task``.  The main set was written first, but the rules were
written with it in view, so its perfect first score says little.  The two
fresh sets were written later and scored once before any fix: those first
scores (``FIRST_RUN_SCORES``) are the honest estimate on new wording.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class RouteCase:
    question: str
    data: str  # a case name from data_profile_cases
    task: Optional[str]
    status: str = "routed"
    explicit: Optional[str] = None  # a task the user picked from a list
    target: Optional[str] = None  # the column to predict, when the route names one


ROUTE_CASES = (
    # Forecasts: many series or one, and data that cannot be forecast.
    RouteCase("What will each store sell in the next 8 weeks?", "retail_store_weeks", "forecast_panel"),
    RouteCase("Спрогнозируй продажи по каждому магазину на месяц вперёд", "russian_shop_sales", "forecast_panel"),
    RouteCase("How many signups will we get next week?", "saas_daily_metrics", "forecast_series"),
    RouteCase("Сделай прогноз выручки на 30 дней", "saas_daily_metrics", "forecast_series"),
    RouteCase("Forecast temperature for the next day", "factory_sensors", "forecast_panel"),
    RouteCase("Predict next month's revenue", "saas_daily_metrics", "forecast_series"),
    RouteCase("How many orders will we get tomorrow?", "promotion_question", "forecast_series"),
    RouteCase("What will the temperature be in each sensor tomorrow?", "factory_sensors", "forecast_panel"),
    RouteCase("Will player sprints increase next month?", "football_players", "forecast_panel"),
    RouteCase("Forecast default rates for next quarter", "bank_loans", "forecast_series", "not_supported_by_data"),
    RouteCase("Forecast the flux for the next 10 days", "variable_star_light_curve", "forecast_series",
              "not_supported_by_data"),
    # Prediction per row.
    RouteCase("Which clients will default?", "bank_loans", "predict", target="default"),
    RouteCase("Predict whether a client will default on the loan", "bank_loans", "predict", target="default"),
    RouteCase("Build a model to predict income", "bank_loans", "predict", target="income"),
    RouteCase("Предскажи, кто порекомендует нас", "customer_survey", "predict", "needs_clarification"),
    RouteCase("Which customers will churn?", "customer_survey", "predict", "needs_clarification"),
    RouteCase("Predict current from voltage", "ohm_law_lab", "predict", target="current_mA"),
    RouteCase("Will new loan applicants default?", "bank_loans", "predict", target="default"),
    # Experiments.
    RouteCase("Did the treatment group convert better than control?", "ab_test_users", "experiment"),
    RouteCase("Which variant won?", "ab_test_users", "experiment"),
    RouteCase("Какая версия победила в A/B тесте?", "ab_test_users", "experiment"),
    RouteCase("Did the treatment arm lower blood pressure compared with placebo?", "clinical_trial", "experiment"),
    RouteCase("Is the new drug better than placebo?", "clinical_trial", "experiment"),
    RouteCase("Did version B win?", "bank_loans", "experiment", "not_supported_by_data"),
    RouteCase("Analyse the A/B test", "saas_daily_metrics", "experiment", "not_supported_by_data"),
    # Effect of a dated change.
    RouteCase("Did the promotion launched on 2025-05-01 increase orders?", "promotion_question", "change_effect"),
    RouteCase("Сработала ли акция с 1 мая 2025?", "promotion_question", "change_effect"),
    RouteCase("Did tutoring improve scores?", "tutoring_program", "change_effect"),
    RouteCase("Помогло ли репетиторство поднять оценки?", "tutoring_program", "change_effect"),
    RouteCase("What was the effect of the price change?", "saas_daily_metrics", "change_effect", "needs_clarification"),
    RouteCase("Did the new policy work?", "bank_loans", "change_effect", "not_supported_by_data"),
    # Drivers of the latest change.
    RouteCase("Why did sales drop last week?", "retail_store_weeks", "change_drivers"),
    RouteCase("Почему упали продажи в последний месяц?", "russian_shop_sales", "change_drivers"),
    RouteCase("What drove the revenue growth?", "saas_daily_metrics", "change_drivers"),
    RouteCase("Which store drove the decline?", "retail_store_weeks", "change_drivers"),
    RouteCase("Why did revenue fall?", "bank_loans", "change_drivers", "not_supported_by_data"),
    # Trends.
    RouteCase("Is revenue growing?", "saas_daily_metrics", "trends"),
    RouteCase("Растут ли продажи?", "russian_shop_sales", "trends"),
    RouteCase("Show the trend in weekly sales", "retail_store_weeks", "trends"),
    RouteCase("Is there seasonality in temperature?", "factory_sensors", "trends"),
    RouteCase("Is the star's brightness changing over time?", "variable_star_light_curve", "trends",
              "not_supported_by_data"),
    RouteCase("How did average scores change over the two years?", "tutoring_program", "trends"),
    RouteCase("Did players run less in later matches?", "football_players", "trends"),
    # Relationships and group differences.
    RouteCase("Is income related to loan amount?", "bank_loans", "associations"),
    RouteCase("Does satisfaction differ by age group?", "customer_survey", "associations"),
    RouteCase("Связана ли зарплата с суммой кредита?", "bank_loans", "associations"),
    RouteCase("What is the correlation between voltage and current?", "ohm_law_lab", "associations"),
    RouteCase("Do regions differ in default rate?", "bank_loans", "associations"),
    RouteCase("Is distance related to sprints?", "football_players", "associations"),
    # Consistent gaps between segments over time.
    RouteCase("Does store S01 always sell more than S02?", "retail_store_weeks", "group_gaps"),
    RouteCase("Do the cities consistently differ in sales?", "russian_shop_sales", "group_gaps"),
    RouteCase("Is the gap between regions stable over time?", "bank_loans", "group_gaps", "not_supported_by_data"),
    # Anomalies and natural groups.
    RouteCase("Find unusual loans", "bank_loans", "anomalies"),
    RouteCase("Есть ли аномалии в показаниях датчиков?", "factory_sensors", "anomalies"),
    RouteCase("What kinds of customers do we have?", "customer_survey", "anomalies"),
    RouteCase("Find outliers in the measurements", "ohm_law_lab", "anomalies"),
    # Overview.
    RouteCase("", "retail_store_weeks", "describe"),
    RouteCase("Give me an overview", "bank_loans", "describe"),
    RouteCase("Что в этих данных?", "customer_survey", "describe"),
    RouteCase("Summarize the dataset", "factory_sensors", "describe"),
    # Data quality.
    RouteCase("Is this file good enough to analyse?", "bank_loans", "data_readiness"),
    RouteCase("Проверь качество данных", "saas_daily_metrics", "data_readiness"),
    RouteCase("Are there missing values or duplicates?", "retail_store_weeks", "data_readiness"),
    # Unclear or mixed questions.
    RouteCase("Help me", "saas_daily_metrics", "describe", "needs_clarification"),
    RouteCase("asdf qwer", "bank_loans", "describe", "needs_clarification"),
    RouteCase("Forecast sales and tell me why they dropped", "retail_store_weeks", None, "needs_clarification"),
    # A task picked from a list.
    RouteCase("", "retail_store_weeks", "forecast_panel", explicit="forecast_panel"),
    RouteCase("", "bank_loans", "experiment", "not_supported_by_data", explicit="experiment"),
    RouteCase("", "bank_loans", None, "unknown_task", explicit="make_me_rich"),
    RouteCase("", "customer_survey", "predict", "needs_clarification", explicit="predict"),
)

# Written after the rules, as fresh paraphrases, and scored once before any
# fix: an estimate of how the rules do on wording they were not built on.
HOLDOUT_CASES = (
    RouteCase("Can you project weekly sales per store for the rest of the quarter?", "retail_store_weeks",
              "forecast_panel"),
    RouteCase("Какой будет выручка через две недели?", "saas_daily_metrics", "forecast_series"),
    RouteCase("Expected number of orders in the coming days?", "promotion_question", "forecast_series"),
    RouteCase("Сколько продаст каждый магазин в ближайшие 7 дней?", "russian_shop_sales", "forecast_panel"),
    RouteCase("Estimate the chance that each applicant defaults", "bank_loans", "predict", target="default"),
    RouteCase("Can we tell in advance which borrowers will not repay?", "bank_loans", "predict",
              "needs_clarification"),
    RouteCase("Оцени вероятность дефолта для каждого клиента", "bank_loans", "predict", "needs_clarification"),
    RouteCase("Is B better than A?", "ab_test_users", "experiment"),
    RouteCase("Should we ship the treatment?", "ab_test_users", "experiment"),
    RouteCase("Есть ли разница между контрольной и тестовой группой по конверсии?", "ab_test_users", "experiment"),
    RouteCase("Did patients on the drug end with lower pressure than those on placebo?", "clinical_trial",
              "experiment"),
    RouteCase("Did the May 1st 2025 promo campaign lift orders?", "promotion_question", "change_effect"),
    RouteCase("Какой эффект дала программа репетиторства?", "tutoring_program", "change_effect"),
    RouteCase("Did introducing tutoring raise average scores?", "tutoring_program", "change_effect"),
    RouteCase("What is behind the fall in weekly sales?", "retail_store_weeks", "change_drivers"),
    RouteCase("Из-за чего выросла выручка?", "saas_daily_metrics", "change_drivers"),
    RouteCase("Explain the last change in temperature", "factory_sensors", "change_drivers"),
    RouteCase("Is there a long-term upward trend in signups?", "saas_daily_metrics", "trends"),
    RouteCase("Как меняются продажи со временем?", "russian_shop_sales", "trends"),
    RouteCase("Are sprints declining over the season?", "football_players", "trends"),
    RouteCase("Does loan size depend on income?", "bank_loans", "associations"),
    RouteCase("Отличается ли удовлетворённость между возрастными группами?", "customer_survey", "associations"),
    RouteCase("How strongly is current tied to voltage?", "ohm_law_lab", "associations"),
    RouteCase("Does Moscow consistently outsell Kazan?", "russian_shop_sales", "group_gaps"),
    RouteCase("Всегда ли один магазин продаёт больше другого?", "russian_shop_sales", "group_gaps"),
    RouteCase("Flag suspicious loan applications", "bank_loans", "anomalies"),
    RouteCase("Are any sensor readings abnormal?", "factory_sensors", "anomalies"),
    RouteCase("Сегментируй респондентов", "customer_survey", "anomalies"),
    RouteCase("Tell me about this data", "football_players", "describe"),
    RouteCase("Покажи основные цифры", "bank_loans", "describe"),
    RouteCase("Can I trust this file?", "saas_daily_metrics", "data_readiness"),
    RouteCase("Есть ли в таблице пустые значения?", "customer_survey", "data_readiness"),
    RouteCase("Did the redesign increase revenue?", "bank_loans", "change_effect", "not_supported_by_data"),
    RouteCase("Forecast the next 5 runs", "ohm_law_lab", "forecast_series", "not_supported_by_data"),
    RouteCase("Which variant won?", "russian_shop_sales", "experiment", "not_supported_by_data"),
    RouteCase("Hello", "customer_survey", "describe", "needs_clarification"),
)

# A second fresh set, written after the fixes for the first one and scored once.
HOLDOUT_2_CASES = (
    RouteCase("I need a 12-week sales outlook for every store", "retail_store_weeks", "forecast_panel"),
    RouteCase("What revenue should we expect next quarter?", "saas_daily_metrics", "forecast_series"),
    RouteCase("Будут ли расти заказы в следующем месяце?", "promotion_question", "forecast_series"),
    RouteCase("Which applicants are most likely to default?", "bank_loans", "predict", target="default"),
    RouteCase("Score every client by default risk", "bank_loans", "predict", target="default"),
    RouteCase("Can we predict satisfaction from age group?", "customer_survey", "predict", target="satisfaction"),
    RouteCase("Did the experiment move conversion?", "ab_test_users", "experiment"),
    RouteCase("Какой вариант лучше по выручке?", "ab_test_users", "experiment"),
    RouteCase("Is the treatment effect on blood pressure significant?", "clinical_trial", "experiment"),
    RouteCase("Did sales go up after the promotion on 1 May 2025?", "promotion_question", "change_effect"),
    RouteCase("Has the tutoring scheme made a difference to scores?", "tutoring_program", "change_effect"),
    RouteCase("What happened to orders after the launch?", "promotion_question", "change_effect",
              "needs_clarification"),
    RouteCase("Which cities are responsible for the latest drop?", "russian_shop_sales", "change_drivers"),
    RouteCase("Why is temperature higher this week?", "factory_sensors", "change_drivers"),
    RouteCase("Are signups trending up or down?", "saas_daily_metrics", "trends"),
    RouteCase("Есть ли сезонность в продажах?", "retail_store_weeks", "trends"),
    RouteCase("How has weekly sales evolved?", "retail_store_weeks", "trends"),
    RouteCase("Do older respondents recommend us less?", "customer_survey", "associations"),
    RouteCase("Is there a link between employment years and income?", "bank_loans", "associations"),
    RouteCase("Does temperature affect the measured current?", "ohm_law_lab", "associations"),
    RouteCase("Is one school ahead of the others every month?", "tutoring_program", "group_gaps"),
    RouteCase("Any weird matches in the player data?", "football_players", "anomalies"),
    RouteCase("Group our clients into profiles", "bank_loans", "anomalies"),
    RouteCase("Give me the highlights", "saas_daily_metrics", "describe"),
    RouteCase("Сводка по данным", "russian_shop_sales", "describe"),
    RouteCase("Check the data before we start", "bank_loans", "data_readiness"),
    RouteCase("Will the light curve keep dimming next week?", "variable_star_light_curve", "forecast_series",
              "not_supported_by_data"),
    RouteCase("Who won the test?", "customer_survey", "experiment", "not_supported_by_data"),
    RouteCase("What should I do?", "retail_store_weeks", "describe", "needs_clarification"),
    RouteCase("Forecast revenue and check whether the A/B test worked", "ab_test_users", None, "needs_clarification"),
)

# Scores of each fresh set on its first run, before the fixes it led to.
FIRST_RUN_SCORES = {"holdout": {"correct": 21, "cases": 36}, "holdout_2": {"correct": 13, "cases": 30}}
ALL_CASES = ROUTE_CASES + HOLDOUT_CASES + HOLDOUT_2_CASES


def evaluate(cases=ALL_CASES, seed: int = 0) -> Dict[str, object]:
    """Accuracy of the router on cases, and how often it routes to a wrong task instead of asking."""
    import numpy as np

    from .data_profile import profile_data
    from .data_profile_cases import CASES
    from .task_router import route_task

    tables = {case.name: case for case in CASES}
    failures: List[Dict[str, object]] = []
    wrong_routes = 0
    for case in cases:
        frame = tables[case.data].build(np.random.default_rng(seed))
        route = route_task(profile_data(frame, prompt=case.question), case.question, task=case.explicit)
        correct = (route["task"] == case.task and route["status"] == case.status
                   and (case.target is None or route["target"] == case.target))
        if not correct:
            wrong_routes += route["status"] == "routed" and route["task"] != case.task
            failures.append({"question": case.question, "data": case.data, "expected": (case.task, case.status),
                             "got": (route["task"], route["status"])})
    return {"cases": len(cases), "correct": len(cases) - len(failures),
            "accuracy": (len(cases) - len(failures)) / len(cases), "wrong_routes": wrong_routes, "failures": failures}
