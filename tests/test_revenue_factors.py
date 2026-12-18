"""Reconcile the two levels of a monthly revenue split independently."""

import io
import json
import random
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src.revenue_factors import _factors
from vibedash.generator_bridge import generate_dashboard_data
from vibedash.question_gate import check_upload
from vibedash.spec import VizSpec
from vibedash.two_level_report import report_in


QUESTION = "Why did revenue fall within each segment? Show each factor in monetary terms."


def sample():
    return pd.DataFrame({
        "Month": ["2025-01", "2025-02"] * 3,
        "Segment": ["Stores", "Stores", "Online", "Online", "Partners", "Partners"],
        "Revenue": [15000, 9000, 12000, 10000, 3000, 5000],
        "Orders": [1000, 750, 800, 800, 300, 500],
        "Visits": [10000, 8000, 9000, 10000, 3000, 4500],
        "UnitsSold": [1500, 1000, 1000, 1000, 300, 500],
    })


def rows(frame, question=QUESTION):
    answer = check_upload(frame, question)["direct_answer"]
    json.dumps(answer, allow_nan=False)
    return {row["segment"]: row for row in answer["rows"]}


def impacts(factors):
    return {f["key"]: f["impact_cents"] for f in factors}


class RevenueFactorsTest(unittest.TestCase):
    def test_factor_questions_in_both_languages(self):
        for question in (QUESTION, "Why did revenue fall by segment? Break it down by price and volume.",
                         "За счёт чего упала выручка внутри каждого сегмента? Покажи вклад каждого фактора в деньгах.",
                         "Почему упала выручка по сегментам? Покажи вклад количества заказов и среднего чека."):
            with self.subTest(question=question):
                result = rows(sample(), question)
                stores = result["Stores"]["factors"]
                self.assertEqual(impacts(stores), {"orders": -337500, "order_value": -262500})
                self.assertEqual(impacts(stores[0]["components"]), {"visits": -261562, "conversion": -75938})
                self.assertEqual(impacts(stores[1]["components"]), {"basket_size": -138542, "unit_revenue": -123958})
                self.assertEqual(impacts(result["Partners"]["factors"]), {"orders": 200000, "order_value": 0})

    def test_offsetting_moves_survive_a_flat_total(self):
        online = rows(sample())["Online"]["factors"][0]
        self.assertEqual(online["impact_cents"], 0)
        self.assertEqual(impacts(online["components"]), {"visits": 116111, "conversion": -116111})

    def test_period_totals_determine_averages_even_with_unequal_rows(self):
        first = sample().iloc[[0]].assign(Revenue=6000, Orders=100, Visits=1000, UnitsSold=600)
        second = sample().iloc[[0]].assign(Revenue=9000, Orders=900, Visits=9000, UnitsSold=900)
        frame = pd.concat([sample().iloc[1:], first, second], ignore_index=True)
        frame["ConversionRate"] = 0.99
        frame["UnitPrice"] = 500
        frame["AverageOrderValue"] = 700
        self.assertEqual(rows(frame)["Stores"]["factors"], rows(sample())["Stores"]["factors"])

    def test_only_requested_months_are_used(self):
        later = sample().iloc[[1]].assign(Month="2025-03", Revenue=999999, Orders=-5)
        frame = pd.concat([sample(), later], ignore_index=True)
        self.assertEqual(rows(frame, "Why did revenue drop in 2025-02 by segment?"), rows(sample()))

    def test_units_alone_support_volume_and_realized_unit_revenue(self):
        frame = sample().drop(columns=["Orders", "Visits"])
        factors = rows(frame)["Stores"]["factors"]
        self.assertEqual(impacts(factors), {"units": -475000, "unit_revenue": -125000})
        self.assertEqual((factors[1]["before"], factors[1]["after"]), (10, 9))

    def test_russian_counts_and_low_cardinality_are_measures(self):
        frame = sample().rename(columns={"Orders": "Заказы", "Visits": "Визиты", "UnitsSold": "Продано единиц"})
        frame["Заказы"] = [100, 80] * 3
        frame["Визиты"] = [1000, 800] * 3
        order, value = rows(frame)["Stores"]["factors"]
        self.assertEqual(order["components"][1]["impact_cents"], 0)
        self.assertEqual(value["components"][1]["key"], "unit_revenue")

    def test_bad_count_blocks_only_its_own_segment_or_level(self):
        for bad in (None, -1, 0, 3.5):
            frame = sample().astype({"Visits": float})
            frame.loc[0, "Visits"] = bad
            result = rows(frame)
            self.assertIn("invalid_visits", result["Stores"]["factor_issues"])
            self.assertNotIn("components", result["Stores"]["factors"][0])
            self.assertIn("components", result["Online"]["factors"][0])
        frame = sample()
        frame.loc[0, "Visits"] = 900
        self.assertIn("visits_below_orders", rows(frame)["Stores"]["factor_issues"])

    def test_stable_counts_per_segment_are_not_category_codes(self):
        frame = sample().assign(Orders=[100, 100, 200, 200, 300, 300])
        stores = rows(frame)["Stores"]
        self.assertEqual(impacts(stores["factors"]), {"orders": 0, "order_value": -600000})

    def test_require_counts_or_unique_order_ids_and_honor_roles(self):
        frame = sample().drop(columns=["Orders", "Visits", "UnitsSold"])
        self.assertEqual(rows(frame)["Online"]["factor_issues"], ["need_counts"])
        ids = frame.assign(order_id=range(len(frame)))
        self.assertEqual(impacts(rows(ids)["Online"]["factors"]), {"orders": 0, "order_value": -200000})
        self.assertEqual(rows(ids.assign(order_id=[1, 1, 2, 3, 4, 5]))["Online"]["factors"], [])
        ambiguous = frame.assign(Orders=100, Transactions=150)
        self.assertEqual(rows(ambiguous)["Stores"]["factor_issues"], ["ambiguous_orders"])
        profile = {"Orders": {"unit": "ratio"}}
        result = check_upload(frame.assign(Orders=100), QUESTION, profiles=profile)
        self.assertEqual(result["direct_answer"]["factor_sources"], {})

    def test_unobserved_month_and_negative_net_do_not_imply_a_price(self):
        frame = sample().drop(0)
        frame.loc[2, "Revenue"] = -99
        result = rows(frame)
        self.assertEqual(result["Stores"]["factor_issues"], ["absent"])
        self.assertEqual(result["Stores"]["contribution"], 9000)
        self.assertEqual(result["Online"]["factor_issues"], ["negative_revenue"])

    def test_rounding_and_reversal_keep_every_cent(self):
        rng = random.Random(53)
        for _ in range(300):
            money = tuple(rng.randrange(1000000) for _ in range(2))
            counts = {key: tuple(rng.randrange(1, 1000) for _ in range(2)) for key in ("orders", "units")}
            counts["visits"] = (1200, 1500)
            factors = _factors(money, counts, [])
            reverse = _factors(money[::-1], {k: v[::-1] for k, v in counts.items()}, [])
            self.assertEqual(sum(impacts(factors).values()), money[1] - money[0])
            for parent, other in zip(factors, reverse):
                self.assertEqual(parent["impact_cents"], -other["impact_cents"])
                self.assertEqual(sum(impacts(parent["components"]).values()), parent["impact_cents"])
                for child, back in zip(parent["components"], other["components"]):
                    self.assertEqual(child["impact_cents"], -back["impact_cents"])


class RevenueFactorReportTest(unittest.TestCase):
    def test_translated_answers_use_stored_values(self):
        data = generate_dashboard_data(sample(), VizSpec(title="Revenue"), prompt=QUESTION)
        for language, impact in (("en", "-3,375"), ("ru", "-3 375")):
            report = report_in(data, language)
            answer = report["answer"][0]
            self.assertTrue(answer["verified"], answer["problems"])
            self.assertIn(impact, answer["plain"]["meaning"])
            self.assertEqual(report["revenue_change"]["rows"][0]["factors"][0]["impact"], impact)

    def test_preview_and_html_export(self):
        import web_app

        frame = pd.concat([sample().assign(Batch=i) for i in range(10)], ignore_index=True)
        data = frame.to_csv(index=False).encode()

        def upload():
            return {"prompt": QUESTION, "datafile": (io.BytesIO(data), "sales.csv")}

        with (TemporaryDirectory() as root, patch.dict(web_app.app.config, {"UPLOAD_FOLDER": root,
              "VIBEDASH_JOB_STORE_PATH": root + "/jobs.sqlite3"}), web_app.app.test_client() as client,
              patch("vibedash.routes.save_session_data") as saved):
            ready = client.post("/vibedash/readiness", data=upload()).get_json()
            contract = json.dumps(dict(ready["semantic_contract"], confirmed=True))
            preview = client.post("/vibedash/preview", data=dict(upload(), semantic_contract=contract))
            self.assertEqual(preview.status_code, 200)
            session_id, session = saved.call_args.args[:2]
            with (patch("vibedash.routes._load_owned_session_data", return_value=session),
                  patch("vibedash.routes.save_export") as export):
                def save(html, _session_id):
                    from pathlib import Path
                    path = Path(root) / "report.html"
                    path.write_text(html, encoding="utf-8")
                    return path

                export.side_effect = save
                report = client.get("/vibedash/export/" + session_id)
                self.assertEqual(report.status_code, 200)
                for page in (preview, report):
                    html = page.get_data(as_text=True)
                    self.assertIn("What changed within each segment", html)
                    self.assertIn("Revenue per unit", html)
                    self.assertIn("-33,750", html)
                report.close()
