"""Several related files -> one analysis table (step 28)."""

import io
import json
import os
import time
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.table_relations import TableRelationError, assemble, composite_keys, find_relations, table_names


def _shop(rng=None, customers=60):
    rng = rng or np.random.default_rng(3)
    people = pd.DataFrame({
        "customer_id": [f"C{i:03d}" for i in range(customers)],
        "region_id": rng.integers(1, 4, customers),
        "churned": rng.choice(["Yes", "No"], customers),
    })
    counts = rng.integers(0, 5, customers)
    rows = np.repeat(np.arange(customers), counts)
    orders = pd.DataFrame({
        "order_id": np.arange(len(rows)),
        "customer_id": people["customer_id"].to_numpy()[rows],
        "amount": rng.gamma(2, 20, len(rows)).round(2),
        "order_date": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 300, len(rows)), "D"),
    })
    regions = pd.DataFrame({"region_id": [1, 2, 3], "region": ["North", "South", "West"]})
    return {"customers": people, "orders": orders, "regions": regions}, counts


class RelationTests(unittest.TestCase):
    def test_links_are_found_by_key_names(self):
        tables, _ = _shop()
        links = {item.link for item in find_relations(tables)}
        self.assertEqual(links, {"orders.customer_id = customers.customer_id",
                                 "customers.region_id = regions.region_id"})

    def test_generic_id_and_row_numbers_link_nothing(self):
        # "id" 1..N in two tables and a saved row number column overlap by construction.
        first = pd.DataFrame({"rownames": range(1, 51), "id": range(1, 51), "x": range(50)})
        second = pd.DataFrame({"rownames": range(1, 51), "id": range(1, 51), "y": range(50)})
        self.assertEqual(find_relations({"first": first, "second": second}), [])

    def test_singular_table_name_and_generic_key(self):
        customers = pd.DataFrame({"id": [f"C{i}" for i in range(30)], "plan": ["a", "b"] * 15})
        orders = pd.DataFrame({"customer_id": [f"C{i % 30}" for i in range(90)], "amount": range(90)})
        [relation] = find_relations({"customers": customers, "orders": orders})
        self.assertEqual(relation.link, "orders.customer_id = customers.id")
        self.assertFalse(relation.one_to_one)

    def test_text_codes_link_by_values_but_integers_do_not(self):
        codes = [f"K-{i:04d}" for i in range(40)]
        parent = pd.DataFrame({"account_code": codes, "tier": ["gold", "silver"] * 20})
        child = pd.DataFrame({"acct_ref_code": [codes[i % 40] for i in range(120)], "value": range(120)})
        [relation] = find_relations({"accounts": parent, "events": child})
        self.assertEqual(relation.matched_by, "values")
        numbers = pd.DataFrame({"acct_ref_code": [i % 40 for i in range(120)], "value": range(120)})
        parent_numbers = pd.DataFrame({"account_code": range(40), "tier": ["gold", "silver"] * 20})
        self.assertEqual(find_relations({"accounts": parent_numbers, "events": numbers}), [])

    def test_two_column_key(self):
        payroll = pd.DataFrame({"season": np.repeat([2020, 2021], 3), "team": ["A", "B", "C"] * 2,
                                "payroll": [10.0, 20.0, 30.0, 11.0, 21.0, 31.0]})
        games = pd.DataFrame({"season": np.repeat([2020, 2021], 9), "team": ["A", "B", "C"] * 6,
                              "points": range(18)})
        [relation] = find_relations({"games": games, "payroll": payroll})
        self.assertEqual(relation.link, "games.season + team = payroll.season + team")
        frame = assemble({"games": games, "payroll": payroll}, question="Are points related to payroll?").frame
        self.assertEqual(len(frame), 18)
        self.assertEqual(frame.loc[frame["team"].eq("B") & frame["season"].eq(2021), "payroll"].unique().tolist(), [21.0])

    def test_composite_keys_are_empty_when_a_part_is_missing(self):
        frame = pd.DataFrame({"a": ["x", None], "b": [1, 2]})
        self.assertEqual(composite_keys(frame, ["a", "b"]).isna().tolist(), [False, True])

    def test_table_names_are_short_and_distinct(self):
        self.assertEqual(table_names(["Customers 2024.xlsx", "orders.csv", "orders.CSV"]),
                         ["customers_2024", "orders", "orders_2"])


class AssemblyTests(unittest.TestCase):
    def test_adding_post_outcome_orders_cannot_change_any_predictor(self):
        tables, _ = _shop()
        options = {"grain": "customers", "cutoff": "2025-02-01"}
        original = assemble(tables, **options)
        retained = tables["customers"].query("churned == 'No'")["customer_id"]
        orders = tables["orders"]
        later = orders[orders.customer_id.isin(retained)].assign(
            order_date=pd.Timestamp("2025-02-01"), amount=99000.0)
        tables["orders"] = pd.concat([later, orders], ignore_index=True)
        result = assemble(tables, **options)
        pd.testing.assert_frame_equal(result.frame, original.frame)
        self.assertEqual(result.report["snapshot"]["tables"][1], {
            "table": "orders", "columns": ["order_date"], "used": len(orders), "excluded": len(later)})
        self.assertNotIn("leak", {item["code"] for item in result.report["warnings"]})
        last = orders.groupby("customer_id").order_date.max()
        expected = (pd.Timestamp(options["cutoff"]) - last).dt.days
        actual = result.frame.set_index("customer_id")["days since last order"]
        self.assertEqual(actual.loc[last.index].tolist(), expected.tolist())

    def test_both_the_event_and_its_availability_must_precede_midnight_utc(self):
        tables, _ = _shop()
        orders = tables["orders"]
        orders["recorded_at"] = "2025-01-31"
        orders.loc[0, "recorded_at"] = "2025-02-01T01:00:00+02:00"
        orders.loc[1, "recorded_at"] = "2025-01-31T23:00:00-02:00"
        orders.loc[2, "recorded_at"] = "2025-02-01T00:00:00Z"
        result = assemble(tables, grain="customers", cutoff="2025-02-01")
        self.assertEqual(result.report["snapshot"]["tables"][1]["excluded"], 2)
        self.assertEqual(result.frame.orders.sum(), len(orders) - 2)
        self.assertAlmostEqual(result.frame["total amount"].sum(), orders.drop([1, 2]).amount.sum())

    def test_bad_dates_and_loss_of_the_base_or_all_links_are_refused(self):
        tables, _ = _shop()
        for grain, cutoff, code in [(None, "2025-02-01", "cutoff_base"),
                                    ("customers", "2025-02-30", "invalid_cutoff"),
                                    ("orders", "2024-01-01", "late_base"),
                                    ("customers", "2024-01-01", "no_history")]:
            with self.subTest(code=code), self.assertRaises(TableRelationError) as error:
                assemble({k: tables[k] for k in ("customers", "orders")}, grain=grain, cutoff=cutoff)
            self.assertEqual(error.exception.code, code)
        for column, invalid in [("available_at", 1738454400), ("event_time", "01/30/2025"),
                                ("date", None), ("posted", "2025-02-30")]:
            with self.subTest(column=column), self.assertRaises(TableRelationError) as error:
                bad = tables["orders"].assign(**{column: invalid})
                assemble(dict(tables, orders=bad), grain="customers", cutoff="2025-02-01")
            self.assertEqual(error.exception.code, "invalid_history_date")

    def test_no_orders_zero_orders_and_unknown_amounts_are_distinct(self):
        tables, counts = _shop()
        unknown, zero = np.flatnonzero(counts > 1)[:2]
        orders = tables["orders"]
        for index, amount in [(unknown, np.nan), (zero, 0.0)]:
            customer = tables["customers"].loc[index, "customer_id"]
            orders.loc[orders.customer_id == customer, "amount"] = amount
        frame = assemble(tables, grain="customers").frame
        self.assertTrue(pd.isna(frame.loc[unknown, "total amount"]))
        self.assertEqual(frame.loc[zero, "total amount"], 0)
        self.assertTrue(frame.loc[counts == 0, "total amount"].eq(0).all())

    def test_question_about_customers_summarizes_their_orders(self):
        tables, counts = _shop()
        assembly = assemble(tables, question="Which customers will churn?")
        frame, report = assembly.frame, assembly.report
        self.assertEqual((report["base"], report["base_reason"]), ("customers", "question"))
        self.assertEqual(len(frame), 60)
        self.assertEqual(frame["orders"].tolist(), counts.tolist())  # customers without orders count 0
        self.assertIn("region", frame.columns)
        expected = tables["orders"].groupby("customer_id")["amount"].sum()
        totals = frame.set_index("customer_id")["total amount"]
        self.assertTrue(np.allclose(totals.loc[expected.index], expected))
        self.assertTrue(frame.loc[frame["orders"].eq(0), "total amount"].eq(0).all())
        self.assertTrue(frame.loc[frame["orders"].eq(0), "average amount"].isna().all())
        self.assertIn("days since last order", frame.columns)
        self.assertIn("leak", {item["code"] for item in report["warnings"]})

    def test_question_about_orders_keeps_every_order_and_looks_up_two_levels(self):
        tables, _ = _shop()
        assembly = assemble(tables, question="Does amount differ by region?")
        self.assertEqual(assembly.report["base"], "orders")
        self.assertEqual(len(assembly.frame), len(tables["orders"]))  # a lookup never adds rows
        self.assertEqual([item["table"] for item in assembly.report["lookups"]], ["customers", "regions"])
        merged = tables["orders"].merge(tables["customers"], on="customer_id").merge(tables["regions"], on="region_id")
        self.assertEqual(assembly.frame["region"].tolist(), merged["region"].tolist())

    def test_without_a_question_the_fact_table_is_the_row_and_the_choice_can_be_changed(self):
        tables, _ = _shop()
        self.assertEqual(assemble(tables).report["base_reason"], "fact_table")
        self.assertEqual(assemble(tables).report["base"], "orders")
        chosen = assemble(tables, grain="customers", question="Does amount differ by region?")
        self.assertEqual((chosen.report["base"], chosen.report["base_reason"]), ("customers", "requested"))
        with self.assertRaises(TableRelationError) as raised:
            assemble(tables, grain="nope")
        self.assertEqual(raised.exception.code, "unknown_table")

    def test_unmatched_rows_and_unlinked_files_are_reported(self):
        tables, _ = _shop()
        orders = tables["orders"].copy()
        orders.loc[:4, "customer_id"] = "GHOST"
        tables = dict(tables, orders=orders, weather=pd.DataFrame({"t": [1.0, 2.0]}))
        report = assemble(tables, question="Which customers will churn?").report
        codes = {item["code"] for item in report["warnings"]}
        self.assertIn("orphans", codes)
        self.assertEqual(report["unconnected"], ["weather"])
        lookup = assemble(dict(tables, orders=orders), question="Does amount differ by region?").report
        self.assertLess(lookup["lookups"][0]["matched_share"], 1.0)

    def test_files_without_a_common_key_are_refused(self):
        with self.assertRaises(TableRelationError) as raised:
            assemble({"a": pd.DataFrame({"x": [1, 2]}), "b": pd.DataFrame({"y": [3, 4]})})
        self.assertEqual(raised.exception.code, "no_key")
        with self.assertRaises(TableRelationError):
            assemble({str(i): pd.DataFrame({"x": [1]}) for i in range(6)})


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import web_app

        cls.app = web_app.app

    def _files(self):
        tables, _ = _shop()
        return [(io.BytesIO(frame.to_csv(index=False).encode()), f"{name}.csv") for name, frame in tables.items()]

    def test_readiness_reports_how_the_files_were_joined(self):
        client = self.app.test_client()
        response = client.post("/vibedash/readiness", content_type="multipart/form-data",
                               data={"datafile": self._files(), "prompt": "Which customers will churn?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["question_check"]["codes"], ["cutoff_required"])
        assembly = response.get_json()["input"]["assembly"]
        self.assertEqual(assembly["base"], "customers")
        self.assertIn("one row is one row of “customers”", assembly["summary"])
        self.assertIn("orders", [column["name"] for column in response.get_json()["semantic_contract"]["columns"]])

    def test_unrelated_files_get_a_translated_reason(self):
        client = self.app.test_client()
        client.set_cookie("dp_lang", "ru")
        data = {"datafile": [(io.BytesIO(b"x\n1\n2\n"), "a.csv"), (io.BytesIO(b"y\n3\n4\n"), "b.csv")]}
        response = client.post("/vibedash/readiness", content_type="multipart/form-data", data=data)
        self.assertEqual(response.status_code, 422)
        self.assertIn("нет общего ключевого столбца", response.get_json()["error"])

    def test_every_file_must_be_a_supported_type(self):
        client = self.app.test_client()
        data = {"datafile": self._files()[:1] + [(io.BytesIO(b"x"), "chart.png")]}
        response = client.post("/vibedash/readiness", content_type="multipart/form-data", data=data)
        self.assertEqual(response.status_code, 400)

    def test_a_quarter_start_does_not_establish_when_the_data_arrived(self):
        tables, _ = _shop()
        tables["orders"]["order_date"] = "Q1 2025"
        files = [(io.BytesIO(frame.to_csv(index=False).encode()), f"{name}.csv") for name, frame in tables.items()]
        response = self.app.test_client().post("/vibedash/readiness", data={
            "datafile": files, "table_grain": "customers", "prediction_cutoff": "2025-02-01"})
        self.assertEqual(response.status_code, 422)
        self.assertIn("order_date", response.get_json()["error"])


class PredictionReviewTests(unittest.TestCase):
    def setUp(self):
        import web_app

        root = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"DATA_PRISM_STATE_DIR": root}))
        self.store = str(Path(root) / "jobs.sqlite3")
        self.enterContext(patch.dict(web_app.app.config, {"UPLOAD_FOLDER": root, "VIBEDASH_JOB_STORE_PATH": self.store}))
        self.client = web_app.app.test_client()
        self.tables, _ = _shop()
        self.tables["orders"].loc[0, "order_date"] = pd.Timestamp("2025-02-01")
        self.form = {"prompt": "Which customers will churn?", "table_grain": "customers",
                     "prediction_cutoff": "2025-02-01"}
        ready = self.post("/vibedash/readiness").get_json()
        assembly = ready["input"]["assembly"]
        self.assertIn("excluded 1", assembly["summary"])
        self.assertIn("no detected dates", assembly["summary"])
        self.form.update(table_review=assembly["review"], snapshot_confirmed="yes",
                         semantic_contract=json.dumps(dict(ready["semantic_contract"], confirmed=True)))

    def post(self, url, **overrides):
        files = [(io.BytesIO(table.to_csv(index=False).encode()), f"{name}.csv")
                 for name, table in self.tables.items()]
        return self.client.post(url, data={**self.form, **overrides, "datafile": files})

    @patch("vibedash.routes.analysis_job_dispatcher.submit")
    def test_unreviewed_or_changed_inputs_do_not_start_training(self, submit):
        for overrides in [{"prediction_cutoff": ""}, {"snapshot_confirmed": ""},
                          {"prediction_cutoff": "2025-02-02"}, {"table_review": "wrong"},
                          {"prediction_cutoff": "", "prompt": "Какие клиенты уйдут?"}]:
            with self.subTest(overrides=overrides):
                self.assertEqual(self.post("/vibedash/jobs", **overrides).status_code, 422)
        self.tables["orders"].loc[1, "amount"] += 100
        changed = self.post("/vibedash/jobs")
        self.assertEqual(changed.status_code, 422)
        self.assertIn("changed", changed.get_json()["error"])
        submit.assert_not_called()
        with patch("vibedash.routes._build_dashboard_session") as build:
            self.assertEqual(self.post("/vibedash/preview", prediction_cutoff="").status_code, 302)
            build.assert_not_called()

    @patch("vibedash.routes.analysis_job_dispatcher.submit", return_value=True)
    def test_worker_rechecks_the_stored_csv(self, _submit):
        from vibedash import routes
        from vibedash.analysis_jobs import AnalysisJobStore

        queued = self.post("/vibedash/jobs")
        self.assertEqual(queued.status_code, 202, queued.get_json())
        job = AnalysisJobStore(self.store).get(queued.get_json()["job_id"])
        path = Path(self.store).parent / job["payload"]["stored_filename"]
        path.write_bytes(path.read_bytes() + b"\n")
        with self.client.application.app_context(), self.assertRaisesRegex(routes.SemanticContractError, "snapshot"):
            routes._process_analysis_job(job)

    def test_review_follows_the_queued_job_to_the_manifest(self):
        queued = self.post("/vibedash/jobs")
        self.assertEqual(queued.status_code, 202, queued.get_json())
        for _ in range(400):
            status = self.client.get(queued.get_json()["status_url"]).get_json()
            if status["status"] in {"completed", "failed"}:
                break
            time.sleep(0.05)
        self.assertEqual(status["status"], "completed", status)
        snapshot = self.client.get(status["manifest_url"]).get_json()["prediction_snapshot"]
        self.assertEqual(snapshot, {"before": "2025-02-01", "timezone": "UTC", "excluded_rows": 1,
                                    "review_sha256": self.form["table_review"]})
        page = self.client.get(status["result_url"])
        self.assertEqual(page.status_code, 200)
        self.assertIn("2025-02-01 at 00:00 UTC", page.get_data(as_text=True))


class QualityGateTests(unittest.TestCase):
    """The planted multi-file questions (vibedash/multi_table_cases.py) through the whole app."""

    def test_planted_questions_are_answered(self):
        from evaluate_multi_table import run

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = run(echo=False)
        outcomes = {item["case"]: item["outcome"] for item in results}
        self.assertEqual(outcomes["shop_churn_no_signal"], "correct", outcomes)
        self.assertEqual([name for name, outcome in outcomes.items() if outcome == "wrong"], [])
        self.assertGreaterEqual(sum(outcome == "correct" for outcome in outcomes.values()), 7, outcomes)


if __name__ == "__main__":
    unittest.main()
