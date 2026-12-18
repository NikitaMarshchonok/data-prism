"""Several related files -> one analysis table (step 28)."""

import io
import unittest
import warnings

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


class QualityGateTests(unittest.TestCase):
    """The planted multi-file questions (vibedash/multi_table_cases.py) through the whole app."""

    def test_planted_questions_are_answered(self):
        from evaluate_multi_table import run

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = run(echo=False)
        outcomes = {item["case"]: item["outcome"] for item in results}
        self.assertEqual([name for name, outcome in outcomes.items() if outcome == "wrong"], [])
        self.assertGreaterEqual(sum(outcome == "correct" for outcome in outcomes.values()), 7, outcomes)


if __name__ == "__main__":
    unittest.main()
