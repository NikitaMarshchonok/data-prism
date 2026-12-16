"""Tables from PostgreSQL and Google Sheets: where the server may connect, what a query may do,
how rows become a file, receipts, and the page's endpoints.

The PostgreSQL tests that need a server run when ``DATA_PRISM_TEST_POSTGRES_URL`` names one
(CI starts a PostgreSQL service); they create their own schema and drop it afterwards.
"""

import base64
import datetime as dt
import decimal
import io
import os
import socket
import unittest
import uuid
from collections import namedtuple
from tempfile import TemporaryDirectory
from unittest import mock

from src import data_sources as sources
from src.data_sources import SourceError

Column = namedtuple("Column", "name type_code")
TEST_URL = os.environ.get("DATA_PRISM_TEST_POSTGRES_URL", "")


def _resolver(*addresses):
    def resolve(host, port, type=None):  # noqa: A002 - the name getaddrinfo uses
        return [(socket.AF_INET6 if ":" in address else socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))
                for address in addresses]
    return resolve


class HostTest(unittest.TestCase):
    def test_a_hosted_server_refuses_its_own_network(self):
        for address in ("127.0.0.1", "10.0.0.5", "192.168.1.2", "172.16.0.1", "169.254.169.254", "::1",
                        "fd00::1", "::ffff:10.0.0.1", "0.0.0.0", "100.64.0.1"):
            with self.subTest(address=address), self.assertRaises(SourceError) as caught:
                sources.resolve_host("db.example.com", 5432, allow_private=False, resolver=_resolver(address))
            self.assertEqual(caught.exception.code, "private_host")

    def test_every_address_is_checked_and_the_checked_one_is_used(self):
        self.assertEqual(sources.resolve_host("db.example.com", 5432, allow_private=False,
                                              resolver=_resolver("8.8.8.8")), "8.8.8.8")
        with self.assertRaises(SourceError):
            sources.resolve_host("db.example.com", 5432, allow_private=False, resolver=_resolver("8.8.8.8", "10.1.1.1"))
        self.assertEqual(sources.resolve_host("db.internal", 5432, allow_private=True,
                                              resolver=_resolver("10.1.1.1")), "10.1.1.1")

    def test_bad_names_and_ports(self):
        for host, port, code in (("", 5432, "bad_host"), ("db host", 5432, "bad_host"), ("db.example.com", 0, "bad_port"),
                                 ("db.example.com", 70000, "bad_port")):
            with self.subTest(host=host, port=port), self.assertRaises(SourceError) as caught:
                sources.resolve_host(host, port, allow_private=False, resolver=_resolver("8.8.8.8"))
            self.assertEqual(caught.exception.code, code)

        def fails(*_args, **_kwargs):
            raise socket.gaierror("no such host")
        with self.assertRaises(SourceError) as caught:
            sources.resolve_host("nowhere.example.com", 5432, allow_private=False, resolver=fails)
        self.assertEqual(caught.exception.code, "unknown_host")


class SettingsTest(unittest.TestCase):
    def test_a_url_or_fields(self):
        settings = sources.postgres_settings({"url": "postgresql://ann:p%40ss@db.example.com:6543/shop?sslmode=require"})
        self.assertEqual((settings.host, settings.port, settings.database, settings.user, settings.password,
                          settings.sslmode), ("db.example.com", 6543, "shop", "ann", "p@ss", "require"))
        self.assertNotIn("p@ss", repr(settings))
        self.assertNotIn("password", settings.describe())
        fields = sources.postgres_settings({"host": "db.example.com", "port": "5433", "database": "shop",
                                            "user": "ann", "password": "x", "sslmode": "disable"})
        self.assertEqual((fields.port, fields.sslmode), (5433, "disable"))
        # A password typed in its own field wins over one in the URL.
        self.assertEqual(sources.postgres_settings({"url": "postgresql://ann:old@h/db", "password": "new"}).password, "new")

    def test_what_is_missing_or_wrong(self):
        cases = (({"host": "h", "database": "d"}, "missing_fields"), ({"url": "mysql://a@h/d"}, "bad_url"),
                 ({"host": "h", "database": "d", "user": "u", "sslmode": "maybe"}, "bad_sslmode"),
                 ({"host": "h", "database": "d", "user": "u", "port": "x"}, "bad_port"))
        for values, code in cases:
            with self.subTest(code=code), self.assertRaises(SourceError) as caught:
                sources.postgres_settings(values)
            self.assertEqual(caught.exception.code, code)


class QueryTest(unittest.TestCase):
    def test_one_reading_statement(self):
        self.assertEqual(sources.check_query("select 1;"), "select 1")
        self.assertEqual(sources.check_query("SELECT ';' AS x; -- done"), "SELECT ';' AS x -- done")
        self.assertEqual(sources.check_query("with a as (select 1) select * from a"), "with a as (select 1) select * from a")
        self.assertEqual(sources.check_query("(select 1) union (select 2)"), "(select 1) union (select 2)")
        self.assertEqual(sources.check_query("select $$;$$, 'it''s; fine' /* ; */"), "select $$;$$, 'it''s; fine' /* ; */")

    def test_what_is_refused_before_the_database(self):
        for query, code in (("", "empty_query"), ("select 1; drop table t", "several_statements"),
                            ("delete from t", "not_a_read"), ("update t set a = 1", "not_a_read"),
                            ("-- select\ndrop table t", "not_a_read"), ("x" * 30_000, "long_query")):
            with self.subTest(query=query[:30]), self.assertRaises(SourceError) as caught:
                sources.check_query(query)
            self.assertEqual(caught.exception.code, code)


class RowsTest(unittest.TestCase):
    def test_rows_become_a_careful_export(self):
        description = [Column("id", 20), Column("price", 1700), Column("day", 1082), Column("at", 1184),
                       Column("meta", 3802), Column("photo", 17), Column("id", 23), Column("key", 2950)]
        key = uuid.UUID(int=7)
        rows = [(1, decimal.Decimal("9.90"), dt.date(2024, 1, 2), dt.datetime(2024, 1, 2, 10, 30), {"a": 1}, b"\x00", None, key),
                (2, None, None, None, [1, 2], None, 5, None)]
        table = sources.rows_to_table("orders.csv", description, rows)
        self.assertEqual(table.columns, ["id", "price", "day", "at", "meta", "id_2", "key"])
        self.assertEqual(table.dropped, ["photo"])
        self.assertEqual(table.renamed, ["id -> id_2"])
        lines = table.data.decode().splitlines()
        self.assertEqual(lines[1], '1,9.9,2024-01-02,2024-01-02 10:30:00,"{""a"": 1}",,' + str(key))
        self.assertEqual(lines[2], '2,,,,"[1, 2]",5,')  # whole numbers stay whole next to a missing value
        self.assertEqual(table.rows, 2)
        with self.assertRaises(SourceError) as caught:
            sources.rows_to_table("t.csv", [Column("a", 25)], [("x" * 100,)] * 20, max_bytes=500)
        self.assertEqual(caught.exception.code, "too_large")


class _Response:
    def __init__(self, status=200, body=b"", headers=None):
        self.status_code, self.body, self.headers = status, body, headers or {}

    def iter_content(self, size):
        for start in range(0, len(self.body), size):
            yield self.body[start:start + size]

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _Session:
    def __init__(self, *responses):
        self.responses, self.urls = list(responses), []

    def get(self, url, **_kwargs):
        self.urls.append(url)
        return self.responses.pop(0)


SHEET = "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789/edit#gid=42"


class SheetTest(unittest.TestCase):
    def test_links_become_export_addresses(self):
        self.assertEqual(sources.sheet_export_url(SHEET), "https://docs.google.com/spreadsheets/d/"
                         "1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789/export?format=csv&gid=42")
        published = "https://docs.google.com/spreadsheets/d/e/2PACX-1vQabcdefghijklmnopqrstuvwxyz/pubhtml"
        self.assertTrue(sources.sheet_export_url(published).endswith("/pub?output=csv"))
        for link in ("http://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/edit",
                     "https://evil.example.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/edit",
                     "https://docs.google.com/document/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/edit"):
            with self.subTest(link=link), self.assertRaises(SourceError):
                sources.sheet_export_url(link)

    def test_a_shared_sheet_through_googles_redirect(self):
        session = _Session(
            _Response(307, headers={"Location": "https://doc-0s-sheets.googleusercontent.com/export/x"}),
            _Response(200, b"month,revenue\n2024-01,10\n2024-02,12\n",
                      {"Content-Type": "text/csv", "Content-Disposition": "attachment; filename=\"Sales - Sheet1.csv\""}))
        table = sources.fetch_sheet(SHEET, session=session)
        self.assertEqual((table.name, table.rows, table.columns), ("Sales_-_Sheet1.csv", 2, ["month", "revenue"]))
        self.assertTrue(session.urls[0].endswith("gid=42"))

    def test_private_moved_large_or_missing(self):
        cases = (
            (_Session(_Response(302, headers={"Location": "https://accounts.google.com/ServiceLogin?x"})), "sheet_private"),
            (_Session(_Response(200, b"<!DOCTYPE html><html>sign in</html>", {"Content-Type": "text/html"})), "sheet_private"),
            (_Session(_Response(302, headers={"Location": "https://attacker.example.com/x.csv"})), "bad_sheet_link"),
            (_Session(_Response(404)), "sheet_missing"),
            (_Session(_Response(200, b"a,b\n" + b"1,2\n" * 1000, {"Content-Type": "text/csv"})), "too_large"),
            (_Session(_Response(200, b"  \n", {"Content-Type": "text/csv"})), "sheet_empty"),
        )
        for session, code in cases:
            with self.subTest(code=code), self.assertRaises(SourceError) as caught:
                sources.fetch_sheet(SHEET, session=session, max_bytes=2000)
            self.assertEqual(caught.exception.code, code)


def _app():
    import web_app
    return web_app.app


class EndpointTest(unittest.TestCase):
    def setUp(self):
        from vibedash import source_routes
        source_routes._calls.clear()
        self.app = _app()
        self.client = self.app.test_client()

    def test_the_hosted_default_refuses_private_addresses_and_needs_json(self):
        reply = self.client.post("/vibedash/sources/postgres/tables",
                                 json={"url": "postgresql://u:p@127.0.0.1:5432/db"})
        self.assertEqual((reply.status_code, reply.get_json()["code"]), (422, "private_host"))
        reply = self.client.post("/vibedash/sources/postgres/tables", data={"url": "postgresql://u:p@8.8.8.8/db"})
        self.assertEqual(reply.get_json()["code"], "missing_fields")  # a form post is not read
        reply = self.client.post("/vibedash/sources/postgres/tables", headers={"Accept-Language": "ru"},
                                 json={"url": "postgresql://u:p@127.0.0.1:5432/db"})
        self.assertIn("публичными", reply.get_json()["error"])

    def test_turned_off_and_rate_limited(self):
        with mock.patch.dict(self.app.config, {"DATA_PRISM_DATA_SOURCES": "off"}):
            self.assertEqual(self.client.post("/vibedash/sources/sheets/fetch", json={"link": SHEET}).status_code, 404)
        with mock.patch("vibedash.source_routes.RATE_MAX_CALLS", 2):
            codes = [self.client.post("/vibedash/sources/sheets/fetch", json={"link": "https://x"}).status_code
                     for _ in range(3)]
        self.assertEqual(codes, [422, 422, 429])

    def test_a_sheet_is_sent_back_with_a_receipt_that_follows_the_bytes(self):
        from vibedash.source_receipts import describe_source, verified_sources

        table = sources.SourceTable(name="sales.csv", data=b"month,revenue\n2024-01,10\n", rows=1, columns=["month", "revenue"])
        with mock.patch("vibedash.source_routes.fetch_sheet", return_value=table):
            body = self.client.post("/vibedash/sources/sheets/fetch", json={"link": SHEET}).get_json()
        file = body["files"][0]
        self.assertEqual(base64.b64decode(file["content"]), table.data)

        class Upload:
            def __init__(self, data):
                self.stream = io.BytesIO(data)

        with self.app.test_request_context():
            kept = verified_sources([("sales.csv", Upload(table.data))], [file["receipt"]])
            self.assertEqual((kept[0]["kind"], kept[0]["rows"], kept[0]["link"]), ("google_sheets", 1, SHEET))
            self.assertIn("Google Sheets", describe_source(kept[0]))
            # The file was changed after loading, or the receipt was made up: no source is claimed.
            self.assertEqual(verified_sources([("sales.csv", Upload(table.data + b"2024-02,99\n"))], [file["receipt"]]), [])
            self.assertEqual(verified_sources([("sales.csv", Upload(table.data))], [file["receipt"][:-3] + "abc"]), [])


@unittest.skipUnless(TEST_URL, "DATA_PRISM_TEST_POSTGRES_URL is not set")
class PostgresTest(unittest.TestCase):
    """Against a real server; the user may be a superuser: the read-only transaction must still hold."""

    @classmethod
    def setUpClass(cls):
        import psycopg

        cls.schema = f"dp_test_{uuid.uuid4().hex[:8]}"
        cls.admin = psycopg.connect(TEST_URL, autocommit=True)
        cls.admin.execute(f"""
            CREATE SCHEMA {cls.schema};
            CREATE TABLE {cls.schema}.customers (customer_id bigint PRIMARY KEY, plan text, signup date);
            CREATE TABLE {cls.schema}.orders (order_id bigint, customer_id bigint, amount numeric(10, 2), qty int);
            INSERT INTO {cls.schema}.customers SELECT i, CASE WHEN i % 3 = 0 THEN 'pro' ELSE 'free' END,
                   DATE '2024-01-01' + i FROM generate_series(1, 60) AS i;
            INSERT INTO {cls.schema}.orders SELECT i, 1 + i % 60, (i % 17) * 1.5, NULLIF(i % 4, 0)
              FROM generate_series(1, 300) AS i;
            CREATE FUNCTION {cls.schema}.sneaky() RETURNS int LANGUAGE sql AS
              'INSERT INTO {cls.schema}.orders (order_id) VALUES (-1) RETURNING 1';
        """)
        cls.settings = sources.postgres_settings({"url": TEST_URL})

    @classmethod
    def tearDownClass(cls):
        cls.admin.execute(f"DROP SCHEMA {cls.schema} CASCADE")
        cls.admin.close()

    def fetch(self, **kwargs):
        return sources.fetch_postgres(self.settings, allow_private=True, **kwargs)

    def test_tables_are_listed_and_loaded_whole(self):
        listed = [table for table in sources.list_tables(self.settings, allow_private=True) if table["schema"] == self.schema]
        self.assertEqual(sorted(table["name"] for table in listed), ["customers", "orders"])
        customers, orders = self.fetch(tables=[{"schema": self.schema, "name": "customers"},
                                               {"schema": self.schema, "name": "orders"}])
        self.assertEqual((customers.name, customers.rows, orders.rows), ("customers.csv", 60, 300))
        self.assertIn(b"\n4,5,6.0,\n", orders.data)  # numeric -> number, missing qty stays empty, whole numbers whole

    def test_the_same_table_gives_the_same_file(self):
        customers = self.fetch(tables=[{"schema": self.schema, "name": "customers"}])[0]
        self.assertTrue(customers.data.split(b"\n")[1].startswith(b"1,"))  # by the primary key
        before = self.fetch(tables=[{"schema": self.schema, "name": "orders"}])[0].data
        # An update that changes nothing still moves the row inside the database's file.
        self.admin.execute(f"UPDATE {self.schema}.orders SET qty = qty WHERE order_id <= 20")
        self.assertEqual(self.fetch(tables=[{"schema": self.schema, "name": "orders"}])[0].data, before)

    def test_the_database_refuses_writes_even_for_a_powerful_user(self):
        for query in (f"SELECT {self.schema}.sneaky()",
                      f"WITH gone AS (DELETE FROM {self.schema}.orders RETURNING *) SELECT * FROM gone"):
            with self.subTest(query=query), self.assertRaises(SourceError) as caught:
                self.fetch(query=query)
            self.assertEqual(caught.exception.code, "not_a_read")
        count = self.admin.execute(f"SELECT count(*) FROM {self.schema}.orders").fetchone()[0]
        self.assertEqual(count, 300)

    def test_too_many_rows_is_refused_not_cut(self):
        with self.assertRaises(SourceError) as caught:
            self.fetch(tables=[{"schema": self.schema, "name": "orders"}], max_rows=299)
        self.assertEqual((caught.exception.code, caught.exception.values["limit"]), ("too_many_rows", 299))
        self.assertEqual(self.fetch(query=f"SELECT * FROM {self.schema}.orders", max_rows=300)[0].rows, 300)

    def test_slow_query_and_database_errors(self):
        with mock.patch.object(sources, "STATEMENT_TIMEOUT_MS", 200), self.assertRaises(SourceError) as caught:
            self.fetch(query="SELECT pg_sleep(2)")
        self.assertEqual(caught.exception.code, "query_timeout")
        with self.assertRaises(SourceError) as caught:
            self.fetch(query="SELECT 1 / 0")
        self.assertEqual((caught.exception.code, caught.exception.values["detail"]), ("query_error", "division by zero"))
        with self.assertRaises(SourceError) as caught:
            self.fetch(tables=[{"schema": self.schema, "name": "missing"}])
        self.assertEqual(caught.exception.code, "no_table")

    def test_from_the_database_to_an_analysis_that_names_its_source(self):
        import json

        app = _app()
        client = app.test_client()
        tables = [{"schema": self.schema, "name": "customers"}, {"schema": self.schema, "name": "orders"}]
        question = "Does the total amount differ by plan?"
        with TemporaryDirectory() as folder, mock.patch.dict(app.config, {
                "UPLOAD_FOLDER": folder, "DATA_PRISM_SOURCE_PRIVATE_HOSTS": "allow"}), \
                mock.patch("vibedash.routes.save_session_data") as save:
            from vibedash import source_routes
            source_routes._calls.clear()
            body = client.post("/vibedash/sources/postgres/fetch", json={"url": TEST_URL, "tables": tables}).get_json()

            def files():
                return [(io.BytesIO(base64.b64decode(file["content"])), file["name"]) for file in body["files"]]

            ready = client.post("/vibedash/readiness", content_type="multipart/form-data",
                                data={"datafile": files(), "prompt": question}).get_json()
            self.assertEqual(sorted(table["name"] for table in ready["input"]["assembly"]["tables"]),
                             ["customers", "orders"])  # the two tables were joined by customer_id
            page = client.post("/vibedash/preview", content_type="multipart/form-data", data={
                "datafile": files(), "prompt": question,
                "semantic_contract": json.dumps(dict(ready["semantic_contract"], confirmed=True)),
                "source_receipt": [file["receipt"] for file in body["files"]]})
        self.assertTrue(save.called)
        sources_seen = save.call_args.args[1]["dashboard_data"]["input_report"]["sources"]
        self.assertEqual([source["table"] for source in sources_seen], [f"{self.schema}.customers", f"{self.schema}.orders"])
        self.assertNotIn("password", json.dumps(sources_seen))
        html = page.get_data(as_text=True)
        self.assertIn("Where the data came from", html)
        self.assertIn(f"PostgreSQL table “{self.schema}.orders”", html)

if __name__ == "__main__":
    unittest.main()
