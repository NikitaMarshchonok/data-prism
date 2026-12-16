# Data from PostgreSQL and Google Sheets

Most company data does not live in files: it sits in a database or a shared spreadsheet, and
exporting it by hand is the first thing that stops people from asking a question at all.  The
landing page can now load a table from **PostgreSQL** (whole tables, or one query) or from a
**Google Sheets** tab shared by link.

## How it works

```
page form ──POST JSON──> /vibedash/sources/postgres/tables   list the tables a user can read
                         /vibedash/sources/postgres/fetch    up to 5 tables, or one SELECT
                         /vibedash/sources/sheets/fetch      one tab of a shared sheet
          <── CSV bytes + signed receipt ──
page puts the CSV into the file field ──> readiness, question check, joins, analysis (unchanged)
```

The server fetches the table and sends it back to the page as CSV (`src/data_sources.py`,
`vibedash/source_routes.py`).  The page puts it into the ordinary file field, so nothing after
that knows or cares where the table came from: the readiness check, the column review, the
question check, the join of several related tables (step 28) and the analysis are exactly the
upload path.  This was chosen over a server-side "connection" object on purpose:

* one code path to test and trust, instead of two that can drift apart;
* the database is read once, at the moment the person presses "Load"; a later re-run uses the
  same rows (a snapshot), not whatever the table holds by then;
* no credentials are kept anywhere: the password is used for one connection and dropped.

Several tables chosen together are joined by their key columns, as several files are.

### Where the data came from

Each loaded table comes with a **receipt**, signed with the server's secret: source (host,
database and table, or the query; or the sheet link), the time, the row count and the SHA-256 of
the exact bytes (`vibedash/source_receipts.py`).  When the analysis starts, a receipt is kept
only if its hash matches one of the uploaded files byte for byte.  The evidence page then shows
"Where the data came from" with the query.  A file edited after loading has another hash, and a
receipt the page made up has no valid signature: in both cases no source is claimed.  The
password is never in a receipt.

## Safety

| Risk | What stops it |
|---|---|
| A visitor uses the database form to reach the hosting network (SSRF) | Every address the host name resolves to must be public; the connection goes to the checked address (`hostaddr`), so a second DNS answer cannot point elsewhere. An on-prem server inside a company network allows private addresses with `DATA_PRISM_SOURCE_PRIVATE_HOSTS=allow` (set in `docker-compose.onprem.yml`) |
| A query changes data | Text check first (one statement, starts with `SELECT`, `WITH`, `TABLE` or `VALUES`), then the real guard: every transaction is opened `READ ONLY`, so the database itself refuses `INSERT`, `DELETE` inside a `WITH`, `nextval()`, or a function that writes, even for a superuser (tested on a real server) |
| A query runs forever or locks tables | `statement_timeout` 60 s, `lock_timeout` 5 s, `idle_in_transaction_session_timeout` 60 s, connect timeout 10 s |
| Too much data | `LIMIT max_rows + 1` is pushed into the query. More than `DATA_PRISM_SOURCE_MAX_ROWS` (200 000) rows is **refused**, not cut: the first rows of an unordered table are an arbitrary sample, and an analysis of them would look like an analysis of the table. The person is asked to filter or group in a query. Results over 50 MB are refused too |
| Credentials leak | The password is used for one connection, never stored or logged; error texts are built from error classes and the database's own primary message ("division by zero"), never from the connection string |
| Abuse of the endpoints | JSON bodies only (a page on another site cannot send JSON without the browser asking first), at most 30 connections per person in 10 minutes, `DATA_PRISM_DATA_SOURCES=off` turns the feature off |
| A sheet link that is not Google | Only `https://docs.google.com/spreadsheets/...`; redirects are followed by hand and only to `docs.google.com` or `*.googleusercontent.com`; a sign-in page or HTML instead of CSV means "not shared" |

The page still recommends a database user that can only read: the read-only transaction does
not stop every side effect a powerful user can call from a `SELECT` (for example ending other
sessions).

### Row order

A database table has no row order: rows move inside the database's files after updates, and
`SELECT *` returns them in whatever order they are stored.  Found by the comparison below: the
same table loaded into PostgreSQL came back with 7% of rows in other places, and a model's
score moved by a point because cross-validation folds are made from row positions.  Whole
tables are therefore read by their primary key, or, without one, sorted into one fixed order;
loading the same table twice gives the same file byte for byte (tested after an update that
moves rows).  A query keeps its own `ORDER BY`.

## Google Sheets

A sheet shared with **"Anyone with the link"** (or published to the web) is read through its
CSV export: the tab the link opens (`gid`).  Private sheets would need Google sign-in (OAuth):
a Google Cloud project, a consent screen and Google's review of the app; that is left for
later.  Until then a private sheet gets a clear message: share it by link, or download it as CSV.

## Checked

* `tests/test_data_sources.py`: address checks (private, loopback, link-local, cloud metadata
  `169.254.169.254`, IPv4-mapped IPv6, mixed answers), settings and URLs, the query check
  (strings, dollar quotes, comments, two statements), type conversion (numeric, dates, JSON,
  UUID, binary columns left out, repeated names, whole numbers next to missing values), the
  sheet download (redirects, private, foreign host, size, empty), receipts (match, changed file,
  forged), the endpoints (private address refused by default, form posts not read, Russian
  messages, turned off, rate limit).  With `DATA_PRISM_TEST_POSTGRES_URL` set (CI starts a
  PostgreSQL 16 service): listing and loading, writes refused even for a superuser, too many
  rows refused, timeout, database errors, the same file twice, and database -> readiness ->
  join -> analysis -> evidence page that names the source.
* `evaluate_sources.py`: every real-data question (development set and blind exam, plain files)
  answered from the file and from the same table loaded into PostgreSQL with typed columns.
  First full run: 63 questions on 53 tables, **the same verdict in all 63**; the same headline
  in 54.  All 9 different headlines are predictions, and only the number differs ("about 15%
  smaller errors" from the file, 24% from the database; titanic 38% / 30%, heart 39% / 56%,
  iris 87% / 94%).  The rows are the same, only their order is not (a file keeps the exporter's
  order, a table without a key is sorted): the model is scored on one 20% holdout chosen from row
  positions, and which rows land in it moves the number by up to 17 points.  That is not a
  database problem, it is the precision of the prediction headline, now measured; see "Found on
  the way" below.

## Found on the way

The prediction headline ("a model predicts X better than a simple guess: about N% smaller
errors") is scored on one holdout of 20% of the rows.  On tables of 300-1 000 rows that number
moves by 2-17 points when only the order of the same rows changes.  The verdict (better than a
guess or not) did not change in any of the 63 questions, but the number is shown with more
precision than it has.  Step 31 fixed it in model selection: the number is now the mean of 10
holdouts with a range (see MODEL_SELECTION.md, "How precise is the score?").  The same run
afterwards: the same headline in 57 of 63, the rest differ by 1-10 points with overlapping ranges.

## Limits

* PostgreSQL and Google Sheets only.  MySQL, SQL Server, BigQuery, Snowflake and private Google
  Sheets (sign-in) are not there yet; the module is written so that a new source only has to
  return CSV bytes.
* One snapshot per load: no scheduled refresh (that comes with saved models and monitoring).
* The table travels to the page and back (twice its size over the network), which is why the
  limit is 50 MB / 200 000 rows.
* A hosted server reaches only databases open to the internet; the database's firewall has to
  allow the service's outgoing addresses (on Render: the service's outbound IP ranges).
* The rate limit is per server process; several processes each allow 30.
