# Several related files

A data scientist rarely gets one table: customers in one file, their orders in another, regions in a
third. Data Prism takes up to five related files at once, links them, and builds one analysis table
whose rows are what the question is about. Everything after that (data check, column review,
engines, two-level report) works as for one file.

Code: [`src/table_relations.py`](../src/table_relations.py) (links, grain, assembly),
[`vibedash/multi_table.py`](../vibedash/multi_table.py) (upload, plain-words report),
[`vibedash/multi_table_cases.py`](../vibedash/multi_table_cases.py) and
[`evaluate_multi_table.py`](../evaluate_multi_table.py) (evaluation),
[`tests/test_multi_table.py`](../tests/test_multi_table.py).

## 1. Links

A link is `child.column -> parent.key`, where the parent's key is unique.

| How it is found | Rule | Why |
| --- | --- | --- |
| By name | `orders.customer_id` -> `customers.customer_id`, `orders.customer_id` -> `customers.id`, at least 50% of the child's keys found in the parent | The usual way files are exported |
| By name, several columns | `games.season + team` -> `payroll.season + team` (2-3 columns with equal names, unique together in the parent) | Season + team, date + store |
| By values | Text codes only (`K-0012`), key-like names on both sides, at least 98% found and 20 different values | Integer ids 1..N of two different tables overlap by construction; linking them by values would join unrelated rows |
| Never | `id` with `id`, row-number columns (`rownames`, `index`, `Unnamed: 0`) | They are unique in every table and link nothing |

Keys are compared as text (`12.0` and `12` are the same key). Personal data (e-mails, phones) is
replaced in each file before the join; the replacement codes are keyed, so masked e-mails still join.

## 2. What one row is (the grain)

1. The person chose a file ("One row of the analysis is one row of ...").
2. The question names the unit: "which customers", "per customer", "each patient", "каждого клиента".
3. The question names a column found in one file only: the first one named decides
   ("Does **amount** differ by region?" -> orders).
4. Otherwise the largest file that points to the others (the fact table), with a note to change it.

The page asks again when the question changes and redoes the review only if the row changes.

## 3. Building the table

* **Lookups (many rows -> one):** columns of the tables the base points to, and the tables those
  point to (two levels). A lookup never adds or removes rows; the share of rows that found a match is
  reported, and below 90% it is a caution.
* **Summaries (one -> many):** rows of the tables that point to the base, per base row: the count
  (named like the file, "orders", 0 when there are none), `total X` and `average X` for each measure,
  and `days since last ...` from the first date column.
* **Report:** every link with its match rate, every added column with its meaning, rows that point
  nowhere and files left out. Without a decision date, dated summaries use the entire history
  and include a leakage warning.

### What was known when the prediction was made?

For a question such as “Which customers will churn?”, upload one row per customer with the later
outcome (`churned`) and a separate file of orders. Choose **customers** as the base and set
**Decision date for predictions** to the first day to exclude, for example `2025-02-01`.

| Order date | Recorded at | Amount | Included in this customer's total |
| --- | --- | ---: | --- |
| Jan 20 | Jan 21 | 40 | Yes |
| Jan 31 | Feb 2 | 90 | No, recorded late |
| Feb 1 | Feb 1 | 30 | No, on the boundary |

The model sees one order worth 40, with 12 days since that order if the dates are at midnight.
The service filters each related file **before** finding keys, joining or summarizing. Every
detected timestamp in a row must precede midnight UTC on the decision date. Offsets are converted
to UTC and timestamps without offsets are treated as UTC. Recency uses the first eligible date
column and counts whole elapsed days to that boundary.

Use full ISO dates or timestamps, such as `2025-01-20` or `2025-01-20T16:30:00+02:00`.
The review lists detected date columns, retained and excluded row counts, and undated files.
Missing or invalid values in a detected date column block the review. A month or quarter start
inferred by the reader cannot establish when the figures became available. Dates on or after
the boundary in the base table block the run to avoid silently removing outcomes.

Check that the base predictors and undated values were already known, including any fields
updated in place. Include a recording timestamp such as `recorded_at` when reporting can lag an
event. Confirm the review and the column roles before starting. An undated export alone cannot
establish availability. Use a separate upload for each decision date.

The web review sends `table_grain` and `prediction_cutoff` to `/vibedash/readiness`. For a
multi-file row prediction, submit `input.assembly.review` as `table_review` with
`snapshot_confirmed=yes` and the confirmed column contract to `/vibedash/jobs` or
`/vibedash/preview`. The server checks the base, date, coverage and combined CSV again.
The job manifest records the UTC boundary, excluded row count and review digest in
`prediction_snapshot`. Descriptive questions still work without a decision date.

## 4. Evaluation

`python evaluate_multi_table.py --real` runs every case through the same requests a browser makes.

| Case | Files | Question | Expected |
| --- | --- | --- | --- |
| shop_churn | customers, orders, regions | Which customers will churn? | one row per customer, model better than a guess |
| shop_amount_region | same | Does amount differ by region? | one row per order, region looked up two levels, difference found |
| school_scores | students, grades | Does score differ by school_type? | one row per grade, difference found |
| clinic_visits | patients, visits | ...do smokers come more often? | one row per patient, visits by smoker |
| company_salary | employees, departments (24) | Does salary differ by location? | difference found |
| league_payroll | results, payroll (season + team) | Are points related to payroll_musd? | link of two columns, association |
| unrelated_files | weather, staff | Does salary depend on temperature? | refused with the reason |
| shop_churn_no_signal | random churn, later orders only from customers who stayed | Which customers will churn? | later orders excluded, no improvement over the baseline |
| Lahman (real) | People, Salaries, Teams | Does salary differ by bats? / ...each team | salaries -> people by playerID, salaries -> teams by yearID + teamID; one row per salary / per team |

Result on 2026-12-13: 10 of 10. First run: 8 correct, 1 honest miss, 1 wrong. What the first run
found:

* **company_salary, 6 departments.** The case first had 6 departments; the engine treated the
  department as the repeating unit and withheld the test (3 departments per city cannot separate the
  city from its departments). That was the right call: the case was changed to 24 departments, not
  the engine.
* **clinic_visits.** "Do smokers come more often?" was not recognised as a comparison. The router now
  reads "more often", "have more", "чаще", "реже" as comparisons, and the count column is named like
  its file ("visits") so a question can name it.

## 5. Limits

* Up to 5 files; links of 1-3 columns; lookups two levels deep, summaries one level (order items ->
  orders -> customers summarizes orders, not items).
* Derived column names are English ("total amount", "days since last order").
* Multi-file row predictions use one shared decision date. Per-row decision times and single-file
  histories are outside this check. Date detection cannot reconstruct an earlier version of a
  mutable field or detect an outcome hidden in an undated feature.
* Large joins are slow: Lahman salaries (26,428 rows, 79 columns after the join) take about 100 s.
* One Excel workbook with several sheets is still read as one sheet; upload the sheets as files.

## Interview topic

The grain of an analysis table and fan-out: joining one-to-many before aggregating duplicates the
"one" side (each customer's churn counted once per order) and inflates every count, sum and test;
the safe order is aggregate the many side to the grain first, then join many-to-one lookups, and
check that row counts did not change. The second topic is leakage through aggregates: features
built from events after the moment of prediction.
