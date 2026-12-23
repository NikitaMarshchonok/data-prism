# Natural business questions

The upload check and report use the same calculation plan. A change of
wording should keep the measure, grouping, filters and arithmetic intact.
Check the field names displayed in the answer, especially when your table
contains several measures of revenue.

## Examples

| Ask in everyday language | Equivalent direct question |
|---|---|
| For each branch, how much sales revenue did we generate in March 2026? | Total Revenue by Branch in March 2026 |
| Which branch earned the most revenue on average in March 2026? | Top 1 Branch by average Revenue in March 2026 |
| How many separate customers were there at Cedar in March 2026? | Count distinct CustomerID for Cedar in March 2026 |
| What percentage of sales revenue did Web bring in? | Share of total Revenue from Web |
| What fraction of calls were dropped, weighted by call volume? | Rate of Dropped / Calls |
| How many records had at least 80 calls and latency below 50 ms? | Count rows where Calls >= 80 and LatencyMs < 50 |

In the [test data](../tests/test_natural_questions.py), Cedar leads March
revenue with 110 across three records. Lake leads average revenue with 50
per record across two records. Replacing “in total” with “on average”
changes which branch wins. In the call table, 50 dropped calls out of 400
give 12.5%. The six records carry different call volumes, so averaging the
individual rates would give a different answer.

## How the service decides

1. The [question parser](../src/natural_questions.py) recognizes a limited
   set of English and Russian expressions. It keeps the original question
   for task routing and clarification.
2. [Column matching](../src/column_semantics.py) first checks the exact
   spelling and normalized header. It then checks whole phrases from a
   small vocabulary. If both Revenue and SalesRevenue exist, “sales revenue”
   chooses SalesRevenue and “top line” needs clarification. NetRevenue
   remains a separate concept.
3. The existing calculation checks enforce reviewed roles, units and filters.
   A distinct customer count requires a single matching key. A weighted
   proportion requires the underlying numerator and denominator. A time
   suffix must agree with the physical unit in the header. The service
   performs no automatic time conversion.

The vocabulary is finite. A business definition such as “profitable
customer” needs an explicit formula and period. Name columns directly when
the service asks for clarification. Check what a row represents before
interpreting a sum, especially for snapshots or repeated transactions.

## Regression evidence

Each of 12 direct questions has two alternative wordings on synthetic
tables. The tests check independently specified numbers and compare
resolved plans. The web test uploads two batches with distinct record IDs
and recalculates each reference on that larger population. Other cases
exercise competing names, missing IDs, unsuitable units and unknown filters.

| Known question set | Stage 9 | Stage 10 |
|---|---:|---:|
| Open cross-domain set | 40/40 | 40/40 |
| Business exam v1 | 60/60 | 60/60 |
| Business exam v2, direct | 40/40 | 40/40 |
| Business exam v2, natural | 2/40 | 10/40 |
| Business exam v2, controls | 20/20 | 20/20 |

The [second exam](BUSINESS_EXAM_V2.md) includes 80 numerical questions and
20 controls. The local replay answered 50 numerical questions correctly,
asked for clarification on 30 and handled all controls as expected. The
questions informed development. A fresh exam is needed to measure how
well these rules transfer to unfamiliar wording.

Run from the repository root. Use a fresh output path for every replay.

```bash
python -m unittest discover -s tests -p 'test_natural_questions.py' -v
mkdir -p outputs
python evaluate_business_exam_v2.py --json outputs/natural-questions.json
```

The default replay checks for errors, wrong results and unverified answers.
With `--strict` the 30 unanswered cases also cause the command to fail.
