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

To specify which values must exceed a threshold, use **each**, **in total**
or **on average**. In the [order example](../tests/test_event_aggregates.py),
the same five customers give three different answers.

| Question | Customers |
|---|---:|
| How many customers placed an order worth over $500? | 2 |
| How many customers spent more than $500 in total? | 3 |
| How many customers placed at least three orders with an average value over $500? | 1 |

For a subset, name it explicitly. For example, “What percentage of customers
placed at least three paid orders averaging over $500 by Channel?” uses
paid orders for both tests. See [how these conditions work](BUSINESS_CALCULATIONS.md#per-event-and-per-entity-thresholds).

In the [test data](../tests/test_natural_questions.py), Cedar leads March
revenue with 110 across three records. Lake leads average revenue with 50
per record across two records. Replacing “in total” with “on average”
changes which branch wins. In the call table, 50 dropped calls out of 400
give 12.5%. The six records carry different call volumes, so averaging the
individual rates would give a different answer.

## Who belongs in the denominator?

The [example event log](../tests/test_audience_questions.py) contains
six customers. Four made a purchase and two purchased at least twice.
The first two questions below count the same two people.

| Question | Result |
|---|---|
| What percentage of all customers made a repeat purchase? | 2 of 6 (33.33%) |
| What share of buyers made a repeat purchase? | 2 of 4 (50%) |
| What percentage of customers who registered in January 2026 made a purchase in February 2026? | 2 of 4 (50%) |
| What percentage of active buyers spent over $1,000 in the last three months? | 2 of 3 (66.67%) |
| How many customers purchased and then made a return? | 2 |
| How many customers bought a product and then returned it? | 1 |

For other kinds of events, use the actual labels from your table.
For example, “Among users with a Trial event in January 2026, what
percentage had an Upgrade event in February 2026?” uses every January
trial user, including those absent from February. Add `by Region` to
group by the region in the trial records.

These questions require an event log. People missing from the whole file
cannot enter the denominator. See [audience rules](BUSINESS_CALCULATIONS.md#audiences-and-follow-up-events)
for date windows, active status and the treatment of returns.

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

## How the report selects evidence

The router keeps a recognized calculation together with its conditions.
In `Total Hours where Team = Control`, the word “Control” selects rows.
In `Count distinct technicians`, the service can use `TechnicianID` if
the reviewed schema identifies it as the only matching key and there is
no competing field. This rule covers simple English plurals ending in
“s”. Use the exact column name for other forms or ambiguous keys.

For event questions, the report identifies the object, tests each event
and applies a frequency threshold to each object. With one trip per row,
these two questions can be asked directly.

| Question | Equivalent calculation with one row per trip |
|---|---|
| How many different drivers ran an Express trip in April 2026? | Count distinct drivers where Route = Express in April 2026 |
| How many drivers had at least two trips delayed by more than 15 minutes? | Count DriverID with at least 2 rows where DelayMinutes > 15 |

A delay of exactly 15 minutes contributes zero to the second count.
For a share, drivers observed in the period with zero matches still
contribute to the denominator. If several rows describe a single trip,
prepare one record per trip first. See [event counts](BUSINESS_CALCULATIONS.md#event-counts)
for the checks on event IDs. A phrase such as “an unusually bad shift”
still needs a measurable definition.

The report checks direct evidence against the resolved calculation and
its result. For other tasks, if a measure was identified, the answer must
cover at least one requested measure. A scope note identifies missing
measures. Other findings remain available separately under **Other
findings and checks** and in the expert appendix. An empty answer has
no calculation verification notice.

## Guided clarification

For a single upload in **Descriptive evidence**, enter a question and
leave the question field. If several interpretations fit a supported
calculation, choose one of the answers below the question. Each choice
updates the request and runs the checks again. The last choice produces
a calculation preview as soon as the inputs support an answer.

For example, suppose `Pro` occurs in both Plan and Channel, and both
NetMetric and GrossMetric are available. Ask `Metric by Region for Pro`.

| What needs clarification | Your choice | Updated question |
|---|---|---|
| Which field contains Pro? | Plan | Metric by Region for Plan = Pro |
| Which measure? | NetMetric | NetMetric by Region for Plan = Pro |
| How should the groups be compared? | average | average NetMetric by Region for Plan = Pro |

The original question and answers remain visible in the page. Use **Undo
last answer** to try another interpretation. Editing the question starts
a new chain. A new file or a change to the column roles or units clears
the choices and rechecks the original wording. The preview uses the current
column selections. Review and confirm the final question, row meaning and
column meanings to create the full dashboard.

Choices cover measures, grouping fields, aggregations, exact category
labels found in multiple columns, individual periods with several date
axes, and repeated budgets. For a repeated budget, the service can charge
the amount once per ID or once per row. A single budget per ID requires
one consistent amount and one segment per ID in scope. A project split
across regions needs an allocation rule before it can use a single budget.

The page sends the file and current question to `POST /vibedash/question-check`
on each turn. An empty `clarification` field requests options. A reply is
a JSON object such as `{"code":"filter_ambiguous","answer":"Plan"}`. The
server rebuilds choices from the current upload, checks that only the
requested part of the calculation changed, and returns the revised wording
and the next question or a preview. A reply outside the current choices
returns HTTP 422. This flow starts no job and stores no conversation on
the server. The normal analysis and retention rules apply when the user
submits the resolved question for a dashboard.

Unsupported wording, missing data, unsafe operations and conflicting
units can still require manual changes. Questions involving several files
and forecast reviews retain their existing workflows. Run the dialogue
tests with `python -m unittest discover -s tests -p 'test_clarification.py' -v`.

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
