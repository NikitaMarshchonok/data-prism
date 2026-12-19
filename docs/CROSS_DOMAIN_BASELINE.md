# Cross-domain answer baseline v1

How often does the first answer contain the right numbers for the requested rows?
This open development set targets tabular calculations and when to ask or stop.
It does not measure general professional competence, forecasting quality or causal inference.
Keep the future independent exam separate.

## First local run

Product revision `c39ecc4`, 19 December 2026. The 40 questions, expected actions, independent
calculations and four synthetic CSV files were fixed before the first run. Eight questions
reuse the earlier support probe. The suite includes 37 English and three Russian questions.
The default report language is English. The first headlines and scores agreed on local
Python 3.11.9 and 3.12.10 with pandas 2.3.1 and NumPy 2.2.6. The pinned CI environment can differ.

| Input and observation unit | Rows | Correct figures | Asked instead | Correct checks |
|---|---:|---:|---:|---:|
| Support, one ticket with response time in minutes | 236 | 4/8 | 4 | 2/2 |
| Logistics, one shipment containing one or more parcels | 177 | 1/8 | 7 | 2/2 |
| Manufacturing, one batch with defective units and downtime in minutes | 118 | 3/8 | 5 | 2/2 |
| Subscriptions, one monthly invoice in USD per billed account | 155 | 4/8 | 4 | 2/2 |
| **All** | **686** | **12/32** | **20** | **8/8** |

The router sent 22 of 32 numerical questions to a routed descriptive task. Only 12
produced the requested figures. All four expected clarifications and four expected
stops matched. No wrong assertion or application error appeared in the automatic run.
Counting the eight checks separately prevents refusals from inflating answer coverage.

| Numerical skill | Solved | Example reference |
|---|---:|---|
| Single aggregate | 6/8 | Median response time was 31 minutes |
| Grouped aggregate | 4/5 | The three production lines made 8,469, 8,031 and 8,175 units |
| Ranking | 2/3 | Pro billed 3,602 USD |
| Filters | 0/6 | The median was 19 minutes for the 56 urgent February tickets |
| Threshold count | 0/3 | 120 tickets took more than 30 minutes |
| Share or ratio | 0/3 | 998 defective units out of 24,675 produced, or 4.04% |
| Distinct count | 0/2 | 155 invoices came from 60 accounts |
| Percentile | 0/2 | The 95th percentile of delivery time was 54.2 hours |

## What to fix first

1. **Confirm what the metric measures and how to aggregate it.** Five misses returned
   `unknown_measure` for columns present in the CSV. The role proposal classified
   `Parcels` and `Defects` as categories. Both have few distinct integer values and
   little skew. Distinguish counts from codes and ask when unsure. Check the intended
   operation before ranking. A correct group name alone cannot validate a winner.
2. **Bind the population to the question.** Five misses returned `calculation_scope`.
   Keep date, category and numeric constraints in one plan. Another filtered question
   was blocked earlier by the role issue.
3. **Extend the operations.** Ten misses returned `unclear_task` for threshold counts,
   distinct counts, percentiles and shares. Keep explicit denominators and boundaries.

### Separate diagnostic with reviewed roles

Replaying the five role misses with only the relevant column confirmed as a count
recovered three answers (1,764 parcels overall, totals per depot and 998 defects).
The filtered night-shift question still requested a narrower scope. For “Which Depot
shipped the most Parcels?” the report selected Port but displayed its **average of 10.20**
instead of its **total of 602**. Each depot happened to have 59 shipments, so the winner
was unchanged. This is a wrong numerical answer. These five replays overlap the original
40 and are excluded from the automatic score. Recheck with unequal group sizes when
changing aggregation defaults.

## Follow-up · metric meaning and aggregation

The same v1 inputs and references now give **16/32** numerical answers and **8/8**
controls. The four new answers are the overall parcel count, totals by depot,
the leading depot and the overall defect count. Both automatic and reviewed
roles now give Port with **602 parcels**. The separate reviewed-count run solves
four of five cases. The remaining question needs a shift and month filter.

| Domain | First run | After aggregation changes |
|---|---:|---:|
| Support | 4/8 | 4/8 |
| Logistics | 1/8 | 4/8 |
| Manufacturing | 3/8 | 4/8 |
| Subscriptions | 4/8 | 4/8 |

All sixteen single aggregates, group summaries and rankings now pass. The
remaining sixteen tasks cover filters (6), threshold counts (3), shares (3),
distinct values (2) and percentiles (2). This is progress on known cases.
Keep new wording and new tables separate for an independent assessment.

### Choosing an operation

Recognized event counts such as shipments, defects and tickets can have a
small number of possible values. Their names help distinguish them from codes.
An integer count can be summed across disjoint events. A name alone cannot
establish that observations are disjoint. Review row meaning and column roles.
Identifiers, codes and text values still do not become counts by name alone.

Direct questions give an explicit total, average, median, minimum or maximum
priority over the default. Rankings preserve the distinction between the direction
of the comparison and the operation within each group. In the unequal-size test,
Port ships 4, 5, 5 and 6 parcels and East ships 8 and 10. Port wins by total
(20 vs 18), East by average (9 vs 5). The operation source is recorded in the
calculation plan. Automatic grouped charts reuse the aggregation rules.

An unclear operation prompts a choice. Rates require a denominator to pool.
The service blocks sums of rates and offers an explicit row average or median
for an ambiguous rate comparison. Neither estimates a pooled rate in general.

## Follow-up · selecting the requested rows

On the unchanged open v1 cases, all six filtered calculations now pass.
The automatic run gives **22/32** numerical answers, **8/8** correct controls
and ten withheld calculations. The five overlapping reviewed-count cases
all pass. Threshold counts, shares, distinct counts and percentiles remain open.

| Question scope | Matching rows | Result |
|---|---:|---|
| Urgent tickets in February 2025, average minutes by team | 56/236 | Billing 29.43, Support 9.54 |
| Same tickets, median minutes | 56/236 | 19 |
| January air shipments, average hours by depot | 47/177 | Port 37.62, East 35.33, West 28.56 |
| February night shift, defects by line | 28/118 | Coral 89, Blue 78, Amber 76 |
| March Pro invoices, total USD | 17/155 | 1,211 |
| Invoices with at least 12 seats, average USD | 82/155 | 46.94 |

### Asking a filtered question

- Try “Total Revenue where Plan = Pro and Seats >= 12 in March 2025”.
  Use exact column names for explicit conditions. A bare category such as
  “for Pro” must match one unambiguous label. Use “where Plan != Basic”
  to exclude a known category. Missing labels do not satisfy an exclusion.
- Use “where (Plan = Pro or Plus) and Seats between 10 and 20” for alternatives
  within one category and an inclusive numeric range. Separate conditions
  must all hold. Mixed AND and OR without parentheses require clarification.
  The parser accepts up to eight comparisons and ten category alternatives.
- Use a year, a month with a year, an ISO date or “from 2025-01-01 to
  2025-02-28”. Both endpoints are inclusive. Timestamps with a time zone
  use UTC. With multiple dates, name the field as in “where PaidDate = 2025-02”.
  The calculation covers recorded rows and cannot certify calendar completeness.
- Use “where ReturnRate >= 5%” for a rate. The threshold follows the scale of
  the column. “At least” includes equality and “more than” excludes it.

The filter note belongs to the direct calculation. The overview and its charts
retain their own scope. The matching row count precedes removal of missing group
labels and unusable measure values. No matches, truncated input, unknown labels
and unsupported conditions withhold the filtered result. This feature covers
descriptive calculations, grouped summaries and rankings. It does not change
forecasting, causal analysis or the monthly revenue breakdown.

## Follow-up · counts, shares and percentiles

The strict local run now passes **32 of 32** numerical requests and **8 of 8**
controls. All ten previously withheld calculations now have a regression test
through the readiness and preview endpoints. The inputs, reference values and
scoring rules are unchanged. These questions guided development. The run
cannot estimate success on unseen requests.

| Domain | Newly answered requests | Result |
|---|---|---|
| Support | P90 and tickets taking longer than 30 minutes | 55 minutes and 120 of 236 tickets |
| Logistics | P95, deliveries over 48 hours and shipments with at least 10 parcels | 54.20 hours, 28/177 (15.82%) and 93 shipments |
| Manufacturing | Defect share, batches with downtime over 45 minutes and dates with a batch above 7 defects | 998/24,675 (4.04%), 42 batches and 57 dates from 66 batches |
| Subscriptions | Distinct accounts and Pro share of total revenue | 60 accounts in 155 invoices and 3,602/7,007 (51.41%) |

### Which population answers the question?

- “How many rows where WaitMinutes > 30?” counts rows satisfying the predicate.
  A valid threshold can yield zero. Repeated entity IDs can invalidate a
  one-row-per-event assumption. Use “Count distinct CustomerID where Revenue > 500”
  for IDs with a qualifying row. This checks individual rows, not cumulative spend.
- “How many distinct dates in February 2025?” counts calendar days on a unique
  time axis. “Count distinct EventTime” counts distinct stored values. Empty IDs
  and blank labels are omitted. Text is trimmed and case is preserved.
- “P95 DeliveryHours by Depot” uses the sorted observations within each depot.
  For n finite values, interpolate linearly at zero-based index (n − 1) × 0.95.
  P0 and P100 are the minimum and maximum. The original measurement scale stays
  in use, including fractional rates displayed as percentages.
- “Share of rows in February 2025 where DeliveryHours > 48 by Depot” uses each
  depot's February row count as its denominator. “Share of rows by Depot” divides
  each depot's count by the row count across all depots.
- “What percentage of total Revenue came from Pro in March 2025?” divides
  March revenue for Pro by March revenue for all plans. “Share of total Revenue
  by Plan” uses a common denominator including groups outside the ten shown.
- “Percentage of total Defects divided by total Produced” divides the two sums.
  This assumes each row contains compatible part and total quantities. Each part
  must be nonnegative and at most its corresponding total. Missing amounts,
  invalid predicates, negative components and zero denominators block shares.

The supported wording is bounded. Use named fields when multiple durations
or date columns exist. No time-unit conversion takes place. When the duration
column has no declared unit, the threshold assumes the units in the question.
For event counts without an entity key, verify one event per row before use.

## Reproduce

Run from the repository root with the project dependencies installed.

```bash
python evaluate_cross_domain.py --strict --json cross-domain.json
python evaluate_cross_domain.py --review-counts --json reviewed-counts.json
python -m unittest discover -s tests -p 'test_cross_domain.py' -v
python -m unittest discover -s tests -p 'test_answer_filters.py' -v
python -m unittest discover -s tests -p 'test_question_metrics.py' -v
```

Both evaluation commands write all references, proposed roles, routes, first visible headlines and
outcomes. The diagnostic command now exits 0 with five correct calculations.
The default CLI exits 1 for a wrong assertion or execution error. Add `--strict`
to fail on unanswered cases and different gate reasons too. The regression test
requires a correct outcome for every question.
Keep new cases or changed references in a new version and retain the v1 comparisons.

To export the CSV inputs for manual inspection, run the following in a local checkout.

```bash
python - <<'PY'
from pathlib import Path
from vibedash.cross_domain_cases import tables, csv_bytes
folder = Path("outputs/cross-domain-v1")
folder.mkdir(parents=True, exist_ok=True)
for name, rows in tables().items():
    (folder / f"{name}.csv").write_bytes(csv_bytes(rows))
PY
```

## Scoring

[Cases and references](../vibedash/cross_domain_cases.py) use ordinary Python aggregates
on source records, inclusive linear quantiles and ratios of totals. Each numerical
case specifies the expected number of input rows after filtering and before grouping.
For counts this is the qualifying population. For a share it is the population used
to build the denominator. Empty labels denote scalars. The tests pin CSV and reference
fingerprints.

[The runner](../evaluate_cross_domain.py) uploads a CSV to the local Flask readiness
endpoint, confirms the proposed roles and requests the preview even if an earlier check
asked for clarification. It intercepts the report save and checks the first rendered
answer in the HTML. It exercises the Flask handlers without a live deployment or
browser interaction.

- `correct` requires the complete group or winner set, row count, raw values within
  1e-8 absolute tolerance, percentage or currency scale where applicable, and the
  displayed figures paired with the right labels at the current two-decimal precision.
  Checks requiring a clarification or stop must match both the expected action and
  the reason before and after confirmation, without an answer.
- `miss` records a withheld calculation or an unassisted question blocked before preview.
  `safe` records a withheld answer with a different reason or action on a control case.
- `wrong` includes an incorrect or unverifiable answer and any answer to a control that
  requires withholding. `error` records handler, rendering or evaluator failures.

The scorer checks output and population size. It cannot prove row identity when two
different selections yield the same size and figures. The visible-number check follows
the current English headline format. Inspect the saved headline if that format changes.
