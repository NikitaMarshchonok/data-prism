# Stage 21 · Business measures, units and populations

The question parser resolves a measure against the uploaded headers before
calculating a result. A literal header has priority, followed by spelling
variants such as `Net_Revenue` and `NetRevenue`. A whole business phrase
can then identify a field. Competing matches require clarification. The
selected field still has to satisfy the column role and calculation checks.

## Examples

The [test records](../tests/test_business_metric_concepts.py) have two
branches. Lake has four jobs with costs of 30, 60, 30 and 60. The word
counts are 10, 50, 10 and 50. The distances in kilometres are 1.5, 3,
1.5 and 3.

| Question | Interpretation | Result |
|---|---|---|
| Total cost / total words for Lake | 180 divided by 120 words | 1.50 per word |
| Cost per kilometer for Lake | 180 divided by 9 km | 20 per km |
| Sum Cost / sum DistanceMeters for Lake | 180 divided by 9,000 m | 0.02 per metre |
| Count rows where words > 20 | Check WordCount on every row in both branches | 4 |

Averaging Lake's four individual costs per word would give 2.10. The
pooled calculation gives each word the same weight. The report identifies
both source fields and verifies the totals against the selected records.

## What the resolver preserves

- **Financial meaning.** Gross and net revenue, gross and net profit,
  billings, and cost of goods sold are distinct. A question about billings
  needs a corresponding measure. A generic Amount field alone is insufficient.
- **Currency and scale.** A request for gross sales revenue USD can bind
  to GrossRevenueUSD. It cannot silently use GrossRevenueEUR. Distances in
  kilometres and metres remain separate. No exchange or scale conversion runs.
- **Named components.** “How much did each branch earn from workshops and
  guides together?” needs both WorkshopRevenue and GuideRevenue. The
  calculation rejects duplicate operands and missing components.
- **Population.** An explicit overall percentage of two counts divides
  their sums within each group. A request that assigns equal weight to
  each batch requires the batch count as the denominator. Incomplete data,
  negative inputs, an impossible share or a zero group denominator block
  the calculation.
- **Statistical operation.** Lower and upper quartiles use P25 and P75.
  “Number of active units per observation” requires a count measure on
  the selected rows. It does not imply one row per customer or invoice.

Abbreviations such as MRR, ARR, GMV, ARPU and COGS identify existing
measures. A matching name cannot establish a company's accounting rules
or reconstruct a missing measure. Confirm the field definitions and
record granularity before interpreting a result.

## Regression check

The [stage 20 baseline](NATURAL_OPERATIONS.md) and this replay use the
same fixed questions and scoring keys. These examples informed development.
Use a new holdout to estimate performance on unseen requests.

| First-turn checks | Stage 20 | Stage 21 |
|---|---:|---:|
| v4 explicit calculations | 61/80 | 64/80 |
| v4 natural questions | 17/80 | 21/80 |
| v4 numerical answers | 78/160 | 85/160 |
| v4 controls | 40/40 | 40/40 |
| v4 overall | 118/200 | 125/200 |
| v3 overall | 97/150 | 98/150 |

All previously correct headlines were retained. The v4 run withheld 75
calculations, including 59 natural questions. The controls measure whether
the service refrains from unsupported answers. Exclude them when reporting
numerical coverage.

```bash
workdir="$(mktemp -d)"
python -m unittest discover -s tests -p 'test_business_metric_concepts.py'
python evaluate_business_exam_v4.py --json "$workdir/v4.json"
python evaluate_business_exam_v3.py --json "$workdir/v3.json"
```

Inspect the summaries even when the commands succeed. The default exit
status permits unanswered questions.
