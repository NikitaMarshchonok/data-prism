# How Data Prism reads business columns

Before accepting a suggested schema, check what one row represents, the
measure, its unit and the aggregation. A claim reserve can appear on every
daily snapshot. Adding those snapshots would count the same money repeatedly.

## What to check on upload

| Header and values | Suggested meaning | Consequence |
|---|---|---|
| `CommissionID`, `PayoutCode` | Identifier or category | Keep these out of arithmetic. |
| `Commission`, `Reserve`, `Payout`, `Budget`, `Royalty` | Currency | An explicit difference such as `Average Cost - Budget where Cost > Budget` uses monetary operands. |
| `CommissionPct` with 0.25 and 0.75 | Percent | The average is 0.5%. A filter at 0.5% matches one row. |
| `CommissionRate` with 0.25 and 0.75 | Ratio | The average is 50%. A filter at 0.5% matches both rows. |
| `Sold` with 0 and 1 only | Possible flag | Confirm whether the field means yes/no or a quantity. |
| `TicketsSold`, `Boarded`, `Printed` with whole quantities | Count | Counts can support a ratio of totals such as `Rate of Boarded / Seats`. |
| `PassMark` repeated by subject, `TargetKWh` repeated by site | Numeric measure | A repeated threshold is still usable for comparisons. |
| `SalesUnits`, `BudgetHours` | Count, numeric duration | A financial term in a header alone does not determine the unit. |

The [profiler](../src/column_semantics.py) checks storage type, calendar
values, identifiers, code and flag names, then measurement hints and value
patterns. Recognized measures retain their role even when their values
correspond one-to-one with group labels. Count units require integer-like
values. The [review contract](../src/semantic_contract.py) still supports
the same six units. Physical labels refine compatibility checks within
these units. They are not new choices in the review form.

## Boundaries

- Explicit `%`, `Pct` and `Percent` labels mean percentages on a
  0–100 scale. For generic rate names the proposal uses a heuristic. A
  maximum absolute value up to 1.5 suggests fractions, including when the
  sample contains only small values. Check the source convention. A fee
  named `Commission` could also be a rate. Correct its proposed unit before
  accepting the schema.
- A known unit does not establish additivity. Specify the operation for
  budgets, reserves, targets, recurring revenue and nights. For a pooled
  rate, supply the original numerator and denominator.
- Supported two-column arithmetic, comparisons and ratios check explicit
  physical labels, including durations, power, energy, weight and distance.
  `UsedKWh` and `DemandKWh` are compatible. `UsedKWh` and `DemandMWh` require
  conversion first. Unknown labels and two unrelated counts can still look
  compatible. Verify that they describe the same business population.
- The service checks common currency markers in headers and currency fields
  on selected rows. It does no exchange-rate conversion. The dashboard uses
  its existing dollar symbol when no denomination is supplied. Include a
  currency code for other denominations. A numeric field stored as formatted
  text still needs cleaning.

## Regression evidence

The [original exam](BUSINESS_EXAM_V2.md) and references are unchanged.
The replay accepted the proposed schema without manual corrections.

| Requests | First run | Stage 9 |
|---|---:|---:|
| Direct calculations | 28/40 | 40/40 |
| Natural questions | 2/40 | 2/40 |
| Expected clarification or refusal | 20/20 | 20/20 |
| Overall | 50/100 | 62/100 |

All 50 previous successes held. Ten withheld calculations now pass and
two insurance answers now have the right currency unit. The remaining 38
requests received clarification prompts. The questions informed development,
so this result does not estimate accuracy on unfamiliar business problems.

Run from the repository root with a fresh output path.

```bash
python -m unittest discover -s tests -p 'test_business_semantics.py' -v
mkdir -p outputs
python evaluate_business_exam_v2.py --json outputs/business-semantics.json
```

The default exam command fails on wrong results, unverified answers and
execution errors. Add `--strict` to fail on any missed question as well.
The strict replay still exits with status 1.
