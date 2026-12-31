# Stage 22 · Conditions per entity and conversion by cohort

Data Prism can count or rank groups of IDs that meet a condition on their
records. The answer reports the field names, threshold and number of
qualifying IDs. In a grouped calculation an ID can qualify independently
in more than one group. For cohort conversion, each ID belongs to its
entry group.

## Which records count?

The [test records](../tests/test_entity_thresholds.py) contain four trucks.
Their recorded amounts are A (100, 310, 1000), B (300, 300), C (200, 400)
and D (310, 10). The 1000 and 10 records have status Void. All other
records have status Paid. The service only applies a status filter when
the question asks for one.

| Question | Calculation | Answer |
|---|---|---|
| Count TruckID with average Amount > 300 | Compare each unrounded mean with 300 | A qualifies |
| Count TruckID where sum Amount >= 600 | Include totals exactly at 600 | A, B and C qualify |
| Count TruckID with at least two records and average Amount > $200 where Status = Paid by Depot | Filter to Paid, group by depot and truck, then apply both conditions | East 2 of 2, West 1 of 2 |

For the last example, D has one paid record. Its value of 310 exceeds
200, but it fails the two-record minimum. B and C both average exactly
300 across all their records. Strict and inclusive comparisons therefore
give different answers. The independent calculation check verifies
intermediate values and the final counts before display.

## Overall occupancy

“How many branches had overall occupancy above 75%?” needs a unique
pair of occupied and total counts for rooms, seats or beds. The test
branches report the following two observations each.

| Branch | Occupied / capacity | Pooled occupancy | Above 75% |
|---|---|---:|---|
| A | 0/1 and 90/99 | 90% | Yes |
| B | 1/1 and 65/99 | 66% | No |
| C | 1/2 and 2/2 | 75% | No |

A simple average of row percentages would reverse A and B. Data Prism
compares 100 times the occupied total with the threshold times the
capacity total for each ID. Fractional counts, occupied counts exceeding
capacity and zero total capacity prevent an answer. Each observation
must cover a comparable interval for this weighting to be meaningful.

When multiple capacity pairs exist, identify the fields explicitly.
For example, ask “Count BranchID where sum OccupiedRooms divided by sum
Rooms > 75%”. A stored occupancy percentage alone cannot supply the
two totals.

## Repeated events and conversion

The [event fixture](../tests/test_entity_thresholds.py) has five customers.
Three made at least two purchases. Four customers made any purchase.

- “Percentage of all CustomerID with at least two Purchase events” returns
  3/5 (60%). People without purchases remain in the denominator.
- “Percentage of buyers with at least two Purchase events” returns 3/4
  (75%). A buyer has at least one purchase in the requested scope.
- “Among customers who registered in July, what percentage made at least
  two purchases in August by Region?” returns East 1/2 and West 0/2.
  Customer A registered in East and purchased in West. D registered in
  August and is outside both July groups.
- “Count distinct CustomerID with a Purchase followed by a Return for the
  same ProductID” returns one. The return must be strictly later and use
  the same product key.

A date without a year requires an unambiguous year in the data. Entry
and outcome months must be ordered. Conflicting entry groups, missing
IDs and duplicate event IDs within a person block the calculation.
Without an event key, each row is assumed to represent one event.
The count is limited to the uploaded history. It cannot establish
whether absent events occurred elsewhere.

## Verification

The tests compare grouped results with independent SQLite queries on
five generated datasets, exercise exact decimal boundaries, alter the
reported counts to test the verifier and run a CSV through both web
endpoints.

```bash
python -m unittest discover -s tests -p 'test_entity_thresholds.py'
workdir="$(mktemp -d)"
python evaluate_business_exam_v4.py --json "$workdir/v4.json"
python evaluate_business_exam_v3.py --json "$workdir/v3.json"
```

### Replay on the existing questions

| First-turn result | [Stage 21](BUSINESS_METRIC_CONCEPTS.md) | Stage 22 |
|---|---:|---:|
| v4 explicit calculations | 64/80 | 77/80 |
| v4 natural questions | 21/80 | 23/80 |
| v4 numerical answers | 85/160 | 100/160 |
| v4 controls | 40/40 | 40/40 |
| v4 overall | 125/200 | 140/200 |
| v3 overall | 98/150 | 98/150 |

All previously correct headlines were retained. The v4 rubric recorded
60 withheld calculations and no incorrect numerical answers. Natural
wording accounted for 57 of the 60 misses. These cases informed development.
Assess generalization on a fresh set before claiming similar coverage
on other business questions.
