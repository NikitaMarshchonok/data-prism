# Stage 23 · Industry terms and the unit of analysis

A hotel reports occupied rooms and available rooms once per day. Which hotels
were more than half full overall? How many daily observations were more than
half full? These questions give different answers even with the same data.

| Hotel | Area | First day | Second day | Overall |
|---|---|---:|---:|---:|
| A | Lake | 1/1 | 2/9 | 3/10 |
| B | Lake | 0/1 | 7/9 | 7/10 |
| C | Hill | 1/2 | 3/6 | 4/8 |

The [example table](../tests/test_industry_questions.py) uses `HotelID`,
`Area`, `OccupiedRooms` and `Rooms`. Try these questions on its six rows.

| Question | Answer |
|---|---|
| How many records had over half of their rooms occupied? | 2, the first day for A and the second day for B |
| How many hotels had over half of their rooms occupied overall? | 1, hotel B |
| How many hotels had at least 50% of their rooms occupied in total? | 2, hotels B and C |
| Percentage of rows where OccupiedRooms >= 50% of Rooms by Area | Lake 2/4 (50%), Hill 2/2 (100%) |

A row comparison supports thresholds such as `Seats / 2`, `0.75 * Seats`
and `75% of Seats`. Each row must have a positive denominator and whole,
nonnegative counts with the part no greater than the total. Exact integer
products preserve ties. An independent check uses fractions on the source
records before release. An overall comparison pools counts for each ID.

## Other supported questions

- “How many suppliers produced more than 28 units in total in April 2025 by Region?”
  filters the period, then sums units for each supplier within each region.
  Competing supplier keys or production quantities block the answer.
- “What are the combined receipts from guides and tours in each area?”
  uses the two named revenue streams. Separate receipt measures require
  clarification. A generic Amount column alone cannot establish billings.
- “What is the 25th percentile of DistanceKm per job at Lake?” assumes one
  observation per job. The answer discloses the assumption. Separate job or
  line keys and a location shared by two dimensions prevent this inference.
- “By the channel of their January visit, what share of these customers made
  a purchase in February?” keeps the January channel when customers move.
- Russian questions can request cost per patrol minute, distance thresholds
  by branch and pooled win rates. The web report uses English labels.

[Industry wording](../src/industry_questions.py) is limited to supported
phrases and schema evidence. It feeds the existing calculation and filter
validators. Header names cannot establish the full business definition of
an observation. Review the displayed fields, units and record assumptions.

## Replay of the existing web exams

| First-turn result | [Stage 22](ENTITY_THRESHOLDS.md) | Stage 23 |
|---|---:|---:|
| v4 natural questions | 23/80 | 58/80 |
| v4 explicit calculations | 77/80 | 80/80 |
| v4 numerical answers | 100/160 | 138/160 |
| v4 controls | 40/40 | 40/40 |
| v4 overall | 140/200 | 178/200 |
| v3 natural questions | 10/60 | 10/60 |
| v3 overall | 98/150 | 98/150 |

All previously correct primary results retained their headlines. The v4
rubric recorded 22 withheld calculations and zero wrong numerical answers.
Ten of the remaining questions concern service invoices or billed amounts
where a generic Amount column needs interpretation. The questions informed
development. The unchanged v3 score is a reason to test unseen language
and schemas before extrapolating the gain.

Run from the repository root with a fresh output directory.

```bash
python -m unittest discover -s tests -p 'test_industry_questions.py'
workdir="$(mktemp -d)"
python evaluate_business_exam_v4.py --json "$workdir/v4.json"
python evaluate_business_exam_v3.py --json "$workdir/v3.json"
```

The default commands permit withheld calculations. Inspect the counts
and per-question outcomes when comparing revisions.
