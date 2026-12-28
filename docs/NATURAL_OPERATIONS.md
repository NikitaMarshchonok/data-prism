# Stage 20 · Natural wording and calculation scope

The upload and report use the same question parser. It recognizes a
bounded range of English and Russian expressions and passes the operation,
fields, filters and grouping to the existing calculation checks.

## Examples

The [test records](../tests/test_natural_operations.py) contain two
branches, two services and two months. In April, Bay generated 50 and 90
from Express and 200 from Basic. A later Express receipt of 850 belongs
to May.

| Request | Result on these records |
|---|---|
| How much revenue did Bay generate from Express in April 2026? | 140 from two records |
| How much revenue did each branch earn on average in April 2026? | Bay 113.33, Hill 117.50 |
| Сколько выручки принёс каждый филиал в сумме в апреле 2026? | Bay 340, Hill 235 |
| How many words were in the largest assignment for each branch? | Bay 180, Hill 140 |
| How much revenue was left after deducting cost for each branch? | Bay 774, Hill 155 |

These examples assume one record per assignment. A recorded assignment
key or line ID blocks that shortcut. If several rows represent one
assignment, a row maximum can understate the largest assignment. Confirm
the granularity of the export before relying on a per-record statistic.

On the separate event fixture, one of four observed customers purchased
twice. Only two bought anything. "What percentage of all customers bought
at least twice?" returns 25%. "Among buyers, what percentage purchased
again?" returns 50%. A signup appearing twice for one person still counts
as one person within that channel.

## Boundaries

- An action such as subscribing needs a matching event in a recognized
  category column and one reviewed entity identifier. A missing identifier
  on a selected row blocks the count. For an ambiguous label, specify the
  field and value explicitly.
- An unresolved location or competing product measure must not silently
  widen the filter. Complex qualifiers can require a more explicit request.
- A calculation followed by a separate forecast request requires a choice.
  The parser can inspect the calculation prefix to detect the conflict.
  Only the complete request may be executed.
- Natural language coverage is limited. The system does not infer arbitrary
  company definitions or prove that an export contains all eligible people.

## Evaluation

Compare with the [audited stage 19 key](BUSINESS_EXAM_V4.md). These
questions informed development, so a replay measures regression and
coverage on known examples. A generalization test needs fresh questions.

| First-turn result | Before | Stage 20 |
|---|---:|---:|
| Natural questions | 3/80 | 17/80 |
| Explicit calculations | 58/80 | 61/80 |
| Controls | 40/40 | 40/40 |
| All v4 cases | 101/200 | 118/200 |
| Earlier v3 cases | 97/150 | 97/150 |

All 101 previous v4 passes retained the same visible answer. Of 160
answerable questions, 78 passed and 82 were withheld for clarification.
Of the 63 remaining natural misses, 23 had `unclear_task` and 22 had
`count_scope`. No incorrect or unverified answer was detected by the
rubric. The 40 controls do not count toward numerical coverage.

```bash
workdir="$(mktemp -d)"
python -m unittest discover -s tests -p 'test_natural_operations.py'
python evaluate_business_exam_v4.py --rescore-first
python evaluate_business_exam_v4.py --json "$workdir/v4.json"
python evaluate_business_exam_v3.py --json "$workdir/v3.json"
```

The default exam exit status allows unanswered calculations. Check
the numerical and natural-language summaries separately. Strict mode
requires every case to pass.
