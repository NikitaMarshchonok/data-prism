# Two levels of one report

A manager and a data scientist read the same analysis. The manager needs
the answer in everyday words, how sure it is and what to do. The data
scientist needs the verdict, the effect with its interval, what it was
compared with, the checks and the limitations. Written separately, the two
texts drift apart. Here both come from the same findings
([RESULT_CONTRACT.md](RESULT_CONTRACT.md)), so they cannot disagree.

`vibedash/two_level_report.py` builds it; the dashboard data carries it under
`two_level_report` (contract `two-level-report-v1`).

## What the report holds

| Part | Contents |
| --- | --- |
| `headline` | The answer to the question; without a question, how many things stand out |
| `caution` | When a check of the field failed, "Check the data first: …" with its headline; otherwise, when the answer leaves out a column the question names, a sentence that says so (and, for a number column read as a category, how to fix it); empty otherwise |
| `data_checks` | Checks of the field ([DOMAIN_PACKS.md](DOMAIN_PACKS.md)) that warned or failed, shown before the answer |
| `answer` | Up to 3 findings of the task the router chose for the question: about the columns the question names first (see below), then best supported first; the same sentence is shown once |
| `question_columns` | The columns the question names that the answer must be about (`analysis_context`) |
| `highlights` | Up to 4 other claims (a trend, a link, a shift), strongest evidence first; a general test of a column the question already answered is left out |
| `not_checked` | Tests that were held back or failed, with the reason in plain words |
| `also_checked` | One sentence for everything that showed nothing: "We also checked 6 links between columns and 3 trends: none stands out from normal ups and downs." |
| `data` | The data quality check |
| `appendix` | Every finding once, with a reference (E1, E2, ...) that the plain cards point to |

Each entry has a `plain` view (headline, meaning, how sure, what to do, what
to keep in mind) and an `expert` view (engine, reference method, verdict,
evidence level, the engine's own sentence, effect with interval and size
class, what it was compared with, checks, limitations, source in the full
engine report).

## How sure, in words

| Evidence | Plain label |
| --- | --- |
| strong | Solid: the data was collected in a way that can answer this |
| moderate | Likely: holds after checks for chance, but the data was not collected to prove it |
| weak | Early signal: could still be chance |
| exact | Counted: computed directly, no estimation |
| none | Nothing found |

## Checks on every plain text

The plain level only translates; a check makes sure of it before a text is
shown (`plain_problems`):

1. **No jargon**: no p-values, intervals, test names, "significant",
   "baseline", "holdout", "correlation" and similar.
2. **No number from nowhere**: every number is one the finding states (its
   effect, interval, counts or its own sentence), in any rounding.
3. **No cause without a design for it**: "caused", "because of", "leads to"
   only for a randomised A/B test or a dated change measured against units
   without the change (evidence `strong`); a link between columns never gets
   them. Negated uses ("not that one changes the other") are allowed.
4. **No certainty the data cannot give**: "proves", "definitely",
   "guaranteed".
5. **Direction matches the verdict**: an increase says up, a decrease down,
   better says better; "no reliable difference" is said as such.
6. **How sure matches the evidence level.**

A text that fails is not shown: the engine's own sentence takes its place,
marked as technical. The same checks will gate any later rewriter of the
plain level (a local language model included): it may change words, never
facts.

## Measured

Tables from 13 fields (retail, SaaS, A/B test, clinical trial, banking,
football, education, physics, astronomy, industry, a Russian shop, a survey,
a promotion), 10 seeds each, 130 runs:

* 14.2 findings per run (1,843 in all); 466 of the 1,203 answered ones
  (39%) are stated by their engine with jargon;
* every plain text passed the checks (0 of 1,843 replaced by the engine
  sentence);
* about 1.5 plain cards per run, plus one sentence for everything that
  showed nothing.

Tests (`tests/test_two_level_report.py`) also check that the checks catch
injected faults: a cause claimed for a link, "definitely", "r = 0.60,
p < 0.001", a percentage that is not in the finding, the wrong direction.

## The answer follows the question

"Why did revenue change?" used to be answered with the largest effect of
the routed task, whatever its column: a table with customer ages and revenue
got "The latest change in age (+5.1%) is within its usual range" as the
answer. The engines already put the named measure first; the report sorted
it away. Now the report reads the analysis focus (`analysis_context`, the
columns the question names, or the confirmed target):

* findings about the named measures form the answer, in the order the
  question names them, those that also cover a named group first ("revenue
  by channel" before "revenue"); the other measures of the same check move
  to the rest of the report;
* a named category is a place to look ("by channel"), not a missing measure;
* in a question about how something moves (latest change, trend, forecast,
  unusual values) a named column that holds numbers but was read as a
  category ("goals", 0 to 7) counts as asked;
* when nothing in the answer is about a named column, `caution` says so
  above the answer, and how to fix it when the column was read as a
  category.

Measured with `vibedash/question_focus_cases.py`: 6 fields (shop, SaaS,
clinic, sport, factory, a Russian shop), 3 kinds of question (latest change,
trend, difference between groups) in English and Russian, 2 named measures
each, 3 seeds, 216 questions, all routed and answered. In each table another
column has the larger recent change.

| | First answer about the named measure | Another column answered, nothing said |
| --- | --- | --- |
| Before (largest effect first) | 72 of 216 (33%) | 144 |
| Now | 186 of 216 (86%) | 0 |

The 30 others are counts with few values ("goals", "defects") that the
profiler reads as categories, so no engine measures them; each of these
answers says so and asks to mark the column as a measure in the data check.
The same pass found that a number column named "patients" was taken for
patient ids (rows "repeat the same patients"); an entity noun only in the
plural on a number column is now read as a count, while "patient" and
"patient_id" stay ids.

## A bug the second level found

Group comparisons reported the interval of the raw mean difference next to
the standardized effect (Hedges' g = -0.33 with an "interval" of -3.76 to
-0.08). The finding now carries an interval only when it belongs to its own
estimate, and the size class the engine gave (`magnitude`). A per-test
interval that excludes zero while the corrected verdict says "not reliable"
gets a limitation that explains why.

## In Russian

On a Russian page the plain level is written in Russian from the same findings
(`vibedash/two_level_report_ru.py`): the same choice of results, in the same
order, with the same expert detail. The analysis stores its report in English;
a Russian page rewrites only the plain level, so switching the language never
changes which results are shown.

The Russian texts pass the same checks with Russian word lists: jargon
(«значимо», «доверительный интервал», «корреляция», «выборка»), words of cause
(«вызвал», «из-за», «благодаря», «привело») unless the design supports a cause,
words of certainty («доказывает», «точно», «наверняка»), direction words
(«вырос», «снизился», «лучше», «хуже») and the "nothing reliable" wording.
Numbers are written the Russian way (1 234,5) and traced back to the finding
after converting them to the English spelling. Engine sentences are English,
so the Russian level never quotes them; a Russian text that fails a check
shows the engine sentence, marked as technical, as in English.

Measured: on the 15 test tables, 214 findings, 0 Russian texts failed a check
(0 in English); on 40 questions about 29 public datasets, 694 findings, 0 failed
in Russian (2 in English, which fall back to the engine sentence).

## Where it appears

* Results page: an "Answer" section first, plain cards with "For experts"
  under each, the one-sentence summary of what showed nothing, and a table
  of all results.
* Audit report: the answer at the top of the executive summary, each card
  pointing to its entry in "Appendix: expert detail". Analyses saved before
  this change get the report rebuilt from their stored findings.

## Not yet

* Russian texts are generic where the English level quotes an engine sentence
  (an overview fact, a check of the field, a personal-data finding); the
  details are in the expert level, which stays in English.
* The decision brief and the older plain-language explanations still read
  the engine reports; the report shows them below the answer.
* Facts of the overview (outliers, rare categories) have plain templates only
  for common kinds; others fall back to a generic sentence.
