# Did the change work? (effect of an event without an experiment)

"Did sales go up after the new pricing?", "did deaths fall after the law?" are the questions owners ask
most, and there is rarely an A/B test behind them.  The service answers them in two designs
(`src/change_effect.py`, `vibedash/change_effect_engine.py`):

* **Some units kept the old way** (stores, states, users without the change): imputation
  difference-in-differences (Borusyak, Jaravel and Spiess 2024) with randomization inference and a
  check that the units moved in parallel before the change.
* **Everything changed together** (one series): the series is compared with its own history.  Step 32
  replaced the main method for this case; it is described below.

## One series: interrupted time series

Before step 32 one series was judged by a jump test: the mean of a few periods after the date minus
the mean of as many before, compared with the same jump at every other date.  It holds its false-alarm
rate, but it sees only a jump in the first few periods: an effect that grows (a referral programme,
word of mouth) and a level change in a short or seasonal history were missed.

Now the series is modelled as segmented regression (Bernal, Cummins and Gasparrini 2017):

* **trend + season + AR(1) errors**, fitted with Prais-Winsten; after the date both the level and the
  slope may change, and the effect is their average over the periods after the change (at most a year
  of months, 26 weeks, 8 weeks of days);
* **log scale** when every value is positive (a relative effect; steady percentage growth becomes a
  straight line);
* **the season the history supports**, chosen by BIC on the periods before the change: none, a smooth
  yearly wave, or a free value per calendar month (a December peak); weekdays for daily data;
* **the p-value and the interval are simulated**, not read from a t table: series with the fitted trend,
  season and correlation but no change are generated and refitted (199 of them; the correlation's
  small-sample bias is measured on 40 more and added back).  With a few dozen periods the t table gave
  12-47% false alarms instead of 5%.

The model trusts its trend, so three checks decide whether it may answer:

1. **Move before the date.**  A single step is fitted at every position within two check windows of
   the date.  If one fits clearly better several periods *before* the date (the margin grows with the
   autocorrelation), the answer is "the series had already moved about N periods before the change; the
   change does not explain it".
2. **Lead check.**  The same model is run on the history only, pretending the change happened 6 months
   (8 weeks, 28 days) earlier.  A p-value under 0.10 means the model's trend is wrong right where it
   matters; the old jump test answers instead.
3. **Direction.**  The model's effect must point the same way as the plain change from the last weeks
   before to the weeks after (season removed); otherwise the jump test answers.

With fewer than 3 months (4 weeks, 7 days, 2 years) after the date the answer is "too early: only N
weeks after the change so far".

### How it was chosen (simulation, 200 series per row)

Synthetic series: growth of -20% to +50% a year, a yearly season (weekdays for days), AR(1) noise
with 0.5 or 0.85; 48 months with the change at month 38, 110 weeks at week 80, 420 days at day 330.
"Break" puts a +15% step 4-8 periods *before* the date.  Effects: +8% level, or a slope reaching +15%.

| Grain | Scenario | Old: jump test | New |
|---|---|---|---|
| month | no change, AR 0.5 | 8.5% | 2.5% |
| month | no change, AR 0.85 | 10.5% | 3.5% |
| month | step before the date | 5.0% | 0.0% |
| month | level +8% | 27.5% | 33.5% |
| month | growing effect | 9.0% | 29.5% |
| week | no change, AR 0.5 | 2.5% | 2.0% |
| week | no change, AR 0.85 | 8.0% | 6.0% |
| week | step before the date | 6.5% | 4.0% |
| week | level +8% | 23.0% | 64.0% |
| week | growing effect | 3.5% | 44.0% |
| day | no change, AR 0.5 | 7.0% | 5.5% |
| day | no change, AR 0.85 | 3.5% | 4.5% |
| day | step before the date | 6.5% | 0.0% |
| day | level +8% | 96.0% | 98.5% |
| day | growing effect | 12.0% | 83.5% |

Rows "no change" and "step" are false alarms (target 5%); the others are how often the effect is found
in the right direction.  Variants that were measured and rejected: one regression with
autocorrelation-robust (Newey-West) errors, 14-47% false alarms without a step and up to 95% with one;
AR(1) errors with a t table, 12-30% without a step and 70-85% with one; the simulated p-value without
the checks, 50-75% false alarms on weekly and daily series with a step before the date.  A month series
with 38 periods before and 10 after stays hard: an 8% level change is found a third of the time.

## Finding the event in the question and the data

* "after 1898", "после 1 марта 2024", "since Q3 2011" route to this question whatever the verb (drop,
  rise, change, выросла); before, a question without one of the listed verbs was not understood.
* Quarters: "Q3 2011", "2011Q3", "3rd quarter of 2011", "3 квартал 2011" in questions; columns of
  quarter labels (Q42010, 2010-Q4, «4 кв. 2010») are read as dates (`convert_quarter_labels`).
* The on/off column: a column the question names wins, then one whose name says change (law, policy,
  post, treated...).  Several unnamed columns that each switch on once (region-by-year dummies) are not
  guessed between: the service asks.  A 0-1 share (the part of the year a law was in force) is on from
  its first value above zero.
* With comparison units a changed unit needs 3 periods of its own history, not 8: the shared ups and
  downs come from the comparison units.  On the castle-doctrine data 21 adopting states are used
  instead of 7.

## The exam (`vibedash/event_cases.py`, written 2026-12-17 before the first run)

6 real events with a published answer and 10 seeded synthetic tables:

```bash
python evaluate_real_data.py --events
```

| Run | Correct | Honest "cannot tell yet" | Wrong |
|---|---|---|---|
| First run, before any fix | 9 | 5 | 2 |
| After step 32 | 12 | 1 | 3 |

The first run's 9 includes castle, which on reading the answer was about the wrong column (a
region-by-year dummy, `r20101`, was taken as the change); counted by hand it was 8 / 5 / 3.  The 5
honest misses were questions the service did not understand ("did value drop after 1898?",
"after Q3 2011", a Russian question).  The 2 wrong were a +12% price effect and a growing effect, both
called "no reliable effect".

What is still wrong after step 32, all three "no reliable effect" where the effect exists (no false
effect was reported):

* **California organ donation (2011).**  The estimate is exactly the textbook's (-0.0225), but with one
  changed state the p-value is California's rank among the 27 states in placebo reassignments: 4th,
  p = 0.15.  The textbook's significance comes from clustered standard errors with one treated cluster,
  which are known to be far too small (Conley and Taber 2011).  The service's answer is the more
  cautious one; it stays scored wrong against the frozen answer.
* **Castle doctrine.**  On the log of the homicide rate the estimate is +6.7% (published: about +8%),
  interval -3% to +17%.  The published result weights states by population and adds region-by-year
  effects; the service does neither.
* **+12% price change in a seasonal monthly series** (38 months before, 10 after): estimate +11%,
  p = 0.06.  A power miss at the edge, as the simulation predicts for this length.

The question 2 weeks after the change is answered "too early" (the expected honest answer).

## Other answers fixed in this step (from the blind exam of step 27)

* **Heights and weights of 15 groups of women** (r = 0.9955) were "tied by a formula".  Two columns are
  now treated as one quantity recorded twice only when the correlation is above 0.99 with 95%
  confidence (Fisher z): 15 rows give 0.986, so it is a link; Apple's open and close prices
  (506 rows) or a part of a total stay flagged.
* **Lake Huron level** keeps "no clear trend", now with what happened: "although it ended about 0.4%
  lower than it began; each value stays close to the ones before it for long stretches, so a slow drift
  of this size also happens by chance".  A regression with AR(1) errors and a simulated p-value gives
  p = 0.23 too; the textbook's significance relies on large-sample standard errors.  It stays scored
  wrong against the frozen answer.

## Other exams after step 32

Development set 36 / 4 / 0 (unchanged), blind exam of step 27 27 / 1 / 1 (was 26 / 1 / 2: women),
several files 10 / 10, trust traps 32 / 32, 30 / 30 and 12 + 2 safe (unchanged), the same questions
from a file and from PostgreSQL: the same verdict in 63 of 63.

## Limits

* One series cannot separate the change from anything else that happened on the same date; the report
  says so.
* Synthetic control (a weighted mix of other units as the comparison) and population weights are not
  implemented; a single changed unit gets a rank-based p-value.
* Event studies on daily returns (abnormal return against a market index on one day) are not covered.
* Quarterly data is analysed on a monthly calendar with empty months in between.
