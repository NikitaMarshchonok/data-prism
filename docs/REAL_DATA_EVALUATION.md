# Real data evaluation

Synthetic test tables show that each engine is right when the data is clean. They cannot show what
happens with the files people actually upload. This evaluation runs 42 public datasets, exactly as
they are published, through the web app the way a user does (upload, data check, confirmed column
roles, question, dashboard) and scores the answer a person reads first.

## What is checked

* **Datasets.** 42 public CSV files from business (Superstore, Telco churn, German credit, insurance),
  health (heart disease, Pima diabetes, health spending), science (CO2, sea ice, sunspots, exoplanets,
  fMRI), sport (NBA Elo, exercise), finance (S&P 500, Dow Jones, Apple, Bitcoin mining), transport
  (airline passengers and safety, taxis, airports), society and culture (Gapminder, police killings,
  college majors, Bechdel test, books). URLs and SHA-256 hashes are in
  [`vibedash/real_data_cases.py`](../vibedash/real_data_cases.py).
* **Messy exports.** Six files are rebuilt the way people export them: an Excel sheet with a title above
  the table, a Russian Excel CSV (`;`, decimal comma, cp1251, Cyrillic headers), `$1,234.50` amounts
  with `($288.77)` negatives, `10%` discounts and a "Total" row, dates written as `20250131` with a
  byte-order mark and blank lines, dashes for missing numbers, and a "Итого" row.
* **Questions.** 40 questions in English and Russian, each with the task and the column(s) a correct
  answer must use: prediction, forecasts of one series and of many, trends, the latest change and its
  drivers, group differences, links between measures, unusual rows.
* **Overview.** An overview of every dataset, to catch crashes and slow files.

Every answer gets one of three outcomes:

| Outcome | Meaning |
|---|---|
| correct | routed to the expected task, and the first answer is about the expected column(s) |
| honest miss | no answer, and the product says why (a caution, or the router says the data cannot answer) |
| wrong | an answer about something else, or a wrong verdict, without a note |

"Wrong" is the number that matters most: a middle-level data scientist may say "I cannot answer
this with these data", but never answers another question as if it were the one asked.

## Results

| | Before (main with step 23) | After |
|---|---|---|
| Correct | 19 of 40 | 35 of 40 |
| Honest misses | 13 | 4 |
| Wrong | 8 | 1 |
| Overview crashes (42 files) | 0 | 0 |
| Question-focus evaluation (216 synthetic questions, step 22) | 186 of 216 first answers on the named measure | 216 of 216 |

Before: six one-series forecasts gave no result ("Forecast: no result." with no reason), "unusual
fares" was answered with clusters, and "tip between smokers" with tip and total bill.

## What was wrong and what changed

| Found on | Problem | Fix |
|---|---|---|
| airline passengers, births, temperatures, S&P 500, Dow Jones, flights | "Forecast X for the next N months" on one series gave no result: the one-series forecast ran only in the Python workflow | One series is forecast in the dashboard by the panel forecast engine with one unit: the simple methods (naive, seasonal naive, Naive2, Theta) compete on overlapping rolling windows, and conformal 80% and 95% intervals are checked on the last window, calibrated only on windows that end before it |
| Telco `TotalCharges`, police killings `age`, `share_white` | A few `" "`, `Unknown`, `-` cells turned a number column into text | Cells that mean "no value" become missing values, are counted and reported; values that are not numbers are reported, not hidden |
| sunspots (since 1749) | `1749-01` was not read as a date (years before 1800 rejected) | Written dates from 1678 are dates; `YYYY-MM` is read as a month; Russian date column names (дата, месяц, год) are known |
| sunspots, 2,820 months | Trend: "not enough data", the coarser grain was promised but never existed | Quarters and years were added as grains |
| Gapminder (every 5th year) | Integer years were read as nanoseconds; 5-year steps looked like gaps | Years are calendar years; evenly spaced years form a regular series |
| Superstore `Postal Code`, COVID `fips`, books `isbn13`, police `state_fp` | Codes were averaged as measures | Code names (postal, zip, fips, isbn, sku, `..._code`) and numbers that match a text column one to one (98% of rows) are categories or identifiers |
| airline safety incidents, Pima pregnancies, tips `size`, Titanic `SibSp`, goals, defects | Counts with few distinct values were read as categories | Whole numbers from zero with a thin upper tail or a right skew are counts (measures); a short table where most values differ is not a category |
| Titanic | "Predict who will survive" did not find `Survived` | A target is found by a word with a short ending added (survive / survived, churn / churned) |
| tips, airline safety | "Does tip differ between smokers…" and "Is X related to Y?" were answered with another pair | "smokers" finds `smoker` (plural); the test of exactly the named columns leads and is always shown, significant or not |
| exoplanets | Rows that carry a discovery year were treated as one time series, so no test ran | Records with many rows per year are compared within years and clustered by year; the same units every year stay a panel |
| Superstore exports | `$1,234`, `(1,200)`, `12%`, a "Total" row, `20250131` dates | Read as numbers and dates, the totals row left out, each step reported in one sentence |
| Superstore by 22 regions | The answer was about other columns without saying so | The answer says that the named column was not compared |

## Known limits (not fixed)

* **Heavy tails (exoplanets).** Orbital periods span seven orders of magnitude; the group test compares
  means, so the large difference between discovery methods is called "no reliable difference". A rank
  or log-scale test is needed. This is the one wrong answer.
* **Health spending, yearly data with 6 countries.** The latest-change drivers need at least 10 rows per
  window; the answer says "not enough data".
* **Shampoo.** Months written as `1-01` (year 1, month 1) are not read as dates.
* **Sentinel numbers.** Values such as `-9.99` or `-999` that mean "missing" (the CO2 file) are not
  recognised.
* **Speed on large files.** NBA Elo (126,314 rows) and books (10,000 rows, 23 columns with long text)
  take about 50 seconds for an overview; every other file takes under 7 seconds.
* **Mutable sources.** Files on `main` branches can change; a changed hash is reported.

## How to run

```bash
python evaluate_real_data.py              # downloads into .cache/real-data on the first run
python evaluate_real_data.py --overview   # plus an overview of every dataset
python evaluate_real_data.py --only titanic --json results.json
```

The command exits with 1 when any answer is wrong, an overview fails, or fewer than 80% are correct.
It needs access to raw.githubusercontent.com. The CI tests
([`tests/test_real_data_robustness.py`](../tests/test_real_data_robustness.py)) rebuild every problem
above on small tables, without the network.
