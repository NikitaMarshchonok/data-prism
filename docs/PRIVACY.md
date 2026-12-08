# Personal data and the audit log

A bank, a clinic or a school will not upload a table of customers to a
service that keeps their e-mails, phone numbers and card numbers in its
files, reports and logs. Data Prism removes them at the door: the moment a
table is read, before profiling, engines, reports, saved results or any
language model see it. Every analysis, report download, export and account
deletion is then written to an audit log that shows if it was edited.

Code: `src/core/privacy.py` (finding and replacing), `src/core/audit_log.py`
(the log), `audit_log.py` (verify and export from the command line).

## What is found and what is done

| Kind | How it is recognised | What happens under `mask` |
| --- | --- | --- |
| E-mail | Shape `name@domain.tld` in 90% of values (50% when the column is named like one) | Replaced with a code `email_3f9a1c0b7d2e` |
| Phone | International shape `+…` in 90% of values, or 7 to 15 digits in a column named phone, mobile, телефон | Code |
| Card number | 13 to 19 digits that pass the **Luhn check** in 90% of values | Code |
| Bank account | IBAN shape that passes the **mod-97 check** | Code |
| IP address | Parses as IPv4 or IPv6 | Code |
| National id | US SSN shape, Russian SNILS with its checksum, or a column named passport, ssn, СНИЛС, ИНН, … | Code |
| Person name | Columns named first/last/full/customer/patient name, ФИО, имя, фамилия; a plain `name` column only if its values look like `Braund, Mr. Owen Harris`, or the table also holds e-mails, phones or ids | Code |
| Street address | Column named address, street, адрес, улица | Code |
| Date of birth | Column named dob, date of birth, дата рождения | Only the year is kept |
| Inside free text | E-mails anywhere; cards and international phones inside a longer text (a comment, a note) | Cut out and replaced with a code |

A **code** is a keyed hash (HMAC-SHA256) of the value: the same e-mail
always gets the same code, so counting customers, repeated orders, joins
and per-customer models still work, but the e-mail itself is gone. Values
are checked, not only names: a column of random 16-digit order ids is not
taken for card numbers, because only one in ten of them passes Luhn.

**Rows that can point to one person.** Sex, age, birth year, postcode and
ethnicity are not identifiers alone, but together they often are: about 87%
of Americans are unique on ZIP code, sex and date of birth (Sweeney, 2000).
These columns are left in place, since they are often what the analysis is
about, and the report counts the rows whose combination is shared by fewer
than 5 rows (*k-anonymity* with k = 5), with what to coarsen before sharing.

## Where it happens

* Every VibeDash read (`_read_vibedash_table`: the readiness check, the
  analysis, comparisons, forecasts) goes through `protect`, so the engines,
  the page, the PDF, the saved session and the audit manifest only ever see
  codes. The key is the same for every read, so the readiness preview and
  the queued analysis get the same table.
* After an analysis has read the upload, the stored file is **replaced by
  the masked table**: nothing raw stays on disk for the retention period.
  The audit manifest keeps the SHA-256 of the file as it was received.
* The page shows a "Personal data check" card before the answer; the
  dashboard data carries the report under `privacy` (contract `privacy-v1`).
* A failure of this step fails the read: an unchecked table is not analysed.

## Outside language models

Nothing is sent to an outside model unless the operator sets
`DATA_PRISM_EXTERNAL_AI=on`. The older page used to send the first rows of
the raw table to OpenAI whenever an API key was present; it now needs that
switch, sends only masked rows, and writes an `external_ai_request` record
(destination, model, how many rows and columns) to the audit log. The local
model (Ollama, `USE_OLLAMA=true`, `OLLAMA_URL`) receives the question and
column names, never rows.

## The audit log

`<state>/audit/audit-log.jsonl`, one JSON record per line:

```json
{"seq": 12, "time": "2026-12-08T05:02:49+00:00", "event": "analysis_completed",
 "actor": "actor_b337371738275110",
 "details": {"dataset_sha256": "21e2…", "rows": 400, "columns": 9, "task": "change_drivers",
             "privacy": {"personal_data_kinds": {"email": 1, "phone": 1}, "cells_cut_from_text": 134}},
 "prev": "<hash of record 11>", "hash": "<sha256 of this record including prev>"}
```

Events: `analysis_completed`, `report_downloaded`, `result_exported`,
`account_exported`, `account_deleted`, `external_ai_request`. The log holds
facts, never values: the actor is a keyed pseudonym of the account or
browser, the dataset is its hash, file names and prompts are not written.

**Why a hash chain.** Each record holds the hash of the one before. Editing,
removing or reordering any record breaks every link after it:

```bash
python audit_log.py verify --state-dir /var/lib/data-prism
python audit_log.py export --state-dir /var/lib/data-prism --since 2026-12-01
```

What the chain alone cannot prove: someone who can rewrite the whole file
can rebuild a consistent chain, and cutting records off the end leaves a
valid shorter chain. Both are caught by keeping the head elsewhere (the last
hash, shown by `/readyz` as `head_fingerprint` and by `verify` as `head`),
for example in a daily ticket, and checking it later:

```bash
python audit_log.py verify --state-dir /var/lib/data-prism --expected-head <hash kept elsewhere>
```

Writes hold an exclusive file lock, so several worker processes share one
chain. A failed write is logged and the request goes on, unless
`DATA_PRISM_AUDIT_REQUIRED=true`, which makes it fail instead (the on-prem
default).

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `DATA_PRISM_PII_POLICY` | `mask` | `mask` replaces personal data; `report` only shows where it is. Any other value stops start-up |
| `DATA_PRISM_PSEUDONYM_KEY` | a key made once in `<state>/privacy/pseudonym.key` | At least 32 characters; set it to keep codes the same across servers |
| `DATA_PRISM_EXTERNAL_AI` | off | Allow the older page's OpenAI summary (masked rows only) |
| `DATA_PRISM_AUDIT_REQUIRED` | false | A request fails if its audit record cannot be written |
| `DATA_PRISM_OFFLINE_ASSETS` | false | Pages load the chart library from this server, not a CDN |

`/readyz` reports all of them under `privacy`, with the audit log's record
count and head.

## How well it works

Measured with `vibedash/privacy_cases.py`: six tables with a known answer
(shop customers, card payments, Russian clients, ship passengers, clinic
patients, and a product catalogue built to look personal without being so),
ten random seeds each.

| Measure | Result |
| --- | --- |
| Personal columns found | 160 of 160, right kind 160 of 160 |
| Columns wrongly flagged (16-digit order ids, 9-digit transaction ids, barcodes, postcodes, version numbers, product names in a `name` column) | 0 |
| Personal data inside free text cut out | 10 of 10 |
| Raw values left after masking | 0 |
| 23 synthetic tables of other fields and 21 public tables (Telco churn, Online Retail, AdventureWorks, diamonds, penguins, gapminder, …) | nothing flagged |
| Titanic with passenger names | `Name` replaced; 172 rows (19%) unique on sex + age |

These cases were written together with the rules, so the numbers are an
upper bound; real exports will hold shapes not covered here.

## Limits

* Coded data is still **personal data** in the sense of the GDPR: whoever
  holds the key can test a guess. It lowers the risk; it does not make data
  anonymous. Rows that can point to one person are reported, not changed.
* A person's name in an oddly named column (`col7`), or a `name` column of
  names in a table with no other personal data and no titles, is missed.
  Phone numbers without `+` are found only in a column named like a phone.
* Comparison inputs are masked when read but their stored files are kept as
  uploaded until the retention cleanup (24 hours by default).
* The older page (`/`, outside VibeDash) masks only what goes to an outside
  model, not its own analysis.
* The log proves integrity, not completeness of what the code chose to log;
  logins are kept in the account's own security events, not here.
