# Stage 24 · Revenue, invoices and customer payments

A business can issue an invoice in January, collect cash in February and
recognize revenue across several months. Start with the event the question
asks about. Choose the amount and the date for that event together.

## Try the same month three ways

The [test table](../tests/test_financial_questions.py) has eight rows. Its
January results are checked independently with SQLite.

| Question | Amount | January filter | Total |
| --- | --- | --- | ---: |
| How much revenue did we earn in January 2025? | Revenue | RecognitionDate | 28 |
| How much did we bill in January 2025? | InvoiceAmount | InvoiceDate | 400 |
| How much did customers actually pay in January 2025? | AmountPaid | PaymentDate | 50 |

“Total payments received where InvoiceDate = 2025-01” gives **38**. It
counts the payments associated with January invoices, even if cash arrived
in February. The difference between 400 and 50 cannot establish an unpaid
balance because those totals cover different sets of invoices.

## What the table needs

- **Revenue.** Use a reported revenue field. A request for explicitly
  recognized revenue needs a recognition field or a corresponding ledger
  event. The service does not derive recognition schedules from invoices.
- **Billings.** Use a field such as `BilledAmount` or `InvoiceAmount`.
  When `InvoiceStatus` is present, issued, open, overdue and paid invoices
  can contribute. Drafts, cancellations and voids are excluded.
- **Receipts.** Use a payment field such as `AmountPaid` or `PaymentAmount`.
  The service checks payment or transaction status when available, with
  `Status` as a fallback. Pending, failed and authorized attempts are
  excluded. Partial payments need a field recording the amount actually
  collected. If there is no status, the source must already contain actual
  receipts. A payment amount alone cannot prove settlement.
- **Shared ledger.** Pair `Amount` with a category such as `EventType`
  containing `Revenue`, `Invoice` and `Payment`. Only matching event rows
  enter the calculation. A generic `Amount` without a type requires a
  confirmation for the current question. Confirm only if all relevant
  amounts have the requested meaning. The choice preserves periods, groups,
  comparisons and thresholds. It does not rename the column for later tasks.

## When to check the source

An implicit period uses the matching financial date, or an unambiguous
general date when there are no financial date fields. If only an invoice
date exists, ask about the invoice cohort explicitly or add the payment date.
Select one currency before combining amounts. No exchange rate is assumed.

Repeated invoice IDs can mean line items or installments. Repeated payment
IDs can mean duplicate imports. For an ordinary total, prepare one record
per relevant ID. The service withholds the total instead of choosing which
duplicate to keep. Without IDs, each selected row is an observation.

For subtraction and ratios involving two financial measures, both operands
need compatible filters. If status or timing rules differ, request separate
totals. Unknown statuses, reversals, refund allocation and reconciliation
across separate tables require additional source information.

## Check locally

```sh
python -m unittest discover -s tests -p 'test_financial_questions.py'
```

The tests cover English and Russian questions, event dates, amounts by
region, status filters, competing measures, currencies, duplicate IDs,
clarification replay, per-job thresholds and the rendered web preview.
Score answers after confirmation separately from first attempts.
