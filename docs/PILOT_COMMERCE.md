# Pilot of the commerce pack with three users

This adds to the [supervised pilot runbook](PILOT_EXECUTION.md) and the
[session scorecard](PILOT_SESSION_SCORECARD.md); everything there still holds
(eligibility, consent, de-identified data only, two cycles, no private data in
this repository). It names what is specific to the
[commerce domain pack](DOMAIN_PACKS.md): whether the product reads a real shop
or subscription table the way its owner does.

Three users show whether the pack is wrong in an obvious way. They do not show
that it works in general or that people will pay.

## Who to invite

Three people who each own a recurring decision on a shop or subscription
table, from three different setups so that the column names differ:

| Profile | Typical table | What it tests |
| --- | --- | --- |
| Owner or marketer of a small online shop (Shopify, WooCommerce, a marketplace seller) | Orders export: order id, date, channel, amount, currency | Order lines vs orders, refunds, currencies, channel comparison |
| Growth or product analyst at a SaaS company | Customers: plan, tenure, MRR, churned | Churn question and target, cost of a miss, recurring revenue |
| Owner of a shop with physical points or a marketplace in Russian | Days by shop: дата, магазин, визиты, заказы, выручка | Russian names and questions, conversion as a ratio of sums |

## Session (35–45 minutes)

Follow the runbook's order: baseline interview, unassisted demo, own data,
debrief. In the own-data step, add three things:

1. **Before the upload**, ask the person to name, for each column, what it
   means and which direction is good. Write it down.
2. **After the upload**, open "Read as E-commerce and SaaS data" and compare
   it with their list, column by column. Do not explain the block first.
3. **Ask them to pick** one of "Questions this data can answer", or to type
   their own question, and note which they chose.

## What to record

Add these fields to the private copy of the scorecard:

- Pack switched on: yes / no (should it have: yes / no)
- Columns the person named as metrics: N
- Columns read as the same metric: N; read as a different metric: N; missed: N
- Roles read correctly (order id, customer, currency, product, segment): yes / partly / no
- Data checks shown: list of check ids; how many the person called real problems
- A check the person did not know about before: yes / no — which
- Suggested question picked: yes, which one / typed own question / none
- The task the product ran matched what the person meant: yes / no
- Time from upload to the first answer the person called useful: minutes
- Good or bad direction in the plain text was right: yes / no / not shown
- Would use it at the next reporting cycle: yes / no / unsure (not a payment
  commitment)

## How to read three sessions

- **A column misread in two of three sessions** is a fault of the pack: add the
  name or fix the rule, and add the case to `vibedash/domain_pack_cases.py`.
- **A check called noise by the person** is either a wrong threshold or a
  missing explanation: read the detail text with them before changing it.
- **A question the person needed that is not suggested** is a candidate for the
  pack's `questions`, if the router can already answer it.
- **Nobody picks a suggested question**: the suggestions are not where people
  look, or not what they ask; this is a product finding, not a model one.

Report numbers with their denominators ("2 of 3 users"); three sessions say
nothing about a share in the market.
