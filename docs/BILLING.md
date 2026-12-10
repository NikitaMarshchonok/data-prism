# Paid plans

Data Prism sells monthly plans through Lemon Squeezy. Lemon Squeezy is the
*merchant of record*: it takes the card, adds the sales tax or VAT of the
buyer's country, issues the invoice, handles refunds and chargebacks, and
pays the store owner out. Data Prism never sees a card number and only
learns, through a signed webhook, which plan an account has.

Code: `vibedash/billing.py` (plans, settings, the store, the webhook),
`vibedash/legal.py` (terms and privacy policy), the screen and the limit
helpers in `vibedash/billing_routes.py`, tests in `tests/test_billing.py`.

## Plans

| Plan | Price shown | Analyses a month | PDF report |
| --- | --- | --- | --- |
| Free | $0 | 5 | carries "Prepared with Data Prism Free" |
| Pro | $29 / month | 100 | clean |
| Team | $79 / month | 500 | clean |

The amount charged is set in Lemon Squeezy, not here: change both together.
Every plan has every engine; plans differ in volume and in the report note.

An *analysis* is one completed upload and question, or one two-period
comparison. The built-in demo, opening a saved result and downloading a
report do not count. The count is per account (or per browser for guests)
and per calendar month in UTC. A request is checked before it starts and
counted when the result is saved, so two analyses started at the same
second can both pass the last free slot: the limit is a soft one, by at most
the number of parallel jobs (2 per account by default).

When the allowance is used:

- the page flow goes to `/vibedash/pricing` with a message;
- `POST /vibedash/jobs` and `POST /vibedash/comparisons/jobs` answer
  **402** with `{"error", "allowance", "pricing_url"}`;
- the event `analysis_refused_limit` is written to the audit log.

Without billing settings (development, on-prem, the free demo) nothing is
limited, the pricing page shows the plans without buttons, and the webhook
answers 404.

## How a purchase flows

1. A signed-in person presses *Upgrade* on `/vibedash/pricing`
   (`POST /vibedash/billing/checkout/<plan>`, form token checked).
2. They are sent to the hosted checkout with
   `checkout[custom][account]=<scope>.<signature>`. The scope is the
   account's analysis scope (a keyed hash, not the e-mail); the signature is
   HMAC-SHA256 with the app's secret key, so only this server can make a
   reference that the webhook will accept.
3. After payment Lemon Squeezy posts `subscription_created` to
   `/vibedash/billing/webhook`, and later `subscription_updated`,
   `subscription_cancelled`, `subscription_expired`, and so on.
4. The webhook is accepted only when `X-Signature` is the hex HMAC-SHA256 of
   the raw body with the signing secret (compared in constant time). Then:
   - the same body twice is applied once (its SHA-256 is stored);
   - an update older than the stored one (`updated_at`) does not overwrite
     it, because webhooks can arrive out of order;
   - a test-mode event is refused unless `DATA_PRISM_BILLING_TEST_MODE=on`;
   - an unknown variant or an unsigned account reference is refused with
     400, so Lemon Squeezy shows the failure and retries.
5. The plan follows the subscription status: `on_trial`, `active` and
   `past_due` (card being retried) keep it; `cancelled` keeps it until
   `ends_at`; `unpaid`, `expired` and `paused` fall back to Free.

Subscriptions, applied webhooks and usage live in
`<state>/billing/billing.sqlite3`, which the runtime backup includes.

An account with a subscription that will charge again cannot be deleted:
the page asks to cancel first in the customer portal. After deletion the
billing rows of the account are removed. Lemon Squeezy keeps its own
records of the purchase (it is the seller).

## Setting it up

1. Create a store at lemonsqueezy.com and complete the identity and store
   verification (it takes a few days; payouts need it). Check at sign-up
   that the service still accepts new stores in your country.
2. Create a product *Data Prism* with two subscription variants, Pro and
   Team, monthly. Note each variant's numeric id and its checkout link
   (Share → checkout URL, an `https://<store>.lemonsqueezy.com/...` link).
3. Settings → Webhooks → add `https://<your domain>/vibedash/billing/webhook`
   with a random signing secret (32+ characters) and the events
   `subscription_created`, `subscription_updated`, `subscription_cancelled`,
   `subscription_resumed`, `subscription_expired`, `subscription_paused`,
   `subscription_unpaused`.
4. Set the environment of the web service (secrets, not in git):

   | Variable | Value |
   | --- | --- |
   | `LEMONSQUEEZY_SIGNING_SECRET` | the webhook signing secret |
   | `DATA_PRISM_CHECKOUT_URL_PRO`, `DATA_PRISM_CHECKOUT_URL_TEAM` | checkout links |
   | `DATA_PRISM_VARIANT_PRO`, `DATA_PRISM_VARIANT_TEAM` | numeric variant ids |
   | `DATA_PRISM_BILLING_PORTAL_URL` | `https://<store>.lemonsqueezy.com/billing` |
   | `DATA_PRISM_OPERATOR_NAME` | your name or company, shown in the terms |
   | `DATA_PRISM_CONTACT_EMAIL` | a support address |

   Half-set billing settings (a link without a variant, a short secret, a
   link that is not https on lemonsqueezy.com) stop the app at start-up
   rather than run with broken payments. `/readyz` shows
   `"billing": "lemon squeezy"` when it is on.
5. Test first in Lemon Squeezy's test mode with
   `DATA_PRISM_BILLING_TEST_MODE=on` and a test card; check the plan on the
   account page and the webhook log in Lemon Squeezy. Remove the variable
   before going live, or test purchases would unlock plans.
6. The app's secret key (`FLASK_SECRET_KEY`) signs account references and
   derives account scopes. Changing it detaches every subscription from its
   account: keep it stable and backed up.
7. Billing needs a persistent disk; see [PAID_HOSTING.md](PAID_HOSTING.md).

## Terms and privacy policy

`/vibedash/terms` and `/vibedash/privacy-policy` are written from what the
code does (retention hours, masking, merchant of record, outside language
model off by default) and change with the settings. They are a plain
description, not legal advice. Before the first paying customer have them
reviewed for your country, and add what it requires (company details,
consumer withdrawal rights in the EU, a data processing agreement for
business customers).

## Not done yet

- One currency and price per plan; no annual plans, coupons or seats.
- Usage is not reported to Lemon Squeezy (no metered billing).
- Team is one account with a larger allowance, not several members.
- A custom checkout domain is refused by the settings check (only
  `*.lemonsqueezy.com`); widen the check if you add one.
- If a subscription event arrives for an account that was deleted, a
  subscription row for the old scope is stored again; it gives nothing to
  anyone because no account maps to that scope.
