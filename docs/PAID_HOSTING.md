# Paid hosting with a disk

The Render Blueprint in `render.yaml` is the free demo: the filesystem is
erased on every restart and deploy. Paying customers need their accounts,
subscriptions, usage counts, saved results and the pseudonym key to survive
a deploy, so the paid service runs on a plan with a persistent disk. The
Blueprint is left on the free plan on purpose: switching costs money and is
the owner's decision.

## Steps on Render

1. Open the service → Settings → Instance type: choose a paid instance
   (Starter is enough for a few pilot customers; analyses are CPU-bound, so
   watch the job time in the logs and move up when it grows).
2. Disks → Add disk: mount path `/var/lib/data-prism`, 5 GB to start.
   Render's notes on cost and limits: <https://render.com/docs/disks>.
   A disk means one instance and no zero-downtime deploys: each deploy has a
   short gap.
3. Keep `DATA_PRISM_STATE_DIR=/var/lib/data-prism`.
4. With the service stopped, open a shell on it once and run
   `python runtime_state.py initialize --state-dir /var/lib/data-prism`.
   Save the printed `state_id` in Render's environment as
   `DATA_PRISM_EXPECTED_STATE_ID` and in your password manager; not in git
   and not only on the disk.
5. Set:

   ```text
   DATA_PRISM_DEPLOYMENT_PROFILE=production
   DATA_PRISM_STATE_DURABILITY=persistent
   DATA_PRISM_EXPECTED_STATE_ID=<the saved value>
   DATA_PRISM_PSEUDONYM_KEY=<64 random hex characters, also in the password manager>
   DATA_PRISM_AUDIT_REQUIRED=true
   ```

   Set the pseudonym key before the first upload: changing it later gives
   the same people new codes. `FLASK_SECRET_KEY` must stay the same from now on (it ties
   subscriptions to accounts). Copy the generated value to the password
   manager.
6. Add the billing variables from [BILLING.md](BILLING.md#setting-it-up).
7. Add your domain (Settings → Custom domains) and use it in the
   Lemon Squeezy webhook URL.
8. Deploy, then check `/readyz`:
   `runtime_storage.state_identity.status` is `verified`, `billing` is
   `lemon squeezy`, `privacy.external_ai` is `off`.
9. Do one test purchase in test mode (see BILLING.md), then switch the store
   to live mode.
10. Turn on alerts and the deploy check: [OPERATIONS.md](OPERATIONS.md).

## Backups

The disk is one copy. Take the offline backup from
[BACKUP_RECOVERY.md](BACKUP_RECOVERY.md) on a schedule (daily at least)
and keep it off Render; it includes `billing/billing.sqlite3` and checks its
tables on restore. If a restore loses a few days of subscription events,
resend them from the webhook log in Lemon Squeezy: the store applies each
event once and keeps the newest.

## Rough monthly cost

Instance plus disk on Render is about the price of one or two Pro
subscriptions a month (check Render's current pricing). Lemon Squeezy takes
a fee per sale (about 5% + 50¢ at the time of writing). The service pays for
itself from the second paying customer; until then it is the price of
having pilots on a real product.
