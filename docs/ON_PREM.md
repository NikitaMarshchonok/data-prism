# Running Data Prism on your own server

For banks, clinics and anyone whose data may not leave their network.
Everything runs in one container on a server you control; the state
(uploads, results, accounts, the pseudonym key, the audit log) lives on one
Docker volume.

## What "nothing leaves" means here

| Path out | On-prem setting |
| --- | --- |
| Outside language models | `DATA_PRISM_EXTERNAL_AI=off`, fixed in the compose file |
| Local language model | Optional `ollama` service in the same compose project; it gets questions and column names, never rows |
| Chart library and fonts from CDNs | `DATA_PRISM_OFFLINE_ASSETS=true`: the chart library is served by the app from the installed `plotly` package; system fonts are used |
| PDF reports | Rendered in the container; WeasyPrint refuses every external fetch |
| Raw personal data at rest | Masked when read; the stored upload is replaced by the masked table |
| Product analytics | Off by default (`DATA_PRISM_PRODUCT_ANALYTICS=off`); when on, it is a local database on the volume, nothing is sent out |
| Loading a table from PostgreSQL | Only when a person presses "Load"; reads (never writes) the database they name. Databases inside your network are allowed (`DATA_PRISM_SOURCE_PRIVATE_HOSTS=allow`); see [DATA_SOURCES.md](DATA_SOURCES.md) |
| Loading a Google Sheets tab | Only when a person presses "Load": the server downloads the sheet from Google. With egress blocked at the firewall this fails with a clear message; `DATA_PRISM_DATA_SOURCES=off` removes both loaders |

The application makes no other outbound calls. To make that a guarantee
and not a promise, block egress for the container at the host firewall:
Docker's own networks cannot both publish a port and forbid internet access.

## Install

You need Docker with Compose v2 and the repository on the server.

```bash
cp .env.onprem.example .env
# fill in FLASK_SECRET_KEY (python -c "import secrets; print(secrets.token_hex(32))")
docker compose -f docker-compose.onprem.yml build
docker compose -f docker-compose.onprem.yml run --rm data-prism \
    python runtime_state.py initialize --state-dir /var/lib/data-prism
# copy the printed state_id into .env as DATA_PRISM_EXPECTED_STATE_ID
docker compose -f docker-compose.onprem.yml up -d
curl -s http://127.0.0.1:5001/readyz
```

`/readyz` must answer `"status": "ready"` with
`runtime_storage.state_identity.status = verified` and, under `privacy`,
`personal_data_policy: mask`, `external_ai: off`. The port is published on
127.0.0.1 only: put your TLS reverse proxy (nginx, Caddy, the bank's
gateway) in front of it.

With a local model:

```bash
docker compose -f docker-compose.onprem.yml --profile llm up -d
docker compose -f docker-compose.onprem.yml exec ollama ollama pull llama3.1:8b
# set USE_OLLAMA=true in .env and restart data-prism
```

## Operate

* **Audit.** Once a day, copy the head from `/readyz`
  (`privacy.audit_log.head_fingerprint`) or from
  `docker compose -f docker-compose.onprem.yml exec data-prism python audit_log.py verify --state-dir /var/lib/data-prism`
  into a system the server's administrators cannot edit. Check later with
  `--expected-head`. See [PRIVACY.md](PRIVACY.md#the-audit-log).
* **Backups.** `runtime_backup.py` (see [BACKUP_RECOVERY.md](BACKUP_RECOVERY.md))
  includes `privacy/` and `audit/`. The backup therefore holds the pseudonym
  key: protect it like the data. Without the key, a restored server gives new
  codes to the same people.
* **Updates.** `git pull`, then `docker compose -f docker-compose.onprem.yml up -d --build`.
  The volume keeps the state; `/readyz` checks it is the same state.
* **Deletion.** Results expire after `VIBEDASH_RETENTION_HOURS`; an account
  owner can delete the account and its results from the account page.

## Limits

* One server, one volume: no high availability. Several workers share the
  volume safely; several servers do not.
* Accounts are local email and password; there is no single sign-on or roles
  yet.
* The image installs its PDF libraries from the Debian mirrors and its Python
  packages from PyPI at build time. A server without internet needs the image
  built elsewhere and loaded (`docker save` / `docker load`) or a local mirror.
