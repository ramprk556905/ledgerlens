# Deployment

LedgerLens is a single-service FastAPI application backed by PostgreSQL with the
`pgvector` extension. This guide covers a container-based deployment.

## 1. Prerequisites

- PostgreSQL 16 with the `pgvector` extension (image: `pgvector/pgvector:pg16`).
- A container runtime (Docker) or a Python 3.11+ host.
- An embedding/answer provider API key if semantic search and question
  answering are required in production (the app starts without one; those
  features return a controlled `*_PROVIDER_UNAVAILABLE` error until configured).

## 2. Environment configuration

Create a `.env` file (see `app/config.py` for every supported field) and set
production values. Key production settings:

```
APP_ENV=production
APP_DEBUG=false
LOG_FORMAT=json
DOCS_ENABLED=false            # optional: disable Swagger/ReDoc in production

TRUSTED_HOSTS=api.example.com
AUTH_ENABLED=true
API_KEYS=<key-one>,<key-two>
RATE_LIMIT_ENABLED=true

DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/ledgerlens
OPENAI_API_KEY=<provider key>       # only if using OpenAI providers
```

The application refuses to start in production with `APP_DEBUG=true`, with empty
or wildcard `TRUSTED_HOSTS`, with `AUTH_ENABLED=true` but no `API_KEYS`, or with
a wildcard CORS origin combined with credentials.

## 3. Database and migrations

Migrations are **not** run automatically at application startup. Run them as a
separate, explicit step during each deploy, before starting the new app version:

```
alembic upgrade head
# with Docker Compose:
docker compose run --rm migrate
```

Expected migration head: `0008`. Verify with `alembic heads`.

## 4. Docker deployment

```
docker build -t ledgerlens:latest .
docker compose up -d postgres
docker compose run --rm migrate        # apply migrations
docker compose up -d api
```

The image runs as a non-root user, writes uploads to the `/data/uploads` volume,
and exposes a liveness `HEALTHCHECK`.

## 5. Worker count

The image starts a single Uvicorn worker. The in-memory rate limiter is
**per-process**, so each additional worker gets an independent limit. For
multiple workers or instances, enforce rate limiting at the reverse proxy /
gateway (or move to a shared store) and set `RATE_LIMIT_ENABLED=false` in the
app, or accept per-worker limits. A common single-instance sizing is
`workers = (2 x CPU cores) + 1` when rate limiting is delegated to the proxy.

## 6. Reverse proxy (HTTPS, limits, headers)

Terminate TLS at a reverse proxy (nginx, Caddy, a cloud load balancer) and:

- Enforce a maximum request body (e.g. `client_max_body_size 60m;`), matching
  `MAX_REQUEST_BODY_MB` / `MAX_UPLOAD_SIZE_MB`.
- Set sensible read/send timeouts (uploads and answering can take seconds).
- Forward `X-Request-ID` (generate one if absent) so tracing is end-to-end.
- Only forward `X-Forwarded-*` from trusted proxies; do not trust arbitrary
  forwarded headers.
- Set `Strict-Transport-Security` at the proxy (the app also sets it in
  production).

## 7. Volumes and persistence

- `pgdata` — PostgreSQL data (must persist).
- `uploads` — stored source PDFs referenced by processing (must persist and be
  writable by the app user).

## 8. Backups

- PostgreSQL: schedule `pg_dump` (or managed snapshots). Test restores.
- Uploads: back up the `uploads` volume. Because rows reference stored files,
  back up the database and uploads together (or close in time) to avoid
  dangling references.
- Retention: keep enough history to recover from a bad deploy or data loss;
  document the retention window per your compliance needs.

## 9. Rollback

1. Stop the new app version.
2. If a migration was applied and the new revision is backward-incompatible,
   review `RUNBOOK.md` before downgrading. Prefer forward-fixes; downgrade only
   with a verified `alembic downgrade` path and a fresh backup.
3. Redeploy the previous image tag.
4. Verify `GET /api/v1/health/ready` returns `200` with all checks `ok`.

## 10. Health probes

- Liveness: `GET /api/v1/health/live` (no dependencies).
- Readiness: `GET /api/v1/health/ready` (database, upload dir, pgvector,
  provider configuration; returns `503` when a required dependency is down).
