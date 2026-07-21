# Runbook

Operational procedures for common incidents. All health checks are safe and
read-only; none mutate data.

## Readiness failing (`GET /api/v1/health/ready` returns 503)

Inspect the `checks` object in the response:

| Check | Meaning | Action |
| --- | --- | --- |
| `database: error` | DB unreachable or slow | See "Database connection failures" |
| `upload_directory: error` | Upload path missing or read-only | Ensure the volume is mounted and writable by the app user |
| `pgvector: error` | Extension missing | `CREATE EXTENSION vector;` (migration `0001` does this) |
| `migration: mismatch` | Schema revision != expected | See "Migration mismatch" |
| `embedding_provider/answer_provider: not_configured` | No API key | Set the provider key if those features are needed (not fatal) |

Provider `not_configured` does **not** fail readiness — search/answer endpoints
return a controlled `*_PROVIDER_UNAVAILABLE` until configured.

## Database connection failures

1. Confirm PostgreSQL is up and reachable from the app network.
2. Verify `DATABASE_URL` (host, port, credentials, database name).
3. Check pool exhaustion: raise `DATABASE_POOL_SIZE` / `DATABASE_MAX_OVERFLOW`
   or reduce concurrency. `pool_pre_ping` recovers stale connections.
4. Confirm the DB is accepting connections (`pg_isready`).

## Migration mismatch

Readiness reports `migration: mismatch` when the database revision differs from
the application's expected head (`0008`).

1. Do not run migrations automatically at startup.
2. Run migrations explicitly: `alembic upgrade head` (or the compose `migrate`
   service).
3. If a bad migration shipped, restore from backup or run a verified
   `alembic downgrade` before redeploying the matching app version.

## Provider outages (embedding / answer)

- Symptoms: search returns `SEARCH_PROVIDER_UNAVAILABLE` /
  `EMBEDDING_REQUEST_FAILED`; questions return `ANSWER_*` errors.
- Transient provider errors (timeouts, rate limits, 5xx) are retried
  automatically; persistent failures surface as controlled errors.
- Verify the provider key and status page. The rest of the app (upload,
  processing, keyword search) keeps working without the provider.

## Disk-space issues

1. Uploads accumulate in the uploads volume. Monitor free space.
2. Reprocessing replaces derived rows but keeps the original upload.
3. See "Upload cleanup" to reclaim space.

## Upload cleanup

- Identify documents safe to remove (e.g. failed or obsolete). Remove their
  stored files and rows together to avoid dangling references.
- Take a database + uploads backup before bulk cleanup.

## High error rates

1. Filter logs by `status_code >= 500` and group by `error_code` and `path`.
2. Use `request_id` to trace a single failing request end-to-end.
3. `INTERNAL_SERVER_ERROR` indicates an unexpected exception — the stack trace is
   logged server-side only; it is never returned to clients.
4. A spike in `429 RATE_LIMIT_EXCEEDED` indicates limit pressure — adjust
   `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` or scale out with
   gateway-level limiting.

## Rollback procedure

1. Stop the current app version.
2. Restore the previous image tag.
3. Only downgrade the database with a verified path and a fresh backup; prefer a
   forward fix.
4. Confirm `GET /api/v1/health/ready` is `200` with all checks `ok`.
