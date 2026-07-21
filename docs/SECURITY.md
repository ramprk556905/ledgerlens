# Security

## Authentication (API keys)

Protected endpoints (document upload/processing, chunking, table extraction and
summarization, embeddings, all search endpoints, and question answering) require
an API key when `AUTH_ENABLED=true`. Health endpoints are always public.

- Send the key in the `X-API-Key` header (configurable via
  `API_KEY_HEADER_NAME`).
- Configure one or more keys as a comma-separated list: `API_KEYS=key-one,key-two`.
- Keys are compared in constant time (`secrets.compare_digest`), and every
  configured key is evaluated per request to avoid timing side channels.
- Missing key → `401 AUTHENTICATION_REQUIRED`; wrong key → `401 INVALID_API_KEY`.

When `AUTH_ENABLED=false` (the development/test default) all endpoints are open;
never run production with authentication disabled.

## Key rotation

1. Add the new key alongside the current one: `API_KEYS=old-key,new-key`.
2. Deploy and migrate clients to the new key.
3. Remove the old key: `API_KEYS=new-key`.
4. Redeploy.

Because multiple keys are accepted simultaneously, rotation needs no downtime.

## Secret management

- Store `API_KEYS`, `DATABASE_URL`, and `OPENAI_API_KEY` in your platform's
  secret store or an untracked `.env` file — never in version control.
- `.env` is git-ignored and excluded from the Docker image (`.dockerignore`).
- Secrets are never baked into the image and never logged (see below).
- `Settings.__repr__`/`__str__` intentionally omit secret fields.

## Logging policy

- Structured JSON logs (`LOG_FORMAT=json`) include request id, method, path,
  status, and duration only.
- A redaction filter masks any metadata field whose name suggests a secret
  (`authorization`, `api_key`, `token`, `secret`, `password`, `openai_api_key`,
  `database_url`, …).
- The application does not log request/response bodies, document text, table
  contents, prompts, or generated answers.

## Transport and headers

- Run behind HTTPS (terminate TLS at a reverse proxy). In production the app
  emits `Strict-Transport-Security`.
- Security headers on every response: `X-Content-Type-Options: nosniff`,
  `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, a restrictive
  `Permissions-Policy`, and `Content-Security-Policy: default-src 'none'` for API
  responses (relaxed only for the docs routes).
- `TRUSTED_HOSTS` rejects requests with an unexpected `Host` header.
- CORS is disabled unless explicitly configured; a wildcard origin cannot be
  combined with credentials.

## File-upload risks

- Uploads are size-limited (`MAX_UPLOAD_SIZE_MB`) and stored outside the code
  path in a dedicated volume.
- Only PDF content is processed; parsing uses PyMuPDF/pdfplumber. Keep these
  dependencies patched.
- Serve uploads (if ever exposed) with `Content-Disposition: attachment` and a
  strict content type; the app itself does not serve raw uploads.

## Rate limiting

`RATE_LIMIT_ENABLED=true` applies a per-key (or per-IP) fixed-window limit and
returns `429` with `Retry-After` and `X-RateLimit-*` headers. The in-memory
limiter is per process; for multi-instance deployments enforce limits at the
gateway.

## Dependency updates

- Pin and periodically update dependencies in `pyproject.toml`.
- Run `pip check` in CI. Optionally run `pip-audit` (not a runtime dependency)
  to scan for known vulnerabilities.

## Reporting vulnerabilities

Report suspected vulnerabilities privately to the maintainers rather than via
public issues, and include reproduction steps and impact. Do not include real
secrets in reports.
