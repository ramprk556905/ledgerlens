# LedgerLens Web

A single-page client (React + Vite + TypeScript) for the LedgerLens API —
upload and manage PDFs, run the ingestion pipeline, search (semantic / keyword
/ hybrid / reranked), and ask grounded questions with citations. Supports
light and dark themes.

## Prerequisites

- Node.js 18+ and npm
- The LedgerLens API running at `http://localhost:8000` (e.g. `uvicorn app.main:app`)

## Run (development)

```bash
cd frontend
npm install
npm run dev
```

Open the printed URL (default http://localhost:5173). The dev server proxies
`/api` to the backend, so no CORS configuration is required. Point at a
different backend with:

```bash
VITE_API_TARGET=http://host:8000 npm run dev
```

## Build (production)

```bash
npm run build      # outputs static assets to dist/
npm run preview    # preview the production build
```

Serve `dist/` behind the same origin as the API, or set `VITE_API_BASE` to the
API's absolute URL at build time and enable CORS on the backend
(`CORS_ENABLED=true`, `CORS_ALLOWED_ORIGINS=...`).

## Notes

- Semantic / hybrid / reranked search and question answering require an
  embedding/answer provider key on the backend (`OPENAI_API_KEY`). Without it,
  upload, processing, and keyword search still work; the UI shows a banner.
