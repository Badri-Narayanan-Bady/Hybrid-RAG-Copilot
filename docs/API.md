# Hybrid RAG Copilot — HTTP API Reference

Machine-readable specification: [`docs/openapi.json`](./openapi.json)

## Request Headers

| Header | Required | Purpose |
|---|---|---|
| `x-workspace-id` | Recommended | Scopes request to an isolated workspace (`[a-zA-Z0-9_-]{8,64}`). Defaults to `default_workspace`. |
| `x-workspace-token` | Anonymous mode | Capability token issued by `/api/workspace/bootstrap` binding session workspace ownership. |
| `Authorization` | When `AUTH_REQUIRED=true` or workspace is private | `Bearer <HMAC-v1 token>` from `/api/auth/login` or `/api/auth/setup`. |
| `x-request-id` | Optional | Correlation ID echoed in responses and structured logs. |

---

## Core Endpoints

### Health, Readiness & Metrics
- `GET /api/health/live` — Fast liveness probe (`200 { status: "alive" }` or `503` during graceful shutdown).
- `GET /api/health/ready` — Verifies storage writability, local ONNX model runtime status, and configured providers.
- `GET /api/health/providers` — Detailed per-provider diagnostics (`available`, `degraded`, `rate_limited`, `auth_failure`, `not_configured`) and OCR policy disclosure.
- `GET /api/metrics` — Operational counters (`documentsIngested`, `queriesExecuted`, `abstentionsTriggered`, `providerErrors`, `rateLimitsBlocked`) and latency percentiles (`p50`/`p95`).

### Authentication & Access Control
- `GET /api/auth/status` — Returns `{ authRequired, hasUsers, authenticated, user }`.
- `POST /api/auth/setup` — Registers a user with `scrypt` per-user salted hashing. First registered user receives `admin` role.
- `POST /api/auth/login` — Verifies credentials with `crypto.timingSafeEqual` and issues a signed HMAC-SHA256 Bearer token.
- `POST /api/auth/logout` — Revokes the active token `jti` immediately.
- `POST /api/auth/rotate` — Increments `tokenVersion` on the user record (invalidating all prior tokens) and returns a new token.

### Knowledge Base & Indexing
- `GET /api/workspace/bootstrap` — Loads workspace manifest, chunking/retrieval settings, provider diagnostics, activities, and benchmark history.
- `POST /api/documents/sample` — Loads the built-in 3-document engineering & policy sample corpus.
- `POST /api/documents/upload` — Multipart `files` field (up to 10 PDF/MD files, 15 MB max/file). Validates `%PDF-` magic header, rejects binary uploads disguised as `.md`, rejects empty/scanned image-only PDFs cleanly, and enforces SHA-256 deduplication.
- `GET /api/documents/:documentId/chunks` — Returns chunk text, section headings, page ranges, and token estimates.
- `POST /api/documents/:documentId/reindex` — Re-parses and re-indexes a single document.
- `DELETE /api/documents/:documentId` — Purges document, chunks, BM25 entries, and isolated vector entries.
- `POST /api/index/rebuild` — Rebuilds full BM25 and dense vector stores atomically.

### Retrieval, Grounded Q&A & Faithfulness
- `POST /api/ask` — Synchronous hybrid RAG response. If generation fails or is rate-limited, returns `generationAvailable: false` with `preservedEvidenceMessage` and full `sources` array intact.
- `POST /api/ask/stream` — Server-Sent Events (`stage`, `evidence`, `token`, `complete`, `error`). Aborting the HTTP request cancels upstream provider generation immediately.
- `POST /api/inspect` — Returns raw Dense, BM25 (with `matchedTerms`), RRF (`k=60`), and Reranked candidates with timings.
- `POST /api/evaluate/faithfulness` — Runs atomic claim decomposition and source verification against cited `[S#]` passages, computing `claimSupportPrecision`, `unsupportedClaimRate`, `citationPrecision`, `citationCoverage`, `answerCompleteness`, and `abstentionCorrectness`.

### Benchmarks & Backup/Restore
- `POST /api/benchmarks/run` — Runs `{ dataset: "standard" | "expanded", includeGenerationEval: boolean }` across Configs A (Dense), B (BM25), C (Hybrid RRF), and D (Hybrid + Neural Cross-Encoder).
- `GET /api/benchmarks/export?format=json|csv` — Downloads persisted benchmark metrics.
- `POST /api/workspaces/backup` — Exports a SHA-256 checksummed, secret-free `WorkspaceBackupBundle`.
- `POST /api/workspaces/restore` — Verifies bundle and per-document SHA-256 digests and restores workspace state atomically.
