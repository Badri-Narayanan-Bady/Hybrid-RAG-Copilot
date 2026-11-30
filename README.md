# Hybrid RAG Copilot — Technical Documentation & Policy Intelligence Platform

**Hybrid RAG Copilot** is a production-hardened, evidence-grounded Retrieval-Augmented Generation (RAG) system for technical manuals, engineering procedures, and enterprise security policies.

Instead of passing raw documents directly into an LLM, it pairs **structure-aware chunking**, **model-isolated dense embeddings**, **Okapi BM25 sparse search**, **Reciprocal Rank Fusion ($k=60$)**, **local CPU neural cross-encoder reranking**, **strict citation & numeric validation**, and **atomic claim-level semantic faithfulness evaluation**.

---

## System Architecture

```mermaid
flowchart TB
  UI["React 19 + Bootstrap 5.3 UI<br/>(Code-Split Views + Light/Dark + Quick Tour)"] --> API["Express API Gateway<br/>(Security Headers, CORS/CSRF, Rate Limits, scrypt Auth)"]
  API --> WS["Workspace Store & Mutex Lock<br/>(Atomic Write + fsync + SHA-256 Backup/Restore)"]
  API --> ING["Ingestion Pipeline<br/>(PDF.js Page Provenance + Markdown AST + Structure Chunker)"]
  ING --> IDX["Dual Index<br/>(Okapi BM25 + Model-Isolated Vector Stores)"]
  API --> RET["4-Stage Retrieval Engine<br/>(Dense -> BM25 -> RRF k=60 -> ONNX Cross-Encoder)"]
  RET --> GEN["Controlled Grounded Generator<br/>(Gemini 4 Hydrogen / Ollama / HF + Untrusted Evidence Tags)"]
  GEN --> VAL["Deterministic Citation & Numeric Validator"]
  GEN --> JUDGE["Semantic Faithfulness Judge<br/>(Atomic Claim Decomposition + Bias Disclosure)"]
```

### Query & Evidence Preservation Flow

```mermaid
sequenceDiagram
  participant User
  participant Server as Express SSE Pipeline
  participant Ret as Dense + BM25 + RRF + Neural Reranker
  participant LLM as Configured Generation Provider
  participant Val as Citation Validator

  User->>Server: POST /api/ask/stream (question, strategy)
  Server->>Ret: Execute dual retrieval & cross-encoder rerank
  Ret-->>User: SSE "evidence" (ranked [S1..Sn] passages preserved early)
  Server->>LLM: Grounded prompt (<evidence> isolated) with bounded retry/timeout
  alt Provider available
    LLM-->>Server: Streamed tokens
    Server-->>User: SSE "token" deltas
    Server->>Val: Check unknown [S#] IDs, unit/numeric hallucinations, abstention
    Server-->>User: SSE "complete" (answer + validation + timings)
  else Provider outage / rate limit / quota exhausted
    Server-->>User: SSE "complete" (generationAvailable=false, preservedEvidenceMessage, full sources intact)
  end
```

---

## Key Engineering Capabilities

1. **Genuine Neural Cross-Encoder & Semantic Local Embeddings (CPU ONNX)**:
   - Reranking uses `Xenova/ms-marco-MiniLM-L-6-v2` (`dtype: q8`) via `@huggingface/transformers` for joint `(query, passage)` sequence classification — no fake reranking claims.
   - Local semantic fallback uses `Xenova/all-MiniLM-L6-v2` (384-d L2-normalized) persisted in a strictly isolated store (`vectors_local-minilm-l6-v2.json`) separate from `gemini-embedding-2` (3072-d).
   - If local ONNX models are disabled (`LOCAL_MODELS_DISABLED=true`), the system honestly discloses `llm_joint_scorer` or `deterministic_heuristic` in `rerankerInfo`.
2. **PDF Ingestion & OCR Policy (Explicit Option A)**:
   - Text-based PDFs (extracted page-by-page with 1-based page numbers via `pdfjs-dist`) and Markdown files are supported.
   - **OCR is disabled** in this runtime (`tesseract` is not installed). Image-only or scanned PDFs with zero extractable text are rejected cleanly with an explicit warning (`OCR_POLICY_DISCLOSURE`) instead of silently indexing empty chunks.
3. **Deterministic Validation + Semantic Faithfulness Evaluation**:
   - Deterministic validator catches fabricated `[S#]` markers, uncited substantive claims, and numeric/unit mismatches (e.g., `12 bar` vs `18 bar`, `15 min` equivalence).
   - Separate Semantic Faithfulness Audit decomposes answers into atomic claims and evaluates `claimSupportPrecision`, `unsupportedClaimRate`, `citationPrecision`, `answerCompleteness`, and `abstentionCorrectness`, with explicit disclosure whenever the judge shares the same model family as the generator.
4. **Crash-Safe Persistence & Verified Backups**:
   - All workspace JSON/index updates serialize per-workspace via FIFO mutex locks (`withWorkspaceLock`) and write via `.tmp` + `fsyncSync` + `renameSync`.
   - Portable backups (`POST /api/workspaces/backup` & `/restore`) carry bundle and per-file SHA-256 digests and contain **zero secrets**.
5. **Production Security**:
   - Optional enforced authentication (`AUTH_REQUIRED=true`) with `scrypt` per-user salted hashing, `crypto.timingSafeEqual`, HMAC-SHA256 Bearer tokens, immediate JTI revocation, token-version rotation, and multi-user workspace ownership/IDOR checks (`401`/`403`).
   - SSRF validation on `OLLAMA_BASE_URL` blocking `169.254.169.254`, metadata hosts, non-HTTP(S) schemes, and embedded credentials.
   - Security headers (`CSP`, `X-Frame-Options`, `X-Content-Type-Options`, `Referrer-Policy`, `Permissions-Policy`), CORS/CSRF `Origin` checks, and sliding-window rate limiters.

---

## Running Locally & Configuration

1. Copy `.env.example` to `.env` and set credentials (never put API keys in client code):
   ```bash
   cp .env.example .env
   ```
2. Install dependencies and start development or production mode:
   ```bash
   npm install
   npm run lint
   npm test
   npm run build
   npm run start
   ```
3. Or run via Docker Compose:
   ```bash
   docker compose up --build -d
   # Optional local Ollama sidecar:
   docker compose --profile ollama up -d
   ```

See [`docs/API.md`](./docs/API.md) and [`docs/openapi.json`](./docs/openapi.json) for full endpoint documentation.
