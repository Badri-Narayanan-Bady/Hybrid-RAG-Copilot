# Hybrid RAG Copilot — Final Engineering Acceptance Report

**Audit Date:** 2026-11-28  
**Target System:** Hybrid RAG Copilot (`http://127.0.0.1:3000`, Node.js + Express + React/Vite + Bootstrap 5.3)  
**Overall Readiness Verdict:** **CONDITIONALLY ACCEPTABLE FOR PRODUCTION** (Core IR, RAG pipeline, security boundaries, responsive UI, onboarding, and production build passed; live Gemini 4 Hydrogen LLM generation/faithfulness judging partially blocked externally by Free Tier 20 RPD quota HTTP 429 and transient HTTP 503).

---

## 1. Executive Summary
- **48 Acceptance Checks (`T01–T48`):** `40 PASS`, `4 PARTIAL`, `0 FAIL`, `2 BLOCKED` (no local OCR binary; external Gemini quota limits during unmocked generation), `2 NOT APPLICABLE` (`docker` absent in container; `HF_TOKEN`/`HF_RERANK_MODEL` unconfigured).
- **Automated Unit & Integration Tests (`npm test`):** `10 / 10` passing (`tsx --test src/rag/rag.test.ts server/pipeline.test.ts`).
- **Automated End-to-End Acceptance Suite (`npm run test:acceptance`):** `16 / 16` executed (`14 PASS`, `2 PARTIAL` on live Gemini generation due to HTTP 429).
- **Browser QA (Headless Chromium via `playwright-cli`):** `0` console errors, `0` uncaught page errors, `0` horizontal overflows across `42` viewport/route combinations (`7` viewports × `6` views).

---

## 2. Test Environment & Mode Coverage
- **Mode A (Local / Mocked):** Deterministic 384-d embeddings, Okapi BM25, RRF `k=60`, deterministic cross-feature scorer, manual IR math verification, index corruption recovery, mocked local HTTP Ollama server for SSE stages/citation repair/abstention.
- **Mode B (Real Local Server + Chromium):** Live Express multipart upload of 10 fixtures (`8p`, `6p`, `44p` PDFs + Markdown + negative fixtures), SHA-256 deduplication, 4-stage Retrieval Inspector, 42-question reproducible benchmarks, JSON/CSV exports, dual workspace isolation, security boundary tests, 9-step Driver.js tour, and responsive UI checks.
- **Mode C (External APIs / Tools):** `gemini-embedding-2` (3072-d) worked across ingestion and benchmarks with graceful fallback into `local-dense-384d-projection`; `gemini-4-hydrogen` Free Tier `20 requests/day` exhausted during live Q&A (`HTTP 429` / transient `HTTP 503`), verified via graceful `generationAvailable: false` degradation.

---

## 3. Defects Found & Fixed During Audit
1. **Citation Validator Unit Normalization & Component/Unit Swap (`src/rag/citationValidator.ts`)** — Added unit equivalence (`min`/`minutes`, `hr`/`hours`, `bar`, `mm`, `nm`, `rpm`, `vac`, `vdc`, `kw`, `dbm`, `%`) and `(number, unit)` pair checking including single-digit quantities (`5 bar`). Verified via `rag.test.ts`.
2. **Multer Oversized HTTP 500, Binary Spoofing & Windows Path Separators (`server.ts`, `server/ragPipeline.ts`, `server/workspaceStore.ts`)** — Wrapped Multer errors to return clean JSON `413`/`400`, added `validateUploadContentAndMime` magic-byte checks, fixed `sanitizeUploadFilename` for Windows `\` paths, and stopped index-count validation from masking JSON parse errors. Verified via `SEC1` & `A3`.
3. **DenseVectorStore Dimension Guard (`src/rag/vectorStore.ts`)** — Enforced strict dimension check in `upsert()` throwing on mismatched vectors. Verified via `A5`.
4. **Driver.js Tour Step 6 Target on Empty Workspace (`src/components/AskView.tsx`)** — Added `data-tour="answer-citations"` to empty state card so Step 6 resolves immediately. Verified across all 9 tour steps in Chromium.
5. **Query Embedding Fallback Alignment Across Retrieval, Inspector & Benchmark (`server/ragPipeline.ts`)** — Caught via browser screenshot inspection (`Stage 1 · Dense Vector: 0 hits` & `Config A: 0.179` when remote query embedding fell back to 384-d against a 3072-d store). Updated `executeRetrievalStrategy`, `inspectRetrievalPipeline`, and `runComparativeBenchmark` to seamlessly switch to the isolated `local-dense-384d-projection` store on fallback. Re-verified in Chromium (`20 hits` in Inspector, `Config A Recall@10 = 1.000`, `MRR = 0.877`).

---

## 4. Retrieval & Benchmark Metrics Summary
### 42-Question Custom Fixture Suite (`B7`, `local-dense-384d-projection`)
| Configuration | Recall@3 | Recall@5 | Recall@10 | Hit@10 | MRR | nDCG@10 | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Config A · Dense Vector | 0.8860 | 0.9035 | 0.9825 | 1.0000 | 0.8755 | 0.8832 | 1.12 ms |
| Config B · Sparse BM25 | 0.9605 | 0.9956 | 1.0000 | 1.0000 | 1.0000 | 0.9872 | 0.49 ms |
| Config C · Hybrid RRF (`k=60`) | 0.9123 | 0.9956 | 1.0000 | 1.0000 | 0.9539 | 0.9470 | 0.27 ms |
| **Config D · Hybrid + Rerank** | **0.9737** | **0.9956** | **1.0000** | **1.0000** | **0.9868** | **0.9887** | **1.57 ms** |

### Built-in 42-Question Reproducibility Benchmark (`B8`, `D_HYBRID_RERANK`)
- Run 1 & Run 2 identical: `Recall@10 = 1.000`, `MRR = 0.9872`. JSON and CSV exports generated and verified.

---

## 5. Production Build & Security Verification
- `npm run build` succeeded in `1.46s` (`dist/index.html`, `dist/assets/index-D2mv4xWP.css`, `dist/assets/index-C2VMYzKK.js`).
- `grep` secret scan across `dist/`: zero leaked `GEMINI_API_KEY`, `HF_TOKEN`, `AIza*`, or `hf_*` tokens.
- `PORT=3100 NODE_ENV=production ./node_modules/.bin/tsx server.ts`: `/api/health` returned `200`, `/` returned `200` SPA HTML, `/api/documents/nonexistent/chunks` returned clean `404` JSON without stack trace.
