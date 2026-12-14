import crypto from 'crypto';
import { BM25Index, type BM25SearchHit } from '../src/rag/bm25.ts';
import { chunkParsedBlocks } from '../src/rag/chunker.ts';
import {
  ABSTENTION_MESSAGE,
  validateAnswerCitations,
} from '../src/rag/citationValidator.ts';
import {
  averageNumbers,
  computeHitRateAtK,
  computeMRR,
  computeNDCGAtK,
  computeRecallAtK,
} from '../src/rag/evaluationMetrics.ts';
import { parseMarkdownDocument } from '../src/rag/markdownParser.ts';
import { reciprocalRankFusion } from '../src/rag/rrf.ts';
import { tokenizeTechnicalText } from '../src/rag/tokenizer.ts';
import type {
  AppSettings,
  AskResponse,
  BenchmarkConfigId,
  BenchmarkConfigSummary,
  BenchmarkReport,
  ChunkMetadata,
  DocumentRecord,
  DocumentType,
  EvidenceSource,
  InspectionResponse,
  ProviderStatus,
  QuestionEvalResult,
  RerankerDescriptor,
  RetrievalCandidate,
  RetrievalMode,
} from '../src/rag/types.ts';
import { DenseVectorStore, type VectorSearchHit } from '../src/rag/vectorStore.ts';
import {
  buildRerankerDescriptor,
  detectProviderStatus,
  embedTextsWithProvider,
  evaluateFaithfulnessWithJudge,
  generateGroundedAnswerWithProvider,
  GENERATION_UNAVAILABLE_EVIDENCE_PRESERVED,
  type ProviderDetection,
  rerankWithProvider,
  streamGroundedAnswerWithProvider,
} from './llmProvider.ts';
import { incrementMetric, recordQueryLatencies } from './observability.ts';
import { parsePdfBuffer } from './pdfParser.ts';
import { EXPANDED_100_EVALUATION_DATASET } from './expandedEvalData.ts';
import {
  generateSampleCommissioningPdf,
  SAMPLE_EVALUATION_DATASET,
  SAMPLE_NETWORK_MANUAL_MD,
  SAMPLE_SECURITY_POLICY_MD,
} from './sampleData.ts';
import {
  appendWorkspaceActivity,
  clearIncompatibleVectorIndexes,
  deleteRawDocumentBytes,
  getStorageDiagnostics,
  INDEX_SCHEMA_VERSION,
  type LoadedWorkspace,
  loadModelIsolatedVectorStore,
  loadWorkspace,
  NotFoundError,
  readRawDocumentBytes,
  sanitizeUploadFilename,
  saveBenchmarkReport,
  saveModelIsolatedVectorStore,
  saveRawDocumentBytes,
  saveWorkspace,
  sha256Buffer,
  withWorkspaceLock,
} from './workspaceStore.ts';

export interface IngestFileInput {
  filename: string;
  buffer: Uint8Array;
  mimetype?: string;
  isSample?: boolean;
}

function validateUploadContentAndMime(
  isPdf: boolean,
  buffer: Uint8Array,
  mimetype?: string
): string | null {
  const mime = (mimetype || '').toLowerCase().split(';')[0].trim();
  const buf = Buffer.from(buffer);

  if (isPdf) {
    if (
      mime &&
      mime !== 'application/pdf' &&
      mime !== 'application/x-pdf' &&
      mime !== 'application/octet-stream'
    ) {
      return `MIME type "${mime}" does not match PDF document format.`;
    }
    const header = buf.subarray(0, 32).toString('latin1').trimStart();
    if (!header.startsWith('%PDF-')) {
      return 'Invalid PDF header: file does not begin with a valid %PDF- signature.';
    }
    return null;
  }

  // Markdown content validation
  if (
    mime &&
    !mime.startsWith('text/') &&
    mime !== 'application/octet-stream' &&
    mime !== 'application/markdown' &&
    mime !== 'application/x-markdown'
  ) {
    return `MIME type "${mime}" does not match Markdown text format.`;
  }

  // Reject binary payloads / spoofed executables / images disguised as .md
  const sample = buf.subarray(0, Math.min(buf.length, 4096));
  if (sample.includes(0)) {
    return 'Binary payload (null bytes detected) rejected for Markdown document.';
  }
  const magic = buf.subarray(0, 8);
  if (
    (magic[0] === 0x4d && magic[1] === 0x5a) || // MZ (PE/EXE)
    (magic[0] === 0x7f && magic[1] === 0x45 && magic[2] === 0x4c && magic[3] === 0x46) || // ELF
    (magic[0] === 0x89 && magic[1] === 0x50 && magic[2] === 0x4e && magic[3] === 0x47) || // PNG
    (magic[0] === 0xff && magic[1] === 0xd8 && magic[2] === 0xff) || // JPEG
    (magic[0] === 0x50 && magic[1] === 0x4b && magic[2] === 0x03 && magic[3] === 0x04) || // ZIP
    buf.subarray(0, 5).toString('latin1') === '%PDF-'
  ) {
    return 'Binary or mismatched file signature rejected for Markdown document.';
  }

  return null;
}

export interface IngestOutcome {
  document: DocumentRecord;
  duplicateOf?: string;
  replacedPrevious?: boolean;
}

export type StreamAskEvent =
  | { type: 'stage'; stage: 'searching' | 'fusing' | 'reranking' | 'generating' | 'validating'; detail: string }
  | {
      type: 'evidence';
      sources: EvidenceSource[];
      retrievalMode: RetrievalMode;
      embeddingEngine: string;
      rerankerInfo: RerankerDescriptor;
      retrievalMs: number;
      rerankingMs: number;
    }
  | { type: 'token'; delta: string }
  | { type: 'complete'; response: AskResponse }
  | { type: 'error'; message: string };

function makeAllowedChunkSet(
  chunks: ChunkMetadata[],
  documentIds?: string[]
): Set<string> | undefined {
  if (!documentIds || documentIds.length === 0) return undefined;
  const docSet = new Set(documentIds);
  const allowed = new Set<string>();
  for (const c of chunks) {
    if (docSet.has(c.documentId)) {
      allowed.add(c.chunkId);
    }
  }
  return allowed;
}

async function ensureDenseEngineAlignment(
  ws: LoadedWorkspace,
  provider: ProviderDetection
): Promise<{ engineUsed: string; fallbackUsed: boolean; fallbackReason?: string }> {
  if (ws.chunks.length === 0) {
    ws.vectorStore.setEngineInfo(provider.activeEmbeddingEngine, ws.vectorStore.getDimension());
    ws.manifest.embeddingEngine = provider.activeEmbeddingEngine;
    ws.manifest.embeddingProvider = provider.activeEmbeddingProvider;
    return { engineUsed: provider.activeEmbeddingEngine, fallbackUsed: false };
  }

  const targetEngine = provider.activeEmbeddingEngine;

  // 1. Check if in-memory vector store already matches active model and chunk count
  if (
    ws.manifest.embeddingEngine === targetEngine &&
    ws.vectorStore.size === ws.chunks.length &&
    ws.vectorStore.getDimension() > 0
  ) {
    return { engineUsed: targetEngine, fallbackUsed: false };
  }

  // 2. Check if a model-isolated vector index already exists on disk for targetEngine
  const cachedIsolatedStore = loadModelIsolatedVectorStore(ws, targetEngine);
  if (cachedIsolatedStore && cachedIsolatedStore.size === ws.chunks.length) {
    ws.vectorStore = cachedIsolatedStore;
    ws.manifest.embeddingEngine = targetEngine;
    ws.manifest.embeddingProvider = provider.activeEmbeddingProvider;
    ws.manifest.embeddingDimension = cachedIsolatedStore.getDimension();
    saveWorkspace(ws);
    return { engineUsed: targetEngine, fallbackUsed: false };
  }

  // 3. Embed chunks cleanly and persist into an isolated model-specific vector index
  const embedRes = await embedTextsWithProvider(
    ws.chunks.map((c) => `${c.section}\n${c.content}`),
    provider
  );
  const dim = embedRes.embeddings[0]?.length || 384;
  const freshStore = new DenseVectorStore(dim, embedRes.engineUsed);
  ws.chunks.forEach((chunk, i) => {
    freshStore.upsert(chunk.chunkId, embedRes.embeddings[i]);
  });
  ws.vectorStore = freshStore;
  saveModelIsolatedVectorStore(
    ws,
    {
      embeddingProvider: embedRes.providerUsed,
      modelIdentifier: embedRes.engineUsed,
      modelRevision: embedRes.modelRevision,
      embeddingDimension: dim,
      createdAt: new Date().toISOString(),
    },
    freshStore
  );
  saveWorkspace(ws);
  return {
    engineUsed: embedRes.engineUsed,
    fallbackUsed: embedRes.fallbackUsed,
    fallbackReason: embedRes.fallbackReason,
  };
}

export async function ingestDocumentsIntoWorkspace(
  workspaceId: string,
  files: IngestFileInput[]
): Promise<{ outcomes: IngestOutcome[]; documents: DocumentRecord[] }> {
  return withWorkspaceLock(workspaceId, async () => {
    const ws = loadWorkspace(workspaceId);
    const provider = await detectProviderStatus();
    const outcomes: IngestOutcome[] = [];

  for (const file of files) {
    const safeName = sanitizeUploadFilename(file.filename);
    const ext = safeName.toLowerCase().split('.').pop() || '';
    const isPdf = ext === 'pdf';
    const isMd = ext === 'md' || ext === 'markdown';

    if (!isPdf && !isMd) {
      const errMsg = `Unsupported file format ".${ext}". Only PDF (.pdf) and Markdown (.md) documents are supported.`;
      outcomes.push({
        document: {
          documentId: `err_${crypto.randomBytes(4).toString('hex')}`,
          documentName: safeName,
          documentType: 'md',
          fileSizeBytes: file.buffer.byteLength,
          pageCount: null,
          chunkCount: 0,
          sourceHash: '',
          uploadedAt: new Date().toISOString(),
          status: 'failed',
          isSample: Boolean(file.isSample),
          warnings: [],
          errorMessage: errMsg,
        },
      });
      appendWorkspaceActivity(workspaceId, {
        type: 'error',
        title: `Upload rejected: ${safeName}`,
        detail: errMsg,
        status: 'error',
      });
      continue;
    }

    if (file.buffer.byteLength === 0) {
      const errMsg = `File "${safeName}" is empty (0 bytes).`;
      outcomes.push({
        document: {
          documentId: `err_${crypto.randomBytes(4).toString('hex')}`,
          documentName: safeName,
          documentType: isPdf ? 'pdf' : 'md',
          fileSizeBytes: 0,
          pageCount: null,
          chunkCount: 0,
          sourceHash: '',
          uploadedAt: new Date().toISOString(),
          status: 'failed',
          isSample: Boolean(file.isSample),
          warnings: [],
          errorMessage: errMsg,
        },
      });
      appendWorkspaceActivity(workspaceId, {
        type: 'error',
        title: `Upload rejected: ${safeName}`,
        detail: errMsg,
        status: 'error',
      });
      continue;
    }

    const mimeOrMagicError = validateUploadContentAndMime(isPdf, file.buffer, file.mimetype);
    if (mimeOrMagicError) {
      outcomes.push({
        document: {
          documentId: `err_${crypto.randomBytes(4).toString('hex')}`,
          documentName: safeName,
          documentType: isPdf ? 'pdf' : 'md',
          fileSizeBytes: file.buffer.byteLength,
          pageCount: null,
          chunkCount: 0,
          sourceHash: '',
          uploadedAt: new Date().toISOString(),
          status: 'failed',
          isSample: Boolean(file.isSample),
          warnings: [],
          errorMessage: mimeOrMagicError,
        },
      });
      appendWorkspaceActivity(workspaceId, {
        type: 'error',
        title: `Upload rejected: ${safeName}`,
        detail: mimeOrMagicError,
        status: 'error',
      });
      continue;
    }

    const rawBuffer = Uint8Array.from(file.buffer);
    const fileSizeBytes = rawBuffer.byteLength;
    const sourceHash = sha256Buffer(rawBuffer);
    const existingSameHash = ws.manifest.documents.find((d) => d.sourceHash === sourceHash);
    if (existingSameHash) {
      outcomes.push({
        document: existingSameHash,
        duplicateOf: existingSameHash.documentName,
      });
      continue;
    }

    // If a file with the same name exists with different content, replace & re-index it cleanly
    const existingSameNameIdx = ws.manifest.documents.findIndex(
      (d) => d.documentName === safeName
    );
    let replacedPrevious = false;
    if (existingSameNameIdx !== -1) {
      const oldDoc = ws.manifest.documents[existingSameNameIdx];
      ws.manifest.documents.splice(existingSameNameIdx, 1);
      ws.chunks = ws.chunks.filter((c) => c.documentId !== oldDoc.documentId);
      deleteRawDocumentBytes(ws, oldDoc.documentId, oldDoc.documentType);
      replacedPrevious = true;
    }

    const docType: DocumentType = isPdf ? 'pdf' : 'md';
    const documentId = `doc_${sourceHash.slice(0, 12)}`;

    try {
      const parsed = isPdf
        ? await parsePdfBuffer(safeName, rawBuffer)
        : parseMarkdownDocument(safeName, Buffer.from(rawBuffer).toString('utf-8'));

      if (parsed.blocks.length === 0) {
        throw new Error(`No text passages could be extracted from "${safeName}".`);
      }

      const newChunks = chunkParsedBlocks({
        documentId,
        documentName: safeName,
        documentType: docType,
        sourceHash,
        isSample: Boolean(file.isSample),
        blocks: parsed.blocks,
        config: {
          targetTokens: ws.settings.chunkSizeTokens,
          overlapTokens: ws.settings.chunkOverlapTokens,
          minTokens: ws.settings.minChunkTokens,
          maxTokens: ws.settings.maxChunkTokens,
        },
      });

      if (newChunks.length === 0) {
        throw new Error(`Chunking produced 0 usable passages for "${safeName}".`);
      }

      const embedRes = await embedTextsWithProvider(
        newChunks.map((c) => `${c.section}\n${c.content}`),
        provider
      );

      if (embedRes.embeddings.length !== newChunks.length) {
        throw new Error('Embedding count mismatch during indexing.');
      }

      const dim = embedRes.embeddings[0]?.length || 384;

      // Never mix vectors from incompatible models or dimensions
      if (
        ws.chunks.length > 0 &&
        (ws.manifest.embeddingEngine !== embedRes.engineUsed ||
          ws.vectorStore.getDimension() !== dim)
      ) {
        const cached = loadModelIsolatedVectorStore(ws, embedRes.engineUsed);
        if (cached && cached.size === ws.chunks.length && cached.getDimension() === dim) {
          ws.vectorStore = cached;
        } else {
          const existingRes = await embedTextsWithProvider(
            ws.chunks.map((c) => `${c.section}\n${c.content}`),
            provider
          );
          if (existingRes.engineUsed !== embedRes.engineUsed) {
            throw new Error(
              `Embedding provider switched mid-ingestion (${embedRes.engineUsed} vs ${existingRes.engineUsed}). Please retry indexing.`
            );
          }
          const rebuiltStore = new DenseVectorStore(dim, existingRes.engineUsed);
          ws.chunks.forEach((c, i) => {
            rebuiltStore.upsert(c.chunkId, existingRes.embeddings[i]);
          });
          ws.vectorStore = rebuiltStore;
        }
      } else if (ws.chunks.length === 0) {
        ws.vectorStore = new DenseVectorStore(dim, embedRes.engineUsed);
      }

      newChunks.forEach((chunk, idx) => {
        ws.vectorStore.upsert(chunk.chunkId, embedRes.embeddings[idx]);
      });

      ws.chunks.push(...newChunks);
      const validIds = new Set(ws.chunks.map((c) => c.chunkId));
      ws.vectorStore.retainOnly(validIds);

      // Rebuild BM25 sparse index across all workspace chunks
      ws.bm25Index = new BM25Index();
      ws.bm25Index.build(ws.chunks);

      if (ws.bm25Index.size !== ws.chunks.length || ws.vectorStore.size !== ws.chunks.length) {
        throw new Error('Dual index integrity verification failed after ingestion.');
      }

      saveRawDocumentBytes(ws, documentId, docType, rawBuffer);

      const warnings = [...parsed.warnings];
      if (embedRes.fallbackUsed && embedRes.fallbackReason) {
        warnings.push(embedRes.fallbackReason);
      }

      const docRecord: DocumentRecord = {
        documentId,
        documentName: safeName,
        documentType: docType,
        fileSizeBytes,
        pageCount: parsed.pageCount,
        chunkCount: newChunks.length,
        sourceHash,
        uploadedAt: new Date().toISOString(),
        status: warnings.length > 0 ? 'warning' : 'indexed',
        isSample: Boolean(file.isSample),
        warnings,
      };

      ws.manifest.documents.push(docRecord);
      ws.manifest.chunkConfig = {
        chunkSizeTokens: ws.settings.chunkSizeTokens,
        chunkOverlapTokens: ws.settings.chunkOverlapTokens,
        minChunkTokens: ws.settings.minChunkTokens,
        maxChunkTokens: ws.settings.maxChunkTokens,
      };
      saveModelIsolatedVectorStore(
        ws,
        {
          embeddingProvider: embedRes.providerUsed,
          modelIdentifier: embedRes.engineUsed,
          modelRevision: embedRes.modelRevision,
          embeddingDimension: dim,
          createdAt: new Date().toISOString(),
        },
        ws.vectorStore
      );
      saveWorkspace(ws);

      appendWorkspaceActivity(workspaceId, {
        type: 'upload',
        title: replacedPrevious ? `Updated ${safeName}` : `Indexed ${safeName}`,
        detail: `${newChunks.length} chunks indexed with ${embedRes.engineUsed} (${dim}d) + Okapi BM25.`,
        status: warnings.length > 0 ? 'warning' : 'success',
      });

      outcomes.push({
        document: docRecord,
        replacedPrevious,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      outcomes.push({
        document: {
          documentId,
          documentName: safeName,
          documentType: docType,
          fileSizeBytes: file.buffer.byteLength,
          pageCount: null,
          chunkCount: 0,
          sourceHash,
          uploadedAt: new Date().toISOString(),
          status: 'failed',
          isSample: Boolean(file.isSample),
          warnings: [],
          errorMessage: msg,
        },
      });
        appendWorkspaceActivity(workspaceId, {
          type: 'error',
          title: `Failed indexing ${safeName}`,
          detail: msg,
          status: 'error',
        });
        incrementMetric('documentsRejected');
      }
    }

    const indexedNow = outcomes.filter((o) => !o.duplicateOf && o.document.status !== 'failed').length;
    if (indexedNow > 0) incrementMetric('documentsIngested', indexedNow);
    const rejectedNow = outcomes.filter((o) => o.document.status === 'failed').length;
    if (rejectedNow > 0) incrementMetric('documentsRejected', rejectedNow);

    return { outcomes, documents: ws.manifest.documents };
  });
}

export async function loadSampleKnowledgeBase(workspaceId: string): Promise<{
  outcomes: IngestOutcome[];
  documents: DocumentRecord[];
}> {
  const pdfBytes = await generateSampleCommissioningPdf();
  return ingestDocumentsIntoWorkspace(workspaceId, [
    {
      filename: 'enterprise_network_installation_manual.md',
      buffer: Buffer.from(SAMPLE_NETWORK_MANUAL_MD, 'utf-8'),
      isSample: true,
    },
    {
      filename: 'corporate_security_policy_manual.md',
      buffer: Buffer.from(SAMPLE_SECURITY_POLICY_MD, 'utf-8'),
      isSample: true,
    },
    {
      filename: 'equipment_commissioning_guide.pdf',
      buffer: pdfBytes,
      isSample: true,
    },
  ]);
}

export async function deleteDocumentFromWorkspace(
  workspaceId: string,
  documentId: string
): Promise<DocumentRecord[]> {
  return withWorkspaceLock(workspaceId, async () => {
    const ws = loadWorkspace(workspaceId);
    const idx = ws.manifest.documents.findIndex((d) => d.documentId === documentId);
    if (idx === -1) {
      return ws.manifest.documents;
    }

    const [removed] = ws.manifest.documents.splice(idx, 1);
    ws.chunks = ws.chunks.filter((c) => c.documentId !== documentId);
    const validIds = new Set(ws.chunks.map((c) => c.chunkId));
    ws.vectorStore.retainOnly(validIds);
    ws.bm25Index = new BM25Index();
    ws.bm25Index.build(ws.chunks);
    deleteRawDocumentBytes(ws, removed.documentId, removed.documentType);

    clearIncompatibleVectorIndexes(ws);
    if (ws.chunks.length > 0 && ws.manifest.embeddingEngine) {
      saveModelIsolatedVectorStore(
        ws,
        {
          embeddingProvider: ws.manifest.embeddingProvider || 'local-projection',
          modelIdentifier: ws.manifest.embeddingEngine,
          modelRevision: '1',
          embeddingDimension: ws.vectorStore.getDimension(),
          createdAt: new Date().toISOString(),
        },
        ws.vectorStore
      );
    }
    saveWorkspace(ws);
    incrementMetric('documentsDeleted');

    appendWorkspaceActivity(workspaceId, {
      type: 'delete',
      title: `Removed ${removed.documentName}`,
      detail: `Updated dual index (${ws.chunks.length} chunks remaining).`,
      status: 'info',
    });

    return ws.manifest.documents;
  });
}

export async function rebuildWorkspaceIndex(workspaceId: string): Promise<{
  documentCount: number;
  chunkCount: number;
  embeddingEngine: string;
}> {
  return withWorkspaceLock(workspaceId, async () => {
    const ws = loadWorkspace(workspaceId);
    const provider = await detectProviderStatus();

    const docsSnapshot = [...ws.manifest.documents];
    const rebuiltDocs: DocumentRecord[] = [];
    const rebuiltChunks: ChunkMetadata[] = [];

    for (const doc of docsSnapshot) {
      const raw = readRawDocumentBytes(ws, doc.documentId, doc.documentType);
      if (!raw) {
        rebuiltDocs.push({
          ...doc,
          status: 'failed',
          errorMessage: 'Original source bytes not found on disk during rebuild.',
        });
        continue;
      }

      const parsed =
        doc.documentType === 'pdf'
          ? await parsePdfBuffer(doc.documentName, raw)
          : parseMarkdownDocument(doc.documentName, raw.toString('utf-8'));

      const docChunks = chunkParsedBlocks({
        documentId: doc.documentId,
        documentName: doc.documentName,
        documentType: doc.documentType,
        sourceHash: doc.sourceHash,
        isSample: doc.isSample,
        blocks: parsed.blocks,
        config: {
          targetTokens: ws.settings.chunkSizeTokens,
          overlapTokens: ws.settings.chunkOverlapTokens,
          minTokens: ws.settings.minChunkTokens,
          maxTokens: ws.settings.maxChunkTokens,
        },
      });

      rebuiltChunks.push(...docChunks);
      rebuiltDocs.push({
        ...doc,
        pageCount: parsed.pageCount,
        chunkCount: docChunks.length,
        status: parsed.warnings.length > 0 ? 'warning' : 'indexed',
        warnings: parsed.warnings,
        errorMessage: undefined,
      });
    }

    const embedRes = await embedTextsWithProvider(
      rebuiltChunks.map((c) => `${c.section}\n${c.content}`),
      provider
    );
    const dim = embedRes.embeddings[0]?.length || 384;
    const newVectorStore = new DenseVectorStore(dim, embedRes.engineUsed);
    rebuiltChunks.forEach((chunk, i) => {
      newVectorStore.upsert(chunk.chunkId, embedRes.embeddings[i]);
    });

    const newBm25 = new BM25Index();
    newBm25.build(rebuiltChunks);

    clearIncompatibleVectorIndexes(ws);
    ws.manifest.documents = rebuiltDocs;
    ws.manifest.chunkConfig = {
      chunkSizeTokens: ws.settings.chunkSizeTokens,
      chunkOverlapTokens: ws.settings.chunkOverlapTokens,
      minChunkTokens: ws.settings.minChunkTokens,
      maxChunkTokens: ws.settings.maxChunkTokens,
    };
    ws.chunks = rebuiltChunks;
    ws.vectorStore = newVectorStore;
    ws.bm25Index = newBm25;

    saveModelIsolatedVectorStore(
      ws,
      {
        embeddingProvider: embedRes.providerUsed,
        modelIdentifier: embedRes.engineUsed,
        modelRevision: embedRes.modelRevision,
        embeddingDimension: dim,
        createdAt: new Date().toISOString(),
      },
      newVectorStore
    );
    saveWorkspace(ws);

    appendWorkspaceActivity(workspaceId, {
      type: 'reindex',
      title: 'Rebuilt dual workspace index',
      detail: `${rebuiltDocs.length} docs · ${rebuiltChunks.length} chunks · ${embedRes.engineUsed} (${dim}d).`,
      status: embedRes.fallbackUsed ? 'warning' : 'success',
    });

    return {
      documentCount: rebuiltDocs.length,
      chunkCount: rebuiltChunks.length,
      embeddingEngine: embedRes.engineUsed,
    };
  });
}

export async function reindexSingleDocument(
  workspaceId: string,
  documentId: string
): Promise<DocumentRecord[]> {
  const preCheck = loadWorkspace(workspaceId);
  const doc = preCheck.manifest.documents.find((d) => d.documentId === documentId);
  if (!doc) {
    throw new NotFoundError('Document not found.');
  }
  const raw = readRawDocumentBytes(preCheck, doc.documentId, doc.documentType);
  if (!raw) {
    throw new Error('Original source file bytes are unavailable for re-indexing.');
  }

  await withWorkspaceLock(workspaceId, async () => {
    const ws = loadWorkspace(workspaceId);
    ws.manifest.documents = ws.manifest.documents.filter((d) => d.documentId !== documentId);
    ws.chunks = ws.chunks.filter((c) => c.documentId !== documentId);
    saveWorkspace(ws);
  });

  const result = await ingestDocumentsIntoWorkspace(workspaceId, [
    {
      filename: doc.documentName,
      buffer: raw,
      isSample: doc.isSample,
    },
  ]);
  return result.documents;
}

export function getDocumentChunks(
  workspaceId: string,
  documentId: string
): { document: DocumentRecord; chunks: ChunkMetadata[] } {
  const ws = loadWorkspace(workspaceId);
  const document = ws.manifest.documents.find((d) => d.documentId === documentId);
  if (!document) {
    throw new NotFoundError('Document not found in workspace.');
  }
  const chunks = ws.chunks
    .filter((c) => c.documentId === documentId)
    .sort((a, b) => a.chunkIndex - b.chunkIndex);
  return { document, chunks };
}

export async function executeRetrievalStrategy(params: {
  ws: LoadedWorkspace;
  query: string;
  mode: RetrievalMode;
  provider: ProviderDetection;
  documentIds?: string[];
  topKCandidates?: number;
  finalContextSize?: number;
  rrfK?: number;
  useProviderReranker?: boolean;
  precomputedQueryVector?: { vector: number[]; engineUsed: string };
  skipAlignmentCheck?: boolean;
}): Promise<{
  candidates: RetrievalCandidate[];
  denseHitsCount: number;
  bm25HitsCount: number;
  retrievalMs: number;
  rerankingMs: number;
  rerankerEngine: string;
  rerankerInfo: RerankerDescriptor;
  embeddingEngineUsed: string;
}> {
  const { ws, query, mode, provider } = params;
  const topK = params.topKCandidates ?? ws.settings.topKCandidates;
  const topN = params.finalContextSize ?? ws.settings.finalContextSize;
  const rrfK = params.rrfK ?? ws.settings.rrfK;
  const allowedChunkIds = makeAllowedChunkSet(ws.chunks, params.documentIds);
  const chunkMap = new Map(ws.chunks.map((c) => [c.chunkId, c]));

  const t0 = performance.now();

  let denseHits: VectorSearchHit[] = [];
  let bm25Hits: BM25SearchHit[] = [];
  let embeddingEngineUsed = ws.manifest.embeddingEngine || provider.activeEmbeddingEngine;

  if (mode === 'dense' || mode === 'hybrid' || mode === 'hybrid_reranked') {
    if (!params.skipAlignmentCheck) {
      const alignment = await ensureDenseEngineAlignment(ws, provider);
      embeddingEngineUsed = alignment.engineUsed;
    } else {
      embeddingEngineUsed = ws.vectorStore.getEmbeddingEngine();
    }

    if (params.precomputedQueryVector) {
      if (
        params.precomputedQueryVector.engineUsed !== ws.vectorStore.getEmbeddingEngine() ||
        params.precomputedQueryVector.vector.length !== ws.vectorStore.getDimension()
      ) {
        const alignedFallback = await ensureDenseEngineAlignment(ws, {
          ...provider,
          activeLlmProvider: 'unavailable',
          activeEmbeddingEngine: params.precomputedQueryVector.engineUsed,
          activeEmbeddingProvider: 'local-projection',
        });
        embeddingEngineUsed = alignedFallback.engineUsed;
      }
      if (
        params.precomputedQueryVector.engineUsed === ws.vectorStore.getEmbeddingEngine() &&
        params.precomputedQueryVector.vector.length === ws.vectorStore.getDimension()
      ) {
        denseHits = ws.vectorStore.search(
          params.precomputedQueryVector.vector,
          topK,
          allowedChunkIds
        );
      }
    } else {
      const queryEmbed = await embedTextsWithProvider([query], provider);
      // Guarantee query vector space strictly matches stored vector space; if remote
      // embedding fell back to local 384d projection, switch to the isolated local index.
      if (queryEmbed.engineUsed !== ws.vectorStore.getEmbeddingEngine()) {
        const fallbackProvider: ProviderDetection = {
          ...provider,
          activeLlmProvider: 'unavailable',
          activeEmbeddingEngine: queryEmbed.engineUsed,
          activeEmbeddingProvider: queryEmbed.providerUsed,
        };
        const alignedFallback = await ensureDenseEngineAlignment(ws, fallbackProvider);
        embeddingEngineUsed = alignedFallback.engineUsed;
        const qVec = queryEmbed.embeddings[0] ?? [];
        if (qVec.length === ws.vectorStore.getDimension()) {
          denseHits = ws.vectorStore.search(qVec, topK, allowedChunkIds);
        }
      } else {
        const qVec = queryEmbed.embeddings[0] ?? [];
        if (qVec.length === ws.vectorStore.getDimension()) {
          denseHits = ws.vectorStore.search(qVec, topK, allowedChunkIds);
        }
      }
    }
  }

  if (mode === 'bm25' || mode === 'hybrid' || mode === 'hybrid_reranked') {
    bm25Hits = ws.bm25Index.search(query, topK, allowedChunkIds);
  }

  const tRetrievalEnd = performance.now();
  const retrievalMs = Number((tRetrievalEnd - t0).toFixed(2));

  if (mode === 'dense') {
    const candidates: RetrievalCandidate[] = denseHits
      .slice(0, topN)
      .map((h, idx) => {
        const chunk = chunkMap.get(h.chunkId)!;
        return {
          chunk,
          denseRank: h.rank,
          denseScore: h.score,
          bm25Rank: null,
          bm25Score: null,
          rrfScore: Number((1 / (rrfK + h.rank)).toFixed(6)),
          rerankerScore: null,
          finalRank: idx + 1,
        };
      })
      .filter((c) => Boolean(c.chunk));

    return {
      candidates,
      denseHitsCount: denseHits.length,
      bm25HitsCount: 0,
      retrievalMs,
      rerankingMs: 0,
      rerankerEngine: 'none',
      rerankerInfo: buildRerankerDescriptor('none'),
      embeddingEngineUsed,
    };
  }

  if (mode === 'bm25') {
    const candidates: RetrievalCandidate[] = bm25Hits
      .slice(0, topN)
      .map((h, idx) => {
        const chunk = chunkMap.get(h.chunkId)!;
        return {
          chunk,
          denseRank: null,
          denseScore: null,
          bm25Rank: h.rank,
          bm25Score: h.score,
          matchedTerms: h.matchedTerms,
          rrfScore: Number((1 / (rrfK + h.rank)).toFixed(6)),
          rerankerScore: null,
          finalRank: idx + 1,
        };
      })
      .filter((c) => Boolean(c.chunk));

    return {
      candidates,
      denseHitsCount: 0,
      bm25HitsCount: bm25Hits.length,
      retrievalMs,
      rerankingMs: 0,
      rerankerEngine: 'none',
      rerankerInfo: buildRerankerDescriptor('none'),
      embeddingEngineUsed,
    };
  }

  const fused = reciprocalRankFusion({
    denseHits,
    bm25Hits,
    chunkMap,
    k: rrfK,
    topK,
  });

  if (mode === 'hybrid' || !ws.settings.enableReranker) {
    const finalList = fused.slice(0, topN).map((c, idx) => ({
      ...c,
      finalRank: idx + 1,
    }));
    return {
      candidates: finalList,
      denseHitsCount: denseHits.length,
      bm25HitsCount: bm25Hits.length,
      retrievalMs,
      rerankingMs: 0,
      rerankerEngine: 'none',
      rerankerInfo: buildRerankerDescriptor('none'),
      embeddingEngineUsed,
    };
  }

  const tRerankStart = performance.now();
  const rerankProvider =
    params.useProviderReranker === false
      ? { ...provider, activeLlmProvider: 'unavailable' as const }
      : provider;
  const { reranked, engineUsed, rerankerInfo } = await rerankWithProvider({
    query,
    candidates: fused,
    topN,
    providerStatus: rerankProvider,
  });
  const rerankingMs = Number((performance.now() - tRerankStart).toFixed(2));

  return {
    candidates: reranked,
    denseHitsCount: denseHits.length,
    bm25HitsCount: bm25Hits.length,
    retrievalMs,
    rerankingMs,
    rerankerEngine: engineUsed,
    rerankerInfo,
    embeddingEngineUsed,
  };
}

function mapCandidatesToSources(candidates: RetrievalCandidate[]): EvidenceSource[] {
  return candidates.map((cand, idx) => ({
    citationId: `S${idx + 1}`,
    chunkId: cand.chunk.chunkId,
    documentId: cand.chunk.documentId,
    documentName: cand.chunk.documentName,
    documentType: cand.chunk.documentType,
    section: cand.chunk.section,
    pageStart: cand.chunk.pageStart,
    pageEnd: cand.chunk.pageEnd,
    content: cand.chunk.content,
    denseRank: cand.denseRank,
    denseScore: cand.denseScore,
    bm25Rank: cand.bm25Rank,
    bm25Score: cand.bm25Score,
    matchedTerms: cand.matchedTerms,
    rrfScore: cand.rrfScore,
    rerankerScore: cand.rerankerScore,
    isSample: cand.chunk.isSample,
  }));
}

export async function inspectRetrievalPipeline(params: {
  workspaceId: string;
  query: string;
  documentIds?: string[];
}): Promise<InspectionResponse> {
  const ws = loadWorkspace(params.workspaceId);
  const provider = await detectProviderStatus();
  const topK = ws.settings.topKCandidates;
  const topN = ws.settings.finalContextSize;
  const rrfK = ws.settings.rrfK;
  const allowedChunkIds = makeAllowedChunkSet(ws.chunks, params.documentIds);
  const chunkMap = new Map(ws.chunks.map((c) => [c.chunkId, c]));

  const alignment = await ensureDenseEngineAlignment(ws, provider);
  let activeInspectionEmbeddingEngine = alignment.engineUsed;

  const t0 = performance.now();
  const queryEmbed = await embedTextsWithProvider([params.query], provider);
  if (queryEmbed.engineUsed !== ws.vectorStore.getEmbeddingEngine()) {
    const fallbackProvider: ProviderDetection = {
      ...provider,
      activeLlmProvider: 'unavailable',
      activeEmbeddingEngine: queryEmbed.engineUsed,
      activeEmbeddingProvider: queryEmbed.providerUsed,
    };
    const fallbackAlignment = await ensureDenseEngineAlignment(ws, fallbackProvider);
    activeInspectionEmbeddingEngine = fallbackAlignment.engineUsed;
  }
  const qVec = queryEmbed.embeddings[0] ?? [];
  const denseHits =
    qVec.length === ws.vectorStore.getDimension()
      ? ws.vectorStore.search(qVec, topK, allowedChunkIds)
      : [];
  const denseMs = Number((performance.now() - t0).toFixed(2));

  const t1 = performance.now();
  const bm25Hits = ws.bm25Index.search(params.query, topK, allowedChunkIds);
  const bm25Ms = Number((performance.now() - t1).toFixed(2));

  const t2 = performance.now();
  const hybridRrfResults = reciprocalRankFusion({
    denseHits,
    bm25Hits,
    chunkMap,
    k: rrfK,
    topK,
  });
  const rrfMs = Number((performance.now() - t2).toFixed(2));

  const t3 = performance.now();
  const { reranked, engineUsed, rerankerInfo } = await rerankWithProvider({
    query: params.query,
    candidates: hybridRrfResults,
    topN,
    providerStatus: provider,
  });
  const rerankMs = Number((performance.now() - t3).toFixed(2));

  const denseResults: RetrievalCandidate[] = denseHits
    .map((h) => ({
      chunk: chunkMap.get(h.chunkId)!,
      denseRank: h.rank,
      denseScore: h.score,
      bm25Rank: null,
      bm25Score: null,
      rrfScore: Number((1 / (rrfK + h.rank)).toFixed(6)),
      rerankerScore: null,
      finalRank: h.rank,
    }))
    .filter((c) => Boolean(c.chunk));

  const bm25Results: RetrievalCandidate[] = bm25Hits
    .map((h) => ({
      chunk: chunkMap.get(h.chunkId)!,
      denseRank: null,
      denseScore: null,
      bm25Rank: h.rank,
      bm25Score: h.score,
      matchedTerms: h.matchedTerms,
      rrfScore: Number((1 / (rrfK + h.rank)).toFixed(6)),
      rerankerScore: null,
      finalRank: h.rank,
    }))
    .filter((c) => Boolean(c.chunk));

  return {
    query: params.query,
    embeddingEngine: activeInspectionEmbeddingEngine,
    rerankerEngine: engineUsed,
    rerankerInfo,
    denseResults,
    bm25Results,
    hybridRrfResults,
    rerankedResults: reranked,
    timings: {
      denseMs,
      bm25Ms,
      rrfMs,
      rerankMs,
    },
  };
}

function buildEmptyCorpusResponse(
  mode: RetrievalMode,
  provider: ProviderDetection,
  ws: LoadedWorkspace,
  totalStart: number
): AskResponse {
  return {
    answer: ABSTENTION_MESSAGE,
    abstained: true,
    generationAvailable: provider.generationAvailable,
    generationProvider: provider.activeLlmProvider,
    retrievalMode: mode,
    embeddingEngine: ws.manifest.embeddingEngine || provider.activeEmbeddingEngine,
    rerankerEngine: 'none',
    rerankerInfo: buildRerankerDescriptor('none'),
    sources: [],
    validation: {
      isValid: true,
      citedIds: [],
      validCitedIds: [],
      unknownCitedIds: [],
      uncitedSubstantiveSentences: [],
      unsupportedNumbers: [],
      citationCoverage: 1,
      abstained: true,
      warnings: ['Knowledge base has no indexed documents yet.'],
    },
    timings: {
      retrievalMs: 0,
      rerankingMs: 0,
      generationMs: 0,
      totalMs: Number((performance.now() - totalStart).toFixed(2)),
    },
    suggestedFollowUpTerms: ['Upload a PDF or Markdown manual', 'Load the sample knowledge base'],
  };
}

const ANAPHORIC_FOLLOWUP_RE =
  /\b(it|its|that|this|they|them|their|those|these|same|above|previous|former|latter|instead|else|otherwise)\b/i;

const ELLIPTICAL_CONTINUATION_RE = /^(and|or|also|what about|how about)\b/i;

export function buildContextualRetrievalQuery(
  question: string,
  history?: Array<{ question: string; answer: string }>
): string {
  const lastQuestion = history?.slice(-1)[0]?.question?.trim();
  if (!lastQuestion) return question;

  const trimmed = question.trim();
  const words = trimmed.split(/\s+/).filter(Boolean);
  const hasAnaphora = ANAPHORIC_FOLLOWUP_RE.test(trimmed);
  const isEllipticalFollowUp =
    words.length <= 2 || (words.length <= 6 && ELLIPTICAL_CONTINUATION_RE.test(trimmed));

  return hasAnaphora || isEllipticalFollowUp ? `${trimmed} ${lastQuestion}` : question;
}

export async function askDocuments(params: {
  workspaceId: string;
  question: string;
  retrievalMode?: RetrievalMode;
  documentIds?: string[];
  history?: Array<{ question: string; answer: string }>;
  evaluateFaithfulness?: boolean;
}): Promise<AskResponse> {
  const totalStart = performance.now();
  const ws = loadWorkspace(params.workspaceId);
  const provider = await detectProviderStatus();
  const mode = params.retrievalMode ?? ws.settings.defaultRetrievalMode;
  incrementMetric('queriesExecuted');

  if (ws.chunks.length === 0) {
    return buildEmptyCorpusResponse(mode, provider, ws, totalStart);
  }

  const retrievalQuery = buildContextualRetrievalQuery(params.question, params.history);

  const retrieval = await executeRetrievalStrategy({
    ws,
    query: retrievalQuery,
    mode,
    provider,
    documentIds: params.documentIds,
  });

  const sources = mapCandidatesToSources(retrieval.candidates);

  const genStart = performance.now();
  const genResult = await generateGroundedAnswerWithProvider({
    question: params.question,
    history: params.history ?? [],
    sources,
    providerStatus: provider,
  });
  const generationMs = Number((performance.now() - genStart).toFixed(2));
  recordQueryLatencies({
    retrievalMs: retrieval.retrievalMs,
    rerankingMs: retrieval.rerankingMs,
    generationMs: genResult.available ? generationMs : undefined,
  });

  if (!genResult.available) {
    incrementMetric('providerErrors');
    if (genResult.errorCategory === 'quota_exhausted' || genResult.errorCategory === 'rate_limited') {
      incrementMetric('quotaErrors');
    }
    return {
      answer: '',
      abstained: false,
      generationAvailable: false,
      generationProvider: genResult.providerLabel,
      generationError: genResult.error,
      preservedEvidenceMessage: GENERATION_UNAVAILABLE_EVIDENCE_PRESERVED,
      retrievalMode: mode,
      embeddingEngine: retrieval.embeddingEngineUsed,
      rerankerEngine: retrieval.rerankerEngine,
      rerankerInfo: retrieval.rerankerInfo,
      sources,
      validation: {
        isValid: false,
        citedIds: [],
        validCitedIds: [],
        unknownCitedIds: [],
        uncitedSubstantiveSentences: [],
        unsupportedNumbers: [],
        citationCoverage: 0,
        abstained: false,
        warnings: [genResult.error || GENERATION_UNAVAILABLE_EVIDENCE_PRESERVED],
      },
      timings: {
        retrievalMs: retrieval.retrievalMs,
        rerankingMs: retrieval.rerankingMs,
        generationMs,
        totalMs: Number((performance.now() - totalStart).toFixed(2)),
      },
    };
  }

  let validation = validateAnswerCitations(genResult.answer, sources);

  let finalAnswer = genResult.answer;
  if (validation.unknownCitedIds.length > 0 && provider.generationAvailable) {
    incrementMetric('citationRepairsTriggered');
    const repairResult = await generateGroundedAnswerWithProvider({
      question: `${params.question}\n\n[Strict validation note: Only cite identifiers from ${sources.map((s) => s.citationId).join(', ')}. Do not invent any other citation ID.]`,
      history: [],
      sources,
      providerStatus: provider,
    });
    if (repairResult.available && repairResult.answer) {
      const repairedValidation = validateAnswerCitations(repairResult.answer, sources);
      if (repairedValidation.unknownCitedIds.length <= validation.unknownCitedIds.length) {
        finalAnswer = repairResult.answer;
        validation = repairedValidation;
      }
    }
  }

  if (validation.abstained) {
    incrementMetric('abstentionsTriggered');
  }

  const shouldJudge = params.evaluateFaithfulness ?? process.env.ENABLE_FAITHFULNESS_ON_ASK === 'true';
  const faithfulness = shouldJudge
    ? await evaluateFaithfulnessWithJudge({
        question: params.question,
        answer: finalAnswer,
        sources,
        providerStatus: provider,
        generationProviderLabel: genResult.providerLabel,
      })
    : undefined;

  const suggestedFollowUpTerms = validation.abstained
    ? Array.from(
        new Set(
          tokenizeTechnicalText(params.question)
            .filter((t) => t.length >= 3)
            .slice(0, 4)
        )
      )
    : undefined;

  appendWorkspaceActivity(params.workspaceId, {
    type: 'ask',
    title: validation.abstained ? 'Abstained (insufficient evidence)' : 'Answered grounded query',
    detail: `"${params.question.slice(0, 72)}" · ${sources.length} sources · ${validation.validCitedIds.length} valid citations`,
    status: validation.isValid ? 'success' : 'warning',
  });

  return {
    answer: finalAnswer,
    abstained: validation.abstained,
    generationAvailable: true,
    generationProvider: genResult.providerLabel,
    retrievalMode: mode,
    embeddingEngine: retrieval.embeddingEngineUsed,
    rerankerEngine: retrieval.rerankerEngine,
    rerankerInfo: retrieval.rerankerInfo,
    sources,
    validation,
    faithfulness,
    timings: {
      retrievalMs: retrieval.retrievalMs,
      rerankingMs: retrieval.rerankingMs,
      generationMs,
      totalMs: Number((performance.now() - totalStart).toFixed(2)),
    },
    suggestedFollowUpTerms,
  };
}

export async function streamAskDocuments(params: {
  workspaceId: string;
  question: string;
  retrievalMode?: RetrievalMode;
  documentIds?: string[];
  history?: Array<{ question: string; answer: string }>;
  signal?: AbortSignal;
  emit: (event: StreamAskEvent) => void;
}): Promise<void> {
  const totalStart = performance.now();
  const { emit, signal } = params;
  const ws = loadWorkspace(params.workspaceId);
  const provider = await detectProviderStatus();
  const mode = params.retrievalMode ?? ws.settings.defaultRetrievalMode;

  if (ws.chunks.length === 0) {
    const emptyRes = buildEmptyCorpusResponse(mode, provider, ws, totalStart);
    emit({ type: 'complete', response: emptyRes });
    return;
  }

  emit({
    type: 'stage',
    stage: 'searching',
    detail:
      mode === 'dense'
        ? 'Searching dense vector index...'
        : mode === 'bm25'
          ? 'Searching sparse Okapi BM25 index...'
          : 'Searching dense vector and Okapi BM25 sparse indexes...',
  });

  const retrievalQuery = buildContextualRetrievalQuery(params.question, params.history);

  const retrieval = await executeRetrievalStrategy({
    ws,
    query: retrievalQuery,
    mode,
    provider,
    documentIds: params.documentIds,
  });

  if (signal?.aborted) return;

  if (mode === 'hybrid' || mode === 'hybrid_reranked') {
    emit({
      type: 'stage',
      stage: mode === 'hybrid_reranked' ? 'reranking' : 'fusing',
      detail:
        mode === 'hybrid_reranked'
          ? `Fused ${retrieval.denseHitsCount} dense + ${retrieval.bm25HitsCount} BM25 hits; scored top ${retrieval.candidates.length} via ${retrieval.rerankerInfo.engine}`
          : `Fused ${retrieval.denseHitsCount} dense + ${retrieval.bm25HitsCount} BM25 hits via RRF (k=${ws.settings.rrfK})`,
    });
  }

  const sources = mapCandidatesToSources(retrieval.candidates);
  emit({
    type: 'evidence',
    sources,
    retrievalMode: mode,
    embeddingEngine: retrieval.embeddingEngineUsed,
    rerankerInfo: retrieval.rerankerInfo,
    retrievalMs: retrieval.retrievalMs,
    rerankingMs: retrieval.rerankingMs,
  });

  emit({
    type: 'stage',
    stage: 'generating',
    detail: provider.generationAvailable
      ? `Generating grounded response via ${provider.activeLlmModel}...`
      : 'LLM generation unavailable — returning retrieved evidence passages.',
  });

  const genStart = performance.now();
  let firstTokenAt: number | null = null;
  incrementMetric('queriesExecuted');
  const genResult = await streamGroundedAnswerWithProvider({
    question: params.question,
    history: params.history ?? [],
    sources,
    providerStatus: provider,
    signal,
    onToken: (delta) => {
      if (firstTokenAt === null) {
        firstTokenAt = performance.now();
      }
      emit({ type: 'token', delta });
    },
  });
  const generationMs = Number((performance.now() - genStart).toFixed(2));
  const ttftMs = firstTokenAt !== null ? Number((firstTokenAt - genStart).toFixed(2)) : undefined;

  if (signal?.aborted) {
    incrementMetric('streamsCancelled');
    return;
  }

  recordQueryLatencies({
    retrievalMs: retrieval.retrievalMs,
    rerankingMs: retrieval.rerankingMs,
    generationMs: genResult.available ? generationMs : undefined,
    ttftMs,
  });

  if (!genResult.available) {
    incrementMetric('providerErrors');
    if (genResult.errorCategory === 'quota_exhausted' || genResult.errorCategory === 'rate_limited') {
      incrementMetric('quotaErrors');
    }
    emit({
      type: 'complete',
      response: {
        answer: '',
        abstained: false,
        generationAvailable: false,
        generationProvider: genResult.providerLabel,
        generationError: genResult.error,
        preservedEvidenceMessage: GENERATION_UNAVAILABLE_EVIDENCE_PRESERVED,
        retrievalMode: mode,
        embeddingEngine: retrieval.embeddingEngineUsed,
        rerankerEngine: retrieval.rerankerEngine,
        rerankerInfo: retrieval.rerankerInfo,
        sources,
        validation: {
          isValid: false,
          citedIds: [],
          validCitedIds: [],
          unknownCitedIds: [],
          uncitedSubstantiveSentences: [],
          unsupportedNumbers: [],
          citationCoverage: 0,
          abstained: false,
          warnings: [genResult.error || GENERATION_UNAVAILABLE_EVIDENCE_PRESERVED],
        },
        timings: {
          retrievalMs: retrieval.retrievalMs,
          rerankingMs: retrieval.rerankingMs,
          generationMs,
          totalMs: Number((performance.now() - totalStart).toFixed(2)),
        },
      },
    });
    return;
  }

  emit({
    type: 'stage',
    stage: 'validating',
    detail: 'Validating inline citations, numerical grounding, and abstention...',
  });

  let finalAnswer = genResult.answer;
  let validation = validateAnswerCitations(finalAnswer, sources);

  if (validation.unknownCitedIds.length > 0 && provider.generationAvailable) {
    incrementMetric('citationRepairsTriggered');
    const repairResult = await generateGroundedAnswerWithProvider({
      question: `${params.question}\n\n[Strict validation note: Only cite identifiers from ${sources.map((s) => s.citationId).join(', ')}. Do not invent any other citation ID.]`,
      history: [],
      sources,
      providerStatus: provider,
    });
    if (repairResult.available && repairResult.answer) {
      const repairedValidation = validateAnswerCitations(repairResult.answer, sources);
      if (repairedValidation.unknownCitedIds.length <= validation.unknownCitedIds.length) {
        finalAnswer = repairResult.answer;
        validation = repairedValidation;
      }
    }
  }

  if (validation.abstained) {
    incrementMetric('abstentionsTriggered');
  }

  const shouldJudge = process.env.ENABLE_FAITHFULNESS_ON_ASK === 'true';
  const faithfulness = shouldJudge
    ? await evaluateFaithfulnessWithJudge({
        question: params.question,
        answer: finalAnswer,
        sources,
        providerStatus: provider,
        generationProviderLabel: genResult.providerLabel,
      })
    : undefined;

  const suggestedFollowUpTerms = validation.abstained
    ? Array.from(
        new Set(
          tokenizeTechnicalText(params.question)
            .filter((t) => t.length >= 3)
            .slice(0, 4)
        )
      )
    : undefined;

  appendWorkspaceActivity(params.workspaceId, {
    type: 'ask',
    title: validation.abstained ? 'Abstained (insufficient evidence)' : 'Answered grounded query',
    detail: `"${params.question.slice(0, 72)}" · ${sources.length} sources · ${validation.validCitedIds.length} valid citations`,
    status: validation.isValid ? 'success' : 'warning',
  });

  emit({
    type: 'complete',
    response: {
      answer: finalAnswer,
      abstained: validation.abstained,
      generationAvailable: true,
      generationProvider: genResult.providerLabel,
      retrievalMode: mode,
      embeddingEngine: retrieval.embeddingEngineUsed,
      rerankerEngine: retrieval.rerankerEngine,
      rerankerInfo: retrieval.rerankerInfo,
      sources,
      validation,
      faithfulness,
      timings: {
        retrievalMs: retrieval.retrievalMs,
        rerankingMs: retrieval.rerankingMs,
        generationMs,
        totalMs: Number((performance.now() - totalStart).toFixed(2)),
      },
      suggestedFollowUpTerms,
    },
  });
}

export async function getProviderAndIndexStatus(
  workspaceId: string,
  preloadedWs?: LoadedWorkspace
): Promise<ProviderStatus> {
  const ws = preloadedWs ?? loadWorkspace(workspaceId);
  const provider = await detectProviderStatus();

  const chunkConfigChanged =
    ws.chunks.length > 0 &&
    (ws.manifest.chunkConfig.chunkSizeTokens !== ws.settings.chunkSizeTokens ||
      ws.manifest.chunkConfig.chunkOverlapTokens !== ws.settings.chunkOverlapTokens);

  const engineMismatch =
    ws.chunks.length > 0 &&
    ws.manifest.embeddingEngine !== null &&
    ws.manifest.embeddingEngine !== provider.activeEmbeddingEngine;

  const needsRebuild = !ws.compatible || chunkConfigChanged || engineMismatch;
  let rebuildReason = ws.compatibilityError;
  if (!rebuildReason && chunkConfigChanged) {
    rebuildReason = 'Chunking settings changed since documents were last indexed.';
  } else if (!rebuildReason && engineMismatch) {
    rebuildReason = `Active embedding engine (${provider.activeEmbeddingEngine}) differs from stored index (${ws.manifest.embeddingEngine}).`;
  }

  return {
    activeEmbeddingEngine: provider.activeEmbeddingEngine,
    activeEmbeddingProvider: provider.activeEmbeddingProvider,
    activeRerankerEngine: provider.activeRerankerEngine,
    rerankerInfo: provider.rerankerInfo,
    activeLlmProvider: provider.activeLlmProvider,
    activeLlmModel: provider.activeLlmModel,
    generationStatus: provider.generationStatus,
    generationAvailable: provider.generationAvailable,
    faithfulnessJudgeAvailable: provider.faithfulnessJudgeAvailable,
    faithfulnessJudgeModel: provider.faithfulnessJudgeModel,
    sameFamilyJudgeBias: provider.sameFamilyJudgeBias,
    ocrPolicy: provider.ocrPolicy,
    providerReason: provider.providerReason,
    supportedProviders: provider.supportedProviders,
    indexHealth: {
      indexVersion: ws.manifest.indexVersion || INDEX_SCHEMA_VERSION,
      compatible: ws.compatible,
      documentCount: ws.manifest.documents.length,
      chunkCount: ws.chunks.length,
      embeddingDimension: ws.vectorStore.getDimension(),
      embeddingEngineOnDisk: ws.manifest.embeddingEngine,
      availableVectorIndexes: Object.values(ws.manifest.vectorIndexes ?? {}),
      needsRebuild,
      rebuildReason,
    },
    workspaceLifecycle: {
      state: ws.lifecycleState,
      message: ws.lifecycleMessage,
      recoveredArtifacts: ws.recoveredArtifacts,
    },
    storageHealth: getStorageDiagnostics(),
  };
}

export async function updateWorkspaceSettings(
  workspaceId: string,
  partial: Partial<AppSettings>
): Promise<AppSettings> {
  return withWorkspaceLock(workspaceId, async () => {
    const ws = loadWorkspace(workspaceId);
    ws.settings = {
      ...ws.settings,
      ...partial,
      chunkSizeTokens: Math.max(200, Math.min(2000, partial.chunkSizeTokens ?? ws.settings.chunkSizeTokens)),
      chunkOverlapTokens: Math.max(0, Math.min(500, partial.chunkOverlapTokens ?? ws.settings.chunkOverlapTokens)),
      topKCandidates: Math.max(5, Math.min(50, partial.topKCandidates ?? ws.settings.topKCandidates)),
      rrfK: Math.max(1, Math.min(200, partial.rrfK ?? ws.settings.rrfK)),
      finalContextSize: Math.max(2, Math.min(12, partial.finalContextSize ?? ws.settings.finalContextSize)),
    };
    saveWorkspace(ws);
    return ws.settings;
  });
}

export async function evaluateAnswerFaithfulness(params: {
  question: string;
  answer: string;
  sources: EvidenceSource[];
  generationProviderLabel?: string;
  expectedAbstention?: boolean | null;
}) {
  const provider = await detectProviderStatus();
  return evaluateFaithfulnessWithJudge({
    ...params,
    providerStatus: provider,
  });
}

export async function runComparativeBenchmark(params: {
  workspaceId: string;
  includeGenerationEval?: boolean;
  dataset?: 'standard' | 'expanded';
}): Promise<BenchmarkReport> {
  incrementMetric('benchmarksRun');
  const dataset =
    params.dataset === 'expanded' ? EXPANDED_100_EVALUATION_DATASET : SAMPLE_EVALUATION_DATASET;
  const datasetLabel =
    params.dataset === 'expanded'
      ? `synthetic-tech-policy-expanded (${dataset.length} questions)`
      : `synthetic-tech-policy-v2 (${dataset.length} questions)`;

  const ws = loadWorkspace(params.workspaceId);
  const provider = await detectProviderStatus();

  const sampleNames = new Set([
    'enterprise_network_installation_manual.md',
    'corporate_security_policy_manual.md',
    'equipment_commissioning_guide.pdf',
  ]);
  const presentNames = new Set(ws.manifest.documents.map((d) => d.documentName));
  if (!Array.from(sampleNames).every((name) => presentNames.has(name))) {
    await loadSampleKnowledgeBase(params.workspaceId);
  }

  const refreshedWs = loadWorkspace(params.workspaceId);
  let alignment = await ensureDenseEngineAlignment(refreshedWs, provider);

  const batchQueryEmbed = await embedTextsWithProvider(
    dataset.map((q) => q.question),
    provider
  );
  if (batchQueryEmbed.engineUsed !== alignment.engineUsed) {
    alignment = await ensureDenseEngineAlignment(refreshedWs, {
      ...provider,
      activeLlmProvider: 'unavailable',
      activeEmbeddingEngine: batchQueryEmbed.engineUsed,
      activeEmbeddingProvider: batchQueryEmbed.providerUsed,
    });
  }
  const precomputedQueryMap = new Map<string, { vector: number[]; engineUsed: string }>();
  dataset.forEach((q, idx) => {
    const vec = batchQueryEmbed.embeddings[idx];
    if (vec && vec.length > 0) {
      precomputedQueryMap.set(q.id, {
        vector: vec,
        engineUsed: batchQueryEmbed.engineUsed,
      });
    }
  });

  const resolvedGroundTruth = new Map<string, string[]>();
  for (const q of dataset) {
    const matchedIds = new Set<string>();
    for (const anchor of q.groundTruthAnchors) {
      const targetLower = anchor.anchorSubstring.toLowerCase();
      for (const chunk of refreshedWs.chunks) {
        if (
          chunk.documentName === anchor.documentName &&
          chunk.content.toLowerCase().includes(targetLower)
        ) {
          matchedIds.add(chunk.chunkId);
        }
      }
    }
    resolvedGroundTruth.set(q.id, Array.from(matchedIds));
  }

  const runEvalGen = Boolean(params.includeGenerationEval && provider.generationAvailable);
  // Allow genuine local/remote neural cross-encoder reranking even during IR-only benchmarks!
  const activeRerankerDescriptor =
    provider.rerankerInfo.mode === 'neural_cross_encoder' || runEvalGen
      ? provider.rerankerInfo
      : buildRerankerDescriptor('local-cross-feature-scorer');

  const configs: Array<{
    id: BenchmarkConfigId;
    label: string;
    mode: RetrievalMode;
    retrievalMethod: string;
    rerankingMethod: string;
    rerankerMode: BenchmarkConfigSummary['rerankerMode'];
  }> = [
    {
      id: 'A_DENSE',
      label: 'Config A · Dense Vector',
      mode: 'dense',
      retrievalMethod: 'Cosine Vector Search',
      rerankingMethod: 'None',
      rerankerMode: 'none',
    },
    {
      id: 'B_BM25',
      label: 'Config B · Sparse BM25',
      mode: 'bm25',
      retrievalMethod: 'Okapi BM25',
      rerankingMethod: 'None',
      rerankerMode: 'none',
    },
    {
      id: 'C_HYBRID_RRF',
      label: 'Config C · Hybrid RRF',
      mode: 'hybrid',
      retrievalMethod: `Dense + BM25 (RRF k=${refreshedWs.settings.rrfK})`,
      rerankingMethod: 'None',
      rerankerMode: 'none',
    },
    {
      id: 'D_HYBRID_RERANK',
      label: 'Config D · Hybrid RRF + Rerank',
      mode: 'hybrid_reranked',
      retrievalMethod: `Dense + BM25 (RRF k=${refreshedWs.settings.rrfK})`,
      rerankingMethod: activeRerankerDescriptor.engine,
      rerankerMode: activeRerankerDescriptor.mode,
    },
  ];

  const summaries: BenchmarkConfigSummary[] = [];
  const perQuestionByConfig = {} as Record<BenchmarkConfigId, QuestionEvalResult[]>;

  for (const cfg of configs) {
    const questionResults: QuestionEvalResult[] = [];
    const retrievalLatencies: number[] = [];
    const rerankLatencies: number[] = [];
    const genLatencies: number[] = [];
    const citationValidities: number[] = [];
    const citationCoverages: number[] = [];
    const unsupportedClaimRates: number[] = [];
    const abstentionChecks: number[] = [];
    const faithfulnessScores: number[] = [];

    for (const q of dataset) {
      const relevantIds = resolvedGroundTruth.get(q.id) ?? [];

      const retrieval = await executeRetrievalStrategy({
        ws: refreshedWs,
        query: q.question,
        mode: cfg.mode,
        provider,
        topKCandidates: refreshedWs.settings.topKCandidates,
        finalContextSize: 10,
        useProviderReranker:
          provider.rerankerInfo.mode === 'neural_cross_encoder' || runEvalGen,
        precomputedQueryVector: precomputedQueryMap.get(q.id),
        skipAlignmentCheck: true,
      });

      const retrievedIds = retrieval.candidates.map((c) => c.chunk.chunkId);
      retrievalLatencies.push(retrieval.retrievalMs);
      rerankLatencies.push(retrieval.rerankingMs);

      const recallAt3 = q.expectedAbstention ? 0 : computeRecallAtK(retrievedIds, relevantIds, 3);
      const recallAt5 = q.expectedAbstention ? 0 : computeRecallAtK(retrievedIds, relevantIds, 5);
      const recallAt10 = q.expectedAbstention ? 0 : computeRecallAtK(retrievedIds, relevantIds, 10);
      const hitRateAt3 = q.expectedAbstention ? 0 : computeHitRateAtK(retrievedIds, relevantIds, 3);
      const hitRateAt5 = q.expectedAbstention ? 0 : computeHitRateAtK(retrievedIds, relevantIds, 5);
      const hitRateAt10 = q.expectedAbstention ? 0 : computeHitRateAtK(retrievedIds, relevantIds, 10);
      const mrr = q.expectedAbstention ? 0 : computeMRR(retrievedIds, relevantIds);
      const ndcgAt5 = q.expectedAbstention ? 0 : computeNDCGAtK(retrievedIds, relevantIds, 5);
      const ndcgAt10 = q.expectedAbstention ? 0 : computeNDCGAtK(retrievedIds, relevantIds, 10);

      let citationValidity: number | null = null;
      let citationCoverage: number | null = null;
      let faithfulnessScore: number | null = null;
      let faithfulnessRationale: string | undefined;
      let abstentionCorrect: boolean | null = null;
      let answerPreview: string | undefined;

      if (runEvalGen) {
        const contextSources = mapCandidatesToSources(
          retrieval.candidates.slice(0, refreshedWs.settings.finalContextSize)
        );

        const tGen = performance.now();
        const gen = await generateGroundedAnswerWithProvider({
          question: q.question,
          history: [],
          sources: contextSources,
          providerStatus: provider,
        });
        genLatencies.push(Number((performance.now() - tGen).toFixed(2)));

        if (gen.available && gen.answer) {
          const val = validateAnswerCitations(gen.answer, contextSources);
          citationValidity =
            val.unknownCitedIds.length === 0 &&
            val.unsupportedNumbers.length === 0 &&
            (val.abstained || val.validCitedIds.length > 0)
              ? 1
              : 0;
          citationCoverage = val.citationCoverage;
          abstentionCorrect = val.abstained === q.expectedAbstention;
          citationValidities.push(citationValidity);
          citationCoverages.push(citationCoverage);
          abstentionChecks.push(abstentionCorrect ? 1 : 0);
          unsupportedClaimRates.push(
            val.unsupportedNumbers.length > 0 || val.uncitedSubstantiveSentences.length > 0 ? 1 : 0
          );
          answerPreview = gen.answer.slice(0, 220);

          const judge = await evaluateFaithfulnessWithJudge({
            question: q.question,
            answer: gen.answer,
            sources: contextSources,
            providerStatus: provider,
            generationProviderLabel: gen.providerLabel,
            expectedAbstention: q.expectedAbstention,
          });
          if (judge.available && judge.score !== null) {
            faithfulnessScore = judge.score;
            faithfulnessRationale = judge.rationale;
            faithfulnessScores.push(judge.score);
            if (judge.unsupportedClaims.length > 0 || judge.contradictions.length > 0) {
              unsupportedClaimRates[unsupportedClaimRates.length - 1] = 1;
            }
          }
        }
      }

      questionResults.push({
        questionId: q.id,
        question: q.question,
        category: q.category,
        expectedAbstention: q.expectedAbstention,
        relevantChunkIds: relevantIds,
        retrievedChunkIds: retrievedIds,
        recallAt3,
        recallAt5,
        recallAt10,
        hitRateAt3,
        hitRateAt5,
        hitRateAt10,
        mrr,
        ndcgAt5,
        ndcgAt10,
        latencyMs: Number((retrieval.retrievalMs + retrieval.rerankingMs).toFixed(2)),
        citationValidity,
        citationCoverage,
        faithfulnessScore,
        faithfulnessRationale,
        abstentionCorrect,
        answerPreview,
      });
    }

    const answerable = questionResults.filter((r) => !r.expectedAbstention);
    perQuestionByConfig[cfg.id] = questionResults;

    summaries.push({
      configId: cfg.id,
      label: cfg.label,
      retrievalMethod: cfg.retrievalMethod,
      rerankingMethod: cfg.rerankingMethod,
      rerankerMode: cfg.rerankerMode,
      questionCount: questionResults.length,
      answerableQuestionCount: answerable.length,
      recallAt3: averageNumbers(answerable.map((r) => r.recallAt3)),
      recallAt5: averageNumbers(answerable.map((r) => r.recallAt5)),
      recallAt10: averageNumbers(answerable.map((r) => r.recallAt10)),
      hitRateAt3: averageNumbers(answerable.map((r) => r.hitRateAt3)),
      hitRateAt5: averageNumbers(answerable.map((r) => r.hitRateAt5)),
      hitRateAt10: averageNumbers(answerable.map((r) => r.hitRateAt10)),
      mrr: averageNumbers(answerable.map((r) => r.mrr)),
      ndcgAt5: averageNumbers(answerable.map((r) => r.ndcgAt5)),
      ndcgAt10: averageNumbers(answerable.map((r) => r.ndcgAt10)),
      avgRetrievalLatencyMs: averageNumbers(retrievalLatencies),
      avgRerankingLatencyMs: averageNumbers(rerankLatencies),
      avgGenerationLatencyMs: genLatencies.length > 0 ? averageNumbers(genLatencies) : null,
      citationValidityRate:
        citationValidities.length > 0 ? averageNumbers(citationValidities) : null,
      citationCoverageRate:
        citationCoverages.length > 0 ? averageNumbers(citationCoverages) : null,
      unsupportedClaimRate:
        unsupportedClaimRates.length > 0 ? averageNumbers(unsupportedClaimRates) : null,
      abstentionAccuracy:
        abstentionChecks.length > 0 ? averageNumbers(abstentionChecks) : null,
      faithfulnessEstimate:
        faithfulnessScores.length > 0 ? averageNumbers(faithfulnessScores) : null,
      faithfulnessNote:
        faithfulnessScores.length > 0
          ? `LLM-based estimate via ${provider.activeLlmModel} claim-decomposition judge (not an absolute proof).`
          : 'Unavailable — run with active LLM judge credentials to evaluate semantic faithfulness.',
    });
  }

  const report: BenchmarkReport = {
    reportId: `bench_${Date.now()}`,
    executedAt: new Date().toISOString(),
    datasetVersion: datasetLabel,
    embeddingEngine: alignment.engineUsed,
    rerankerEngine: activeRerankerDescriptor.engine,
    rerankerInfo: activeRerankerDescriptor,
    judgeModel: runEvalGen && provider.faithfulnessJudgeAvailable ? provider.activeLlmModel : null,
    faithfulnessEvaluated: runEvalGen && summaries.some((s) => s.faithfulnessEstimate !== null),
    configuration: {
      topKCandidates: refreshedWs.settings.topKCandidates,
      rrfK: refreshedWs.settings.rrfK,
      finalContextSize: refreshedWs.settings.finalContextSize,
      chunkSizeTokens: refreshedWs.settings.chunkSizeTokens,
      chunkOverlapTokens: refreshedWs.settings.chunkOverlapTokens,
    },
    summaries,
    perQuestionByConfig,
  };

  await withWorkspaceLock(params.workspaceId, async () => {
    saveBenchmarkReport(refreshedWs, report);
    const hybridSummary = summaries.find((s) => s.configId === 'D_HYBRID_RERANK');
    appendWorkspaceActivity(params.workspaceId, {
      type: 'benchmark',
      title: `Completed ${dataset.length}-question benchmark`,
      detail: hybridSummary
        ? `Config D Recall@10 ${(hybridSummary.recallAt10 * 100).toFixed(1)}% · MRR ${hybridSummary.mrr.toFixed(3)} · ${alignment.engineUsed}`
        : 'Comparative evaluation saved.',
      status: 'success',
    });
  });

  return report;
}
