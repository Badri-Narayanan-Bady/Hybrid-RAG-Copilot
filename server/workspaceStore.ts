import crypto from 'crypto';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { BM25Index, type BM25SerializedIndex } from '../src/rag/bm25.ts';
import { DEFAULT_CHUNKER_CONFIG } from '../src/rag/chunker.ts';
import type {
  ActivityEvent,
  AppSettings,
  BenchmarkReport,
  ChunkMetadata,
  DocumentRecord,
  StorageHealthDiagnostics,
  VectorIndexMetadata,
  WorkspaceLifecycleState,
} from '../src/rag/types.ts';
import { DenseVectorStore, type SerializedVectorStore } from '../src/rag/vectorStore.ts';
import {
  atomicWriteFileSyncImpl,
  LocalDurableStorageAdapter,
  type WorkspaceStorageAdapter,
} from './storageAdapter.ts';

export const INDEX_SCHEMA_VERSION = '2.0.0';
export const BACKUP_FORMAT_VERSION = '1.0.0';

export class StorageUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'StorageUnavailableError';
  }
}

export class NotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'NotFoundError';
  }
}

function isDirectoryWritableSync(dirPath: string): boolean {
  try {
    fs.mkdirSync(dirPath, { recursive: true });
    const probe = path.join(dirPath, `.write_probe_${process.pid}_${crypto.randomBytes(3).toString('hex')}`);
    fs.writeFileSync(probe, 'ok', 'utf-8');
    fs.unlinkSync(probe);
    return true;
  } catch {
    return false;
  }
}

export function isServerlessEphemeralRuntime(): boolean {
  return Boolean(
    process.env.VERCEL ||
      process.env.VERCEL_ENV ||
      process.env.AWS_LAMBDA_FUNCTION_NAME ||
      process.env.FUNCTION_TARGET
  );
}

export function getStorageRoot(): string {
  const custom = process.env.WORKSPACE_STORAGE_ROOT?.trim();
  if (custom) {
    return path.resolve(custom);
  }
  if (isServerlessEphemeralRuntime()) {
    return path.join(os.tmpdir(), 'hybrid-rag-workspaces');
  }
  const cwdStorage = path.resolve(process.cwd(), 'storage', 'workspaces');
  if (!isDirectoryWritableSync(cwdStorage)) {
    const tmpFallback = path.join(os.tmpdir(), 'hybrid-rag-workspaces');
    if (isDirectoryWritableSync(tmpFallback)) {
      return tmpFallback;
    }
  }
  return cwdStorage;
}

export const storageAdapter: WorkspaceStorageAdapter = new LocalDurableStorageAdapter(getStorageRoot);

export function verifyStorageHealth(): { writable: boolean; reason?: string } {
  return storageAdapter.verifyHealth();
}

export function getStorageDiagnostics(): StorageHealthDiagnostics {
  return storageAdapter.getDiagnostics();
}

export function getSystemStorageDir(): string {
  const root = getStorageRoot();
  const sysDir = path.resolve(root, '_system');
  try {
    storageAdapter.ensureDir(sysDir);
  } catch (err) {
    throw new StorageUnavailableError(
      `System storage directory is unavailable (${err instanceof Error ? err.message : 'unwritable'}).`
    );
  }
  return sysDir;
}

export interface WorkspaceManifest {
  indexVersion: string;
  workspaceId: string;
  embeddingEngine: string | null;
  embeddingProvider: string | null;
  embeddingDimension: number;
  vectorIndexes: Record<string, VectorIndexMetadata>;
  chunkConfig: {
    chunkSizeTokens: number;
    chunkOverlapTokens: number;
    minChunkTokens: number;
    maxChunkTokens: number;
  };
  documents: DocumentRecord[];
  updatedAt: string;
}

export interface WorkspaceAcl {
  workspaceId: string;
  ownerUserId: string | null;
  visibility: 'private' | 'shared';
  members: Record<string, 'owner' | 'member' | 'readonly'>;
  createdAt: string;
  updatedAt: string;
}

export interface LoadedWorkspace {
  workspaceId: string;
  dir: string;
  manifest: WorkspaceManifest;
  settings: AppSettings;
  chunks: ChunkMetadata[];
  vectorStore: DenseVectorStore;
  bm25Index: BM25Index;
  latestBenchmark: BenchmarkReport | null;
  benchmarkHistory: BenchmarkReport[];
  activities: ActivityEvent[];
  compatible: boolean;
  compatibilityError?: string;
  lifecycleState: WorkspaceLifecycleState;
  lifecycleMessage?: string;
  recoveredArtifacts?: string[];
  restoredExisting?: boolean;
}

export interface WorkspaceBackupBundle {
  backupVersion: string;
  exportedAt: string;
  workspaceId: string;
  includesSecrets: false;
  bundleSha256: string;
  manifest: WorkspaceManifest;
  settings: AppSettings;
  chunks: ChunkMetadata[];
  bm25: BM25SerializedIndex;
  vectorIndexes: Record<string, SerializedVectorStore>;
  documents: Array<{
    documentId: string;
    documentType: 'pdf' | 'md';
    sha256: string;
    contentBase64: string;
  }>;
  benchmarkHistory: BenchmarkReport[];
  activities: ActivityEvent[];
}

export function sanitizeWorkspaceId(rawId: string | undefined | null): string {
  const candidate = (rawId ?? '').trim();
  if (/^[a-zA-Z0-9_-]{8,64}$/.test(candidate) && candidate !== '_system') {
    return candidate;
  }
  return 'default_workspace';
}

export function sanitizeUploadFilename(filename: string): string {
  const withoutDirs = filename.split(/[\\/]/).pop() ?? '';
  const base = path.basename(withoutDirs).replace(/[^a-zA-Z0-9._-]/g, '_');
  if (!base || base === '.' || base === '..') {
    return `document_${Date.now()}.txt`;
  }
  return base.slice(0, 120);
}

export function sanitizeModelKey(modelIdentifier: string): string {
  return modelIdentifier.replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 80) || 'default_model';
}

export function assertPathConfined(baseDir: string, targetPath: string): string {
  const resolvedBase = path.resolve(baseDir);
  const resolvedTarget = path.resolve(targetPath);
  if (!resolvedTarget.startsWith(resolvedBase + path.sep) && resolvedTarget !== resolvedBase) {
    throw new Error('Path traversal attempt blocked.');
  }
  return resolvedTarget;
}

/**
 * Crash-safe atomic file write:
 * writes to a sibling temporary file, fsyncs descriptor to storage,
 * and atomically renames over destination.
 */
export function atomicWriteFileSync(targetPath: string, data: Uint8Array | string): void {
  atomicWriteFileSyncImpl(targetPath, data);
}

function cleanupOrphanTempFiles(dirPath: string): void {
  if (!fs.existsSync(dirPath)) return;
  for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
    const full = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      cleanupOrphanTempFiles(full);
    } else if (entry.isFile() && /\.tmp\.\d+\.[a-f0-9]+$/i.test(entry.name)) {
      try {
        fs.unlinkSync(full);
      } catch {
        // ignore active temp file from another process
      }
    }
  }
}

// Per-workspace FIFO async mutex queue
const workspaceLockQueues = new Map<string, Promise<void>>();
let activeLockCount = 0;

export function getActiveWorkspaceLockCount(): number {
  return activeLockCount;
}

export async function withWorkspaceLock<T>(
  workspaceId: string,
  fn: () => Promise<T> | T
): Promise<T> {
  const safeId = sanitizeWorkspaceId(workspaceId);
  const previous = workspaceLockQueues.get(safeId) ?? Promise.resolve();
  let releaseCurrent!: () => void;
  const current = new Promise<void>((resolve) => {
    releaseCurrent = resolve;
  });
  const chained = previous.then(() => current);
  workspaceLockQueues.set(safeId, chained);

  await previous;
  activeLockCount += 1;
  try {
    return await fn();
  } finally {
    activeLockCount -= 1;
    releaseCurrent();
    if (workspaceLockQueues.get(safeId) === chained) {
      workspaceLockQueues.delete(safeId);
    }
  }
}

export async function waitForActiveWorkspaceLocks(timeoutMs = 5000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (workspaceLockQueues.size > 0 && Date.now() < deadline) {
    await Promise.allSettled(Array.from(workspaceLockQueues.values()));
  }
}

export function defaultSettings(): AppSettings {
  const envChunk = Number(process.env.CHUNK_SIZE_TOKENS) || DEFAULT_CHUNKER_CONFIG.targetTokens;
  const envOverlap = Number(process.env.CHUNK_OVERLAP_TOKENS) || DEFAULT_CHUNKER_CONFIG.overlapTokens;
  const envTopK = Number(process.env.TOP_K_CANDIDATES) || 20;
  const envRrfK = Number(process.env.RRF_K) || 60;
  const envFinalContext = Number(process.env.FINAL_CONTEXT_SIZE) || 6;

  return {
    chunkSizeTokens: Math.max(200, Math.min(2000, envChunk)),
    chunkOverlapTokens: Math.max(0, Math.min(500, envOverlap)),
    minChunkTokens: DEFAULT_CHUNKER_CONFIG.minTokens,
    maxChunkTokens: Math.max(envChunk + 200, DEFAULT_CHUNKER_CONFIG.maxTokens),
    topKCandidates: Math.max(5, Math.min(50, envTopK)),
    rrfK: Math.max(1, Math.min(200, envRrfK)),
    finalContextSize: Math.max(2, Math.min(12, envFinalContext)),
    defaultRetrievalMode: 'hybrid_reranked',
    enableReranker: true,
  };
}

function getWorkspaceDir(workspaceId: string): string {
  const safeId = sanitizeWorkspaceId(workspaceId);
  const storageRoot = getStorageRoot();
  try {
    fs.mkdirSync(storageRoot, { recursive: true });
    const dir = assertPathConfined(storageRoot, path.join(storageRoot, safeId));
    fs.mkdirSync(dir, { recursive: true });
    fs.mkdirSync(assertPathConfined(dir, path.join(dir, 'documents')), { recursive: true });
    fs.mkdirSync(assertPathConfined(dir, path.join(dir, 'vector_indexes')), { recursive: true });
    return dir;
  } catch (err) {
    if (err instanceof Error && /Path traversal/i.test(err.message)) {
      throw err;
    }
    throw new StorageUnavailableError(
      `Workspace storage directory is unavailable (${err instanceof Error ? err.message : 'unwritable'}).`
    );
  }
}

export function workspaceExists(workspaceId: string): boolean {
  const safeId = sanitizeWorkspaceId(workspaceId);
  const storageRoot = getStorageRoot();
  const dir = assertPathConfined(storageRoot, path.join(storageRoot, safeId));
  return fs.existsSync(dir);
}

export function getWorkspaceAcl(workspaceId: string, createIfMissing = true): WorkspaceAcl {
  const safeId = sanitizeWorkspaceId(workspaceId);
  const storageRoot = getStorageRoot();
  const dir = createIfMissing
    ? getWorkspaceDir(safeId)
    : assertPathConfined(storageRoot, path.join(storageRoot, safeId));
  const aclPath = assertPathConfined(dir, path.join(dir, 'acl.json'));
  if (fs.existsSync(aclPath)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(aclPath, 'utf-8')) as Partial<WorkspaceAcl>;
      return {
        workspaceId: safeId,
        ownerUserId: typeof parsed.ownerUserId === 'string' ? parsed.ownerUserId : null,
        visibility: parsed.visibility === 'shared' ? 'shared' : 'private',
        members: parsed.members && typeof parsed.members === 'object' ? parsed.members : {},
        createdAt: parsed.createdAt || new Date().toISOString(),
        updatedAt: parsed.updatedAt || new Date().toISOString(),
      };
    } catch {
      quarantineCorruptFile(aclPath);
    }
  }
  const now = new Date().toISOString();
  const fresh: WorkspaceAcl = {
    workspaceId: safeId,
    ownerUserId: null,
    visibility: 'private',
    members: {},
    createdAt: now,
    updatedAt: now,
  };
  if (createIfMissing) {
    atomicWriteFileSync(aclPath, JSON.stringify(fresh, null, 2));
  }
  return fresh;
}

export function saveWorkspaceAcl(acl: WorkspaceAcl): WorkspaceAcl {
  const dir = getWorkspaceDir(acl.workspaceId);
  const aclPath = assertPathConfined(dir, path.join(dir, 'acl.json'));
  const updated: WorkspaceAcl = {
    ...acl,
    updatedAt: new Date().toISOString(),
  };
  atomicWriteFileSync(aclPath, JSON.stringify(updated, null, 2));
  return updated;
}

export function sha256Buffer(data: Uint8Array | string): string {
  return crypto.createHash('sha256').update(data).digest('hex');
}

function getModelVectorFilePath(dir: string, modelIdentifier: string): string {
  const indexesDir = assertPathConfined(dir, path.join(dir, 'vector_indexes'));
  const fileName = `vectors_${sanitizeModelKey(modelIdentifier)}.json`;
  return assertPathConfined(indexesDir, path.join(indexesDir, fileName));
}

export function loadModelIsolatedVectorStore(
  ws: LoadedWorkspace,
  modelIdentifier: string
): DenseVectorStore | null {
  const targetPath = getModelVectorFilePath(ws.dir, modelIdentifier);
  if (!fs.existsSync(targetPath)) return null;
  try {
    const raw = JSON.parse(fs.readFileSync(targetPath, 'utf-8')) as SerializedVectorStore;
    const store = DenseVectorStore.deserialize(raw);
    if (store.size === ws.chunks.length) {
      return store;
    }
    return null;
  } catch {
    return null;
  }
}

export function saveModelIsolatedVectorStore(
  ws: LoadedWorkspace,
  meta: Omit<VectorIndexMetadata, 'indexVersion' | 'normalization' | 'chunkCount' | 'chunkConfig'>,
  store: DenseVectorStore
): void {
  const targetPath = getModelVectorFilePath(ws.dir, meta.modelIdentifier);
  atomicWriteFileSync(targetPath, JSON.stringify(store.serialize()));

  ws.manifest.vectorIndexes[meta.modelIdentifier] = {
    indexVersion: INDEX_SCHEMA_VERSION,
    embeddingProvider: meta.embeddingProvider,
    modelIdentifier: meta.modelIdentifier,
    modelRevision: meta.modelRevision,
    embeddingDimension: meta.embeddingDimension,
    normalization: 'L2',
    createdAt: meta.createdAt,
    chunkCount: store.size,
    chunkConfig: { ...ws.manifest.chunkConfig },
  };
  ws.manifest.embeddingEngine = meta.modelIdentifier;
  ws.manifest.embeddingProvider = meta.embeddingProvider;
  ws.manifest.embeddingDimension = meta.embeddingDimension;
}

function quarantineCorruptFile(filePath: string): void {
  if (!fs.existsSync(filePath)) return;
  try {
    const backupPath = `${filePath}.corrupt.${Date.now()}`;
    fs.renameSync(filePath, backupPath);
  } catch {
    // ignore quarantine errors
  }
}

export function loadWorkspace(workspaceId: string): LoadedWorkspace {
  const safeId = sanitizeWorkspaceId(workspaceId);
  const health = verifyStorageHealth();
  if (!health.writable) {
    throw new StorageUnavailableError(
      `Persistent workspace storage is currently unavailable (${health.reason || 'unwritable'}).`
    );
  }

  const dir = getWorkspaceDir(safeId);
  cleanupOrphanTempFiles(dir);

  const settingsPath = assertPathConfined(dir, path.join(dir, 'settings.json'));
  const manifestPath = assertPathConfined(dir, path.join(dir, 'manifest.json'));
  const chunksPath = assertPathConfined(dir, path.join(dir, 'chunks.json'));
  const legacyVectorsPath = assertPathConfined(dir, path.join(dir, 'vectors.json'));
  const bm25Path = assertPathConfined(dir, path.join(dir, 'bm25.json'));
  const benchmarkPath = assertPathConfined(dir, path.join(dir, 'latest_benchmark.json'));
  const benchmarkHistoryPath = assertPathConfined(dir, path.join(dir, 'benchmark_history.json'));
  const activityPath = assertPathConfined(dir, path.join(dir, 'activity.json'));

  const restoredExisting = fs.existsSync(manifestPath);
  const recoveredArtifacts: string[] = [];

  let settings = defaultSettings();
  if (fs.existsSync(settingsPath)) {
    try {
      settings = { ...settings, ...JSON.parse(fs.readFileSync(settingsPath, 'utf-8')) };
    } catch {
      quarantineCorruptFile(settingsPath);
      atomicWriteFileSync(settingsPath, JSON.stringify(settings, null, 2));
      recoveredArtifacts.push('settings.json (reset corrupt settings)');
    }
  }

  let manifest: WorkspaceManifest = {
    indexVersion: INDEX_SCHEMA_VERSION,
    workspaceId: safeId,
    embeddingEngine: null,
    embeddingProvider: null,
    embeddingDimension: 384,
    vectorIndexes: {},
    chunkConfig: {
      chunkSizeTokens: settings.chunkSizeTokens,
      chunkOverlapTokens: settings.chunkOverlapTokens,
      minChunkTokens: settings.minChunkTokens,
      maxChunkTokens: settings.maxChunkTokens,
    },
    documents: [],
    updatedAt: new Date().toISOString(),
  };

  let compatible = true;
  let compatibilityError: string | undefined;

  if (fs.existsSync(manifestPath)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(manifestPath, 'utf-8')) as Partial<WorkspaceManifest>;
      manifest = {
        ...manifest,
        ...parsed,
        workspaceId: safeId,
        vectorIndexes: parsed.vectorIndexes ?? {},
        documents: Array.isArray(parsed.documents) ? parsed.documents : [],
      };
      if (parsed.indexVersion && parsed.indexVersion !== INDEX_SCHEMA_VERSION && parsed.indexVersion !== '1.0.0') {
        compatible = false;
        compatibilityError = `Index version mismatch (found ${parsed.indexVersion}, expected ${INDEX_SCHEMA_VERSION}). Rebuild index required.`;
      }
    } catch {
      quarantineCorruptFile(manifestPath);
      compatible = false;
      compatibilityError = 'Corrupted workspace manifest backed up and safely re-initialized. Rebuild index if documents were previously indexed.';
      recoveredArtifacts.push('manifest.json (quarantined & re-initialized)');
    }
  }

  let chunks: ChunkMetadata[] = [];
  if (fs.existsSync(chunksPath)) {
    try {
      const parsedChunks = JSON.parse(fs.readFileSync(chunksPath, 'utf-8'));
      chunks = Array.isArray(parsedChunks) ? (parsedChunks as ChunkMetadata[]) : [];
    } catch {
      quarantineCorruptFile(chunksPath);
      compatible = false;
      compatibilityError = 'Corrupted chunk metadata backed up safely. Rebuild index required.';
      recoveredArtifacts.push('chunks.json (quarantined)');
    }
  }

  let vectorStore = new DenseVectorStore(manifest.embeddingDimension || 384);
  if (manifest.embeddingEngine) {
    const modelPath = getModelVectorFilePath(dir, manifest.embeddingEngine);
    if (fs.existsSync(modelPath)) {
      try {
        const rawVec = JSON.parse(fs.readFileSync(modelPath, 'utf-8')) as SerializedVectorStore;
        vectorStore = DenseVectorStore.deserialize(rawVec);
      } catch {
        quarantineCorruptFile(modelPath);
        compatible = false;
        compatibilityError = 'Model-isolated dense vector index was corrupted and quarantined. Rebuild index required.';
        recoveredArtifacts.push('vector_index (quarantined)');
      }
    } else if (fs.existsSync(legacyVectorsPath)) {
      try {
        const rawVec = JSON.parse(fs.readFileSync(legacyVectorsPath, 'utf-8')) as SerializedVectorStore;
        vectorStore = DenseVectorStore.deserialize(rawVec);
      } catch {
        compatible = false;
        compatibilityError = 'Dense vector index is corrupted. Rebuild index required.';
      }
    }
  }

  let bm25Index = new BM25Index();
  let bm25NeedsRebuild = false;
  if (fs.existsSync(bm25Path)) {
    try {
      const rawBm25 = JSON.parse(fs.readFileSync(bm25Path, 'utf-8')) as BM25SerializedIndex;
      bm25Index = BM25Index.deserialize(rawBm25);
    } catch {
      quarantineCorruptFile(bm25Path);
      bm25NeedsRebuild = true;
    }
  } else if (chunks.length > 0) {
    bm25NeedsRebuild = true;
  }

  if (bm25NeedsRebuild && chunks.length > 0) {
    bm25Index = new BM25Index();
    bm25Index.build(chunks);
    atomicWriteFileSync(bm25Path, JSON.stringify(bm25Index.serialize()));
    recoveredArtifacts.push('bm25.json (reconstructed from chunks)');
  }

  if (
    compatible &&
    chunks.length > 0 &&
    (vectorStore.size !== chunks.length || bm25Index.size !== chunks.length)
  ) {
    compatible = false;
    compatibilityError = `Index count mismatch (chunks=${chunks.length}, vectors=${vectorStore.size}, bm25=${bm25Index.size}). Rebuild index recommended.`;
  }

  let latestBenchmark: BenchmarkReport | null = null;
  if (fs.existsSync(benchmarkPath)) {
    try {
      latestBenchmark = JSON.parse(fs.readFileSync(benchmarkPath, 'utf-8')) as BenchmarkReport;
    } catch {
      latestBenchmark = null;
    }
  }

  let benchmarkHistory: BenchmarkReport[] = [];
  if (fs.existsSync(benchmarkHistoryPath)) {
    try {
      benchmarkHistory = JSON.parse(fs.readFileSync(benchmarkHistoryPath, 'utf-8')) as BenchmarkReport[];
    } catch {
      benchmarkHistory = latestBenchmark ? [latestBenchmark] : [];
    }
  } else if (latestBenchmark) {
    benchmarkHistory = [latestBenchmark];
  }

  let activities: ActivityEvent[] = [];
  if (fs.existsSync(activityPath)) {
    try {
      activities = JSON.parse(fs.readFileSync(activityPath, 'utf-8')) as ActivityEvent[];
    } catch {
      activities = [];
    }
  }

  const lifecycleState: WorkspaceLifecycleState = !compatible
    ? 'DEGRADED'
    : recoveredArtifacts.length > 0
      ? 'RECOVERING'
      : 'READY';

  const lifecycleMessage = !compatible
    ? compatibilityError
    : recoveredArtifacts.length > 0
      ? `Safely recovered workspace artifacts: ${recoveredArtifacts.join(', ')}.`
      : restoredExisting
        ? 'Restored existing workspace state.'
        : 'Initialized new workspace cleanly.';

  return {
    workspaceId: safeId,
    dir,
    manifest,
    settings,
    chunks,
    vectorStore,
    bm25Index,
    latestBenchmark,
    benchmarkHistory,
    activities,
    compatible,
    compatibilityError,
    lifecycleState,
    lifecycleMessage,
    recoveredArtifacts,
    restoredExisting,
  };
}

/**
 * Idempotent, locked workspace initialization entrypoint.
 * Persists initial baseline files atomically on first creation so reloads
 * cleanly restore the exact workspace state, and recovers safely from
 * interrupted or corrupted index artifacts without losing stored documents.
 */
export async function initializeWorkspace(workspaceId: string): Promise<LoadedWorkspace> {
  return withWorkspaceLock(workspaceId, () => {
    const ws = loadWorkspace(workspaceId);
    const manifestPath = assertPathConfined(ws.dir, path.join(ws.dir, 'manifest.json'));
    const settingsPath = assertPathConfined(ws.dir, path.join(ws.dir, 'settings.json'));
    const chunksPath = assertPathConfined(ws.dir, path.join(ws.dir, 'chunks.json'));
    const bm25Path = assertPathConfined(ws.dir, path.join(ws.dir, 'bm25.json'));

    if (!fs.existsSync(settingsPath)) {
      atomicWriteFileSync(settingsPath, JSON.stringify(ws.settings, null, 2));
    }
    if (!fs.existsSync(chunksPath)) {
      atomicWriteFileSync(chunksPath, JSON.stringify(ws.chunks));
    }
    if (!fs.existsSync(bm25Path)) {
      atomicWriteFileSync(bm25Path, JSON.stringify(ws.bm25Index.serialize()));
    }
    if (!fs.existsSync(manifestPath) || (ws.recoveredArtifacts?.length ?? 0) > 0) {
      atomicWriteFileSync(manifestPath, JSON.stringify(ws.manifest, null, 2));
    }
    const aclPath = assertPathConfined(ws.dir, path.join(ws.dir, 'acl.json'));
    if (!fs.existsSync(aclPath)) {
      getWorkspaceAcl(ws.workspaceId, true);
    }

    if (ws.lifecycleState === 'RECOVERING') {
      ws.lifecycleState = 'READY';
    }
    return ws;
  });
}

export function saveWorkspace(ws: LoadedWorkspace): void {
  const dir = ws.dir;
  ws.manifest.updatedAt = new Date().toISOString();
  ws.manifest.indexVersion = INDEX_SCHEMA_VERSION;

  atomicWriteFileSync(
    assertPathConfined(dir, path.join(dir, 'settings.json')),
    JSON.stringify(ws.settings, null, 2)
  );
  atomicWriteFileSync(
    assertPathConfined(dir, path.join(dir, 'manifest.json')),
    JSON.stringify(ws.manifest, null, 2)
  );
  atomicWriteFileSync(
    assertPathConfined(dir, path.join(dir, 'chunks.json')),
    JSON.stringify(ws.chunks)
  );
  if (ws.manifest.embeddingEngine) {
    const modelPath = getModelVectorFilePath(dir, ws.manifest.embeddingEngine);
    atomicWriteFileSync(modelPath, JSON.stringify(ws.vectorStore.serialize()));
  }
  atomicWriteFileSync(
    assertPathConfined(dir, path.join(dir, 'bm25.json')),
    JSON.stringify(ws.bm25Index.serialize())
  );
}

export function clearIncompatibleVectorIndexes(ws: LoadedWorkspace): void {
  ws.manifest.vectorIndexes = {};
  const indexesDir = assertPathConfined(ws.dir, path.join(ws.dir, 'vector_indexes'));
  if (fs.existsSync(indexesDir)) {
    for (const f of fs.readdirSync(indexesDir)) {
      if (f.endsWith('.json')) {
        fs.unlinkSync(assertPathConfined(indexesDir, path.join(indexesDir, f)));
      }
    }
  }
}

export function appendWorkspaceActivity(
  workspaceId: string,
  event: Omit<ActivityEvent, 'id' | 'timestamp'>
): ActivityEvent[] {
  const ws = loadWorkspace(workspaceId);
  const next: ActivityEvent = {
    ...event,
    id: `act_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    timestamp: new Date().toISOString(),
  };
  const updated = [next, ...ws.activities].slice(0, 40);
  const activityPath = assertPathConfined(ws.dir, path.join(ws.dir, 'activity.json'));
  atomicWriteFileSync(activityPath, JSON.stringify(updated, null, 2));
  return updated;
}

export function saveRawDocumentBytes(
  ws: LoadedWorkspace,
  documentId: string,
  ext: string,
  bytes: Uint8Array | string
): void {
  const docsDir = assertPathConfined(ws.dir, path.join(ws.dir, 'documents'));
  const target = assertPathConfined(docsDir, path.join(docsDir, `${documentId}.${ext}`));
  atomicWriteFileSync(target, bytes);
}

export function readRawDocumentBytes(
  ws: LoadedWorkspace,
  documentId: string,
  ext: string
): Buffer | null {
  const docsDir = assertPathConfined(ws.dir, path.join(ws.dir, 'documents'));
  const target = assertPathConfined(docsDir, path.join(docsDir, `${documentId}.${ext}`));
  if (!fs.existsSync(target)) return null;
  return fs.readFileSync(target);
}

export function deleteRawDocumentBytes(
  ws: LoadedWorkspace,
  documentId: string,
  ext: string
): void {
  const docsDir = assertPathConfined(ws.dir, path.join(ws.dir, 'documents'));
  const target = assertPathConfined(docsDir, path.join(docsDir, `${documentId}.${ext}`));
  if (fs.existsSync(target)) {
    fs.unlinkSync(target);
  }
}

export function saveBenchmarkReport(ws: LoadedWorkspace, report: BenchmarkReport): void {
  const benchmarkPath = assertPathConfined(ws.dir, path.join(ws.dir, 'latest_benchmark.json'));
  atomicWriteFileSync(benchmarkPath, JSON.stringify(report, null, 2));

  const historyPath = assertPathConfined(ws.dir, path.join(ws.dir, 'benchmark_history.json'));
  const updatedHistory = [report, ...ws.benchmarkHistory.filter((r) => r.reportId !== report.reportId)].slice(0, 15);
  atomicWriteFileSync(historyPath, JSON.stringify(updatedHistory, null, 2));
}

function computeBackupContentDigest(payload: Omit<WorkspaceBackupBundle, 'bundleSha256'>): string {
  return sha256Buffer(JSON.stringify(payload));
}

/**
 * Exports a portable, secret-free workspace backup bundle containing
 * documents, chunks, model-isolated dense indexes, BM25 index, settings,
 * benchmarks, and activity logs with SHA-256 integrity verification.
 */
export function exportWorkspaceBackup(workspaceId: string): WorkspaceBackupBundle {
  const ws = loadWorkspace(workspaceId);
  const documents: WorkspaceBackupBundle['documents'] = [];
  for (const doc of ws.manifest.documents) {
    const raw = readRawDocumentBytes(ws, doc.documentId, doc.documentType);
    if (raw) {
      documents.push({
        documentId: doc.documentId,
        documentType: doc.documentType,
        sha256: sha256Buffer(raw),
        contentBase64: raw.toString('base64'),
      });
    }
  }

  const vectorIndexes: Record<string, SerializedVectorStore> = {};
  for (const modelId of Object.keys(ws.manifest.vectorIndexes ?? {})) {
    const store = loadModelIsolatedVectorStore(ws, modelId);
    if (store) {
      vectorIndexes[modelId] = store.serialize();
    }
  }
  if (ws.manifest.embeddingEngine && !vectorIndexes[ws.manifest.embeddingEngine]) {
    vectorIndexes[ws.manifest.embeddingEngine] = ws.vectorStore.serialize();
  }

  const body: Omit<WorkspaceBackupBundle, 'bundleSha256'> = {
    backupVersion: BACKUP_FORMAT_VERSION,
    exportedAt: new Date().toISOString(),
    workspaceId: ws.workspaceId,
    includesSecrets: false,
    manifest: ws.manifest,
    settings: ws.settings,
    chunks: ws.chunks,
    bm25: ws.bm25Index.serialize(),
    vectorIndexes,
    documents,
    benchmarkHistory: ws.benchmarkHistory,
    activities: ws.activities,
  };

  return {
    ...body,
    bundleSha256: computeBackupContentDigest(body),
  };
}

/**
 * Restores a verified workspace backup bundle into a target workspace directory.
 * Rejects tampered bundles or corrupted document digests cleanly without
 * leaving partial state behind.
 */
export function restoreWorkspaceBackup(
  targetWorkspaceId: string,
  bundle: WorkspaceBackupBundle,
  ownerUserId?: string | null
): LoadedWorkspace {
  if (!bundle || bundle.backupVersion !== BACKUP_FORMAT_VERSION) {
    throw new Error('Unsupported or invalid workspace backup bundle version.');
  }

  const { bundleSha256, ...body } = bundle;
  const computedDigest = computeBackupContentDigest(body);
  if (!bundleSha256 || bundleSha256 !== computedDigest) {
    throw new Error('Workspace backup integrity check failed: bundle SHA-256 mismatch.');
  }

  for (const doc of bundle.documents) {
    const buf = Buffer.from(doc.contentBase64, 'base64');
    if (sha256Buffer(buf) !== doc.sha256) {
      throw new Error(`Document checksum verification failed for ${doc.documentId}.`);
    }
  }

  const safeId = sanitizeWorkspaceId(targetWorkspaceId);
  const storageRoot = getStorageRoot();
  const targetDir = assertPathConfined(storageRoot, path.join(storageRoot, safeId));
  if (fs.existsSync(targetDir)) {
    fs.rmSync(targetDir, { recursive: true, force: true });
  }

  const dir = getWorkspaceDir(safeId);
  const restoredManifest: WorkspaceManifest = {
    ...bundle.manifest,
    workspaceId: safeId,
    indexVersion: INDEX_SCHEMA_VERSION,
    updatedAt: new Date().toISOString(),
  };

  atomicWriteFileSync(
    assertPathConfined(dir, path.join(dir, 'settings.json')),
    JSON.stringify(bundle.settings, null, 2)
  );
  atomicWriteFileSync(
    assertPathConfined(dir, path.join(dir, 'manifest.json')),
    JSON.stringify(restoredManifest, null, 2)
  );
  atomicWriteFileSync(
    assertPathConfined(dir, path.join(dir, 'chunks.json')),
    JSON.stringify(bundle.chunks)
  );
  atomicWriteFileSync(
    assertPathConfined(dir, path.join(dir, 'bm25.json')),
    JSON.stringify(bundle.bm25)
  );

  for (const [modelId, serializedVec] of Object.entries(bundle.vectorIndexes ?? {})) {
    const modelPath = getModelVectorFilePath(dir, modelId);
    atomicWriteFileSync(modelPath, JSON.stringify(serializedVec));
  }

  const docsDir = assertPathConfined(dir, path.join(dir, 'documents'));
  for (const doc of bundle.documents) {
    const safeDocId = sanitizeModelKey(doc.documentId);
    const safeExt = doc.documentType === 'pdf' ? 'pdf' : 'md';
    const docPath = assertPathConfined(docsDir, path.join(docsDir, `${safeDocId}.${safeExt}`));
    atomicWriteFileSync(docPath, Buffer.from(doc.contentBase64, 'base64'));
  }

  if (bundle.benchmarkHistory.length > 0) {
    atomicWriteFileSync(
      assertPathConfined(dir, path.join(dir, 'latest_benchmark.json')),
      JSON.stringify(bundle.benchmarkHistory[0], null, 2)
    );
    atomicWriteFileSync(
      assertPathConfined(dir, path.join(dir, 'benchmark_history.json')),
      JSON.stringify(bundle.benchmarkHistory, null, 2)
    );
  }

  if (bundle.activities.length > 0) {
    atomicWriteFileSync(
      assertPathConfined(dir, path.join(dir, 'activity.json')),
      JSON.stringify(bundle.activities, null, 2)
    );
  }

  if (ownerUserId) {
    saveWorkspaceAcl({
      workspaceId: safeId,
      ownerUserId,
      visibility: 'private',
      members: { [ownerUserId]: 'owner' },
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    });
  }

  const reloaded = loadWorkspace(safeId);
  if (!reloaded.compatible) {
    throw new Error(reloaded.compatibilityError || 'Restored workspace failed compatibility check.');
  }
  return reloaded;
}

/**
 * Deletes stale temporary/session workspaces older than `maxAgeHours`
 * (always preserving `default_workspace` and `_system`).
 */
export function pruneExpiredWorkspaces(maxAgeHours = 72): string[] {
  const storageRoot = getStorageRoot();
  if (!fs.existsSync(storageRoot)) return [];
  const cutoff = Date.now() - maxAgeHours * 3600 * 1000;
  const removed: string[] = [];

  for (const entry of fs.readdirSync(storageRoot, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    if (entry.name === 'default_workspace' || entry.name === '_system') continue;
    const wsDir = assertPathConfined(storageRoot, path.join(storageRoot, entry.name));
    const manifestPath = path.join(wsDir, 'manifest.json');
    try {
      const mtimeMs = fs.existsSync(manifestPath)
        ? fs.statSync(manifestPath).mtimeMs
        : fs.statSync(wsDir).mtimeMs;
      if (mtimeMs < cutoff) {
        fs.rmSync(wsDir, { recursive: true, force: true });
        removed.push(entry.name);
      }
    } catch {
      // ignore locked/vanished entry
    }
  }
  return removed;
}
