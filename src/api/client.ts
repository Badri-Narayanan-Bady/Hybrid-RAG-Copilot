import {
  ActivityEvent,
  AppSettings,
  AskResponse,
  BenchmarkReport,
  ChunkMetadata,
  DocumentRecord,
  EvidenceSource,
  InspectionResponse,
  ProviderStatus,
  RerankerDescriptor,
  RetrievalMode,
  SemanticFaithfulnessResult,
} from '../rag/types';

const WORKSPACE_STORAGE_KEY = 'hybrid_rag_workspace_id';
const AUTH_TOKEN_KEY = 'hybrid_rag_auth_token';

export class ApiError extends Error {
  statusCode: number;
  constructor(message: string, statusCode: number) {
    super(message);
    this.statusCode = statusCode;
  }
}

export function getOrCreateWorkspaceId(): string {
  try {
    const existing = window.localStorage.getItem(WORKSPACE_STORAGE_KEY);
    if (existing && /^[a-zA-Z0-9_-]{8,64}$/.test(existing)) {
      return existing;
    }
    const randomPart =
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID().replace(/-/g, '').slice(0, 16)
        : Math.random().toString(36).slice(2, 14);
    const id = `ws_${randomPart}`;
    window.localStorage.setItem(WORKSPACE_STORAGE_KEY, id);
    return id;
  } catch {
    return 'default_workspace';
  }
}

export function getAuthToken(): string | null {
  try {
    return window.sessionStorage.getItem(AUTH_TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setAuthToken(token: string | null): void {
  try {
    if (token) {
      window.sessionStorage.setItem(AUTH_TOKEN_KEY, token);
    } else {
      window.sessionStorage.removeItem(AUTH_TOKEN_KEY);
    }
  } catch {
    // ignore storage errors
  }
}

export function getWorkspaceCapToken(workspaceId: string): string | null {
  try {
    return window.localStorage.getItem(`hybrid_rag_ws_token_${workspaceId}`);
  } catch {
    return null;
  }
}

export function setWorkspaceCapToken(workspaceId: string, token: string | undefined): void {
  if (!token) return;
  try {
    window.localStorage.setItem(`hybrid_rag_ws_token_${workspaceId}`, token);
  } catch {
    // ignore
  }
}

export interface AuthUserSummary {
  userId: string;
  username: string;
  role: 'admin' | 'member' | 'readonly';
}

export interface AuthStatusPayload {
  authRequired: boolean;
  hasUsers: boolean;
  userCount: number;
  authenticated: boolean;
  user: AuthUserSummary | null;
}

export interface BootstrapPayload {
  workspaceId: string;
  workspaceToken?: string;
  authRequired?: boolean;
  documents: DocumentRecord[];
  settings: AppSettings;
  status: ProviderStatus;
  latestBenchmark: BenchmarkReport | null;
  benchmarkHistory: BenchmarkReport[];
  activities: ActivityEvent[];
  samplePrompts: string[];
  evalQuestionCount: number;
  expandedEvalQuestionCount?: number;
}

export interface IngestOutcomeClient {
  document: DocumentRecord;
  duplicateOf?: string;
  replacedPrevious?: boolean;
}

export type StreamAskClientEvent =
  | {
      type: 'stage';
      stage: 'searching' | 'fusing' | 'reranking' | 'generating' | 'validating';
      detail: string;
    }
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

function buildAuthHeaders(extra?: HeadersInit): Headers {
  const workspaceId = getOrCreateWorkspaceId();
  const headers = new Headers(extra);
  headers.set('x-workspace-id', workspaceId);
  const bearer = getAuthToken();
  if (bearer) {
    headers.set('Authorization', `Bearer ${bearer}`);
  }
  const capToken = getWorkspaceCapToken(workspaceId);
  if (capToken) {
    headers.set('x-workspace-token', capToken);
  }
  return headers;
}

async function apiFetch<T>(url: string, options: RequestInit = {}): Promise<T> {
  const headers = buildAuthHeaders(options.headers);
  if (!(options.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const res = await fetch(url, {
    ...options,
    headers,
  });

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new ApiError(
      (data as { error?: string }).error || `Request failed with HTTP ${res.status}`,
      res.status
    );
  }
  return data as T;
}

export const ragApi = {
  authStatus(): Promise<AuthStatusPayload> {
    return apiFetch<AuthStatusPayload>('/api/auth/status');
  },

  async setupAccount(params: {
    username: string;
    password: string;
  }): Promise<{ user: AuthUserSummary; token: string }> {
    const res = await apiFetch<{ user: AuthUserSummary; token: string }>('/api/auth/setup', {
      method: 'POST',
      body: JSON.stringify(params),
    });
    setAuthToken(res.token);
    return res;
  },

  async login(params: {
    username: string;
    password: string;
  }): Promise<{ user: AuthUserSummary; token: string }> {
    const res = await apiFetch<{ user: AuthUserSummary; token: string }>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify(params),
    });
    setAuthToken(res.token);
    return res;
  },

  async logout(): Promise<void> {
    try {
      await apiFetch('/api/auth/logout', { method: 'POST' });
    } finally {
      setAuthToken(null);
    }
  },

  async rotateToken(): Promise<{ token: string; rotatedAt: string }> {
    const res = await apiFetch<{ token: string; rotatedAt: string }>('/api/auth/rotate', {
      method: 'POST',
    });
    setAuthToken(res.token);
    return res;
  },

  async bootstrap(): Promise<BootstrapPayload> {
    const res = await apiFetch<BootstrapPayload>('/api/workspace/bootstrap');
    if (res.workspaceToken) {
      setWorkspaceCapToken(res.workspaceId, res.workspaceToken);
    }
    return res;
  },

  loadSampleDocs(): Promise<{
    outcomes: IngestOutcomeClient[];
    documents: DocumentRecord[];
    status: ProviderStatus;
    activities: ActivityEvent[];
  }> {
    return apiFetch('/api/documents/sample', { method: 'POST' });
  },

  uploadDocuments(files: File[]): Promise<{
    outcomes: IngestOutcomeClient[];
    documents: DocumentRecord[];
    status: ProviderStatus;
    activities: ActivityEvent[];
  }> {
    const formData = new FormData();
    for (const file of files) {
      formData.append('files', file);
    }
    return apiFetch('/api/documents/upload', {
      method: 'POST',
      body: formData,
    });
  },

  getDocumentChunks(documentId: string): Promise<{
    document: DocumentRecord;
    chunks: ChunkMetadata[];
  }> {
    return apiFetch(`/api/documents/${encodeURIComponent(documentId)}/chunks`);
  },

  reindexDocument(documentId: string): Promise<{
    documents: DocumentRecord[];
    status: ProviderStatus;
    activities: ActivityEvent[];
  }> {
    return apiFetch(`/api/documents/${encodeURIComponent(documentId)}/reindex`, {
      method: 'POST',
    });
  },

  deleteDocument(documentId: string): Promise<{
    documents: DocumentRecord[];
    status: ProviderStatus;
    activities: ActivityEvent[];
  }> {
    return apiFetch(`/api/documents/${encodeURIComponent(documentId)}`, {
      method: 'DELETE',
    });
  },

  rebuildIndex(): Promise<{
    summary: { documentCount: number; chunkCount: number; embeddingEngine: string };
    documents: DocumentRecord[];
    status: ProviderStatus;
    activities: ActivityEvent[];
  }> {
    return apiFetch('/api/index/rebuild', { method: 'POST' });
  },

  ask(params: {
    question: string;
    retrievalMode: RetrievalMode;
    documentIds?: string[];
    history?: Array<{ question: string; answer: string }>;
  }): Promise<AskResponse> {
    return apiFetch('/api/ask', {
      method: 'POST',
      body: JSON.stringify(params),
    });
  },

  evaluateFaithfulness(params: {
    question: string;
    answer: string;
    sources: EvidenceSource[];
    generationProviderLabel?: string;
  }): Promise<SemanticFaithfulnessResult> {
    return apiFetch('/api/evaluate/faithfulness', {
      method: 'POST',
      body: JSON.stringify(params),
    });
  },

  async askStream(
    params: {
      question: string;
      retrievalMode: RetrievalMode;
      documentIds?: string[];
      history?: Array<{ question: string; answer: string }>;
      signal?: AbortSignal;
    },
    onEvent: (event: StreamAskClientEvent) => void
  ): Promise<void> {
    const headers = buildAuthHeaders({ 'Content-Type': 'application/json' });
    const res = await fetch('/api/ask/stream', {
      method: 'POST',
      headers,
      body: JSON.stringify({
        question: params.question,
        retrievalMode: params.retrievalMode,
        documentIds: params.documentIds,
        history: params.history,
      }),
      signal: params.signal,
    });

    if (!res.ok) {
      const errJson = await res.json().catch(() => ({}));
      throw new ApiError(
        (errJson as { error?: string }).error || `Stream failed with HTTP ${res.status}`,
        res.status
      );
    }

    if (!res.body) {
      throw new Error('Streaming response body unavailable.');
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split('\n\n');
      buffer = frames.pop() ?? '';

      for (const frame of frames) {
        const line = frame
          .split('\n')
          .find((l) => l.startsWith('data: '));
        if (!line) continue;
        const jsonStr = line.slice(6).trim();
        if (!jsonStr) continue;
        try {
          const parsed = JSON.parse(jsonStr) as StreamAskClientEvent;
          onEvent(parsed);
        } catch {
          // Ignore malformed partial chunk
        }
      }
    }

    if (buffer.trim()) {
      const line = buffer
        .split('\n')
        .find((l) => l.startsWith('data: '));
      if (line) {
        const jsonStr = line.slice(6).trim();
        if (jsonStr) {
          try {
            const parsed = JSON.parse(jsonStr) as StreamAskClientEvent;
            onEvent(parsed);
          } catch {
            // Ignore malformed trailing chunk
          }
        }
      }
    }
  },

  inspect(params: {
    query: string;
    documentIds?: string[];
  }): Promise<InspectionResponse> {
    return apiFetch('/api/inspect', {
      method: 'POST',
      body: JSON.stringify(params),
    });
  },

  runBenchmark(
    includeGenerationEval: boolean,
    dataset: 'standard' | 'expanded' = 'standard'
  ): Promise<{
    report: BenchmarkReport;
    documents: DocumentRecord[];
    status: ProviderStatus;
    benchmarkHistory: BenchmarkReport[];
    activities: ActivityEvent[];
  }> {
    return apiFetch('/api/benchmarks/run', {
      method: 'POST',
      body: JSON.stringify({ includeGenerationEval, dataset }),
    });
  },

  updateSettings(settings: Partial<AppSettings>): Promise<{
    settings: AppSettings;
    status: ProviderStatus;
  }> {
    return apiFetch('/api/settings', {
      method: 'PUT',
      body: JSON.stringify(settings),
    });
  },

  exportBackup(): Promise<Record<string, unknown>> {
    return apiFetch('/api/workspaces/backup', {
      method: 'POST',
    });
  },

  restoreBackup(bundle: unknown): Promise<{
    ok: boolean;
    workspaceId: string;
    documentCount: number;
    chunkCount: number;
    embeddingEngine: string | null;
  }> {
    return apiFetch('/api/workspaces/restore', {
      method: 'POST',
      body: JSON.stringify(bundle),
    });
  },

  exportBenchmarkUrl(format: 'json' | 'csv', reportId?: string): string {
    const wsId = getOrCreateWorkspaceId();
    const reportQuery = reportId ? `&reportId=${encodeURIComponent(reportId)}` : '';
    const bearer = getAuthToken();
    const capToken = getWorkspaceCapToken(wsId);
    const tokenQuery = bearer ? `&token=${encodeURIComponent(bearer)}` : '';
    const capQuery = capToken ? `&workspaceToken=${encodeURIComponent(capToken)}` : '';
    return `/api/benchmarks/export?format=${format}&workspaceId=${encodeURIComponent(wsId)}${reportQuery}${tokenQuery}${capQuery}`;
  },
};
