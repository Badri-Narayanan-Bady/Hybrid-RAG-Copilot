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
  StorageHealthDiagnostics,
  WorkspaceLifecycleState,
} from '../rag/types';
import { resolveApiUrl } from './urlResolver';

const WORKSPACE_STORAGE_KEY = 'hybrid_rag_workspace_id';
const AUTH_TOKEN_KEY = 'hybrid_rag_auth_token';

export type ApiErrorCategory =
  | 'network'
  | 'service_unavailable'
  | 'storage_unavailable'
  | 'auth_required'
  | 'capability_stale'
  | 'proxy_interstitial'
  | 'config_error'
  | 'client_error'
  | 'server_error';

export class ApiError extends Error {
  statusCode: number;
  category: ApiErrorCategory;
  code?: string;
  requestId?: string;
  retryable: boolean;

  constructor(
    message: string,
    statusCode: number,
    options?: {
      category?: ApiErrorCategory;
      code?: string;
      requestId?: string;
      retryable?: boolean;
    }
  ) {
    super(message);
    this.name = 'ApiError';
    this.statusCode = statusCode;
    this.category =
      options?.category ??
      (statusCode === 0
        ? 'network'
        : statusCode === 401
          ? 'auth_required'
          : statusCode >= 500
            ? 'server_error'
            : 'client_error');
    this.code = options?.code;
    this.requestId = options?.requestId;
    this.retryable =
      options?.retryable ??
      (statusCode === 0 || statusCode === 429 || statusCode === 502 || statusCode === 503 || statusCode === 504);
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

export function clearWorkspaceCapToken(workspaceId: string): void {
  try {
    window.localStorage.removeItem(`hybrid_rag_ws_token_${workspaceId}`);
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
  lifecycleState?: WorkspaceLifecycleState;
  lifecycleMessage?: string;
  recoveredArtifacts?: string[];
  restoredExisting?: boolean;
  storageHealth?: StorageHealthDiagnostics;
  documents: DocumentRecord[];
  settings: AppSettings;
  status: ProviderStatus;
  latestBenchmark: BenchmarkReport | null;
  benchmarkHistory: BenchmarkReport[];
  activities: ActivityEvent[];
  samplePrompts: string[];
  evalQuestionCount: number;
  expandedEvalQuestionCount?: number;
  requestId?: string;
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

async function parseApiResponse<T>(res: Response): Promise<T> {
  const requestId = res.headers.get('x-request-id') || undefined;
  const contentType = (res.headers.get('content-type') || '').toLowerCase();
  const rawText = await res.text();

  if (!contentType.includes('application/json')) {
    const looksLikeHtml = /<html|<!doctype|<title>/i.test(rawText);
    if (looksLikeHtml) {
      const titleMatch = rawText.match(/<title>([^<]+)<\/title>/i);
      const title = titleMatch ? titleMatch[1].trim() : '';
      if (/cookie check|user_auth/i.test(rawText)) {
        throw new ApiError(
          'Browser preview session check intercepted the API request. Refresh the page to renew your preview session cookies.',
          res.status || 401,
          { category: 'proxy_interstitial', code: 'PROXY_AUTH_INTERSTITIAL', requestId, retryable: false }
        );
      }
      if (res.status === 403 || /forbidden/i.test(title)) {
        throw new ApiError(
          'Workspace capability token expired after a server restart or proxy check.',
          403,
          { category: 'capability_stale', code: 'PROXY_403', requestId, retryable: true }
        );
      }
      if (res.status === 502 || res.status === 503 || res.status === 504 || /warmup|starting/i.test(rawText)) {
        throw new ApiError(
          'Backend workspace service is warming up or temporarily unavailable.',
          res.status || 503,
          { category: 'service_unavailable', code: 'PROXY_WARMUP', requestId, retryable: true }
        );
      }
      if (res.status === 404) {
        throw new ApiError(
          'API endpoint returned HTTP 404. Ensure the Express backend server is running and handling /api/* requests.',
          404,
          { category: 'config_error', code: 'API_NOT_FOUND', requestId, retryable: false }
        );
      }
      throw new ApiError(
        `Received unexpected HTML page${title ? ` ("${title}")` : ''} instead of API JSON (HTTP ${res.status}).`,
        res.status || 502,
        { category: 'proxy_interstitial', code: 'UNEXPECTED_HTML', requestId, retryable: true }
      );
    }

    if (res.status === 404) {
      throw new ApiError(
        'API endpoint returned HTTP 404. Ensure the Express backend server is running and handling /api/* requests.',
        404,
        { category: 'config_error', code: 'API_NOT_FOUND', requestId, retryable: false }
      );
    }

    throw new ApiError(
      `Unexpected non-JSON API response (HTTP ${res.status}).`,
      res.status || 502,
      { category: 'server_error', requestId, retryable: res.status >= 500 }
    );
  }

  let data: Record<string, unknown>;
  try {
    data = (rawText ? JSON.parse(rawText) : {}) as Record<string, unknown>;
  } catch {
    throw new ApiError(
      `Malformed JSON payload returned by server (HTTP ${res.status}).`,
      res.status || 502,
      { category: 'server_error', requestId, retryable: true }
    );
  }

  if (!res.ok) {
    const errMsg =
      (typeof data.error === 'string' && data.error) ||
      (typeof data.message === 'string' && data.message) ||
      `Request failed with HTTP ${res.status}`;
    const code = typeof data.code === 'string' ? data.code : undefined;
    const errReqId = typeof data.requestId === 'string' ? data.requestId : requestId;

    let category: ApiErrorCategory = 'client_error';
    let retryable = false;

    if (res.status === 401 || code === 'AUTH_REQUIRED') {
      category = 'auth_required';
      retryable = false;
    } else if (
      res.status === 403 &&
      (code === 'STALE_WORKSPACE_TOKEN' || /capability token/i.test(errMsg))
    ) {
      category = 'capability_stale';
      retryable = true;
    } else if (res.status === 404) {
      category = 'config_error';
      retryable = false;
    } else if (res.status === 503 && code === 'STORAGE_UNAVAILABLE') {
      category = 'storage_unavailable';
      retryable = true;
    } else if (res.status === 429 || res.status === 502 || res.status === 503 || res.status === 504) {
      category = 'service_unavailable';
      retryable = true;
    } else if (res.status >= 500) {
      category = 'server_error';
      retryable = true;
    }

    throw new ApiError(errMsg, res.status, {
      category,
      code,
      requestId: errReqId,
      retryable,
    });
  }

  return data as unknown as T;
}

async function performFetch(url: string, options: RequestInit, headers: Headers): Promise<Response> {
  try {
    return await fetch(url, {
      ...options,
      headers,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiError(
      'Unable to reach the workspace server. Check your network connection or wait a moment for the service to start.',
      0,
      { category: 'network', code: 'NETWORK_ERROR', retryable: true }
    );
  }
}

async function apiFetch<T>(
  endpointPath: string,
  options: RequestInit = {},
  allowCapRecovery = true
): Promise<T> {
  const wsId = getOrCreateWorkspaceId();
  const hadCapToken = Boolean(getWorkspaceCapToken(wsId));
  const headers = buildAuthHeaders(options.headers);
  if (!(options.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const targetUrl = resolveApiUrl(
    endpointPath,
    import.meta.env?.VITE_API_BASE_URL,
    { isProduction: Boolean(import.meta.env?.PROD) }
  );
  const res = await performFetch(targetUrl, options, headers);
  try {
    return await parseApiResponse<T>(res);
  } catch (err) {
    if (
      allowCapRecovery &&
      err instanceof ApiError &&
      err.statusCode === 403 &&
      err.category === 'capability_stale' &&
      hadCapToken &&
      !getAuthToken()
    ) {
      clearWorkspaceCapToken(wsId);
      if (!endpointPath.startsWith('/api/workspace/bootstrap')) {
        await ragApi.bootstrap();
      }
      return apiFetch<T>(endpointPath, options, false);
    }
    throw err;
  }
}

function validateBootstrapPayload(data: BootstrapPayload): BootstrapPayload {
  if (
    !data ||
    typeof data.workspaceId !== 'string' ||
    !data.settings ||
    !data.status ||
    !data.status.indexHealth
  ) {
    throw new ApiError(
      'Workspace bootstrap returned an incomplete response structure.',
      502,
      { category: 'server_error', code: 'INVALID_BOOTSTRAP_PAYLOAD', requestId: data?.requestId, retryable: true }
    );
  }
  return data;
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
    const data = validateBootstrapPayload(
      await apiFetch<BootstrapPayload>('/api/workspace/bootstrap')
    );
    if (data.workspaceToken) {
      setWorkspaceCapToken(data.workspaceId, data.workspaceToken);
    }
    return data;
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
    onEvent: (event: StreamAskClientEvent) => void,
    allowCapRecovery = true
  ): Promise<void> {
    const wsId = getOrCreateWorkspaceId();
    const hadCapToken = Boolean(getWorkspaceCapToken(wsId));
    const headers = buildAuthHeaders({ 'Content-Type': 'application/json' });
    const streamUrl = resolveApiUrl(
      '/api/ask/stream',
      import.meta.env?.VITE_API_BASE_URL,
      { isProduction: Boolean(import.meta.env?.PROD) }
    );
    const res = await performFetch(
      streamUrl,
      {
        method: 'POST',
        body: JSON.stringify({
          question: params.question,
          retrievalMode: params.retrievalMode,
          documentIds: params.documentIds,
          history: params.history,
        }),
        signal: params.signal,
      },
      headers
    );

    if (!res.ok) {
      try {
        await parseApiResponse<never>(res);
      } catch (err) {
        if (
          allowCapRecovery &&
          err instanceof ApiError &&
          err.statusCode === 403 &&
          err.category === 'capability_stale' &&
          hadCapToken &&
          !getAuthToken()
        ) {
          clearWorkspaceCapToken(wsId);
          await ragApi.bootstrap();
          return ragApi.askStream(params, onEvent, false);
        }
        throw err;
      }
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
    return resolveApiUrl(
      `/api/benchmarks/export?format=${format}&workspaceId=${encodeURIComponent(wsId)}${reportQuery}${tokenQuery}${capQuery}`,
      import.meta.env?.VITE_API_BASE_URL,
      { isProduction: Boolean(import.meta.env?.PROD) }
    );
  },
};
