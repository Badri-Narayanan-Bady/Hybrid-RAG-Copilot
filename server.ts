import 'dotenv/config';
import express, { type NextFunction, type Request, type Response } from 'express';
import fs from 'fs';
import http from 'http';
import multer from 'multer';
import path from 'path';
import { fileURLToPath } from 'url';
import { z } from 'zod';
import {
  authenticateUser,
  type AuthSessionUser,
  authorizeWorkspaceRequest,
  ensureEnvSeededAdmin,
  getAuthStatusSummary,
  isAuthRequired,
  registerOrSetupUser,
  revokeSessionToken,
  rotateUserTokens,
  signWorkspaceCapabilityToken,
  verifySessionToken,
} from './server/auth.ts';
import { detectProviderStatus } from './server/llmProvider.ts';
import { getLocalModelRuntimeState, warmupLocalModels } from './server/localModels.ts';
import {
  emitStructuredLog,
  generateRequestId,
  getOperationalMetricsSnapshot,
  incrementMetric,
  recordWorkspaceInitLatency,
} from './server/observability.ts';
import {
  askDocuments,
  deleteDocumentFromWorkspace,
  evaluateAnswerFaithfulness,
  getDocumentChunks,
  getProviderAndIndexStatus,
  ingestDocumentsIntoWorkspace,
  inspectRetrievalPipeline,
  loadSampleKnowledgeBase,
  rebuildWorkspaceIndex,
  reindexSingleDocument,
  runComparativeBenchmark,
  streamAskDocuments,
  updateWorkspaceSettings,
} from './server/ragPipeline.ts';
import { SAMPLE_DEMO_PROMPTS, SAMPLE_EVALUATION_DATASET } from './server/sampleData.ts';
import { EXPANDED_100_EVALUATION_DATASET } from './server/expandedEvalData.ts';
import {
  exportWorkspaceBackup,
  getStorageDiagnostics,
  getStorageRoot,
  initializeWorkspace,
  loadWorkspace,
  NotFoundError,
  pruneExpiredWorkspaces,
  restoreWorkspaceBackup,
  sanitizeWorkspaceId,
  StorageUnavailableError,
  verifyStorageHealth,
  waitForActiveWorkspaceLocks,
  type WorkspaceBackupBundle,
} from './server/workspaceStore.ts';

function resolveServerPort(): number {
  const args = process.argv.slice(2);
  let cliPort: string | undefined;
  for (let i = 0; i < args.length; i += 1) {
    if (args[i] === '--port' && args[i + 1]) {
      cliPort = args[i + 1];
      break;
    }
    if (args[i].startsWith('--port=')) {
      cliPort = args[i].slice('--port='.length);
      break;
    }
  }
  const raw = cliPort ?? process.env.PORT ?? '3000';
  const parsed = Number(raw);
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > 65535) {
    throw new Error(`Invalid server port "${raw}". Expected an integer between 1 and 65535.`);
  }
  return parsed;
}

const PORT = resolveServerPort();

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 15 * 1024 * 1024, // 15 MB per file
    files: 10,
  },
});

interface AuthenticatedRequest extends Request {
  requestId?: string;
  authUser?: AuthSessionUser | null;
}

function getWorkspaceIdFromRequest(req: Request): string {
  const headerVal = req.header('x-workspace-id');
  const queryVal = typeof req.query.workspaceId === 'string' ? req.query.workspaceId : undefined;
  return sanitizeWorkspaceId(headerVal || queryVal);
}

function extractBearerToken(req: Request): string | null {
  const auth = req.header('authorization');
  if (auth && /^Bearer\s+/i.test(auth)) {
    return auth.replace(/^Bearer\s+/i, '').trim();
  }
  const queryToken = typeof req.query.token === 'string' ? req.query.token : null;
  return queryToken?.trim() || null;
}

function getWorkspaceCapToken(req: Request): string | null {
  const h = req.header('x-workspace-token');
  if (h) return h.trim();
  const q = typeof req.query.workspaceToken === 'string' ? req.query.workspaceToken : null;
  return q?.trim() || null;
}

// Sliding window in-memory rate limiter
const rateLimitBuckets = new Map<string, number[]>();

function createRateLimiter(bucketName: string, maxRequests: number, windowMs: number) {
  return (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
    const ip = req.ip || req.socket.remoteAddress || 'unknown';
    const userKey = req.authUser?.userId || ip;
    const key = `${bucketName}:${userKey}`;
    const now = Date.now();
    const cutoff = now - windowMs;
    const hits = (rateLimitBuckets.get(key) || []).filter((ts) => ts > cutoff);

    if (hits.length >= maxRequests) {
      incrementMetric('rateLimitsBlocked');
      const retryAfterSec = Math.max(1, Math.ceil((hits[0] + windowMs - now) / 1000));
      res.setHeader('Retry-After', String(retryAfterSec));
      res.status(429).json({
        error: `Rate limit exceeded for ${bucketName}. Retry after ${retryAfterSec}s.`,
        retryAfterSec,
      });
      return;
    }

    hits.push(now);
    rateLimitBuckets.set(key, hits);
    next();
  };
}

function requireWorkspaceAccess(action: 'read' | 'write' | 'delete' | 'admin') {
  return (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
    const workspaceId = getWorkspaceIdFromRequest(req);
    const decision = authorizeWorkspaceRequest({
      workspaceId,
      authUser: req.authUser ?? null,
      workspaceCapToken: getWorkspaceCapToken(req),
      action,
    });
    if (!decision.allowed) {
      if (decision.statusCode === 503) {
        incrementMetric('workspaceInitsFailed');
        const msg = decision.reason || 'Workspace storage is temporarily unavailable.';
        res.status(503).json({
          success: false,
          error: msg,
          message: msg,
          code: 'STORAGE_UNAVAILABLE',
          requestId: req.requestId,
        });
        return;
      }
      incrementMetric('authFailures');
      const code =
        decision.statusCode === 401
          ? 'AUTH_REQUIRED'
          : decision.reason?.includes('capability token')
            ? 'STALE_WORKSPACE_TOKEN'
            : 'ACCESS_DENIED';
      const msg = decision.reason || 'Access denied.';
      res.status(decision.statusCode).json({
        success: false,
        error: msg,
        message: msg,
        code,
        requestId: req.requestId,
      });
      return;
    }
    next();
  };
}

const AskSchema = z.object({
  question: z.string().trim().min(1, 'Question is required').max(2000),
  retrievalMode: z.enum(['dense', 'bm25', 'hybrid', 'hybrid_reranked']).optional(),
  documentIds: z.array(z.string()).optional(),
  history: z
    .array(
      z.object({
        question: z.string().max(2000),
        answer: z.string().max(6000),
      })
    )
    .max(10)
    .optional(),
});

const InspectSchema = z.object({
  query: z.string().trim().min(1, 'Query is required').max(1000),
  documentIds: z.array(z.string()).optional(),
});

const SettingsSchema = z.object({
  chunkSizeTokens: z.number().int().min(200).max(2000).optional(),
  chunkOverlapTokens: z.number().int().min(0).max(500).optional(),
  minChunkTokens: z.number().int().min(20).max(400).optional(),
  maxChunkTokens: z.number().int().min(300).max(2500).optional(),
  topKCandidates: z.number().int().min(5).max(50).optional(),
  rrfK: z.number().int().min(1).max(200).optional(),
  finalContextSize: z.number().int().min(2).max(12).optional(),
  defaultRetrievalMode: z.enum(['dense', 'bm25', 'hybrid', 'hybrid_reranked']).optional(),
  enableReranker: z.boolean().optional(),
});

const BenchmarkRunSchema = z.object({
  includeGenerationEval: z.boolean().optional(),
  dataset: z.enum(['standard', 'expanded']).optional(),
});

const AuthCredentialsSchema = z.object({
  username: z.string().trim().min(3).max(40),
  password: z.string().min(8).max(128),
  role: z.enum(['admin', 'member', 'readonly']).optional(),
});

const FaithfulnessEvalSchema = z.object({
  question: z.string().trim().min(1).max(2000),
  answer: z.string().trim().min(1).max(12000),
  sources: z.array(
    z.object({
      citationId: z.string(),
      chunkId: z.string(),
      documentId: z.string(),
      documentName: z.string(),
      documentType: z.enum(['pdf', 'md']),
      section: z.string(),
      pageStart: z.number().nullable(),
      pageEnd: z.number().nullable(),
      content: z.string(),
      denseRank: z.number().nullable(),
      denseScore: z.number().nullable(),
      bm25Rank: z.number().nullable(),
      bm25Score: z.number().nullable(),
      matchedTerms: z.array(z.string()).optional(),
      rrfScore: z.number(),
      rerankerScore: z.number().nullable(),
      isSample: z.boolean(),
    })
  ),
  generationProviderLabel: z.string().optional(),
  expectedAbstention: z.boolean().nullable().optional(),
});

export async function createApp(options?: { forceProductionStatic?: boolean; serverless?: boolean }) {
  const storageHealth = verifyStorageHealth();
  if (!storageHealth.writable) {
    emitStructuredLog({
      severity: 'ERROR',
      operation: 'startup_storage_check',
      errorCategory: 'STORAGE_UNAVAILABLE',
      detail: `Storage root "${getStorageRoot()}" is not writable: ${storageHealth.reason || 'unknown error'}`,
    });
  } else {
    try {
      ensureEnvSeededAdmin();
      const retentionHours = Number(process.env.WORKSPACE_RETENTION_HOURS);
      const safeRetentionHours =
        Number.isFinite(retentionHours) && retentionHours > 0 ? retentionHours : 72;
      const pruned = pruneExpiredWorkspaces(safeRetentionHours);
      if (pruned.length > 0) {
        emitStructuredLog({
          severity: 'INFO',
          operation: 'workspace_retention_prune',
          detail: `Pruned ${pruned.length} expired workspace(s).`,
        });
      }
    } catch (err) {
      emitStructuredLog({
        severity: 'ERROR',
        operation: 'startup_storage_init',
        detail: err instanceof Error ? err.message : 'Failed during startup storage housekeeping.',
      });
    }
  }

  if (
    process.env.NODE_ENV === 'production' &&
    isAuthRequired() &&
    !process.env.AUTH_SESSION_SECRET?.trim()
  ) {
    emitStructuredLog({
      severity: 'WARN',
      operation: 'startup_auth_config',
      detail:
        'AUTH_REQUIRED=true without AUTH_SESSION_SECRET; sessions will invalidate on container restart.',
    });
  }

  const storageDiag = getStorageDiagnostics();
  if (storageDiag.durableWarning) {
    emitStructuredLog({
      severity: 'WARN',
      operation: 'startup_storage_durability',
      detail: storageDiag.durableWarning,
    });
  }

  const app = express();
  app.disable('x-powered-by');
  app.set('trust proxy', 1);

  let isShuttingDown = false;
  const activeStreamControllers = new Set<AbortController>();

  // Request ID & structured access logs
  app.use((req: AuthenticatedRequest, res: Response, next: NextFunction) => {
    const reqId = (req.header('x-request-id') || '').trim() || generateRequestId();
    req.requestId = reqId;
    res.setHeader('x-request-id', reqId);

    const start = performance.now();
    res.on('finish', () => {
      if (req.path.startsWith('/api')) {
        emitStructuredLog({
          severity: res.statusCode >= 500 ? 'ERROR' : res.statusCode >= 400 ? 'WARN' : 'INFO',
          requestId: reqId,
          workspaceId: getWorkspaceIdFromRequest(req),
          operation: `${req.method} ${req.path}`,
          statusCode: res.statusCode,
          durationMs: Number((performance.now() - start).toFixed(2)),
        });
      }
    });
    next();
  });

  // Security headers (keep X-Frame-Options on /api only so AI Studio / Cloud Run iframe embedding of HTML works cleanly)
  app.use((req: Request, res: Response, next: NextFunction) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    if (req.path.startsWith('/api')) {
      res.setHeader('X-Frame-Options', 'SAMEORIGIN');
    }
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    res.setHeader('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
    const allowedConnectOrigins = (process.env.ALLOWED_ORIGINS || '')
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
      .join(' ');
    res.setHeader(
      'Content-Security-Policy',
      `default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src 'self' data: https://fonts.gstatic.com; img-src 'self' data: blob:; connect-src 'self'${allowedConnectOrigins ? ` ${allowedConnectOrigins}` : ''} ws: wss:;`
    );
    if (req.secure || req.header('x-forwarded-proto') === 'https') {
      res.setHeader('Strict-Transport-Security', 'max-age=31536000; includeSubDomains');
    }
    next();
  });

  // CORS + CSRF Origin enforcement for browser mutating requests (reverse-proxy aware via X-Forwarded-Host / APP_URL)
  app.use('/api', (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
    const allowedEnv = (process.env.ALLOWED_ORIGINS || '')
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const origin = req.header('origin');
    const hostHeader = req.header('host')?.trim();
    const forwardedHostHeader = req
      .header('x-forwarded-host')
      ?.split(',')[0]
      ?.trim();

    let appUrlHost: string | null = null;
    if (process.env.APP_URL?.trim()) {
      try {
        appUrlHost = new URL(process.env.APP_URL.trim()).host;
      } catch {
        appUrlHost = null;
      }
    }

    const vercelHosts = [
      process.env.VERCEL_URL?.trim(),
      process.env.VERCEL_BRANCH_URL?.trim(),
      process.env.VERCEL_PROJECT_PRODUCTION_URL?.trim(),
    ].filter((v): v is string => Boolean(v));

    const allowedHosts = new Set(
      [hostHeader, forwardedHostHeader, appUrlHost, ...vercelHosts].filter((v): v is string => Boolean(v))
    );

    const isSameOrigin = (() => {
      if (!origin) return true;
      try {
        const parsed = new URL(origin);
        return allowedHosts.has(parsed.host);
      } catch {
        return false;
      }
    })();

    const isAllowedOrigin = !origin || isSameOrigin || allowedEnv.includes(origin);

    if (!isAllowedOrigin) {
      const msg = `Cross-origin request blocked by CORS/CSRF policy (${origin}).`;
      res.status(403).json({
        success: false,
        error: msg,
        message: msg,
        code: 'ORIGIN_BLOCKED',
        requestId: req.requestId,
      });
      return;
    }

    if (origin && isAllowedOrigin) {
      res.setHeader('Access-Control-Allow-Origin', origin);
      res.setHeader('Vary', 'Origin');
      res.setHeader(
        'Access-Control-Allow-Headers',
        'Content-Type, Authorization, x-workspace-id, x-workspace-token, x-request-id'
      );
      res.setHeader('Access-Control-Expose-Headers', 'x-request-id');
      res.setHeader('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, OPTIONS');
    }

    if (req.method === 'OPTIONS') {
      res.status(204).end();
      return;
    }

    next();
  });

  // Reject new /api requests during graceful shutdown
  app.use('/api', (req: Request, res: Response, next: NextFunction) => {
    if (isShuttingDown && req.path !== '/health/live') {
      res.status(503).json({ error: 'Server is shutting down cleanly. Please retry shortly.' });
      return;
    }
    next();
  });

  app.use(express.json({ limit: '25mb' }));

  // Attach authenticated user if valid Bearer token is provided
  app.use('/api', (req: AuthenticatedRequest, _res: Response, next: NextFunction) => {
    const token = extractBearerToken(req);
    req.authUser = token ? verifySessionToken(token) : null;
    next();
  });

  const askLimiter = createRateLimiter('ask', Number(process.env.RATE_LIMIT_ASK_MAX) || 60, 60_000);
  const uploadLimiter = createRateLimiter('upload', Number(process.env.RATE_LIMIT_UPLOAD_MAX) || 20, 60_000);
  const benchLimiter = createRateLimiter('benchmark', Number(process.env.RATE_LIMIT_BENCH_MAX) || 8, 60_000);
  const authLimiter = createRateLimiter('auth', Number(process.env.RATE_LIMIT_AUTH_MAX) || 20, 60_000);

  // Health & Readiness & Metrics endpoints
  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ ok: !isShuttingDown, service: 'hybrid-rag-copilot' });
  });

  const handleLiveness = (_req: Request, res: Response) => {
    if (isShuttingDown) {
      res.status(503).json({ status: 'shutting_down', service: 'hybrid-rag-copilot' });
      return;
    }
    res.json({
      status: 'alive',
      service: 'hybrid-rag-copilot',
      uptimeSec: Math.round(process.uptime()),
      timestamp: new Date().toISOString(),
    });
  };
  app.get('/api/health/live', handleLiveness);
  app.get('/api/live', handleLiveness);

  const handleReadiness = async (_req: Request, res: Response) => {
    try {
      const storage = verifyStorageHealth();
      const diag = getStorageDiagnostics();
      if (!storage.writable || isShuttingDown) {
        res.status(503).json({
          ready: false,
          storageWritable: storage.writable,
          storageAdapter: diag.adapter,
          durableWarning: diag.durableWarning,
          error: isShuttingDown
            ? 'Server is shutting down cleanly.'
            : storage.reason || 'Workspace storage is not writable.',
        });
        return;
      }

      const provider = await detectProviderStatus();
      const localModels = getLocalModelRuntimeState();
      res.status(200).json({
        ready: true,
        storageWritable: true,
        storageAdapter: diag.adapter,
        durableWarning: diag.durableWarning,
        localModels,
        providers: {
          llmProvider: provider.activeLlmProvider,
          llmModel: provider.activeLlmModel,
          generationStatus: provider.generationStatus,
          generationAvailable: provider.generationAvailable,
          embeddingEngine: provider.activeEmbeddingEngine,
          rerankerEngine: provider.activeRerankerEngine,
          rerankerMode: provider.rerankerInfo.mode,
        },
        authRequired: isAuthRequired(),
        ocrPolicy: provider.ocrPolicy,
      });
    } catch (err) {
      res.status(503).json({
        ready: false,
        storageWritable: false,
        error: err instanceof Error ? err.message : 'Readiness probe failed.',
      });
    }
  };
  app.get('/api/health/ready', handleReadiness);
  app.get('/api/ready', handleReadiness);

  app.get('/api/health/providers', async (_req: Request, res: Response) => {
    const provider = await detectProviderStatus();
    res.json({
      activeLlmProvider: provider.activeLlmProvider,
      activeLlmModel: provider.activeLlmModel,
      generationStatus: provider.generationStatus,
      generationAvailable: provider.generationAvailable,
      faithfulnessJudgeAvailable: provider.faithfulnessJudgeAvailable,
      faithfulnessJudgeModel: provider.faithfulnessJudgeModel,
      sameFamilyJudgeBias: provider.sameFamilyJudgeBias,
      activeEmbeddingEngine: provider.activeEmbeddingEngine,
      activeRerankerEngine: provider.activeRerankerEngine,
      rerankerInfo: provider.rerankerInfo,
      ocrPolicy: provider.ocrPolicy,
      providerReason: provider.providerReason,
      supportedProviders: provider.supportedProviders,
      localModels: getLocalModelRuntimeState(),
    });
  });

  app.get('/api/metrics', (req: AuthenticatedRequest, res: Response) => {
    if (isAuthRequired() && !req.authUser) {
      res.status(401).json({ error: 'Authentication required to inspect runtime metrics.' });
      return;
    }
    res.json(getOperationalMetricsSnapshot(getStorageRoot()));
  });

  // Authentication endpoints
  app.get('/api/auth/status', (req: AuthenticatedRequest, res: Response) => {
    const summary = getAuthStatusSummary();
    res.json({
      ...summary,
      authenticated: Boolean(req.authUser),
      user: req.authUser
        ? {
            userId: req.authUser.userId,
            username: req.authUser.username,
            role: req.authUser.role,
          }
        : null,
    });
  });

  app.post('/api/auth/setup', authLimiter, (req: AuthenticatedRequest, res: Response) => {
    const parsed = AuthCredentialsSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message || 'Invalid account credentials.' });
      return;
    }
    try {
      const result = registerOrSetupUser({
        username: parsed.data.username,
        password: parsed.data.password,
        role: parsed.data.role,
        requireFirstRunOrAdmin: req.authUser ?? null,
      });
      res.status(201).json(result);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Account registration failed.';
      res.status(msg.includes('exists') ? 409 : 400).json({ error: msg });
    }
  });

  app.post('/api/auth/login', authLimiter, (req: Request, res: Response) => {
    const parsed = AuthCredentialsSchema.pick({ username: true, password: true }).safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Username and password are required.' });
      return;
    }
    const result = authenticateUser(parsed.data);
    if (!result) {
      incrementMetric('authFailures');
      res.status(401).json({ error: 'Invalid username or password.' });
      return;
    }
    res.json(result);
  });

  app.post('/api/auth/logout', (req: Request, res: Response) => {
    const token = extractBearerToken(req);
    if (!token || !revokeSessionToken(token)) {
      res.status(401).json({ error: 'Valid session Bearer token required.' });
      return;
    }
    res.json({ ok: true, revoked: true });
  });

  app.post('/api/auth/rotate', (req: AuthenticatedRequest, res: Response) => {
    if (!req.authUser) {
      res.status(401).json({ error: 'Authentication required to rotate session tokens.' });
      return;
    }
    const nextToken = rotateUserTokens(req.authUser.userId);
    if (!nextToken) {
      res.status(404).json({ error: 'User account not found.' });
      return;
    }
    res.json({ token: nextToken, rotatedAt: new Date().toISOString() });
  });

  // Workspace bootstrap (idempotent, lock-serialized initialization & recovery)
  app.get(
    '/api/workspace/bootstrap',
    requireWorkspaceAccess('read'),
    async (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
      const tStart = performance.now();
      try {
        const workspaceId = getWorkspaceIdFromRequest(req);
        const ws = await initializeWorkspace(workspaceId);
        const status = await getProviderAndIndexStatus(workspaceId, ws);
        const workspaceToken = !isAuthRequired()
          ? signWorkspaceCapabilityToken(ws.workspaceId)
          : undefined;
        const durationMs = Number((performance.now() - tStart).toFixed(2));
        recordWorkspaceInitLatency(durationMs);
        incrementMetric('workspaceInitsSucceeded');
        if ((ws.recoveredArtifacts?.length ?? 0) > 0) {
          incrementMetric('workspaceInitsRecovered');
        }
        res.json({
          workspaceId: ws.workspaceId,
          workspaceToken,
          authRequired: isAuthRequired(),
          lifecycleState: ws.lifecycleState,
          lifecycleMessage: ws.lifecycleMessage,
          recoveredArtifacts: ws.recoveredArtifacts ?? [],
          restoredExisting: Boolean(ws.restoredExisting),
          storageHealth: status.storageHealth,
          documents: ws.manifest.documents,
          settings: ws.settings,
          status,
          latestBenchmark: ws.latestBenchmark,
          benchmarkHistory: ws.benchmarkHistory,
          activities: ws.activities,
          samplePrompts: SAMPLE_DEMO_PROMPTS,
          evalQuestionCount: SAMPLE_EVALUATION_DATASET.length,
          expandedEvalQuestionCount: EXPANDED_100_EVALUATION_DATASET.length,
          requestId: req.requestId,
        });
      } catch (err) {
        incrementMetric('workspaceInitsFailed');
        next(err);
      }
    }
  );

  // Sample corpus & Document endpoints
  app.post(
    '/api/documents/sample',
    requireWorkspaceAccess('write'),
    async (req: Request, res: Response, next: NextFunction) => {
      try {
        const workspaceId = getWorkspaceIdFromRequest(req);
        const result = await loadSampleKnowledgeBase(workspaceId);
        const status = await getProviderAndIndexStatus(workspaceId);
        const ws = loadWorkspace(workspaceId);
        res.json({
          outcomes: result.outcomes,
          documents: result.documents,
          status,
          activities: ws.activities,
        });
      } catch (err) {
        next(err);
      }
    }
  );

  app.post(
    '/api/documents/upload',
    requireWorkspaceAccess('write'),
    uploadLimiter,
    (req: Request, res: Response, next: NextFunction) => {
      upload.array('files', 10)(req, res, (err: unknown) => {
        if (err instanceof multer.MulterError) {
          if (err.code === 'LIMIT_FILE_SIZE') {
            res.status(413).json({ error: 'Uploaded file exceeds the 15 MB per-file size limit.' });
            return;
          }
          res.status(400).json({ error: `Upload limit error: ${err.message}` });
          return;
        }
        if (err) {
          next(err);
          return;
        }
        next();
      });
    },
    async (req: Request, res: Response, next: NextFunction) => {
      try {
        const workspaceId = getWorkspaceIdFromRequest(req);
        const files = (req.files as Express.Multer.File[]) || [];
        if (files.length === 0) {
          res.status(400).json({ error: 'No files were attached to the upload request.' });
          return;
        }
        const inputs = files.map((f) => ({
          filename: f.originalname,
          buffer: f.buffer,
          mimetype: f.mimetype,
          isSample: false,
        }));
        const result = await ingestDocumentsIntoWorkspace(workspaceId, inputs);
        const status = await getProviderAndIndexStatus(workspaceId);
        const ws = loadWorkspace(workspaceId);
        res.json({
          outcomes: result.outcomes,
          documents: result.documents,
          status,
          activities: ws.activities,
        });
      } catch (err) {
        next(err);
      }
    }
  );

  app.get(
    '/api/documents/:documentId/chunks',
    requireWorkspaceAccess('read'),
    (req: Request, res: Response, next: NextFunction) => {
      try {
        const workspaceId = getWorkspaceIdFromRequest(req);
        const documentId = String(req.params.documentId || '');
        const detail = getDocumentChunks(workspaceId, documentId);
        res.json(detail);
      } catch (err) {
        next(err);
      }
    }
  );

  app.post(
    '/api/documents/:documentId/reindex',
    requireWorkspaceAccess('write'),
    async (req: Request, res: Response, next: NextFunction) => {
      try {
        const workspaceId = getWorkspaceIdFromRequest(req);
        const documentId = String(req.params.documentId || '');
        const documents = await reindexSingleDocument(workspaceId, documentId);
        const status = await getProviderAndIndexStatus(workspaceId);
        const ws = loadWorkspace(workspaceId);
        res.json({ documents, status, activities: ws.activities });
      } catch (err) {
        next(err);
      }
    }
  );

  app.delete(
    '/api/documents/:documentId',
    requireWorkspaceAccess('delete'),
    async (req: Request, res: Response, next: NextFunction) => {
      try {
        const workspaceId = getWorkspaceIdFromRequest(req);
        const documentId = String(req.params.documentId || '');
        const documents = await deleteDocumentFromWorkspace(workspaceId, documentId);
        const status = await getProviderAndIndexStatus(workspaceId);
        const ws = loadWorkspace(workspaceId);
        res.json({ documents, status, activities: ws.activities });
      } catch (err) {
        next(err);
      }
    }
  );

  app.post(
    '/api/index/rebuild',
    requireWorkspaceAccess('write'),
    async (req: Request, res: Response, next: NextFunction) => {
      try {
        const workspaceId = getWorkspaceIdFromRequest(req);
        const summary = await rebuildWorkspaceIndex(workspaceId);
        const ws = loadWorkspace(workspaceId);
        const status = await getProviderAndIndexStatus(workspaceId);
        res.json({
          summary,
          documents: ws.manifest.documents,
          status,
          activities: ws.activities,
        });
      } catch (err) {
        next(err);
      }
    }
  );

  // Q&A + Streaming + Faithfulness Evaluation
  app.post(
    '/api/ask',
    requireWorkspaceAccess('read'),
    askLimiter,
    async (req: Request, res: Response, next: NextFunction) => {
      try {
        const parsed = AskSchema.safeParse(req.body);
        if (!parsed.success) {
          res.status(400).json({ error: parsed.error.issues[0]?.message || 'Invalid request' });
          return;
        }
        const workspaceId = getWorkspaceIdFromRequest(req);
        const answer = await askDocuments({
          workspaceId,
          question: parsed.data.question,
          retrievalMode: parsed.data.retrievalMode,
          documentIds: parsed.data.documentIds,
          history: parsed.data.history,
        });
        res.json(answer);
      } catch (err) {
        next(err);
      }
    }
  );

  app.post(
    '/api/ask/stream',
    requireWorkspaceAccess('read'),
    askLimiter,
    async (req: Request, res: Response) => {
      const parsed = AskSchema.safeParse(req.body);
      if (!parsed.success) {
        res.status(400).json({ error: parsed.error.issues[0]?.message || 'Invalid request' });
        return;
      }

      const workspaceId = getWorkspaceIdFromRequest(req);
      const controller = new AbortController();
      activeStreamControllers.add(controller);
      let closed = false;

      res.on('close', () => {
        if (!res.writableEnded) {
          closed = true;
          controller.abort();
        }
      });

      res.setHeader('Content-Type', 'text/event-stream');
      res.setHeader('Cache-Control', 'no-cache, no-transform');
      res.setHeader('Connection', 'keep-alive');
      res.setHeader('X-Accel-Buffering', 'no');
      res.flushHeaders?.();

      const writeEvent = (payload: unknown) => {
        if (closed) return;
        res.write(`data: ${JSON.stringify(payload)}\n\n`);
      };

      const heartbeatTimer = setInterval(() => {
        if (!closed) {
          res.write(': keepalive\n\n');
        }
      }, 15_000);

      try {
        await streamAskDocuments({
          workspaceId,
          question: parsed.data.question,
          retrievalMode: parsed.data.retrievalMode,
          documentIds: parsed.data.documentIds,
          history: parsed.data.history,
          signal: controller.signal,
          emit: (event) => writeEvent(event),
        });
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Streaming failed.';
        writeEvent({ type: 'error', message });
      } finally {
        clearInterval(heartbeatTimer);
        activeStreamControllers.delete(controller);
        if (!closed) {
          res.end();
        }
      }
    }
  );

  app.post(
    '/api/evaluate/faithfulness',
    requireWorkspaceAccess('read'),
    askLimiter,
    async (req: Request, res: Response, next: NextFunction) => {
      try {
        const parsed = FaithfulnessEvalSchema.safeParse(req.body);
        if (!parsed.success) {
          res.status(400).json({ error: parsed.error.issues[0]?.message || 'Invalid faithfulness payload.' });
          return;
        }
        const result = await evaluateAnswerFaithfulness({
          question: parsed.data.question,
          answer: parsed.data.answer,
          sources: parsed.data.sources,
          generationProviderLabel: parsed.data.generationProviderLabel,
          expectedAbstention: parsed.data.expectedAbstention ?? null,
        });
        res.json(result);
      } catch (err) {
        next(err);
      }
    }
  );

  app.post(
    '/api/inspect',
    requireWorkspaceAccess('read'),
    async (req: Request, res: Response, next: NextFunction) => {
      try {
        const parsed = InspectSchema.safeParse(req.body);
        if (!parsed.success) {
          res.status(400).json({ error: parsed.error.issues[0]?.message || 'Invalid query' });
          return;
        }
        const workspaceId = getWorkspaceIdFromRequest(req);
        const inspection = await inspectRetrievalPipeline({
          workspaceId,
          query: parsed.data.query,
          documentIds: parsed.data.documentIds,
        });
        res.json(inspection);
      } catch (err) {
        next(err);
      }
    }
  );

  // Benchmarks
  app.post(
    '/api/benchmarks/run',
    requireWorkspaceAccess('write'),
    benchLimiter,
    async (req: Request, res: Response, next: NextFunction) => {
      try {
        const parsed = BenchmarkRunSchema.safeParse(req.body ?? {});
        if (!parsed.success) {
          res.status(400).json({ error: 'Invalid benchmark configuration' });
          return;
        }
        const workspaceId = getWorkspaceIdFromRequest(req);
        const report = await runComparativeBenchmark({
          workspaceId,
          includeGenerationEval: parsed.data.includeGenerationEval,
          dataset: parsed.data.dataset,
        });
        const ws = loadWorkspace(workspaceId);
        const status = await getProviderAndIndexStatus(workspaceId);
        res.json({
          report,
          documents: ws.manifest.documents,
          status,
          benchmarkHistory: ws.benchmarkHistory,
          activities: ws.activities,
        });
      } catch (err) {
        next(err);
      }
    }
  );

  app.get(
    '/api/benchmarks/export',
    requireWorkspaceAccess('read'),
    (req: Request, res: Response) => {
      const workspaceId = getWorkspaceIdFromRequest(req);
      const ws = loadWorkspace(workspaceId);
      const reportId = typeof req.query.reportId === 'string' ? req.query.reportId : undefined;
      const report =
        (reportId && ws.benchmarkHistory.find((r) => r.reportId === reportId)) ||
        ws.latestBenchmark;

      if (!report) {
        res.status(404).json({ error: 'No benchmark report has been executed yet.' });
        return;
      }

      const format = req.query.format === 'csv' ? 'csv' : 'json';
      if (format === 'json') {
        res.setHeader('Content-Type', 'application/json');
        res.setHeader(
          'Content-Disposition',
          `attachment; filename="hybrid_rag_benchmark_${report.reportId}.json"`
        );
        res.send(JSON.stringify(report, null, 2));
        return;
      }

      const header = [
        'configId',
        'label',
        'retrievalMethod',
        'rerankingMethod',
        'rerankerMode',
        'questionCount',
        'recallAt3',
        'recallAt5',
        'recallAt10',
        'hitRateAt3',
        'hitRateAt5',
        'hitRateAt10',
        'mrr',
        'ndcgAt5',
        'ndcgAt10',
        'avgRetrievalLatencyMs',
        'avgRerankingLatencyMs',
        'citationValidityRate',
        'citationCoverageRate',
        'unsupportedClaimRate',
        'abstentionAccuracy',
        'faithfulnessEstimate',
      ];
      const rows = report.summaries.map((s) =>
        [
          s.configId,
          `"${s.label}"`,
          `"${s.retrievalMethod}"`,
          `"${s.rerankingMethod}"`,
          s.rerankerMode,
          s.questionCount,
          s.recallAt3,
          s.recallAt5,
          s.recallAt10,
          s.hitRateAt3,
          s.hitRateAt5,
          s.hitRateAt10,
          s.mrr,
          s.ndcgAt5,
          s.ndcgAt10,
          s.avgRetrievalLatencyMs,
          s.avgRerankingLatencyMs,
          s.citationValidityRate ?? 'unavailable',
          s.citationCoverageRate ?? 'unavailable',
          s.unsupportedClaimRate ?? 'unavailable',
          s.abstentionAccuracy ?? 'unavailable',
          s.faithfulnessEstimate ?? 'unavailable',
        ].join(',')
      );
      res.setHeader('Content-Type', 'text/csv');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="hybrid_rag_benchmark_${report.reportId}.csv"`
      );
      res.send([header.join(','), ...rows].join('\n'));
    }
  );

  // Settings
  app.put(
    '/api/settings',
    requireWorkspaceAccess('write'),
    async (req: Request, res: Response, next: NextFunction) => {
      try {
        const parsed = SettingsSchema.safeParse(req.body);
        if (!parsed.success) {
          res.status(400).json({ error: parsed.error.issues[0]?.message || 'Invalid settings' });
          return;
        }
        const workspaceId = getWorkspaceIdFromRequest(req);
        const settings = await updateWorkspaceSettings(workspaceId, parsed.data);
        const status = await getProviderAndIndexStatus(workspaceId);
        res.json({ settings, status });
      } catch (err) {
        next(err);
      }
    }
  );

  // Workspace Backup & Restore
  app.post(
    '/api/workspaces/backup',
    requireWorkspaceAccess('read'),
    (req: Request, res: Response, next: NextFunction) => {
      try {
        const workspaceId = getWorkspaceIdFromRequest(req);
        const bundle = exportWorkspaceBackup(workspaceId);
        incrementMetric('backupsCreated');
        res.setHeader('Content-Type', 'application/json');
        res.setHeader(
          'Content-Disposition',
          `attachment; filename="hybrid_rag_backup_${workspaceId}.json"`
        );
        res.json(bundle);
      } catch (err) {
        next(err);
      }
    }
  );

  app.post(
    '/api/workspaces/restore',
    requireWorkspaceAccess('admin'),
    (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
      try {
        const workspaceId = getWorkspaceIdFromRequest(req);
        const bundle = req.body as WorkspaceBackupBundle;
        const restored = restoreWorkspaceBackup(workspaceId, bundle, req.authUser?.userId ?? null);
        incrementMetric('backupsRestored');
        res.json({
          ok: true,
          workspaceId: restored.workspaceId,
          documentCount: restored.manifest.documents.length,
          chunkCount: restored.chunks.length,
          embeddingEngine: restored.manifest.embeddingEngine,
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Workspace restore failed.';
        res.status(400).json({ error: msg });
        return;
      }
    }
  );

  // JSON 404 for unknown /api/* routes (must precede SPA fallback)
  app.use('/api', (req: AuthenticatedRequest, res: Response) => {
    const msg = `API route not found: ${req.method} ${req.originalUrl}`;
    res.status(404).json({
      success: false,
      error: msg,
      message: msg,
      code: 'NOT_FOUND',
      requestId: req.requestId,
    });
  });

  // JSON error handler for /api/* (never expose stack traces)
  app.use('/api', (err: unknown, req: AuthenticatedRequest, res: Response, _next: NextFunction) => {
    const rawMsg = err instanceof Error ? err.message : 'Internal server error';
    const isStorageUnavailable = err instanceof StorageUnavailableError;
    const isNotFound = err instanceof NotFoundError;
    const status = isStorageUnavailable ? 503 : isNotFound ? 404 : 500;
    const code = isStorageUnavailable
      ? 'STORAGE_UNAVAILABLE'
      : isNotFound
        ? 'NOT_FOUND'
        : 'INTERNAL_ERROR';
    const message =
      process.env.NODE_ENV === 'production' && status === 500
        ? 'Internal server error'
        : rawMsg;
    emitStructuredLog({
      severity: 'ERROR',
      requestId: req.requestId,
      workspaceId: getWorkspaceIdFromRequest(req),
      operation: 'api_error_handler',
      statusCode: status,
      errorCategory: code,
      detail: rawMsg,
    });
    res.status(status).json({
      success: false,
      error: message,
      message,
      code,
      requestId: req.requestId,
    });
  });

  const isServerless = Boolean(
    options?.serverless ||
      process.env.VERCEL ||
      process.env.VERCEL_ENV ||
      process.env.AWS_LAMBDA_FUNCTION_NAME ||
      process.env.FUNCTION_TARGET
  );
  const distDir = path.resolve(process.cwd(), 'dist');
  const isNpmStart = process.env.npm_lifecycle_event === 'start';
  const isDevExplicit =
    !options?.forceProductionStatic &&
    !isServerless &&
    !isNpmStart &&
    (process.env.NODE_ENV === 'development' || process.argv.includes('--dev'));
  const hasBuiltDist = fs.existsSync(path.join(distDir, 'index.html'));
  const isProd =
    Boolean(options?.forceProductionStatic) ||
    isServerless ||
    process.env.NODE_ENV === 'production' ||
    isNpmStart ||
    (!isDevExplicit && hasBuiltDist);

  if (isProd && hasBuiltDist) {
    app.use(express.static(distDir));
    app.get('*', (req, res, next) => {
      if (req.path.startsWith('/api')) {
        next();
        return;
      }
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else if (!isProd) {
    const viteModuleName = ['vi', 'te'].join('');
    const { createServer: createViteServer } = await import(/* @vite-ignore */ viteModuleName);
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else if (!isServerless) {
    app.get('*', (req, res, next) => {
      if (req.path.startsWith('/api')) {
        next();
        return;
      }
      res
        .status(503)
        .send('Production frontend bundle not found. Run "npm run build" before starting the server.');
    });
  }

  return {
    app,
    activeStreamControllers,
    setShuttingDown: (val: boolean) => {
      isShuttingDown = val;
    },
  };
}

export async function startServer() {
  const { app, activeStreamControllers, setShuttingDown } = await createApp();

  const server: http.Server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`Hybrid RAG Copilot server listening on http://0.0.0.0:${PORT}`);
    // Non-blocking warmup for local ONNX models when enabled
    if (process.env.WARMUP_LOCAL_MODELS !== 'false') {
      void warmupLocalModels().catch(() => {});
    }
  });

  let shuttingDownStarted = false;
  const gracefulShutdown = async (signalName: string) => {
    if (shuttingDownStarted) return;
    shuttingDownStarted = true;
    setShuttingDown(true);
    emitStructuredLog({
      severity: 'INFO',
      operation: 'graceful_shutdown_start',
      detail: `Received ${signalName}; draining connections and workspace locks.`,
    });

    for (const ctrl of activeStreamControllers) {
      ctrl.abort();
    }

    await waitForActiveWorkspaceLocks(5000);

    server.close(() => {
      emitStructuredLog({
        severity: 'INFO',
        operation: 'graceful_shutdown_complete',
        detail: 'HTTP server closed cleanly.',
      });
      process.exit(0);
    });
    server.closeIdleConnections?.();

    setTimeout(() => {
      server.closeAllConnections?.();
      process.exit(0);
    }, 3000).unref();
  };

  process.on('SIGTERM', () => void gracefulShutdown('SIGTERM'));
  process.on('SIGINT', () => void gracefulShutdown('SIGINT'));
  return server;
}

const isEntrypoint = (() => {
  try {
    return Boolean(
      process.argv[1] &&
        path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url))
    );
  } catch {
    return false;
  }
})();

if (isEntrypoint && process.env.SKIP_SERVER_LISTEN !== 'true') {
  startServer().catch((err) => {
    console.error('Failed to start Hybrid RAG Copilot server:', err);
    process.exit(1);
  });
}
