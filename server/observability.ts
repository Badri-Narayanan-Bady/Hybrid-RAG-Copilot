import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { redactProviderSecrets } from './providerHealth.ts';

export interface StructuredLogEntry {
  timestamp: string;
  severity: 'INFO' | 'WARN' | 'ERROR';
  requestId?: string;
  workspaceId?: string;
  operation: string;
  durationMs?: number;
  provider?: string;
  model?: string;
  strategy?: string;
  statusCode?: number;
  errorCategory?: string;
  detail?: string;
}

const latencyBuckets = {
  initMs: [] as number[],
  retrievalMs: [] as number[],
  rerankingMs: [] as number[],
  generationMs: [] as number[],
  ttftMs: [] as number[],
};

const MAX_LATENCY_SAMPLES = 300;

const counters = {
  workspaceInitsSucceeded: 0,
  workspaceInitsRecovered: 0,
  workspaceInitsFailed: 0,
  documentsIngested: 0,
  documentsRejected: 0,
  documentsDeleted: 0,
  queriesExecuted: 0,
  streamsCancelled: 0,
  abstentionsTriggered: 0,
  citationRepairsTriggered: 0,
  providerErrors: 0,
  quotaErrors: 0,
  authFailures: 0,
  rateLimitsBlocked: 0,
  benchmarksRun: 0,
  backupsCreated: 0,
  backupsRestored: 0,
};

function recordLatency(bucket: keyof typeof latencyBuckets, ms: number | undefined): void {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms < 0) return;
  const arr = latencyBuckets[bucket];
  arr.push(Number(ms.toFixed(2)));
  if (arr.length > MAX_LATENCY_SAMPLES) {
    arr.shift();
  }
}

function percentile(values: number[], p: number): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

export function incrementMetric(key: keyof typeof counters, amount = 1): void {
  counters[key] += amount;
}

export function recordWorkspaceInitLatency(ms: number): void {
  recordLatency('initMs', ms);
}

export function recordQueryLatencies(params: {
  retrievalMs?: number;
  rerankingMs?: number;
  generationMs?: number;
  ttftMs?: number;
}): void {
  recordLatency('retrievalMs', params.retrievalMs);
  recordLatency('rerankingMs', params.rerankingMs);
  recordLatency('generationMs', params.generationMs);
  recordLatency('ttftMs', params.ttftMs);
}

export function generateRequestId(): string {
  return `req_${crypto.randomBytes(6).toString('hex')}`;
}

export function redactLogPayload<T>(input: T): T {
  if (typeof input === 'string') {
    return redactProviderSecrets(input) as unknown as T;
  }
  if (Array.isArray(input)) {
    return input.map((v) => redactLogPayload(v)) as unknown as T;
  }
  if (input && typeof input === 'object') {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(input)) {
      if (/authorization|cookie|secret|password|passcode|token|apiKey/i.test(k)) {
        out[k] = '[REDACTED]';
      } else {
        out[k] = redactLogPayload(v);
      }
    }
    return out as T;
  }
  return input;
}

export function emitStructuredLog(entry: Omit<StructuredLogEntry, 'timestamp'>): void {
  if (process.env.STRUCTURED_LOGS === 'false' || process.env.NODE_ENV === 'test') {
    return;
  }
  const safeEntry: StructuredLogEntry = redactLogPayload({
    timestamp: new Date().toISOString(),
    ...entry,
  });
  const line = JSON.stringify(safeEntry);
  if (safeEntry.severity === 'ERROR') {
    console.error(line);
  } else if (safeEntry.severity === 'WARN') {
    console.warn(line);
  } else {
    console.log(line);
  }
}

function getDirSizeBytes(dirPath: string): number {
  if (!fs.existsSync(dirPath)) return 0;
  let total = 0;
  for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
    const full = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      total += getDirSizeBytes(full);
    } else if (entry.isFile()) {
      try {
        total += fs.statSync(full).size;
      } catch {
        // ignore transient file
      }
    }
  }
  return total;
}

export function getOperationalMetricsSnapshot(storageRoot: string) {
  const mem = process.memoryUsage();
  return {
    service: 'hybrid-rag-copilot',
    uptimeSec: Math.round(process.uptime()),
    counters: { ...counters },
    latenciesMs: {
      workspaceInit: {
        samples: latencyBuckets.initMs.length,
        p50: percentile(latencyBuckets.initMs, 50),
        p95: percentile(latencyBuckets.initMs, 95),
      },
      retrieval: {
        samples: latencyBuckets.retrievalMs.length,
        p50: percentile(latencyBuckets.retrievalMs, 50),
        p95: percentile(latencyBuckets.retrievalMs, 95),
      },
      reranking: {
        samples: latencyBuckets.rerankingMs.length,
        p50: percentile(latencyBuckets.rerankingMs, 50),
        p95: percentile(latencyBuckets.rerankingMs, 95),
      },
      generation: {
        samples: latencyBuckets.generationMs.length,
        p50: percentile(latencyBuckets.generationMs, 50),
        p95: percentile(latencyBuckets.generationMs, 95),
      },
      ttft: {
        samples: latencyBuckets.ttftMs.length,
        p50: percentile(latencyBuckets.ttftMs, 50),
        p95: percentile(latencyBuckets.ttftMs, 95),
      },
    },
    resources: {
      rssBytes: mem.rss,
      heapUsedBytes: mem.heapUsed,
      heapTotalBytes: mem.heapTotal,
      workspaceStorageBytes: getDirSizeBytes(storageRoot),
    },
  };
}
