import type { ProviderHealthState } from '../src/rag/types.ts';

export type ProviderId = 'gemini' | 'ollama' | 'huggingface';

export interface ProviderRuntimeRecord {
  status: ProviderHealthState;
  lastSuccessAt: string | null;
  lastFailureAt: string | null;
  lastErrorCategory: string | null;
  lastErrorMessage: string | null;
  cooldownUntilMs: number;
  consecutiveFailures: number;
}

export interface ClassifiedProviderError {
  category:
    | 'auth_failure'
    | 'invalid_request'
    | 'quota_exhausted'
    | 'rate_limited'
    | 'timeout'
    | 'transient_unavailable'
    | 'network_error'
    | 'unknown_error';
  retryable: boolean;
  retryAfterMs: number | null;
  healthState: ProviderHealthState;
  sanitizedMessage: string;
}

const providerRecords = new Map<ProviderId, ProviderRuntimeRecord>();

function getOrCreateRecord(id: ProviderId): ProviderRuntimeRecord {
  let rec = providerRecords.get(id);
  if (!rec) {
    rec = {
      status: 'not_configured',
      lastSuccessAt: null,
      lastFailureAt: null,
      lastErrorCategory: null,
      lastErrorMessage: null,
      cooldownUntilMs: 0,
      consecutiveFailures: 0,
    };
    providerRecords.set(id, rec);
  }
  return rec;
}

export function resetProviderHealthForTests(): void {
  providerRecords.clear();
}

export function getProviderRuntimeRecord(id: ProviderId): ProviderRuntimeRecord {
  const rec = getOrCreateRecord(id);
  // Automatically recover from temporary cooldown once elapsed
  if (rec.status === 'rate_limited' && rec.cooldownUntilMs > 0 && Date.now() >= rec.cooldownUntilMs) {
    return {
      ...rec,
      status: 'degraded',
    };
  }
  return { ...rec };
}

export function markProviderSuccess(id: ProviderId): void {
  const rec = getOrCreateRecord(id);
  rec.status = 'available';
  rec.lastSuccessAt = new Date().toISOString();
  rec.lastErrorCategory = null;
  rec.lastErrorMessage = null;
  rec.cooldownUntilMs = 0;
  rec.consecutiveFailures = 0;
}

export function markProviderFailure(id: ProviderId, classified: ClassifiedProviderError): void {
  const rec = getOrCreateRecord(id);
  rec.status = classified.healthState;
  rec.lastFailureAt = new Date().toISOString();
  rec.lastErrorCategory = classified.category;
  rec.lastErrorMessage = classified.sanitizedMessage;
  rec.consecutiveFailures += 1;

  if (classified.category === 'quota_exhausted') {
    rec.cooldownUntilMs = Date.now() + 90_000;
  } else if (classified.category === 'rate_limited') {
    rec.cooldownUntilMs = Date.now() + Math.min(45_000, classified.retryAfterMs ?? 15_000);
  } else if (classified.healthState === 'auth_failure') {
    rec.cooldownUntilMs = Date.now() + 10 * 60 * 1000;
  }
}

export function isProviderInHardCooldown(id: ProviderId): {
  blocked: boolean;
  reason?: string;
  state: ProviderHealthState;
} {
  const rec = getOrCreateRecord(id);
  if (rec.status === 'auth_failure') {
    return {
      blocked: true,
      state: 'auth_failure',
      reason: rec.lastErrorMessage || `${id} authentication failed.`,
    };
  }
  if (rec.status === 'rate_limited' && rec.cooldownUntilMs > Date.now()) {
    return {
      blocked: true,
      state: 'rate_limited',
      reason: rec.lastErrorMessage || `${id} quota/rate limit active.`,
    };
  }
  return { blocked: false, state: rec.status };
}

export function redactProviderSecrets(text: string): string {
  return text
    .replace(/AIza[0-9A-Za-z_-]{15,}/g, '[REDACTED_GEMINI_KEY]')
    .replace(/hf_[0-9A-Za-z]{10,}/g, '[REDACTED_HF_TOKEN]')
    .replace(/Bearer\s+[A-Za-z0-9._-]+/gi, 'Bearer [REDACTED_TOKEN]');
}

export function parseRetryAfterMs(headerVal: string | null | undefined, bodyText?: string): number | null {
  if (headerVal) {
    const sec = Number(headerVal);
    if (Number.isFinite(sec) && sec > 0) {
      return Math.min(120_000, Math.round(sec * 1000));
    }
    const dt = Date.parse(headerVal);
    if (!Number.isNaN(dt) && dt > Date.now()) {
      return Math.min(120_000, dt - Date.now());
    }
  }
  if (bodyText) {
    const match = bodyText.match(/retry\s*(?:in|after)\s*(\d+(?:\.\d+)?)\s*s/i);
    if (match) {
      return Math.min(120_000, Math.round(Number(match[1]) * 1000));
    }
    const jsonDelay = bodyText.match(/"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"/i);
    if (jsonDelay) {
      return Math.min(120_000, Math.round(Number(jsonDelay[1]) * 1000));
    }
  }
  return null;
}

export function classifyProviderError(err: unknown, retryAfterHeader?: string | null): ClassifiedProviderError {
  const raw = redactProviderSecrets(err instanceof Error ? err.message : String(err));
  const lower = raw.toLowerCase();

  if (
    lower.includes('401') ||
    lower.includes('403') ||
    lower.includes('unauthenticated') ||
    lower.includes('permission_denied') ||
    lower.includes('api key not valid') ||
    lower.includes('invalid api key')
  ) {
    return {
      category: 'auth_failure',
      retryable: false,
      retryAfterMs: null,
      healthState: 'auth_failure',
      sanitizedMessage: raw,
    };
  }

  if (lower.includes('400') || lower.includes('invalid_argument')) {
    return {
      category: 'invalid_request',
      retryable: false,
      retryAfterMs: null,
      healthState: 'degraded',
      sanitizedMessage: raw,
    };
  }

  const isExplicitPerMinute =
    lower.includes('perminute') ||
    lower.includes('per_minute') ||
    lower.includes('per-minute') ||
    lower.includes('requests_per_minute') ||
    lower.includes('tokens_per_minute') ||
    lower.includes('rate limit');

  const isDailyQuotaExhausted =
    !isExplicitPerMinute &&
    (lower.includes('quota') ||
      lower.includes('resource_exhausted') ||
      lower.includes('perday') ||
      lower.includes('daily') ||
      lower.includes('limit: 0') ||
      lower.includes('limit: 20'));

  if (lower.includes('429') || isDailyQuotaExhausted || isExplicitPerMinute) {
    const retryAfterMs = parseRetryAfterMs(retryAfterHeader, raw);
    if (isDailyQuotaExhausted && (retryAfterMs === null || retryAfterMs > 45_000)) {
      return {
        category: 'quota_exhausted',
        retryable: false,
        retryAfterMs,
        healthState: 'rate_limited',
        sanitizedMessage: raw,
      };
    }
    return {
      category: 'rate_limited',
      retryable: true,
      retryAfterMs: retryAfterMs ?? 2500,
      healthState: 'rate_limited',
      sanitizedMessage: raw,
    };
  }

  if (lower.includes('abort') || lower.includes('timeout') || lower.includes('timed out')) {
    return {
      category: 'timeout',
      retryable: true,
      retryAfterMs: 800,
      healthState: 'degraded',
      sanitizedMessage: raw,
    };
  }

  if (
    lower.includes('503') ||
    lower.includes('502') ||
    lower.includes('504') ||
    lower.includes('unavailable') ||
    lower.includes('high demand') ||
    lower.includes('overloaded')
  ) {
    return {
      category: 'transient_unavailable',
      retryable: true,
      retryAfterMs: 1800,
      healthState: 'degraded',
      sanitizedMessage: raw,
    };
  }

  if (
    lower.includes('econnrefused') ||
    lower.includes('enotfound') ||
    lower.includes('fetch failed') ||
    lower.includes('network')
  ) {
    return {
      category: 'network_error',
      retryable: true,
      retryAfterMs: 1000,
      healthState: 'unavailable',
      sanitizedMessage: raw,
    };
  }

  return {
    category: 'unknown_error',
    retryable: false,
    retryAfterMs: null,
    healthState: 'degraded',
    sanitizedMessage: raw,
  };
}

/**
 * Validates server-side OLLAMA_BASE_URL against SSRF / cloud metadata targets.
 * Blocks non-http(s) schemes, embedded URL credentials, link-local cloud metadata IPs
 * (169.254.0.0/16), and common metadata hostnames.
 */
export function validateOllamaBaseUrl(rawUrl: string | undefined | null): {
  valid: boolean;
  normalizedUrl: string | null;
  reason?: string;
} {
  if (!rawUrl || !rawUrl.trim()) {
    return { valid: false, normalizedUrl: null, reason: 'OLLAMA_BASE_URL is empty.' };
  }
  let parsed: URL;
  try {
    parsed = new URL(rawUrl.trim());
  } catch {
    return { valid: false, normalizedUrl: null, reason: 'Invalid OLLAMA_BASE_URL syntax.' };
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return { valid: false, normalizedUrl: null, reason: `Unsupported protocol "${parsed.protocol}" for Ollama.` };
  }

  if (parsed.username || parsed.password) {
    return { valid: false, normalizedUrl: null, reason: 'Embedded credentials in OLLAMA_BASE_URL are rejected.' };
  }

  const host = parsed.hostname.toLowerCase();
  if (
    host === '169.254.169.254' ||
    host.startsWith('169.254.') ||
    host === 'metadata.google.internal' ||
    host === 'metadata' ||
    host === '0.0.0.0' ||
    host.startsWith('fe80:')
  ) {
    return {
      valid: false,
      normalizedUrl: null,
      reason: `SSRF guard blocked disallowed host "${host}" in OLLAMA_BASE_URL.`,
    };
  }

  return {
    valid: true,
    normalizedUrl: `${parsed.protocol}//${parsed.host}${parsed.pathname.replace(/\/$/, '')}`,
  };
}
