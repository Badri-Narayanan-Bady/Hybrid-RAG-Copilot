export function normalizeApiBaseUrl(
  raw?: string | null,
  options?: { isProduction?: boolean }
): string {
  const trimmed = (raw ?? '').trim();
  if (!trimmed) return '';

  // Strip trailing slashes and any accidental trailing /api segment
  let normalized = trimmed.replace(/\/+$/, '');
  if (/\/api$/i.test(normalized)) {
    normalized = normalized.slice(0, -4).replace(/\/+$/, '');
  }

  if (options?.isProduction) {
    try {
      const parsed = new URL(normalized);
      if (parsed.hostname === 'localhost' || parsed.hostname === '127.0.0.1') {
        return '';
      }
    } catch {
      if (/^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(normalized)) {
        return '';
      }
    }
  }

  return normalized;
}

export function resolveApiUrl(
  endpointPath: string,
  configuredBase?: string | null,
  options?: { isProduction?: boolean }
): string {
  const cleanPath = endpointPath.startsWith('/') ? endpointPath : `/${endpointPath}`;
  const base = normalizeApiBaseUrl(configuredBase, options);
  return base ? `${base}${cleanPath}` : cleanPath;
}
