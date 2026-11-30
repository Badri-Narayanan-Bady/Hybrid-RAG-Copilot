import 'dotenv/config';

const targetBase = (
  process.argv[2] ||
  process.env.DEPLOY_URL ||
  process.env.APP_URL ||
  'http://127.0.0.1:3000'
).replace(/\/+$/, '');

interface CheckResult {
  name: string;
  url: string;
  status: number;
  contentType: string;
  ok: boolean;
  detail: string;
}

async function probe(name: string, path: string, headers: Record<string, string> = {}): Promise<{
  res: Response;
  text: string;
  result: Omit<CheckResult, 'ok' | 'detail'>;
}> {
  const url = `${targetBase}${path}`;
  const res = await fetch(url, {
    method: 'GET',
    redirect: 'manual',
    headers,
  });
  const text = await res.text();
  return {
    res,
    text,
    result: {
      name,
      url,
      status: res.status,
      contentType: res.headers.get('content-type') || '',
    },
  };
}

async function main() {
  const checks: CheckResult[] = [];
  const authBearer = process.env.SMOKE_AUTH_TOKEN?.trim() || '';

  // 1. Frontend root
  {
    const { text, result } = await probe('Frontend root HTML', '/');
    const isAuthBridge = result.status === 302 && /__cookie_check|user_auth/i.test(text);
    const ok =
      result.status === 200 &&
      result.contentType.toLowerCase().includes('text/html') &&
      /Hybrid RAG Copilot/i.test(text);
    checks.push({
      ...result,
      ok,
      detail: isAuthBridge
        ? 'Blocked by Cloud Run / AI Studio auth bridge (302 cookie check).'
        : ok
          ? 'Served application HTML cleanly.'
          : `Unexpected response (${result.status} ${result.contentType}).`,
    });
  }

  // 2. Liveness & Readiness & Auth status
  for (const [name, path] of [
    ['Liveness endpoint', '/api/health/live'],
    ['Readiness endpoint', '/api/health/ready'],
    ['Auth status endpoint', '/api/auth/status'],
  ] as const) {
    const { text, result } = await probe(name, path);
    const isJson = result.contentType.toLowerCase().includes('application/json');
    const ok = result.status === 200 && isJson;
    checks.push({
      ...result,
      ok,
      detail: ok ? 'Returned 200 JSON.' : text.slice(0, 140),
    });
  }

  // 3. Unknown API route must return JSON 404, not HTML
  {
    const { text, result } = await probe('Unknown /api JSON 404', '/api/__smoke_nonexistent_route');
    const isJson = result.contentType.toLowerCase().includes('application/json');
    let code = '';
    if (isJson) {
      try {
        code = String((JSON.parse(text) as { code?: string }).code || '');
      } catch {
        code = '';
      }
    }
    const ok = result.status === 404 && isJson && code === 'NOT_FOUND';
    checks.push({
      ...result,
      ok,
      detail: ok ? 'Returned structured JSON 404 (NOT_FOUND).' : text.slice(0, 140),
    });
  }

  // 4. Workspace bootstrap read-only / non-destructive smoke check
  // Note: uses default_workspace when unauthenticated or SMOKE_AUTH_TOKEN when provided;
  // never creates or deletes user workspaces.
  {
    const headers: Record<string, string> = {};
    if (authBearer) {
      headers.Authorization = `Bearer ${authBearer}`;
    }
    const { text, result } = await probe('Workspace bootstrap', '/api/workspace/bootstrap', headers);
    const isJson = result.contentType.toLowerCase().includes('application/json');
    if (result.status === 401 && isJson && !authBearer) {
      checks.push({
        ...result,
        ok: true,
        detail: 'AUTH_REQUIRED=true enforced (401 JSON). Provide SMOKE_AUTH_TOKEN to verify authenticated bootstrap.',
      });
    } else if (result.status === 200 && isJson) {
      const parsed = JSON.parse(text) as { workspaceId?: string; status?: unknown; settings?: unknown };
      const ok = Boolean(parsed.workspaceId && parsed.status && parsed.settings);
      checks.push({
        ...result,
        ok,
        detail: ok ? `Workspace "${parsed.workspaceId}" initialized cleanly.` : 'Incomplete bootstrap JSON payload.',
      });
    } else {
      checks.push({
        ...result,
        ok: false,
        detail: text.slice(0, 160),
      });
    }
  }

  console.log(`\nDeployment Smoke Test Target: ${targetBase}\n`);
  console.table(
    checks.map((c) => ({
      Check: c.name,
      Status: c.status,
      ContentType: c.contentType.split(';')[0] || 'none',
      Result: c.ok ? 'PASS' : 'FAIL',
      Detail: c.detail.slice(0, 80),
    }))
  );

  const failed = checks.filter((c) => !c.ok);
  if (failed.length > 0) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error('Smoke test failed:', err);
  process.exit(1);
});
