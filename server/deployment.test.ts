import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { normalizeApiBaseUrl, resolveApiUrl } from '../src/api/urlResolver.ts';

process.env.NODE_ENV = 'test';
process.env.LOCAL_MODELS_DISABLED = 'true';
process.env.WARMUP_LOCAL_MODELS = 'false';
process.env.STRUCTURED_LOGS = 'false';
process.env.SKIP_SERVER_LISTEN = 'true';

const { createApp } = await import('../server.ts');

async function startTestServer(options?: { forceProductionStatic?: boolean }) {
  const { app } = await createApp(options);
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const address = server.address();
  if (!address || typeof address === 'string') {
    throw new Error('Failed to resolve ephemeral test server port.');
  }
  const baseUrl = `http://127.0.0.1:${address.port}`;
  return {
    baseUrl,
    close: () =>
      new Promise<void>((resolve, reject) => {
        server.closeAllConnections?.();
        server.close((err) => (err ? reject(err) : resolve()));
      }),
  };
}

test('frontend API URL resolver normalizes base URLs, deduplicates /api, and rejects production localhost', () => {
  assert.equal(resolveApiUrl('/api/workspace/bootstrap', ''), '/api/workspace/bootstrap');
  assert.equal(resolveApiUrl('api/workspace/bootstrap', undefined), '/api/workspace/bootstrap');
  assert.equal(
    resolveApiUrl('/api/workspace/bootstrap', 'https://api.example.com/'),
    'https://api.example.com/api/workspace/bootstrap'
  );
  assert.equal(
    resolveApiUrl('/api/workspace/bootstrap', 'https://api.example.com/api/'),
    'https://api.example.com/api/workspace/bootstrap'
  );
  assert.equal(
    normalizeApiBaseUrl('http://localhost:3000', { isProduction: true }),
    ''
  );
  assert.equal(
    resolveApiUrl('/api/workspace/bootstrap', 'http://127.0.0.1:3000', { isProduction: true }),
    '/api/workspace/bootstrap'
  );
  assert.equal(
    resolveApiUrl('/api/workspace/bootstrap', 'http://127.0.0.1:3000', { isProduction: false }),
    'http://127.0.0.1:3000/api/workspace/bootstrap'
  );
});

test('production Express app serves dist static assets, routes API before SPA fallback, and returns JSON 404 for unknown /api routes', async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'rag-deploy-test-'));
  const prevRoot = process.env.WORKSPACE_STORAGE_ROOT;
  process.env.WORKSPACE_STORAGE_ROOT = tmpRoot;

  const hasDist = fs.existsSync(path.resolve(process.cwd(), 'dist', 'index.html'));
  const srv = await startTestServer({ forceProductionStatic: hasDist });
  try {
    // 1. Unknown API route returns structured JSON 404 (not HTML)
    const unknownRes = await fetch(`${srv.baseUrl}/api/nonexistent/route`);
    assert.equal(unknownRes.status, 404);
    assert.match(unknownRes.headers.get('content-type') || '', /application\/json/);
    const unknownBody = (await unknownRes.json()) as {
      success: boolean;
      error: string;
      message: string;
      code: string;
      requestId: string;
    };
    assert.equal(unknownBody.success, false);
    assert.equal(unknownBody.code, 'NOT_FOUND');
    assert.ok(unknownBody.requestId);
    assert.match(unknownBody.error, /API route not found/);

    // 2. Health & readiness & auth status endpoints return JSON 200
    for (const p of ['/api/health', '/api/health/live', '/api/live', '/api/health/ready', '/api/ready', '/api/auth/status']) {
      const res = await fetch(`${srv.baseUrl}${p}`);
      assert.equal(res.status, 200, `Expected 200 for ${p}`);
      assert.match(res.headers.get('content-type') || '', /application\/json/);
    }

    // 3. Production SPA & static assets served cleanly when dist/ exists
    if (hasDist) {
      const rootRes = await fetch(`${srv.baseUrl}/`);
      assert.equal(rootRes.status, 200);
      assert.match(rootRes.headers.get('content-type') || '', /text\/html/);
      const html = await rootRes.text();
      assert.match(html, /Hybrid RAG Copilot/i);

      const spaRouteRes = await fetch(`${srv.baseUrl}/settings`);
      assert.equal(spaRouteRes.status, 200);
      assert.match(spaRouteRes.headers.get('content-type') || '', /text\/html/);

      const assetMatch = html.match(/src="(\/assets\/[^"]+\.js)"/);
      assert.ok(assetMatch, 'Expected built JS asset reference in dist/index.html');
      const assetRes = await fetch(`${srv.baseUrl}${assetMatch[1]}`);
      assert.equal(assetRes.status, 200);
      const assetJs = await assetRes.text();
      assert.equal(assetJs.includes('http://localhost:3000'), false, 'Production JS must not hardcode localhost:3000');
    }
  } finally {
    await srv.close();
    if (prevRoot === undefined) {
      delete process.env.WORKSPACE_STORAGE_ROOT;
    } else {
      process.env.WORKSPACE_STORAGE_ROOT = prevRoot;
    }
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test('workspace bootstrap endpoint is idempotent under concurrent calls, supports CORS preflight, and recovers cleanly on retry after storage outage', async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'rag-bootstrap-test-'));
  const prevRoot = process.env.WORKSPACE_STORAGE_ROOT;
  process.env.WORKSPACE_STORAGE_ROOT = tmpRoot;

  const srv = await startTestServer({ forceProductionStatic: false });
  const wsId = 'ws_test_bootstrap_1';

  try {
    // 1. CORS OPTIONS preflight matching X-Forwarded-Host succeeds with exposed x-request-id
    const preflightRes = await fetch(`${srv.baseUrl}/api/workspace/bootstrap`, {
      method: 'OPTIONS',
      headers: {
        Origin: 'https://deploy.example.run.app',
        'X-Forwarded-Host': 'deploy.example.run.app',
      },
    });
    assert.equal(preflightRes.status, 204);
    assert.equal(preflightRes.headers.get('access-control-allow-origin'), 'https://deploy.example.run.app');
    assert.match(preflightRes.headers.get('access-control-expose-headers') || '', /x-request-id/i);

    // 2. Untrusted cross-origin request is blocked with JSON 403
    const blockedOriginRes = await fetch(`${srv.baseUrl}/api/workspace/bootstrap`, {
      headers: {
        Origin: 'https://untrusted.attacker.invalid',
      },
    });
    assert.equal(blockedOriginRes.status, 403);
    const blockedBody = (await blockedOriginRes.json()) as { success: boolean; code: string };
    assert.equal(blockedBody.success, false);
    assert.equal(blockedBody.code, 'ORIGIN_BLOCKED');

    // 3. Concurrent workspace bootstrap requests are idempotent and preserve workspace state
    const results = await Promise.all(
      Array.from({ length: 5 }, () =>
        fetch(`${srv.baseUrl}/api/workspace/bootstrap`, {
          headers: { 'x-workspace-id': wsId },
        }).then(async (r) => ({ status: r.status, body: (await r.json()) as Record<string, unknown> }))
      )
    );
    for (const r of results) {
      assert.equal(r.status, 200);
      assert.equal(r.body.workspaceId, wsId);
      assert.ok(typeof r.body.workspaceToken === 'string' && r.body.workspaceToken.startsWith(`wsc.${wsId}.`));
      assert.ok(r.body.settings);
      assert.ok(r.body.status);
    }

    // 4. Simulated transient storage unavailability returns 503, then retry succeeds with same workspace
    const blockingFile = path.join(tmpRoot, 'blocked_file');
    fs.writeFileSync(blockingFile, 'not_a_dir', 'utf-8');
    process.env.WORKSPACE_STORAGE_ROOT = path.join(blockingFile, 'nested');

    const failRes = await fetch(`${srv.baseUrl}/api/workspace/bootstrap`, {
      headers: { 'x-workspace-id': wsId },
    });
    assert.equal(failRes.status, 503);
    const failBody = (await failRes.json()) as { success: boolean; code: string; requestId: string };
    assert.equal(failBody.success, false);
    assert.equal(failBody.code, 'STORAGE_UNAVAILABLE');
    assert.ok(failBody.requestId);

    // Restore storage and retry bootstrap cleanly
    process.env.WORKSPACE_STORAGE_ROOT = tmpRoot;
    const retryRes = await fetch(`${srv.baseUrl}/api/workspace/bootstrap`, {
      headers: {
        'x-workspace-id': wsId,
        'x-workspace-token': String(results[0].body.workspaceToken),
      },
    });
    assert.equal(retryRes.status, 200);
    const retryBody = (await retryRes.json()) as { workspaceId: string; restoredExisting: boolean };
    assert.equal(retryBody.workspaceId, wsId);
    assert.equal(retryBody.restoredExisting, true);
  } finally {
    await srv.close();
    if (prevRoot === undefined) {
      delete process.env.WORKSPACE_STORAGE_ROOT;
    } else {
      process.env.WORKSPACE_STORAGE_ROOT = prevRoot;
    }
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
