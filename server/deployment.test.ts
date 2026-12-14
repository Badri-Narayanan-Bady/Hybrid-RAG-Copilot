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

test('Vercel serverless handler normalizes rewritten /api URLs, uses tmpdir storage, keeps cap tokens valid across cold instances, and serves sample PDF + SSE', async () => {
  const {
    default: vercelHandler,
    normalizeVercelRequestUrl,
    resetServerlessAppCacheForTests,
  } = await import('./vercelHandler.ts');

  assert.equal(
    normalizeVercelRequestUrl('/api/index?__vercel_path=workspace/bootstrap'),
    '/api/workspace/bootstrap'
  );
  assert.equal(
    normalizeVercelRequestUrl('/api/index?__vercel_path=benchmarks/export&format=csv&workspaceId=ws_abc12345'),
    '/api/benchmarks/export?format=csv&workspaceId=ws_abc12345'
  );
  assert.equal(normalizeVercelRequestUrl('/api/index'), '/api');
  assert.equal(normalizeVercelRequestUrl('/api/health/ready'), '/api/health/ready');

  const vercelJson = JSON.parse(fs.readFileSync(path.resolve(process.cwd(), 'vercel.json'), 'utf-8')) as {
    buildCommand?: string;
    outputDirectory?: string;
    rewrites?: Array<{ source: string; destination: string }>;
    functions?: Record<
      string,
      { excludeFiles?: string; includeFiles?: string; maxDuration?: number; memory?: number }
    >;
  };
  const fnCfg = vercelJson.functions?.['api/index.js'];
  assert.ok(fnCfg, 'vercel.json must configure api/index.js');
  assert.ok(fs.existsSync(path.resolve(process.cwd(), 'api', 'index.js')), 'api/index.js must exist in source');
  assert.ok((vercelJson.buildCommand?.length ?? 0) <= 256, 'buildCommand <= 256 chars');
  assert.ok((vercelJson.outputDirectory?.length ?? 0) <= 256, 'outputDirectory <= 256 chars');
  assert.ok((fnCfg.excludeFiles?.length ?? 0) <= 256, `excludeFiles must be <= 256 chars (got ${fnCfg.excludeFiles?.length})`);
  assert.ok((fnCfg.includeFiles?.length ?? 0) <= 256, `includeFiles must be <= 256 chars (got ${fnCfg.includeFiles?.length})`);
  assert.ok((fnCfg.maxDuration ?? 0) >= 1 && (fnCfg.maxDuration ?? 0) <= 3600);
  assert.ok((fnCfg.memory ?? 0) >= 128 && (fnCfg.memory ?? 0) <= 10240);
  assert.ok(
    vercelJson.rewrites?.some(
      (r) => r.source === '/api/(.*)' && r.destination === '/api/index?__vercel_path=$1'
    ),
    'vercel.json must rewrite /api/(.*) to /api/index?__vercel_path=$1'
  );
  assert.ok(
    vercelJson.rewrites?.some((r) => r.source === '/((?!api|assets/).*)' && r.destination === '/index.html'),
    'vercel.json must configure SPA fallback rewrite'
  );

  const savedEnv = {
    VERCEL: process.env.VERCEL,
    VERCEL_ENV: process.env.VERCEL_ENV,
    VERCEL_PROJECT_ID: process.env.VERCEL_PROJECT_ID,
    VERCEL_DEPLOYMENT_ID: process.env.VERCEL_DEPLOYMENT_ID,
    WORKSPACE_STORAGE_ROOT: process.env.WORKSPACE_STORAGE_ROOT,
    LOCAL_MODELS_DISABLED: process.env.LOCAL_MODELS_DISABLED,
    AUTH_SESSION_SECRET: process.env.AUTH_SESSION_SECRET,
  };

  process.env.VERCEL = '1';
  process.env.VERCEL_ENV = 'production';
  process.env.VERCEL_PROJECT_ID = 'prj_hybrid_rag_test';
  process.env.VERCEL_DEPLOYMENT_ID = 'dpl_hybrid_rag_test_001';
  delete process.env.WORKSPACE_STORAGE_ROOT;
  delete process.env.LOCAL_MODELS_DISABLED;
  delete process.env.AUTH_SESSION_SECRET;
  resetServerlessAppCacheForTests();

  const wsId = `ws_vercel_${Date.now()}`;
  const server = http.createServer((req, res) => {
    void vercelHandler(req, res).catch((err) => {
      if (!res.headersSent) {
        res.statusCode = 500;
        res.end(err instanceof Error ? err.message : 'Serverless handler error');
      }
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const addr = server.address();
  if (!addr || typeof addr === 'string') {
    throw new Error('Failed to start Vercel simulation server.');
  }
  const baseUrl = `http://127.0.0.1:${addr.port}`;

  try {
    // 1. Rewritten readiness route succeeds and discloses ephemeral /tmp storage
    const readyRes = await fetch(`${baseUrl}/api/index?__vercel_path=health/ready`);
    assert.equal(readyRes.status, 200);
    const readyBody = (await readyRes.json()) as {
      ready: boolean;
      storageWritable: boolean;
      durableWarning: string | null;
      localModels: { disabled: boolean };
    };
    assert.equal(readyBody.ready, true);
    assert.equal(readyBody.storageWritable, true);
    assert.equal(readyBody.localModels.disabled, true);
    assert.match(readyBody.durableWarning || '', /\/tmp/i);

    // 2. Rewritten workspace bootstrap succeeds cleanly
    const bootRes = await fetch(`${baseUrl}/api/index?__vercel_path=workspace/bootstrap`, {
      headers: { 'x-workspace-id': wsId },
    });
    assert.equal(bootRes.status, 200);
    const bootBody = (await bootRes.json()) as {
      workspaceId: string;
      workspaceToken: string;
      storageHealth: { writable: boolean; durableWarning: string | null };
    };
    assert.equal(bootBody.workspaceId, wsId);
    assert.equal(bootBody.storageHealth.writable, true);
    assert.ok(bootBody.workspaceToken.startsWith(`wsc.${wsId}.`));

    // 3. Simulate a cold second serverless container; cap token from instance 1 must still verify!
    resetServerlessAppCacheForTests();

    const sampleRes = await fetch(`${baseUrl}/api/index?__vercel_path=documents/sample`, {
      method: 'POST',
      headers: {
        'x-workspace-id': wsId,
        'x-workspace-token': bootBody.workspaceToken,
      },
    });
    assert.equal(sampleRes.status, 200);
    const sampleBody = (await sampleRes.json()) as {
      documents: Array<{ documentName: string; documentType: string }>;
    };
    assert.ok(sampleBody.documents.some((d) => d.documentType === 'pdf'));
    assert.ok(sampleBody.documents.some((d) => d.documentType === 'md'));

    // 4. Tampered capability token is still rejected cleanly with 403 STALE_WORKSPACE_TOKEN
    const badTokenRes = await fetch(`${baseUrl}/api/index?__vercel_path=workspace/bootstrap`, {
      headers: {
        'x-workspace-id': wsId,
        'x-workspace-token': `wsc.${wsId}.tampered_signature`,
      },
    });
    assert.equal(badTokenRes.status, 403);
    const badTokenBody = (await badTokenRes.json()) as { code: string };
    assert.equal(badTokenBody.code, 'STALE_WORKSPACE_TOKEN');

    // 5. Multipart document upload, retrieval inspect, SSE stream, and backup export all succeed cleanly
    const form = new FormData();
    form.append(
      'files',
      new Blob(['# Vercel Smoke Policy\n\n## Retention\n\nAudit records must be retained for 90 days.\n'], {
        type: 'text/markdown',
      }),
      'vercel_smoke_policy.md'
    );
    const uploadRes = await fetch(`${baseUrl}/api/index?__vercel_path=documents/upload`, {
      method: 'POST',
      headers: {
        'x-workspace-id': wsId,
        'x-workspace-token': bootBody.workspaceToken,
      },
      body: form,
    });
    assert.equal(uploadRes.status, 200);
    const uploadBody = (await uploadRes.json()) as {
      documents: Array<{ documentName: string }>;
    };
    assert.ok(uploadBody.documents.some((d) => d.documentName === 'vercel_smoke_policy.md'));

    const inspectRes = await fetch(`${baseUrl}/api/index?__vercel_path=inspect`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-workspace-id': wsId,
        'x-workspace-token': bootBody.workspaceToken,
      },
      body: JSON.stringify({ query: 'How long are audit records retained?' }),
    });
    assert.equal(inspectRes.status, 200);
    const inspectBody = (await inspectRes.json()) as { rerankedResults: unknown[] };
    assert.ok(inspectBody.rerankedResults.length > 0);

    const streamRes = await fetch(`${baseUrl}/api/index?__vercel_path=ask/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-workspace-id': wsId,
        'x-workspace-token': bootBody.workspaceToken,
      },
      body: JSON.stringify({
        question: 'What is the maximum lockout threshold?',
        retrievalMode: 'hybrid_reranked',
      }),
    });
    assert.equal(streamRes.status, 200);
    assert.match(streamRes.headers.get('content-type') || '', /text\/event-stream/);
    const sseText = await streamRes.text();
    assert.match(sseText, /"type":"evidence"/);
    assert.match(sseText, /"type":"complete"/);

    const backupRes = await fetch(`${baseUrl}/api/index?__vercel_path=workspaces/backup`, {
      method: 'POST',
      headers: {
        'x-workspace-id': wsId,
        'x-workspace-token': bootBody.workspaceToken,
      },
    });
    assert.equal(backupRes.status, 200);
    const backupBody = (await backupRes.json()) as { bundleSha256: string; documents: unknown[] };
    assert.ok(backupBody.bundleSha256);
    assert.ok(backupBody.documents.length >= 4);

    // 6. Unknown rewritten /api route returns structured JSON 404
    const notFoundRes = await fetch(`${baseUrl}/api/index?__vercel_path=does/not/exist`);
    assert.equal(notFoundRes.status, 404);
    const notFoundBody = (await notFoundRes.json()) as { code: string };
    assert.equal(notFoundBody.code, 'NOT_FOUND');
  } finally {
    await new Promise<void>((resolve, reject) => {
      server.closeAllConnections?.();
      server.close((err) => (err ? reject(err) : resolve()));
    });
    resetServerlessAppCacheForTests();
    const tmpWsDir = path.join(os.tmpdir(), 'hybrid-rag-workspaces', wsId);
    fs.rmSync(tmpWsDir, { recursive: true, force: true });
    for (const [k, v] of Object.entries(savedEnv)) {
      if (v === undefined) {
        delete process.env[k];
      } else {
        process.env[k] = v;
      }
    }
  }
});

test('CI/Docker lockfile and workflow configurations are valid and synchronized', () => {
  const pkgPath = path.resolve(process.cwd(), 'package.json');
  const lockPath = path.resolve(process.cwd(), 'package-lock.json');
  const ciPath = path.resolve(process.cwd(), '.github', 'workflows', 'ci.yml');
  const dockerfilePath = path.resolve(process.cwd(), 'Dockerfile');

  assert.ok(fs.existsSync(lockPath), 'package-lock.json must exist for actions/setup-node cache: npm and npm ci');
  const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf-8')) as {
    dependencies?: Record<string, string>;
    devDependencies?: Record<string, string>;
  };
  const lock = JSON.parse(fs.readFileSync(lockPath, 'utf-8')) as {
    lockfileVersion?: number;
    packages?: Record<string, { dependencies?: Record<string, string>; devDependencies?: Record<string, string> }>;
  };
  assert.ok((lock.lockfileVersion ?? 0) >= 2, 'Expected npm lockfileVersion >= 2');
  const rootLock = lock.packages?.[''];
  assert.ok(rootLock, 'package-lock.json must contain root package entry');
  assert.deepEqual(rootLock.dependencies ?? {}, pkg.dependencies ?? {});
  assert.deepEqual(rootLock.devDependencies ?? {}, pkg.devDependencies ?? {});

  const ciYml = fs.readFileSync(ciPath, 'utf-8');
  assert.match(ciYml, /cache:\s*["']npm["']/);
  assert.match(ciYml, /npm ci/);
  assert.match(ciYml, /kill -TERM/);
  assert.doesNotMatch(ciYml, /kill -SIGTERM/);

  const dockerfile = fs.readFileSync(dockerfilePath, 'utf-8');
  assert.match(dockerfile, /package-lock\.json/);
  assert.match(dockerfile, /RUN npm ci/);
  assert.match(dockerfile, /CMD \["node", "server\.ts"\]/);
});


