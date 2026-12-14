import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { parsePdfBuffer } from './pdfParser';
import {
  askDocuments,
  buildContextualRetrievalQuery,
  deleteDocumentFromWorkspace,
  executeRetrievalStrategy,
  getDocumentChunks,
  getProviderAndIndexStatus,
  ingestDocumentsIntoWorkspace,
  inspectRetrievalPipeline,
  loadSampleKnowledgeBase,
  runComparativeBenchmark,
} from './ragPipeline';
import { computeLocalDenseEmbedding, DenseVectorStore } from '../src/rag/vectorStore';
import { buildRerankerDescriptor, OCR_POLICY_DISCLOSURE } from './llmProvider';
import { generateSampleCommissioningPdf, SAMPLE_EVALUATION_DATASET } from './sampleData';
import { EXPANDED_100_EVALUATION_DATASET } from './expandedEvalData';
import {
  atomicWriteFileSync,
  exportWorkspaceBackup,
  initializeWorkspace,
  loadWorkspace,
  restoreWorkspaceBackup,
  saveModelIsolatedVectorStore,
  saveWorkspace,
  StorageUnavailableError,
  withWorkspaceLock,
} from './workspaceStore';
import {
  authenticateUser,
  authorizeWorkspaceRequest,
  registerOrSetupUser,
  revokeSessionToken,
  rotateUserTokens,
  signWorkspaceCapabilityToken,
  verifySessionToken,
} from './auth';
import {
  classifyProviderError,
  parseRetryAfterMs,
  validateOllamaBaseUrl,
} from './providerHealth';
import {
  embedTextsWithLocalMiniLM,
  isLocalModelsDisabled,
  scorePairsWithLocalCrossEncoder,
} from './localModels';

const TEST_WS = 'test_ws_integration_01';

function cleanupTestWorkspace(wsId = TEST_WS) {
  const target = path.resolve(process.cwd(), 'storage', 'workspaces', wsId);
  if (fs.existsSync(target)) {
    fs.rmSync(target, { recursive: true, force: true });
  }
}

test('generated multi-page PDF parses with accurate 1-based page provenance', async () => {
  const pdfBytes = await generateSampleCommissioningPdf();
  const parsed = await parsePdfBuffer('equipment_commissioning_guide.pdf', pdfBytes);
  assert.equal(parsed.pageCount, 6);
  assert.equal(parsed.warnings.length, 0);
  const page5Blocks = parsed.blocks.filter((b) => b.pageStart === 5);
  assert.ok(page5Blocks.length > 0, 'Page 5 content should be extracted with pageStart=5');
  assert.ok(
    page5Blocks.some((b) => b.text.includes('15 minutes')),
    'Page 5 should preserve shutdown wait time text'
  );
});

test('end-to-end workspace ingestion, model-isolated vector storage, retrieval inspection, chunk inspection, deletion, and 42-question benchmark', async () => {
  cleanupTestWorkspace();
  try {
    const sampleRes = await loadSampleKnowledgeBase(TEST_WS);
    assert.equal(sampleRes.documents.length, 3);
    assert.ok(sampleRes.documents.every((d) => d.status === 'indexed' && d.chunkCount > 0));

    const status = await getProviderAndIndexStatus(TEST_WS);
    assert.ok(status.indexHealth.availableVectorIndexes.length >= 1);
    const activeMeta = status.indexHealth.availableVectorIndexes[0];
    assert.equal(activeMeta.normalization, 'L2');
    assert.equal(activeMeta.chunkCount, status.indexHealth.chunkCount);
    assert.ok(status.ocrPolicy.includes('OCR disabled'));

    const firstDoc = sampleRes.documents[0];
    const docDetail = getDocumentChunks(TEST_WS, firstDoc.documentId);
    assert.equal(docDetail.chunks.length, firstDoc.chunkCount);

    const dupRes = await loadSampleKnowledgeBase(TEST_WS);
    assert.equal(dupRes.documents.length, 3, 'Duplicate load must not duplicate documents');
    assert.ok(dupRes.outcomes.every((o) => Boolean(o.duplicateOf)));

    const badRes = await ingestDocumentsIntoWorkspace(TEST_WS, [
      { filename: 'malware.exe', buffer: Buffer.from('MZ') },
    ]);
    assert.equal(badRes.outcomes[0].document.status, 'failed');

    const inspection = await inspectRetrievalPipeline({
      workspaceId: TEST_WS,
      query: 'C++ SDK E-4021 ALPN h2',
    });
    assert.ok(inspection.denseResults.length > 0);
    assert.ok(inspection.bm25Results.length > 0);
    assert.ok((inspection.bm25Results[0].matchedTerms?.length ?? 0) > 0);
    assert.ok(inspection.hybridRrfResults.length > 0);
    assert.ok(inspection.rerankedResults.length > 0);
    assert.ok(inspection.rerankerInfo.disclosure.length > 10);
    assert.ok(
      inspection.rerankedResults[0].chunk.content.includes('E-4021'),
      'Top reranked passage must contain E-4021'
    );

    const askRes = await askDocuments({
      workspaceId: TEST_WS,
      question: 'What happens if pressure exceeds 4.8 bar on HX-400?',
      retrievalMode: 'hybrid_reranked',
    });
    assert.ok(askRes.sources.length > 0);
    assert.equal(askRes.sources[0].documentName, 'equipment_commissioning_guide.pdf');
    assert.ok(askRes.sources.some((s) => s.content.includes('4.8 bar')));

    assert.equal(SAMPLE_EVALUATION_DATASET.length, 42);
    assert.equal(EXPANDED_100_EVALUATION_DATASET.length, 100);
    const report = await runComparativeBenchmark({
      workspaceId: TEST_WS,
      includeGenerationEval: false,
    });
    assert.equal(report.summaries.length, 4);
    assert.equal(report.summaries[0].questionCount, 42);
    const hybridRerank = report.summaries.find((s) => s.configId === 'D_HYBRID_RERANK')!;
    assert.ok(hybridRerank.recallAt10 >= 0.75, `Expected high Recall@10, got ${hybridRerank.recallAt10}`);
    assert.ok(hybridRerank.mrr > 0.5, `Expected strong MRR, got ${hybridRerank.mrr}`);

    const wsAfterBench = loadWorkspace(TEST_WS);
    assert.ok(wsAfterBench.activities.length >= 3);
    assert.ok(wsAfterBench.benchmarkHistory.length >= 1);

    const pdfDoc = sampleRes.documents.find((d) => d.documentType === 'pdf')!;
    const afterDelete = await deleteDocumentFromWorkspace(TEST_WS, pdfDoc.documentId);
    assert.equal(afterDelete.length, 2);
  } finally {
    cleanupTestWorkspace();
  }
});

test('executeRetrievalStrategy aligns to isolated local-384d index when query falls back against a 3072d index', async () => {
  const wsId = 'test_ws_fallback_align_02';
  cleanupTestWorkspace(wsId);
  try {
    await ingestDocumentsIntoWorkspace(wsId, [
      {
        filename: 'valve_spec.md',
        buffer: Buffer.from('# Relief Valve\nRV-90 relief valve opens at 11.5 bar on pump P-302.'),
      },
    ]);
    const ws = loadWorkspace(wsId);
    const remoteStore = new DenseVectorStore(3072, 'gemini-embedding-2');
    for (const c of ws.chunks) {
      const vec3072 = new Array(3072).fill(0);
      vec3072[0] = 1;
      remoteStore.upsert(c.chunkId, vec3072);
    }
    ws.vectorStore = remoteStore;
    saveModelIsolatedVectorStore(
      ws,
      {
        embeddingProvider: 'gemini',
        modelIdentifier: 'gemini-embedding-2',
        modelRevision: 'gemini-embedding-2-v1',
        embeddingDimension: 3072,
        createdAt: new Date().toISOString(),
      },
      remoteStore
    );
    saveWorkspace(ws);

    const reloaded = loadWorkspace(wsId);
    const localVec = computeLocalDenseEmbedding('RV-90 relief valve 11.5 bar', 384);
    const res = await executeRetrievalStrategy({
      ws: reloaded,
      query: 'RV-90 relief valve 11.5 bar',
      mode: 'dense',
      provider: {
        activeLlmProvider: 'unavailable',
        activeLlmModel: 'none',
        activeEmbeddingEngine: 'gemini-embedding-2',
        activeEmbeddingProvider: 'gemini',
        activeRerankerEngine: 'local-cross-feature-scorer',
        rerankerInfo: buildRerankerDescriptor('local-cross-feature-scorer'),
        generationStatus: 'not_configured',
        generationAvailable: false,
        faithfulnessJudgeAvailable: false,
        faithfulnessJudgeModel: null,
        sameFamilyJudgeBias: false,
        ocrPolicy: OCR_POLICY_DISCLOSURE,
        providerReason: 'test',
        supportedProviders: [],
      },
      precomputedQueryVector: {
        vector: localVec,
        engineUsed: 'local-dense-384d-projection',
      },
      skipAlignmentCheck: true,
    });
    assert.ok(res.denseHitsCount > 0, 'Expected non-zero dense hits via isolated local 384d alignment');
    assert.equal(res.embeddingEngineUsed, 'local-dense-384d-projection');
  } finally {
    cleanupTestWorkspace(wsId);
  }
});

test('atomicWriteFileSync, withWorkspaceLock, and portable SHA-256 backup/restore protect data integrity', async () => {
  const wsSource = 'test_ws_backup_src_03';
  const wsTarget = 'test_ws_backup_dst_04';
  cleanupTestWorkspace(wsSource);
  cleanupTestWorkspace(wsTarget);
  try {
    // Atomic write & orphan cleanup
    const wsDir = path.resolve(process.cwd(), 'storage', 'workspaces', wsSource);
    fs.mkdirSync(wsDir, { recursive: true });
    const orphanPath = path.join(wsDir, 'test.json.tmp.99999');
    fs.writeFileSync(orphanPath, 'stale');
    atomicWriteFileSync(path.join(wsDir, 'test.json'), '{"ok":true}');
    assert.equal(fs.readFileSync(path.join(wsDir, 'test.json'), 'utf-8'), '{"ok":true}');

    // Mutex serialization ordering check
    const order: number[] = [];
    await Promise.all([
      withWorkspaceLock(wsSource, async () => {
        await new Promise((r) => setTimeout(r, 25));
        order.push(1);
      }),
      withWorkspaceLock(wsSource, async () => {
        order.push(2);
      }),
    ]);
    assert.deepEqual(order, [1, 2]);

    await ingestDocumentsIntoWorkspace(wsSource, [
      {
        filename: 'backup_doc.md',
        buffer: Buffer.from('# Backup Spec\nEmergency purge takes 4 minutes at 1.5 bar nitrogen.'),
      },
    ]);

    const bundle = exportWorkspaceBackup(wsSource);
    assert.equal(bundle.includesSecrets, false);
    assert.equal(bundle.documents.length, 1);

    const restored = restoreWorkspaceBackup(wsTarget, bundle);
    assert.equal(restored.manifest.documents.length, 1);
    assert.ok(restored.chunks.some((c) => c.content.includes('1.5 bar nitrogen')));

    // Tampered bundle rejected cleanly
    const tampered = { ...bundle, bundleSha256: '0'.repeat(64) };
    assert.throws(() => restoreWorkspaceBackup(wsTarget, tampered), /integrity check failed/i);
  } finally {
    cleanupTestWorkspace(wsSource);
    cleanupTestWorkspace(wsTarget);
  }
});

test('authentication, token revocation/rotation, workspace ACL IDOR protection, SSRF guard, and error classifier work accurately', () => {
  const prevRoot = process.env.WORKSPACE_STORAGE_ROOT;
  const tmpAuthRoot = path.resolve(process.cwd(), 'storage', 'workspaces', '_test_auth_isolation');
  if (fs.existsSync(tmpAuthRoot)) fs.rmSync(tmpAuthRoot, { recursive: true, force: true });
  process.env.WORKSPACE_STORAGE_ROOT = tmpAuthRoot;

  try {
    const alice = registerOrSetupUser({ username: 'alice_eng', password: 'StrongPassword1!' });
    const bob = registerOrSetupUser({ username: 'bob_secops', password: 'AnotherPassword2!' });

    assert.ok(verifySessionToken(alice.token));
    const badLogin = authenticateUser({ username: 'alice_eng', password: 'wrong' });
    assert.equal(badLogin, null);

    // Owner vs cross-user IDOR enforcement
    const aliceWs = 'alice_private_ws_01';
    const allowOwner = authorizeWorkspaceRequest({
      workspaceId: aliceWs,
      authUser: verifySessionToken(alice.token),
      action: 'write',
    });
    assert.equal(allowOwner.allowed, true);

    const denyBob = authorizeWorkspaceRequest({
      workspaceId: aliceWs,
      authUser: verifySessionToken(bob.token),
      action: 'read',
    });
    assert.equal(denyBob.allowed, false);
    assert.equal(denyBob.statusCode, 403);

    // Token revocation & rotation
    assert.equal(revokeSessionToken(bob.token), true);
    assert.equal(verifySessionToken(bob.token), null);
    const rotatedAliceToken = rotateUserTokens(alice.user.userId)!;
    assert.equal(verifySessionToken(alice.token), null);
    assert.ok(verifySessionToken(rotatedAliceToken));

    // Capability token validation
    const cap = signWorkspaceCapabilityToken('anon_ws_1234');
    const badCapDecision = authorizeWorkspaceRequest({
      workspaceId: 'anon_ws_1234',
      authUser: null,
      workspaceCapToken: `${cap}tamper`,
      action: 'read',
    });
    assert.equal(badCapDecision.statusCode, 403);

    // SSRF checks on OLLAMA_BASE_URL
    assert.equal(validateOllamaBaseUrl('http://169.254.169.254/latest/meta-data').valid, false);
    assert.equal(validateOllamaBaseUrl('file:///etc/passwd').valid, false);
    assert.equal(validateOllamaBaseUrl('http://user:pass@localhost:11434').valid, false);
    assert.equal(validateOllamaBaseUrl('http://127.0.0.1:11434').valid, true);

    // Provider error classifier & Retry-After
    assert.equal(classifyProviderError(new Error('HTTP 401 Invalid API key')).retryable, false);
    assert.equal(classifyProviderError(new Error('429 RESOURCE_EXHAUSTED quota exceeded')).category, 'quota_exhausted');
    assert.equal(classifyProviderError(new Error('503 Service Unavailable')).retryable, true);
    assert.equal(parseRetryAfterMs('12'), 12000);
  } finally {
    if (prevRoot === undefined) {
      delete process.env.WORKSPACE_STORAGE_ROOT;
    } else {
      process.env.WORKSPACE_STORAGE_ROOT = prevRoot;
    }
    if (fs.existsSync(tmpAuthRoot)) fs.rmSync(tmpAuthRoot, { recursive: true, force: true });
  }
});

test('local ONNX neural cross-encoder and 384-d MiniLM embeddings score relevant passages higher when enabled', async (t) => {
  if (isLocalModelsDisabled()) {
    t.skip('LOCAL_MODELS_DISABLED=true in this test run');
    return;
  }
  const ce = await scorePairsWithLocalCrossEncoder({
    query: 'What is the PX-450 pump maximum continuous operating pressure?',
    passages: [
      'The breakroom coffee machine brews espresso at 9 bars every morning.',
      'The PX-450 pump approved maximum continuous operating pressure is 12 bar.',
    ],
  });
  assert.equal(ce.scores.length, 2);
  assert.ok(
    ce.scores[1] > ce.scores[0],
    `Expected relevant passage score (${ce.scores[1]}) > irrelevant (${ce.scores[0]})`
  );

  const emb = await embedTextsWithLocalMiniLM(['hydraulic flange bolt torque', 'vacation policy']);
  assert.equal(emb.dimension, 384);
  assert.equal(emb.embeddings.length, 2);
});

test('concurrent initializeWorkspace is idempotent, creates durable baseline files, and succeeds with zero LLM keys', async () => {
  const wsId = 'test_ws_concurrent_init_05';
  cleanupTestWorkspace(wsId);
  const prevGemini = process.env.GEMINI_API_KEY;
  const prevOllama = process.env.OLLAMA_BASE_URL;
  const prevHf = process.env.HF_API_TOKEN;
  delete process.env.GEMINI_API_KEY;
  delete process.env.OLLAMA_BASE_URL;
  delete process.env.HF_API_TOKEN;

  try {
    const results = await Promise.all(
      Array.from({ length: 10 }, () => initializeWorkspace(wsId))
    );
    assert.equal(results.length, 10);
    assert.ok(results.every((r) => r.workspaceId === wsId && r.lifecycleState === 'READY'));

    const wsDir = path.resolve(process.cwd(), 'storage', 'workspaces', wsId);
    for (const fileName of ['manifest.json', 'settings.json', 'chunks.json', 'bm25.json', 'acl.json']) {
      assert.ok(fs.existsSync(path.join(wsDir, fileName)), `Expected ${fileName} to be persisted`);
    }

    const status = await getProviderAndIndexStatus(wsId);
    assert.equal(status.workspaceLifecycle?.state, 'READY');
    assert.equal(status.storageHealth?.writable, true);
  } finally {
    if (prevGemini !== undefined) process.env.GEMINI_API_KEY = prevGemini;
    if (prevOllama !== undefined) process.env.OLLAMA_BASE_URL = prevOllama;
    if (prevHf !== undefined) process.env.HF_API_TOKEN = prevHf;
    cleanupTestWorkspace(wsId);
  }
});

test('workspace corruption recovery quarantines corrupt bm25/settings/manifest and preserves stored raw documents', async () => {
  const wsId = 'test_ws_corrupt_recovery_06';
  cleanupTestWorkspace(wsId);
  try {
    await ingestDocumentsIntoWorkspace(wsId, [
      {
        filename: 'resilience_policy.md',
        buffer: Buffer.from('# Resilience Policy\nValve XV-19 must stay closed during purge cycle P2.'),
      },
    ]);

    const wsDir = path.resolve(process.cwd(), 'storage', 'workspaces', wsId);
    // Corrupt bm25.json and settings.json
    fs.writeFileSync(path.join(wsDir, 'bm25.json'), '{broken-json', 'utf-8');
    fs.writeFileSync(path.join(wsDir, 'settings.json'), '{broken-settings', 'utf-8');

    const recovered = await initializeWorkspace(wsId);
    assert.equal(recovered.manifest.documents.length, 1);
    assert.ok((recovered.recoveredArtifacts?.length ?? 0) >= 2);
    assert.ok(recovered.bm25Index.search('XV-19 purge', 5).length > 0, 'BM25 index should be reconstructed from chunks');

    const filesAfter = fs.readdirSync(wsDir);
    assert.ok(filesAfter.some((f) => f.startsWith('bm25.json.corrupt.')));
    assert.ok(filesAfter.some((f) => f.startsWith('settings.json.corrupt.')));

    // Corrupt manifest.json -> should quarantine cleanly and preserve documents dir
    fs.writeFileSync(path.join(wsDir, 'manifest.json'), '{broken-manifest', 'utf-8');
    const degraded = loadWorkspace(wsId);
    assert.equal(degraded.compatible, false);
    assert.equal(degraded.lifecycleState, 'DEGRADED');
    assert.ok(fs.readdirSync(path.join(wsDir, 'documents')).length === 1);
  } finally {
    cleanupTestWorkspace(wsId);
  }
});

test('unwritable storage root surfaces StorageUnavailableError and HTTP 503 decision cleanly', async () => {
  const prevRoot = process.env.WORKSPACE_STORAGE_ROOT;
  const tmpBlocked = path.resolve(process.cwd(), 'storage', 'workspaces', '_test_unwritable_file');
  fs.mkdirSync(path.dirname(tmpBlocked), { recursive: true });
  // Point WORKSPACE_STORAGE_ROOT at a regular file so mkdir/write probe fails deterministically (even under root)
  fs.writeFileSync(tmpBlocked, 'not-a-directory', 'utf-8');
  process.env.WORKSPACE_STORAGE_ROOT = tmpBlocked;

  try {
    await assert.rejects(
      () => initializeWorkspace('unwritable_ws_01'),
      (err: unknown) => err instanceof StorageUnavailableError
    );
    const decision = authorizeWorkspaceRequest({
      workspaceId: 'unwritable_ws_01',
      authUser: null,
      action: 'read',
    });
    assert.equal(decision.allowed, false);
    assert.equal(decision.statusCode, 503);
  } finally {
    if (prevRoot === undefined) {
      delete process.env.WORKSPACE_STORAGE_ROOT;
    } else {
      process.env.WORKSPACE_STORAGE_ROOT = prevRoot;
    }
    if (fs.existsSync(tmpBlocked)) fs.unlinkSync(tmpBlocked);
  }
});

test('buildContextualRetrievalQuery avoids polluting standalone questions while expanding anaphoric follow-ups', () => {
  const history = [
    {
      question: 'What is the grounding resistance limit for NX-9000?',
      answer: 'Earth resistance must not exceed 1.5 ohms.',
    },
  ];
  assert.equal(
    buildContextualRetrievalQuery('What is the API token rotation period?', history),
    'What is the API token rotation period?'
  );
  assert.equal(
    buildContextualRetrievalQuery('How do you verify it?', history),
    'How do you verify it? What is the grounding resistance limit for NX-9000?'
  );
  assert.equal(
    buildContextualRetrievalQuery('What about 6 GHz?', history),
    'What about 6 GHz? What is the grounding resistance limit for NX-9000?'
  );
});


