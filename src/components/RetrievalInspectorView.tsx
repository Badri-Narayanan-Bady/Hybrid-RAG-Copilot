import { ArrowRight, Info, SearchCode } from 'lucide-react';
import React, { useState } from 'react';
import { Alert, Button, Col, Form, Row, Tab, Table, Tabs } from 'react-bootstrap';
import { DocumentRecord, InspectionResponse, RetrievalCandidate } from '../rag/types';

interface RetrievalInspectorViewProps {
  documents: DocumentRecord[];
  onInspect: (query: string) => Promise<InspectionResponse>;
  isInspecting: boolean;
  onInspected?: () => void;
}

type StageKey = 'matrix' | 'dense' | 'bm25' | 'rrf' | 'reranked';

export function RetrievalInspectorView({
  documents,
  onInspect,
  isInspecting,
  onInspected,
}: RetrievalInspectorViewProps) {
  const [query, setQuery] = useState('Why does C++ SDK error E-4021 occur and how do you fix it?');
  const [inspection, setInspection] = useState<InspectionResponse | null>(null);
  const [activeStage, setActiveStage] = useState<StageKey>('matrix');
  const [error, setError] = useState<string | null>(null);

  const runInspect = async (q: string) => {
    const trimmed = q.trim();
    if (!trimmed) return;
    setError(null);
    try {
      const result = await onInspect(trimmed);
      setInspection(result);
      onInspected?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Retrieval inspection failed.');
    }
  };

  const renderCandidateCards = (list: RetrievalCandidate[], stage: Exclude<StageKey, 'matrix'>) => {
    if (list.length === 0) {
      return (
        <div className="copilot-card p-4 text-center" style={{ fontSize: '0.84rem', color: 'var(--rc-text-muted)' }}>
          No candidates scored in this stage.
        </div>
      );
    }

    return (
      <div className="d-flex flex-column gap-2.5">
        {list.map((cand) => {
          const rrfIndex = inspection
            ? inspection.hybridRrfResults.findIndex((r) => r.chunk.chunkId === cand.chunk.chunkId) + 1
            : 0;
          const rankDelta = stage === 'reranked' && rrfIndex > 0 ? rrfIndex - cand.finalRank : 0;

          return (
            <div key={`${stage}-${cand.chunk.chunkId}`} className="copilot-evidence-card">
              <div className="d-flex flex-wrap justify-content-between align-items-start gap-2 mb-2">
                <div className="min-w-0">
                  <div className="d-flex align-items-center gap-2 mb-0.5">
                    <span className="font-mono fw-bold" style={{ fontSize: '0.8rem', color: 'var(--rc-accent)' }}>
                      #{cand.finalRank}
                    </span>
                    <span className="fw-semibold" style={{ fontSize: '0.84rem' }}>
                      {cand.chunk.documentName}
                    </span>
                    {stage === 'reranked' && rankDelta !== 0 && (
                      <span
                        className="font-mono px-1.5 py-0.5 rounded"
                        style={{
                          fontSize: '0.7rem',
                          background: rankDelta > 0 ? 'var(--rc-teal-soft)' : 'var(--rc-surface-subtle)',
                          color: rankDelta > 0 ? 'var(--rc-teal)' : 'var(--rc-text-muted)',
                        }}
                      >
                        {rankDelta > 0 ? `▲ +${rankDelta}` : `▼ ${rankDelta}`} vs RRF
                      </span>
                    )}
                  </div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
                    {cand.chunk.section}
                    {cand.chunk.pageStart !== null ? ` · Page ${cand.chunk.pageStart}` : ' · Markdown'}
                  </div>
                </div>

                <div className="d-flex flex-wrap gap-2 font-mono tabular-nums" style={{ fontSize: '0.73rem' }}>
                  {stage === 'dense' && cand.denseScore !== null && (
                    <span>Cosine: {cand.denseScore.toFixed(4)}</span>
                  )}
                  {stage === 'bm25' && cand.bm25Score !== null && (
                    <span>BM25: {cand.bm25Score.toFixed(3)}</span>
                  )}
                  {(stage === 'rrf' || stage === 'reranked') && (
                    <>
                      <span>RRF: {cand.rrfScore.toFixed(5)}</span>
                      {cand.denseRank !== null && <span>· Dense #{cand.denseRank}</span>}
                      {cand.bm25Rank !== null && <span>· BM25 #{cand.bm25Rank}</span>}
                      {cand.rerankerScore !== null && (
                        <span className="fw-semibold" style={{ color: 'var(--rc-accent)' }}>
                          · Rerank {cand.rerankerScore.toFixed(4)}
                        </span>
                      )}
                    </>
                  )}
                </div>
              </div>

              {cand.matchedTerms && cand.matchedTerms.length > 0 && (
                <div className="mb-2 font-mono" style={{ fontSize: '0.72rem', color: 'var(--rc-teal)' }}>
                  Matched BM25 tokens: {cand.matchedTerms.join(', ')}
                </div>
              )}

              <div className="copilot-passage-box">{cand.chunk.content}</div>
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div className="d-flex flex-column gap-4" data-tour="inspector-workbench">
      {/* Query Workbench */}
      <Form
        onSubmit={(e) => {
          e.preventDefault();
          void runInspect(query);
        }}
        className="copilot-card p-4"
      >
        <h2 className="fs-6 fw-semibold mb-1">4-Stage Retrieval Pipeline Inspector</h2>
        <p className="mb-3" style={{ fontSize: '0.82rem', color: 'var(--rc-text-muted)' }}>
          Trace how Dense Vector similarity, Okapi BM25 exact token matching, Reciprocal Rank Fusion (k=60), and reranking score and reorder passages.
        </p>

        <div className="d-flex flex-column flex-sm-row gap-2">
          <Form.Control
            type="text"
            aria-label="Inspection query"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Enter a technical query, code, or policy question..."
          />
          <Button
            type="submit"
            className="btn-copilot-primary d-inline-flex align-items-center justify-content-center gap-2 px-4 flex-shrink-0"
            disabled={isInspecting || documents.length === 0 || !query.trim()}
          >
            <SearchCode size={16} />
            <span>{isInspecting ? 'Inspecting...' : 'Run Pipeline Trace'}</span>
          </Button>
        </div>

        <div className="d-flex flex-wrap align-items-center gap-2 mt-3" style={{ fontSize: '0.76rem' }}>
          <span style={{ color: 'var(--rc-text-muted)' }}>Diagnostic presets:</span>
          {[
            'C++ SDK error E-4021 TLS ALPN h2',
            '4.8 bar RV-12 pressure',
            '802.11ax CAPWAP UDP 5246 5247',
            '45 days API token rotation',
          ].map((sampleQ) => (
            <button
              key={sampleQ}
              type="button"
              className="btn btn-sm border"
              style={{
                fontSize: '0.74rem',
                background: 'var(--rc-surface-subtle)',
                borderColor: 'var(--rc-border)',
                color: 'var(--rc-text-secondary)',
              }}
              onClick={() => {
                setQuery(sampleQ);
                void runInspect(sampleQ);
              }}
            >
              {sampleQ}
            </button>
          ))}
        </div>
      </Form>

      {documents.length === 0 && (
        <Alert variant="warning" className="mb-0 rounded-3" style={{ fontSize: '0.84rem' }}>
          Load sample documents or upload files in the Knowledge Base before tracing retrieval stages.
        </Alert>
      )}

      {error && (
        <Alert variant="danger" className="mb-0 rounded-3" style={{ fontSize: '0.84rem' }}>
          {error}
        </Alert>
      )}

      {inspection && (
        <>
          {/* 4-Stage Pipeline Summary Bar */}
          <Row className="g-3">
            {[
              {
                step: 'Stage 1 · Dense Vector',
                count: inspection.denseResults.length,
                ms: inspection.timings.denseMs,
                sub: inspection.embeddingEngine,
              },
              {
                step: 'Stage 2 · Sparse BM25',
                count: inspection.bm25Results.length,
                ms: inspection.timings.bm25Ms,
                sub: 'Okapi BM25 (k1=1.5, b=0.75)',
              },
              {
                step: 'Stage 3 · Hybrid RRF',
                count: inspection.hybridRrfResults.length,
                ms: inspection.timings.rrfMs,
                sub: 'Reciprocal Rank Fusion (k=60)',
              },
              {
                step: 'Stage 4 · Final Reranked',
                count: inspection.rerankedResults.length,
                ms: inspection.timings.rerankMs,
                sub: inspection.rerankerInfo.engine,
              },
            ].map((s) => (
              <Col sm={6} lg={3} key={s.step}>
                <div className="copilot-stat-card">
                  <div className="fw-medium mb-1" style={{ fontSize: '0.76rem', color: 'var(--rc-text-muted)' }}>
                    {s.step}
                  </div>
                  <div className="d-flex align-items-baseline justify-content-between">
                    <span className="fs-4 fw-bold tabular-nums">{s.count} hits</span>
                    <span className="font-mono tabular-nums" style={{ fontSize: '0.75rem', color: 'var(--rc-accent)' }}>
                      {s.ms} ms
                    </span>
                  </div>
                  <div className="font-mono text-truncate mt-1" style={{ fontSize: '0.72rem', color: 'var(--rc-text-muted)' }}>
                    {s.sub}
                  </div>
                </div>
              </Col>
            ))}
          </Row>

          {/* Reranker Honest Disclosure */}
          <div className="copilot-card-subtle p-3 d-flex align-items-start gap-2.5" style={{ fontSize: '0.8rem' }}>
            <Info size={16} className="mt-0.5 flex-shrink-0" style={{ color: 'var(--rc-accent)' }} />
            <div>
              <strong className="font-mono">{inspection.rerankerInfo.mode}</strong>:{' '}
              <span style={{ color: 'var(--rc-text-secondary)' }}>
                {inspection.rerankerInfo.disclosure}
              </span>
            </div>
          </div>

          <Tabs
            activeKey={activeStage}
            onSelect={(k) => setActiveStage((k as StageKey) || 'matrix')}
          >
            <Tab eventKey="matrix" title="Comparison Matrix">
              <div className="copilot-card overflow-hidden mt-3">
                <div className="table-responsive">
                  <Table hover className="copilot-table align-middle">
                    <thead>
                      <tr>
                        <th>Reranked #</th>
                        <th>Document & Section</th>
                        <th className="text-end">Dense #</th>
                        <th className="text-end">BM25 #</th>
                        <th className="text-end">RRF #</th>
                        <th className="text-end">Movement</th>
                        <th className="text-end">Rerank Score</th>
                      </tr>
                    </thead>
                    <tbody>
                      {inspection.rerankedResults.map((cand) => {
                        const rrfRank =
                          inspection.hybridRrfResults.findIndex(
                            (r) => r.chunk.chunkId === cand.chunk.chunkId
                          ) + 1;
                        const delta = rrfRank > 0 ? rrfRank - cand.finalRank : 0;
                        return (
                          <tr key={cand.chunk.chunkId}>
                            <td className="font-mono fw-bold" style={{ color: 'var(--rc-accent)' }}>
                              #{cand.finalRank}
                            </td>
                            <td>
                              <div className="fw-semibold" style={{ fontSize: '0.83rem' }}>
                                {cand.chunk.documentName}
                              </div>
                              <div style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
                                {cand.chunk.section}
                              </div>
                            </td>
                            <td className="text-end font-mono tabular-nums">
                              {cand.denseRank !== null ? `#${cand.denseRank}` : '—'}
                            </td>
                            <td className="text-end font-mono tabular-nums">
                              {cand.bm25Rank !== null ? `#${cand.bm25Rank}` : '—'}
                            </td>
                            <td className="text-end font-mono tabular-nums">
                              {rrfRank > 0 ? `#${rrfRank}` : '—'}
                            </td>
                            <td className="text-end font-mono tabular-nums">
                              {delta === 0 ? (
                                <span style={{ color: 'var(--rc-text-muted)' }}>0</span>
                              ) : delta > 0 ? (
                                <span style={{ color: 'var(--rc-teal)' }}>▲ +{delta}</span>
                              ) : (
                                <span style={{ color: 'var(--rc-text-muted)' }}>▼ {delta}</span>
                              )}
                            </td>
                            <td className="text-end font-mono tabular-nums fw-semibold">
                              {cand.rerankerScore?.toFixed(4) ?? '—'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </Table>
                </div>
              </div>
            </Tab>

            <Tab eventKey="dense" title={`Dense Vector (${inspection.denseResults.length})`}>
              <div className="mt-3">{renderCandidateCards(inspection.denseResults, 'dense')}</div>
            </Tab>

            <Tab eventKey="bm25" title={`Sparse BM25 (${inspection.bm25Results.length})`}>
              <div className="mt-3">{renderCandidateCards(inspection.bm25Results, 'bm25')}</div>
            </Tab>

            <Tab eventKey="rrf" title={`RRF Fusion (${inspection.hybridRrfResults.length})`}>
              <div className="mt-3">{renderCandidateCards(inspection.hybridRrfResults, 'rrf')}</div>
            </Tab>

            <Tab eventKey="reranked" title={`Final Reranked (${inspection.rerankedResults.length})`}>
              <div className="mt-3">{renderCandidateCards(inspection.rerankedResults, 'reranked')}</div>
            </Tab>
          </Tabs>
        </>
      )}
    </div>
  );
}
