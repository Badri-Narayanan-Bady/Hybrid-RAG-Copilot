import {
  ArrowRight,
  BarChart3,
  CheckCircle2,
  Circle,
  Compass,
  Database,
  FileText,
  Layers,
  MessageSquareText,
  SearchCode,
  Sparkles,
  Upload,
} from 'lucide-react';
import React from 'react';
import { Button, Col, ProgressBar, Row } from 'react-bootstrap';
import {
  ActivityEvent,
  BenchmarkReport,
  DocumentRecord,
  OnboardingProgress,
  ProviderStatus,
} from '../rag/types';

export type NavSection =
  | 'overview'
  | 'ask'
  | 'knowledge'
  | 'inspector'
  | 'evaluation'
  | 'settings';

interface OverviewViewProps {
  documents: DocumentRecord[];
  status: ProviderStatus;
  latestBenchmark: BenchmarkReport | null;
  activities: ActivityEvent[];
  onboarding: OnboardingProgress;
  evalQuestionCount: number;
  isDocBusy: boolean;
  onNavigate: (section: NavSection) => void;
  onLoadSampleDocs: () => Promise<void>;
  onStartTour: () => void;
}

function formatRelativeTime(iso: string): string {
  const diffMs = Date.now() - new Date(iso).getTime();
  const mins = Math.floor(diffMs / 60000);
  if (mins < 1) return 'Just now';
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return new Date(iso).toLocaleDateString();
}

export function OverviewView({
  documents,
  status,
  latestBenchmark,
  activities,
  onboarding,
  evalQuestionCount,
  isDocBusy,
  onNavigate,
  onLoadSampleDocs,
  onStartTour,
}: OverviewViewProps) {
  const checklistItems: Array<{
    id: keyof OnboardingProgress;
    label: string;
    detail: string;
    done: boolean;
    target: NavSection;
  }> = [
    {
      id: 'hasUploadedOrLoadedDocs',
      label: 'Add documents to your workspace',
      detail: 'Upload PDF/Markdown files or load the 3-document engineering & policy corpus.',
      done: onboarding.hasUploadedOrLoadedDocs,
      target: 'knowledge',
    },
    {
      id: 'hasIndexedDocs',
      label: 'Verify dual dense + BM25 index',
      detail: 'Confirm chunks are vectorized and indexed with zero schema mismatches.',
      done: onboarding.hasIndexedDocs,
      target: 'knowledge',
    },
    {
      id: 'hasAskedQuestion',
      label: 'Ask a grounded natural-language question',
      detail: 'Submit a query using Hybrid + Rerank and watch SSE citation grounding.',
      done: onboarding.hasAskedQuestion,
      target: 'ask',
    },
    {
      id: 'hasInspectedCitation',
      label: 'Verify an inline citation [S1]',
      detail: 'Click any citation marker in an answer to highlight the exact source passage.',
      done: onboarding.hasInspectedCitation,
      target: 'ask',
    },
    {
      id: 'hasInspectedRetrieval',
      label: 'Inspect 4-stage retrieval pipeline',
      detail: 'Compare Dense, Okapi BM25 matched terms, RRF fusion, and reranking.',
      done: onboarding.hasInspectedRetrieval,
      target: 'inspector',
    },
    {
      id: 'hasRunBenchmark',
      label: `Run ${evalQuestionCount}-question comparative benchmark`,
      detail: 'Measure Recall@K, MRR, and nDCG across all 4 retrieval strategies.',
      done: onboarding.hasRunBenchmark,
      target: 'evaluation',
    },
  ];

  const completedCount = checklistItems.filter((c) => c.done).length;
  const checklistPct = Math.round((completedCount / checklistItems.length) * 100);

  const hybridSummary = latestBenchmark?.summaries.find(
    (s) => s.configId === 'D_HYBRID_RERANK'
  );

  return (
    <div className="d-flex flex-column gap-4">
      {/* Hero Banner */}
      <section
        className="copilot-card p-4 p-lg-5"
        data-tour="overview-hero"
      >
        <Row className="align-items-center g-4">
          <Col lg={8}>
            <div className="d-flex align-items-center gap-2 mb-2 text-uppercase fw-semibold" style={{ fontSize: '0.72rem', letterSpacing: '0.06em', color: 'var(--rc-accent)' }}>
              <Sparkles size={14} />
              <span>Evidence-Grounded Document Intelligence</span>
            </div>
            <h2 className="fw-bold mb-2" style={{ fontSize: '1.65rem', letterSpacing: '-0.02em' }}>
              Your knowledge workspace
            </h2>
            <p className="mb-3" style={{ color: 'var(--rc-text-muted)', maxWidth: '44rem', fontSize: '0.94rem', lineHeight: 1.6 }}>
              Upload technical manuals, security policies, and standard operating procedures — then ask questions backed by verifiable inline citations, dual dense + BM25 retrieval, RRF fusion, and reproducible IR evaluation.
            </p>
            <div className="d-flex flex-wrap gap-2">
              <Button
                className="btn-copilot-primary d-inline-flex align-items-center gap-2 px-3 py-2"
                onClick={() => onNavigate('ask')}
              >
                <MessageSquareText size={16} />
                <span>Ask Documents</span>
              </Button>
              <Button
                className="btn-copilot-ghost d-inline-flex align-items-center gap-2 px-3 py-2"
                onClick={() => onNavigate('knowledge')}
              >
                <Upload size={16} />
                <span>Upload Documents</span>
              </Button>
              {documents.length === 0 && (
                <Button
                  className="btn-copilot-ghost d-inline-flex align-items-center gap-2 px-3 py-2"
                  disabled={isDocBusy}
                  onClick={onLoadSampleDocs}
                >
                  <Database size={16} />
                  <span>{isDocBusy ? 'Loading Sample Docs...' : 'Load Sample Corpus'}</span>
                </Button>
              )}
              <Button
                className="btn-copilot-ghost d-inline-flex align-items-center gap-2 px-3 py-2"
                onClick={onStartTour}
              >
                <Compass size={16} />
                <span>Take a quick tour</span>
              </Button>
            </div>
          </Col>

          <Col lg={4}>
            <div className="copilot-card-subtle p-3">
              <div className="d-flex justify-content-between align-items-center mb-2">
                <span className="fw-semibold" style={{ fontSize: '0.82rem' }}>
                  Active Engine Stack
                </span>
                <span className="d-inline-flex align-items-center gap-1" style={{ fontSize: '0.75rem', color: status.generationAvailable ? 'var(--rc-teal)' : 'var(--rc-amber)' }}>
                  <span className={`status-dot ${status.generationAvailable ? 'status-dot-teal' : 'status-dot-amber'}`} />
                  {status.generationAvailable ? `Ready (${status.generationStatus})` : 'Retrieval Only'}
                </span>
              </div>
              <dl className="mb-0 d-flex flex-column gap-2" style={{ fontSize: '0.78rem' }}>
                <div className="d-flex justify-content-between gap-2">
                  <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>LLM</dt>
                  <dd className="mb-0 font-mono text-truncate">
                    {status.generationAvailable ? (
                      status.activeLlmModel
                    ) : (
                      <span
                        title="LLM generation is unconfigured or in rate-limit cooldown. Set GEMINI_API_KEY in hosting environment variables to enable synthesis."
                        style={{ color: 'var(--rc-amber)', cursor: 'help' }}
                      >
                        Unavailable
                      </span>
                    )}
                  </dd>
                </div>
                <div className="d-flex justify-content-between gap-2">
                  <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Embeddings</dt>
                  <dd className="mb-0 font-mono text-truncate">{status.activeEmbeddingEngine}</dd>
                </div>
                <div className="d-flex justify-content-between gap-2">
                  <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Reranker</dt>
                  <dd className="mb-0 font-mono text-truncate">{status.rerankerInfo.engine}</dd>
                </div>
                <div className="d-flex justify-content-between gap-2">
                  <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Index Health</dt>
                  <dd className="mb-0 font-mono">
                    {status.indexHealth.needsRebuild ? 'Rebuild Needed' : 'Synchronized'}
                  </dd>
                </div>
              </dl>
            </div>
          </Col>
        </Row>
      </section>

      {/* Summary KPI Cards */}
      <Row className="g-3">
        <Col xs={6} lg={3}>
          <div className="copilot-stat-card">
            <div className="d-flex justify-content-between align-items-center mb-2">
              <span style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)', fontWeight: 500 }}>
                Indexed Documents
              </span>
              <FileText size={16} style={{ color: 'var(--rc-accent)' }} />
            </div>
            <div className="fs-3 fw-bold tabular-nums">{documents.length}</div>
            <div style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
              {documents.filter((d) => d.documentType === 'pdf').length} PDF ·{' '}
              {documents.filter((d) => d.documentType === 'md').length} Markdown
            </div>
          </div>
        </Col>

        <Col xs={6} lg={3}>
          <div className="copilot-stat-card">
            <div className="d-flex justify-content-between align-items-center mb-2">
              <span style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)', fontWeight: 500 }}>
                Searchable Chunks
              </span>
              <Layers size={16} style={{ color: 'var(--rc-teal)' }} />
            </div>
            <div className="fs-3 fw-bold tabular-nums">{status.indexHealth.chunkCount}</div>
            <div className="font-mono text-truncate" style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
              {status.indexHealth.embeddingDimension}d dense + Okapi BM25
            </div>
          </div>
        </Col>

        <Col xs={6} lg={3}>
          <div className="copilot-stat-card">
            <div className="d-flex justify-content-between align-items-center mb-2">
              <span style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)', fontWeight: 500 }}>
                Hybrid+Rerank MRR
              </span>
              <BarChart3 size={16} style={{ color: 'var(--rc-accent)' }} />
            </div>
            <div className="fs-3 fw-bold tabular-nums">
              {hybridSummary ? hybridSummary.mrr.toFixed(3) : '—'}
            </div>
            <div style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
              {hybridSummary
                ? `Recall@10 ${(hybridSummary.recallAt10 * 100).toFixed(0)}%`
                : 'Not benchmarked yet'}
            </div>
          </div>
        </Col>

        <Col xs={6} lg={3}>
          <div className="copilot-stat-card">
            <div className="d-flex justify-content-between align-items-center mb-2">
              <span style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)', fontWeight: 500 }}>
                Setup Progress
              </span>
              <CheckCircle2 size={16} style={{ color: 'var(--rc-teal)' }} />
            </div>
            <div className="fs-3 fw-bold tabular-nums">{checklistPct}%</div>
            <div style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
              {completedCount} of {checklistItems.length} milestones complete
            </div>
          </div>
        </Col>
      </Row>

      {/* Main Split: Getting Started Checklist + Recent Activity */}
      <Row className="g-4">
        <Col lg={7}>
          <div className="copilot-card p-4 h-100">
            <div className="d-flex justify-content-between align-items-center mb-3">
              <div>
                <h3 className="fs-6 fw-semibold mb-1">Getting Started Checklist</h3>
                <p className="mb-0" style={{ fontSize: '0.8rem', color: 'var(--rc-text-muted)' }}>
                  Follow these verified steps to explore evidence-grounded RAG end to end.
                </p>
              </div>
              <span className="font-mono fw-semibold tabular-nums" style={{ fontSize: '0.8rem', color: 'var(--rc-accent)' }}>
                {completedCount}/{checklistItems.length}
              </span>
            </div>

            <ProgressBar
              now={checklistPct}
              style={{ height: '6px', backgroundColor: 'var(--rc-surface-subtle)' }}
              className="mb-3"
            />

            <div className="d-flex flex-column gap-2">
              {checklistItems.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onNavigate(item.target)}
                  className="btn text-start p-2.5 rounded-3 d-flex align-items-start justify-content-between gap-3 border"
                  style={{
                    background: item.done ? 'var(--rc-surface-subtle)' : 'var(--rc-surface)',
                    borderColor: 'var(--rc-border)',
                  }}
                >
                  <div className="d-flex align-items-start gap-2.5">
                    {item.done ? (
                      <CheckCircle2 size={18} className="mt-0.5 flex-shrink-0" style={{ color: 'var(--rc-teal)' }} />
                    ) : (
                      <Circle size={18} className="mt-0.5 flex-shrink-0" style={{ color: 'var(--rc-text-muted)' }} />
                    )}
                    <div>
                      <div
                        className="fw-medium"
                        style={{
                          fontSize: '0.85rem',
                          color: item.done ? 'var(--rc-text-muted)' : 'var(--rc-text-primary)',
                          textDecoration: item.done ? 'line-through' : 'none',
                        }}
                      >
                        {item.label}
                      </div>
                      <div style={{ fontSize: '0.76rem', color: 'var(--rc-text-muted)' }}>
                        {item.detail}
                      </div>
                    </div>
                  </div>
                  <ArrowRight size={15} className="mt-1 flex-shrink-0" style={{ color: 'var(--rc-text-muted)' }} />
                </button>
              ))}
            </div>
          </div>
        </Col>

        <Col lg={5}>
          <div className="copilot-card p-4 h-100 d-flex flex-column">
            <div className="d-flex justify-content-between align-items-center mb-3">
              <div>
                <h3 className="fs-6 fw-semibold mb-1">Recent Activity</h3>
                <p className="mb-0" style={{ fontSize: '0.8rem', color: 'var(--rc-text-muted)' }}>
                  Live workspace events recorded on disk.
                </p>
              </div>
              <span className="font-mono" style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
                {activities.length} events
              </span>
            </div>

            {activities.length === 0 ? (
              <div className="copilot-card-subtle p-4 text-center my-auto">
                <p className="mb-2 fw-medium" style={{ fontSize: '0.85rem' }}>
                  No workspace events recorded yet
                </p>
                <p className="mb-0" style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)' }}>
                  Upload documents, ask a question, or run a benchmark to see real execution history here.
                </p>
              </div>
            ) : (
              <div className="d-flex flex-column gap-2 overflow-auto" style={{ maxHeight: '360px' }}>
                {activities.slice(0, 10).map((act) => {
                  const dotClass =
                    act.status === 'success'
                      ? 'status-dot-teal'
                      : act.status === 'warning'
                        ? 'status-dot-amber'
                        : act.status === 'error'
                          ? 'status-dot-danger'
                          : 'status-dot-muted';
                  return (
                    <div
                      key={act.id}
                      className="p-2.5 rounded-3 border"
                      style={{ borderColor: 'var(--rc-border)', background: 'var(--rc-surface-subtle)' }}
                    >
                      <div className="d-flex justify-content-between align-items-center gap-2 mb-1">
                        <span className="d-inline-flex align-items-center gap-2 fw-medium text-truncate" style={{ fontSize: '0.82rem' }}>
                          <span className={`status-dot ${dotClass}`} />
                          <span className="text-truncate">{act.title}</span>
                        </span>
                        <span className="font-mono flex-shrink-0" style={{ fontSize: '0.72rem', color: 'var(--rc-text-muted)' }}>
                          {formatRelativeTime(act.timestamp)}
                        </span>
                      </div>
                      <div style={{ fontSize: '0.76rem', color: 'var(--rc-text-muted)' }}>
                        {act.detail}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </Col>
      </Row>

      {/* Quick Actions Grid */}
      <section>
        <h3 className="fs-6 fw-semibold mb-3">Quick Actions</h3>
        <Row className="g-3">
          <Col sm={6} lg={3}>
            <button
              type="button"
              className="copilot-quick-card"
              onClick={() => onNavigate('ask')}
            >
              <MessageSquareText size={20} className="mb-2" style={{ color: 'var(--rc-accent)' }} />
              <div className="fw-semibold mb-1" style={{ fontSize: '0.9rem' }}>
                Ask Questions
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)' }}>
                Stream grounded answers with clickable inline [S1] source verification.
              </div>
            </button>
          </Col>

          <Col sm={6} lg={3}>
            <button
              type="button"
              className="copilot-quick-card"
              onClick={() => onNavigate('knowledge')}
            >
              <Database size={20} className="mb-2" style={{ color: 'var(--rc-teal)' }} />
              <div className="fw-semibold mb-1" style={{ fontSize: '0.9rem' }}>
                Knowledge Base
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)' }}>
                Upload PDF or Markdown manuals, inspect parsed chunks, or rebuild indexes.
              </div>
            </button>
          </Col>

          <Col sm={6} lg={3}>
            <button
              type="button"
              className="copilot-quick-card"
              onClick={() => onNavigate('inspector')}
            >
              <SearchCode size={20} className="mb-2" style={{ color: 'var(--rc-accent)' }} />
              <div className="fw-semibold mb-1" style={{ fontSize: '0.9rem' }}>
                Retrieval Inspector
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)' }}>
                Trace Dense, BM25 matched terms, RRF k=60 fusion, and reranking movement.
              </div>
            </button>
          </Col>

          <Col sm={6} lg={3}>
            <button
              type="button"
              className="copilot-quick-card"
              onClick={() => onNavigate('evaluation')}
            >
              <BarChart3 size={20} className="mb-2" style={{ color: 'var(--rc-teal)' }} />
              <div className="fw-semibold mb-1" style={{ fontSize: '0.9rem' }}>
                Benchmarks
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)' }}>
                Run the {evalQuestionCount}-question suite and export JSON or CSV reports.
              </div>
            </button>
          </Col>
        </Row>
      </section>
    </div>
  );
}
