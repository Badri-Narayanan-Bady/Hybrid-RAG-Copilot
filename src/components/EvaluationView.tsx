import { BarChart3, Download, HelpCircle, Info, Play } from 'lucide-react';
import React, { useMemo, useState } from 'react';
import {
  Alert,
  Button,
  Col,
  Form,
  OverlayTrigger,
  Row,
  Table,
  Tooltip,
} from 'react-bootstrap';
import { ragApi } from '../api/client';
import {
  BenchmarkConfigId,
  BenchmarkConfigSummary,
  BenchmarkReport,
  ProviderStatus,
} from '../rag/types';

interface EvaluationViewProps {
  report: BenchmarkReport | null;
  benchmarkHistory: BenchmarkReport[];
  status: ProviderStatus;
  evalQuestionCount: number;
  expandedEvalQuestionCount?: number;
  onRunBenchmark: (includeGenerationEval: boolean, dataset: 'standard' | 'expanded') => Promise<void>;
  isRunning: boolean;
}

function MetricTooltip({ label, definition }: { label: string; definition: string }) {
  return (
    <OverlayTrigger
      placement="top"
      overlay={<Tooltip id={`tip-${label}`}>{definition}</Tooltip>}
    >
      <span className="d-inline-flex align-items-center gap-1" style={{ cursor: 'help' }}>
        <span>{label}</span>
        <HelpCircle size={13} style={{ color: 'var(--rc-text-muted)' }} />
      </span>
    </OverlayTrigger>
  );
}

function GroupedMetricChart({
  title,
  summaries,
  series,
}: {
  title: string;
  summaries: BenchmarkConfigSummary[];
  series: Array<{
    key: keyof BenchmarkConfigSummary;
    label: string;
    color: string;
  }>;
}) {
  const width = 560;
  const height = 220;
  const padLeft = 42;
  const padRight = 16;
  const padTop = 18;
  const padBottom = 42;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const groupW = plotW / Math.max(1, summaries.length);
  const barW = Math.min(24, (groupW - 22) / series.length);

  return (
    <div className="copilot-card p-4 h-100">
      <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
        <h3 className="fw-semibold mb-0" style={{ fontSize: '0.88rem' }}>
          {title}
        </h3>
        <div className="d-flex flex-wrap align-items-center gap-3" style={{ fontSize: '0.74rem', color: 'var(--rc-text-muted)' }}>
          {series.map((s) => (
            <span key={String(s.key)} className="d-inline-flex align-items-center gap-1.5">
              <span
                className="rounded-1 d-inline-block"
                style={{ width: 10, height: 10, backgroundColor: s.color }}
              />
              {s.label}
            </span>
          ))}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-100 h-auto overflow-visible"
        role="img"
        aria-label={title}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = padTop + plotH * (1 - tick);
          return (
            <g key={tick}>
              <line
                x1={padLeft}
                y1={y}
                x2={width - padRight}
                y2={y}
                stroke="var(--rc-border)"
                strokeDasharray={tick === 0 ? undefined : '3 3'}
              />
              <text
                x={padLeft - 6}
                y={y + 3}
                textAnchor="end"
                fontSize="10"
                fill="var(--rc-text-muted)"
                fontFamily="IBM Plex Mono, monospace"
              >
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}

        {summaries.map((summary, gIdx) => {
          const groupStart = padLeft + gIdx * groupW;
          const totalBarsW = series.length * barW + (series.length - 1) * 4;
          const barsOffset = groupStart + (groupW - totalBarsW) / 2;

          const shortLabel =
            summary.configId === 'A_DENSE'
              ? 'Dense'
              : summary.configId === 'B_BM25'
                ? 'BM25'
                : summary.configId === 'C_HYBRID_RRF'
                  ? 'Hybrid RRF'
                  : 'Hybrid + Rerank';

          return (
            <g key={summary.configId}>
              {series.map((s, sIdx) => {
                const rawVal = Number(summary[s.key] ?? 0);
                const val = Math.max(0, Math.min(1, rawVal));
                const barH = val * plotH;
                const x = barsOffset + sIdx * (barW + 4);
                const y = padTop + plotH - barH;
                return (
                  <g key={String(s.key)}>
                    <rect
                      x={x}
                      y={y}
                      width={barW}
                      height={Math.max(1, barH)}
                      rx={3}
                      fill={s.color}
                    >
                      <title>{`${shortLabel} · ${s.label}: ${val.toFixed(3)}`}</title>
                    </rect>
                    <text
                      x={x + barW / 2}
                      y={Math.max(padTop + 10, y - 4)}
                      textAnchor="middle"
                      fontSize="9"
                      fill="var(--rc-text-secondary)"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {val.toFixed(2)}
                    </text>
                  </g>
                );
              })}
              <text
                x={groupStart + groupW / 2}
                y={height - 14}
                textAnchor="middle"
                fontSize="11"
                fontWeight="500"
                fill="var(--rc-text-secondary)"
              >
                {shortLabel}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function EvaluationView({
  report,
  benchmarkHistory,
  status,
  evalQuestionCount,
  expandedEvalQuestionCount = 100,
  onRunBenchmark,
  isRunning,
}: EvaluationViewProps) {
  const [includeGenEval, setIncludeGenEval] = useState(false);
  const [selectedDataset, setSelectedDataset] = useState<'standard' | 'expanded'>('standard');
  const [selectedConfig, setSelectedConfig] = useState<BenchmarkConfigId>('D_HYBRID_RERANK');
  const [selectedReportId, setSelectedReportId] = useState<string | null>(null);
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [error, setError] = useState<string | null>(null);

  const displayedReport = useMemo(() => {
    if (selectedReportId) {
      const found = benchmarkHistory.find((r) => r.reportId === selectedReportId);
      if (found) return found;
    }
    return report;
  }, [selectedReportId, benchmarkHistory, report]);

  const handleRun = async () => {
    setError(null);
    setSelectedReportId(null);
    try {
      await onRunBenchmark(includeGenEval && status.generationAvailable, selectedDataset);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Benchmark execution failed.');
    }
  };

  const activeQuestions = useMemo(() => {
    const list = displayedReport?.perQuestionByConfig?.[selectedConfig] ?? [];
    if (categoryFilter === 'all') return list;
    return list.filter((q) => q.category === categoryFilter);
  }, [displayedReport, selectedConfig, categoryFilter]);

  const hybridSummary = displayedReport?.summaries.find(
    (s) => s.configId === 'D_HYBRID_RERANK'
  );
  const denseSummary = displayedReport?.summaries.find((s) => s.configId === 'A_DENSE');

  return (
    <div className="d-flex flex-column gap-4" data-tour="evaluation-dashboard">
      {/* Runner Header */}
      <div className="copilot-card p-4 d-flex flex-column flex-xl-row justify-content-between align-items-xl-center gap-3">
        <div>
          <h2 className="fs-6 fw-semibold mb-1">Retrieval performance</h2>
          <p className="mb-0" style={{ fontSize: '0.82rem', color: 'var(--rc-text-muted)' }}>
            Reproducible evaluation comparing Dense Vector, Sparse BM25, Hybrid RRF, and Hybrid + Reranking across technical manuals, tables, conflicts, and abstention checks.
          </p>
        </div>

        <div className="d-flex flex-wrap align-items-center gap-3 flex-shrink-0">
          <div className="copilot-segment" role="group" aria-label="Evaluation Dataset Size">
            <button
              type="button"
              disabled={isRunning}
              onClick={() => setSelectedDataset('standard')}
              className={`copilot-segment-btn ${selectedDataset === 'standard' ? 'is-active' : ''}`}
            >
              {evalQuestionCount}Q Core
            </button>
            <button
              type="button"
              disabled={isRunning}
              onClick={() => setSelectedDataset('expanded')}
              className={`copilot-segment-btn ${selectedDataset === 'expanded' ? 'is-active' : ''}`}
            >
              {expandedEvalQuestionCount}Q Expanded
            </button>
          </div>
          <Form.Check
            type="checkbox"
            id="include-gen-eval"
            label={`Include LLM Citation & Faithfulness Judge${!status.generationAvailable ? ' (Unavailable)' : ''}`}
            checked={includeGenEval && status.generationAvailable}
            disabled={!status.generationAvailable || isRunning}
            onChange={(e) => setIncludeGenEval(e.target.checked)}
            style={{ fontSize: '0.8rem' }}
          />
          <Button
            className="btn-copilot-primary d-inline-flex align-items-center gap-1.5 px-3 py-2"
            disabled={isRunning}
            onClick={handleRun}
          >
            <Play size={15} />
            <span>{isRunning ? 'Running Benchmark...' : 'Run Benchmark'}</span>
          </Button>
        </div>
      </div>

      {error && (
        <Alert variant="danger" className="mb-0 rounded-3" style={{ fontSize: '0.84rem' }}>
          {error}
        </Alert>
      )}

      {!displayedReport ? (
        <div className="copilot-card p-5 text-center">
          <BarChart3 size={30} className="mb-2" style={{ color: 'var(--rc-text-muted)' }} />
          <h3 className="fs-6 fw-semibold mb-1">No Benchmark Results Executed Yet</h3>
          <p className="mb-0 mx-auto" style={{ fontSize: '0.84rem', color: 'var(--rc-text-muted)', maxWidth: '34rem' }}>
            Click "Run Benchmark" above to evaluate all 4 retrieval configurations against the {evalQuestionCount}-question ground-truth suite.
          </p>
        </div>
      ) : (
        <>
          {/* Run Selector + Exports */}
          <div className="copilot-card p-3 p-md-4 d-flex flex-column flex-lg-row justify-content-between align-items-lg-center gap-3">
            <div className="font-mono tabular-nums" style={{ fontSize: '0.76rem', color: 'var(--rc-text-muted)' }}>
              <div style={{ color: 'var(--rc-text-primary)' }}>
                Executed: {new Date(displayedReport.executedAt).toLocaleString()} · {displayedReport.datasetVersion}
              </div>
              <div>
                Embeddings: {displayedReport.embeddingEngine} · Reranker: {displayedReport.rerankerEngine} · Judge:{' '}
                {displayedReport.judgeModel ?? 'Unavailable'}
              </div>
            </div>

            <div className="d-flex flex-wrap align-items-center gap-2">
              {benchmarkHistory.length > 1 && (
                <Form.Select
                  size="sm"
                  aria-label="Select historical benchmark run"
                  value={displayedReport.reportId}
                  onChange={(e) => setSelectedReportId(e.target.value)}
                  style={{ width: '210px' }}
                >
                  {benchmarkHistory.map((h, idx) => (
                    <option key={h.reportId} value={h.reportId}>
                      {idx === 0 ? 'Latest: ' : ''}
                      {new Date(h.executedAt).toLocaleTimeString()} ({h.embeddingEngine.slice(0, 14)})
                    </option>
                  ))}
                </Form.Select>
              )}
              <a
                href={ragApi.exportBenchmarkUrl('json', displayedReport.reportId)}
                className="btn btn-sm btn-copilot-ghost d-inline-flex align-items-center gap-1.5"
              >
                <Download size={14} />
                <span>JSON</span>
              </a>
              <a
                href={ragApi.exportBenchmarkUrl('csv', displayedReport.reportId)}
                className="btn btn-sm btn-copilot-ghost d-inline-flex align-items-center gap-1.5"
              >
                <Download size={14} />
                <span>CSV</span>
              </a>
            </div>
          </div>

          {/* KPI Cards with Definitions */}
          {hybridSummary && (
            <Row className="g-3">
              <Col xs={6} md={4} lg={2}>
                <div className="copilot-stat-card">
                  <div className="mb-1" style={{ fontSize: '0.74rem', color: 'var(--rc-text-muted)' }}>
                    <MetricTooltip
                      label="Recall@5"
                      definition="Fraction of relevant ground-truth chunks retrieved in the top 5 passages."
                    />
                  </div>
                  <div className="fs-4 fw-bold tabular-nums">{(hybridSummary.recallAt5 * 100).toFixed(1)}%</div>
                  <div className="font-mono" style={{ fontSize: '0.71rem', color: 'var(--rc-teal)' }}>
                    {denseSummary
                      ? `${((hybridSummary.recallAt5 - denseSummary.recallAt5) * 100).toFixed(1)} pts vs Dense`
                      : ''}
                  </div>
                </div>
              </Col>

              <Col xs={6} md={4} lg={2}>
                <div className="copilot-stat-card">
                  <div className="mb-1" style={{ fontSize: '0.74rem', color: 'var(--rc-text-muted)' }}>
                    <MetricTooltip
                      label="Recall@10"
                      definition="Fraction of relevant ground-truth chunks retrieved in the top 10 passages."
                    />
                  </div>
                  <div className="fs-4 fw-bold tabular-nums">{(hybridSummary.recallAt10 * 100).toFixed(1)}%</div>
                  <div className="font-mono" style={{ fontSize: '0.71rem', color: 'var(--rc-text-muted)' }}>
                    Hit@10: {(hybridSummary.hitRateAt10 * 100).toFixed(0)}%
                  </div>
                </div>
              </Col>

              <Col xs={6} md={4} lg={2}>
                <div className="copilot-stat-card">
                  <div className="mb-1" style={{ fontSize: '0.74rem', color: 'var(--rc-text-muted)' }}>
                    <MetricTooltip
                      label="MRR"
                      definition="Mean Reciprocal Rank: average 1/rank of the first relevant retrieved chunk."
                    />
                  </div>
                  <div className="fs-4 fw-bold tabular-nums" style={{ color: 'var(--rc-accent)' }}>
                    {hybridSummary.mrr.toFixed(3)}
                  </div>
                  <div className="font-mono" style={{ fontSize: '0.71rem', color: 'var(--rc-text-muted)' }}>
                    Dense: {denseSummary?.mrr.toFixed(3) ?? '—'}
                  </div>
                </div>
              </Col>

              <Col xs={6} md={4} lg={2}>
                <div className="copilot-stat-card">
                  <div className="mb-1" style={{ fontSize: '0.74rem', color: 'var(--rc-text-muted)' }}>
                    <MetricTooltip
                      label="nDCG@10"
                      definition="Normalized Discounted Cumulative Gain at rank 10 across graded positions."
                    />
                  </div>
                  <div className="fs-4 fw-bold tabular-nums">{hybridSummary.ndcgAt10.toFixed(3)}</div>
                  <div className="font-mono" style={{ fontSize: '0.71rem', color: 'var(--rc-text-muted)' }}>
                    nDCG@5: {hybridSummary.ndcgAt5.toFixed(3)}
                  </div>
                </div>
              </Col>

              <Col xs={6} md={4} lg={2}>
                <div className="copilot-stat-card">
                  <div className="mb-1" style={{ fontSize: '0.74rem', color: 'var(--rc-text-muted)' }}>
                    <MetricTooltip
                      label="Latency"
                      definition="Average retrieval + reranking execution time per question."
                    />
                  </div>
                  <div className="fs-4 fw-bold tabular-nums">
                    {(hybridSummary.avgRetrievalLatencyMs + hybridSummary.avgRerankingLatencyMs).toFixed(1)} ms
                  </div>
                  <div className="font-mono" style={{ fontSize: '0.71rem', color: 'var(--rc-text-muted)' }}>
                    Rerank: {hybridSummary.avgRerankingLatencyMs.toFixed(1)} ms
                  </div>
                </div>
              </Col>

              <Col xs={6} md={4} lg={2}>
                <div className="copilot-stat-card">
                  <div className="mb-1" style={{ fontSize: '0.74rem', color: 'var(--rc-text-muted)' }}>
                    <MetricTooltip
                      label="Faithfulness"
                      definition="LLM claim-decomposition judge estimate (explicitly Unavailable when run in IR-only mode)."
                    />
                  </div>
                  <div className="fs-4 fw-bold tabular-nums">
                    {hybridSummary.faithfulnessEstimate !== null
                      ? hybridSummary.faithfulnessEstimate.toFixed(3)
                      : 'N/A'}
                  </div>
                  <div className="font-mono" style={{ fontSize: '0.71rem', color: 'var(--rc-text-muted)' }}>
                    {hybridSummary.citationValidityRate !== null
                      ? `Cite Valid: ${Math.round(hybridSummary.citationValidityRate * 100)}%`
                      : 'Unavailable (IR-only)'}
                  </div>
                </div>
              </Col>
            </Row>
          )}

          {/* Side-by-Side Comparison Table */}
          <div className="copilot-card overflow-hidden">
            <div className="p-3 p-md-4 border-bottom" style={{ borderColor: 'var(--rc-border)' }}>
              <h3 className="fs-6 fw-semibold mb-0">4-Configuration Comparative Metrics</h3>
            </div>
            <div className="table-responsive">
              <Table hover className="copilot-table align-middle">
                <thead>
                  <tr>
                    <th>Configuration</th>
                    <th className="text-end">Recall@3</th>
                    <th className="text-end">Recall@5</th>
                    <th className="text-end">Recall@10</th>
                    <th className="text-end">Hit@5</th>
                    <th className="text-end">MRR</th>
                    <th className="text-end">nDCG@10</th>
                    <th className="text-end">Latency</th>
                    <th className="text-end">Cite Valid</th>
                    <th className="text-end">Abstain Acc</th>
                    <th className="text-end">Faithfulness</th>
                  </tr>
                </thead>
                <tbody>
                  {displayedReport.summaries.map((s) => (
                    <tr key={s.configId}>
                      <td>
                        <div className="fw-semibold" style={{ fontSize: '0.84rem' }}>{s.label}</div>
                        <div style={{ fontSize: '0.73rem', color: 'var(--rc-text-muted)' }}>
                          {s.retrievalMethod} · Rerank: {s.rerankingMethod}
                        </div>
                      </td>
                      <td className="text-end font-mono tabular-nums text-nowrap">{s.recallAt3.toFixed(3)}</td>
                      <td className="text-end font-mono tabular-nums text-nowrap">{s.recallAt5.toFixed(3)}</td>
                      <td className="text-end font-mono tabular-nums fw-semibold text-nowrap">{s.recallAt10.toFixed(3)}</td>
                      <td className="text-end font-mono tabular-nums text-nowrap">{s.hitRateAt5.toFixed(3)}</td>
                      <td className="text-end font-mono tabular-nums fw-semibold text-nowrap" style={{ color: 'var(--rc-accent)' }}>
                        {s.mrr.toFixed(3)}
                      </td>
                      <td className="text-end font-mono tabular-nums text-nowrap">{s.ndcgAt10.toFixed(3)}</td>
                      <td className="text-end font-mono tabular-nums text-nowrap">
                        {(s.avgRetrievalLatencyMs + s.avgRerankingLatencyMs).toFixed(1)} ms
                      </td>
                      <td className="text-end font-mono tabular-nums text-nowrap">
                        {s.citationValidityRate !== null
                          ? `${Math.round(s.citationValidityRate * 100)}%`
                          : 'Unavailable'}
                      </td>
                      <td className="text-end font-mono tabular-nums text-nowrap">
                        {s.abstentionAccuracy !== null
                          ? `${Math.round(s.abstentionAccuracy * 100)}%`
                          : 'Unavailable'}
                      </td>
                      <td className="text-end font-mono tabular-nums text-nowrap">
                        {s.faithfulnessEstimate !== null
                          ? s.faithfulnessEstimate.toFixed(3)
                          : 'Unavailable'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            </div>
          </div>

          {/* Grouped Charts */}
          <Row className="g-4">
            <Col lg={6}>
              <GroupedMetricChart
                title="Recall@K by Retrieval Strategy"
                summaries={displayedReport.summaries}
                series={[
                  { key: 'recallAt3', label: 'Recall@3', color: '#94A3B8' },
                  { key: 'recallAt5', label: 'Recall@5', color: '#5B5CE2' },
                  { key: 'recallAt10', label: 'Recall@10', color: '#12A594' },
                ]}
              />
            </Col>
            <Col lg={6}>
              <GroupedMetricChart
                title="Ranking Quality (MRR & nDCG) by Strategy"
                summaries={displayedReport.summaries}
                series={[
                  { key: 'mrr', label: 'MRR', color: '#5B5CE2' },
                  { key: 'ndcgAt5', label: 'nDCG@5', color: '#6366F1' },
                  { key: 'ndcgAt10', label: 'nDCG@10', color: '#12A594' },
                ]}
              />
            </Col>
          </Row>

          {/* Methodology & Limitations Disclosure */}
          <div className="copilot-card-subtle p-3 p-md-4 d-flex align-items-start gap-2.5" style={{ fontSize: '0.8rem' }}>
            <Info size={16} className="mt-0.5 flex-shrink-0" style={{ color: 'var(--rc-accent)' }} />
            <div>
              <strong>Evaluation Methodology & Limitations:</strong> Retrieval metrics (Recall@K, HitRate@K, MRR, nDCG@K) are deterministic IR measurements against dynamically anchored workspace chunks across {displayedReport.summaries[0]?.answerableQuestionCount ?? 39} answerable and {displayedReport.summaries[0] ? displayedReport.summaries[0].questionCount - displayedReport.summaries[0].answerableQuestionCount : 3} abstention queries.{' '}
              {displayedReport.faithfulnessEvaluated
                ? `Faithfulness scores reflect LLM-based claim decomposition (${displayedReport.judgeModel}) and are estimates rather than formal proof.`
                : 'Answer-level metrics (Citation Validity, Abstention Accuracy, Faithfulness) remain marked Unavailable unless executed with the LLM Judge option enabled.'}{' '}
              Reranker mode for Config D: <span className="font-mono">{displayedReport.rerankerInfo?.disclosure}</span>
            </div>
          </div>

          {/* Per-Question Breakdown */}
          <div className="copilot-card overflow-hidden">
            <div className="p-3 p-md-4 border-bottom d-flex flex-column flex-lg-row gap-3 justify-content-between align-items-lg-center" style={{ borderColor: 'var(--rc-border)' }}>
              <h3 className="fs-6 fw-semibold mb-0">
                Per-Question Diagnostics ({activeQuestions.length})
              </h3>
              <div className="d-flex flex-wrap gap-2 align-items-center">
                <Form.Select
                  size="sm"
                  aria-label="Filter benchmark question category"
                  value={categoryFilter}
                  onChange={(e) => setCategoryFilter(e.target.value)}
                  style={{ width: '175px' }}
                >
                  <option value="all">All Categories</option>
                  <option value="technical_identifier">Technical IDs</option>
                  <option value="numerical_table">Numerical Tables</option>
                  <option value="direct">Direct Facts</option>
                  <option value="semantic">Semantic</option>
                  <option value="multi_section">Multi-Section</option>
                  <option value="conflicting_passages">Conflicting Passages</option>
                  <option value="insufficient_evidence">Abstention</option>
                </Form.Select>

                <div className="copilot-segment">
                  {displayedReport.summaries.map((s) => (
                    <button
                      key={s.configId}
                      type="button"
                      onClick={() => setSelectedConfig(s.configId)}
                      className={`copilot-segment-btn ${selectedConfig === s.configId ? 'is-active' : ''}`}
                    >
                      {s.configId.replace('_', ' ')}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="table-responsive">
              <Table hover className="copilot-table align-middle">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Question</th>
                    <th>Category</th>
                    <th className="text-end">Recall@5</th>
                    <th className="text-end">MRR</th>
                    <th className="text-end">nDCG@10</th>
                  </tr>
                </thead>
                <tbody>
                  {activeQuestions.map((qr) => (
                    <tr key={qr.questionId}>
                      <td className="font-mono" style={{ color: 'var(--rc-text-muted)' }}>
                        {qr.questionId}
                      </td>
                      <td style={{ maxWidth: '34rem' }}>{qr.question}</td>
                      <td className="font-mono" style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
                        {qr.category}
                      </td>
                      <td className="text-end font-mono tabular-nums">
                        {qr.expectedAbstention ? 'Abstain' : qr.recallAt5.toFixed(2)}
                      </td>
                      <td className="text-end font-mono tabular-nums">
                        {qr.expectedAbstention ? '—' : qr.mrr.toFixed(3)}
                      </td>
                      <td className="text-end font-mono tabular-nums">
                        {qr.expectedAbstention ? '—' : qr.ndcgAt10.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
