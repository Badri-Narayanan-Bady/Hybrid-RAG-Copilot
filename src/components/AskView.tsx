import {
  AlertTriangle,
  ArrowUp,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Database,
  FileText,
  PanelRightClose,
  PanelRightOpen,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Square,
} from 'lucide-react';
import React, { useMemo, useState } from 'react';
import { Alert, Button, Col, Form, Row, Spinner, Tab, Tabs } from 'react-bootstrap';
import {
  ConversationTurn,
  DocumentRecord,
  EvidenceSource,
  ProviderStatus,
  RerankerDescriptor,
  RetrievalMode,
  SemanticFaithfulnessResult,
} from '../rag/types';

export interface ActiveStreamState {
  question: string;
  stage: 'searching' | 'fusing' | 'reranking' | 'generating' | 'validating';
  stageDetail: string;
  partialAnswer: string;
  sources: EvidenceSource[];
  retrievalMode: RetrievalMode;
  embeddingEngine?: string;
  rerankerInfo?: RerankerDescriptor;
  retrievalMs?: number;
  rerankingMs?: number;
}

interface AskViewProps {
  documents: DocumentRecord[];
  status: ProviderStatus;
  samplePrompts: string[];
  turns: ConversationTurn[];
  retrievalMode: RetrievalMode;
  onRetrievalModeChange: (mode: RetrievalMode) => void;
  onAsk: (question: string, selectedDocIds: string[]) => Promise<void>;
  onStopAsk: () => void;
  onClearConversation: () => void;
  onLoadSampleDocs: () => Promise<void>;
  onNavigateToKnowledgeBase: () => void;
  onCitationInspected: () => void;
  onEvaluateFaithfulness?: (turnId: string) => Promise<SemanticFaithfulnessResult>;
  isAsking: boolean;
  streamState: ActiveStreamState | null;
  isLoadingSamples: boolean;
  errorMessage: string | null;
}

const MODE_OPTIONS: Array<{ id: RetrievalMode; label: string }> = [
  { id: 'hybrid_reranked', label: 'Hybrid + Rerank' },
  { id: 'hybrid', label: 'Hybrid RRF' },
  { id: 'dense', label: 'Dense Vector' },
  { id: 'bm25', label: 'Sparse BM25' },
];

function formatPageLabel(source: EvidenceSource): string {
  if (source.pageStart === null) return 'Markdown';
  if (source.pageEnd !== null && source.pageEnd !== source.pageStart) {
    return `Pages ${source.pageStart}–${source.pageEnd}`;
  }
  return `Page ${source.pageStart}`;
}

function renderInlineFormatting(text: string): React.ReactNode[] {
  const segments = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return segments.map((seg, idx) => {
    if (seg.startsWith('**') && seg.endsWith('**') && seg.length > 4) {
      return <strong key={idx}>{seg.slice(2, -2)}</strong>;
    }
    if (seg.startsWith('`') && seg.endsWith('`') && seg.length > 2) {
      return (
        <code
          key={idx}
          className="px-1 py-0.5 rounded"
          style={{
            fontSize: '0.82rem',
            background: 'var(--rc-surface-subtle)',
            color: 'var(--rc-text-primary)',
          }}
        >
          {seg.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={idx}>{seg}</React.Fragment>;
  });
}

function renderAnswerWithClickableCitations(
  text: string,
  validIds: Set<string>,
  onSelectCitation: (id: string) => void
) {
  const parts = text.split(/(\[[S]\d+(?:\s*,\s*S\d+)*\])/gi);
  return parts.map((part, idx) => {
    const match = part.match(/^\[(S\d+(?:\s*,\s*S\d+)*)\]$/i);
    if (!match) {
      return <React.Fragment key={idx}>{renderInlineFormatting(part)}</React.Fragment>;
    }
    const ids = match[1].split(/\s*,\s*/).map((s) => s.trim().toUpperCase());
    return (
      <span key={idx} className="d-inline-flex align-items-center gap-1 mx-0.5">
        {ids.map((id) => {
          const isKnown = validIds.has(id);
          return (
            <button
              key={id}
              type="button"
              onClick={() => isKnown && onSelectCitation(id)}
              title={isKnown ? `Inspect evidence passage ${id}` : `Unverified citation ${id}`}
              className={`citation-chip ${isKnown ? '' : 'is-invalid'}`}
            >
              [{id}]
            </button>
          );
        })}
      </span>
    );
  });
}

export function AskView({
  documents,
  status,
  samplePrompts,
  turns,
  retrievalMode,
  onRetrievalModeChange,
  onAsk,
  onStopAsk,
  onClearConversation,
  onLoadSampleDocs,
  onNavigateToKnowledgeBase,
  onCitationInspected,
  onEvaluateFaithfulness,
  isAsking,
  streamState,
  isLoadingSamples,
  errorMessage,
}: AskViewProps) {
  const [questionInput, setQuestionInput] = useState('');
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [selectedTurnId, setSelectedTurnId] = useState<string | null>(null);
  const [highlightedCitationId, setHighlightedCitationId] = useState<string | null>(null);
  const [expandedPassages, setExpandedPassages] = useState<Record<string, boolean>>({});
  const [evidenceOpen, setEvidenceOpen] = useState(true);
  const [mobileTab, setMobileTab] = useState<'answer' | 'evidence'>('answer');
  const [copiedTurnId, setCopiedTurnId] = useState<string | null>(null);
  const [evaluatingTurnId, setEvaluatingTurnId] = useState<string | null>(null);
  const [faithfulnessError, setFaithfulnessError] = useState<string | null>(null);

  const activeTurn = useMemo(() => {
    if (turns.length === 0) return null;
    if (selectedTurnId) {
      const found = turns.find((t) => t.id === selectedTurnId);
      if (found) return found;
    }
    return turns[turns.length - 1];
  }, [turns, selectedTurnId]);

  const activeSources = streamState ? streamState.sources : activeTurn?.response.sources ?? [];
  const citedIdSet = useMemo(() => {
    if (streamState) return new Set<string>();
    return new Set(activeTurn?.response.validation.validCitedIds ?? []);
  }, [streamState, activeTurn]);

  const submitQuestion = async (rawText: string) => {
    const trimmed = rawText.trim();
    if (!trimmed || isAsking) return;
    setQuestionInput('');
    setHighlightedCitationId(null);
    setMobileTab('answer');
    await onAsk(trimmed, selectedDocIds);
    setSelectedTurnId(null);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await submitQuestion(questionInput);
  };

  const handleSelectCitation = (citationId: string) => {
    setHighlightedCitationId(citationId);
    setExpandedPassages((prev) => ({ ...prev, [citationId]: true }));
    setEvidenceOpen(true);
    setMobileTab('evidence');
    onCitationInspected();
    setTimeout(() => {
      const el = document.getElementById(`evidence-card-${citationId}`);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }, 60);
  };

  const handleCopyAnswer = async (turn: ConversationTurn) => {
    try {
      await navigator.clipboard.writeText(turn.response.answer);
      setCopiedTurnId(turn.id);
      setTimeout(() => setCopiedTurnId(null), 1800);
    } catch {
      // ignore clipboard restrictions
    }
  };

  const toggleDocFilter = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const renderEvidenceList = () => {
    if (activeSources.length === 0) {
      return (
        <div className="copilot-card p-4 text-center" style={{ fontSize: '0.84rem', color: 'var(--rc-text-muted)' }}>
          {streamState
            ? 'Retrieving ranked source passages...'
            : 'No matching passages were retrieved for the active document scope.'}
        </div>
      );
    }

    const sortedSources = [...activeSources].sort((a, b) => {
      const aCited = citedIdSet.has(a.citationId) ? 0 : 1;
      const bCited = citedIdSet.has(b.citationId) ? 0 : 1;
      return aCited - bCited;
    });

    return (
      <div className="d-flex flex-column gap-2.5">
        {sortedSources.map((src) => {
          const isHighlighted = highlightedCitationId === src.citationId;
          const isPrimaryCited = citedIdSet.has(src.citationId);
          const isExpanded = Boolean(expandedPassages[src.citationId]) || isHighlighted;
          const isLong = src.content.length > 320;
          const displayedText =
            isExpanded || !isLong ? src.content : `${src.content.slice(0, 320)}...`;

          return (
            <div
              key={src.chunkId}
              id={`evidence-card-${src.citationId}`}
              className={`copilot-evidence-card ${isHighlighted ? 'is-highlighted' : ''} ${
                isPrimaryCited ? 'is-primary' : ''
              }`}
            >
              <div className="d-flex justify-content-between align-items-start gap-2 mb-2">
                <div className="min-w-0">
                  <div className="d-flex align-items-center gap-2 mb-0.5">
                    <span className="font-mono fw-bold" style={{ fontSize: '0.8rem', color: 'var(--rc-accent)' }}>
                      [{src.citationId}]
                    </span>
                    <span className="fw-semibold text-truncate d-inline-flex align-items-center gap-1" style={{ fontSize: '0.82rem' }}>
                      <FileText size={13} style={{ color: 'var(--rc-text-muted)' }} className="flex-shrink-0" />
                      <span className="text-truncate">{src.documentName}</span>
                    </span>
                  </div>
                  <div className="text-truncate" style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
                    {src.section} · <span className="font-mono">{formatPageLabel(src)}</span>
                  </div>
                </div>
                {isPrimaryCited && (
                  <span
                    className="font-mono px-1.5 py-0.5 rounded flex-shrink-0"
                    style={{
                      fontSize: '0.68rem',
                      background: 'var(--rc-teal-soft)',
                      color: 'var(--rc-teal)',
                      fontWeight: 600,
                    }}
                  >
                    Cited
                  </span>
                )}
              </div>

              <div className="copilot-passage-box mb-2">{displayedText}</div>

              {src.matchedTerms && src.matchedTerms.length > 0 && (
                <div className="mb-2 font-mono" style={{ fontSize: '0.71rem', color: 'var(--rc-text-muted)' }}>
                  BM25 terms: {src.matchedTerms.slice(0, 6).join(', ')}
                </div>
              )}

              <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 font-mono tabular-nums" style={{ fontSize: '0.71rem', color: 'var(--rc-text-muted)' }}>
                <div>
                  {src.rerankerScore !== null && (
                    <span>Rerank {src.rerankerScore.toFixed(3)} · </span>
                  )}
                  <span>RRF {src.rrfScore.toFixed(4)}</span>
                  {src.denseRank !== null && (
                    <span> · Dense #{src.denseRank} ({src.denseScore?.toFixed(3)})</span>
                  )}
                  {src.bm25Rank !== null && (
                    <span> · BM25 #{src.bm25Rank} ({src.bm25Score?.toFixed(2)})</span>
                  )}
                </div>

                {isLong && (
                  <button
                    type="button"
                    className="btn btn-link p-0 text-decoration-none d-inline-flex align-items-center gap-1"
                    style={{ fontSize: '0.75rem', fontFamily: 'var(--font-sans)' }}
                    onClick={() =>
                      setExpandedPassages((prev) => ({
                        ...prev,
                        [src.citationId]: !isExpanded,
                      }))
                    }
                  >
                    {isExpanded ? (
                      <>
                        Collapse <ChevronUp size={13} />
                      </>
                    ) : (
                      <>
                        Expand <ChevronDown size={13} />
                      </>
                    )}
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    );
  };

  const renderAnswerPane = () => {
    if (streamState) {
      return (
        <div className="copilot-card p-4" data-tour="answer-citations">
          <div className="d-flex justify-content-between align-items-start gap-3 pb-3 mb-3 border-bottom" style={{ borderColor: 'var(--rc-border)' }}>
            <div>
              <div className="fw-medium mb-1" style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
                Streaming Question
              </div>
              <h3 className="fs-6 fw-semibold mb-1">{streamState.question}</h3>
              <div className="d-flex align-items-center gap-2 font-mono" style={{ fontSize: '0.75rem', color: 'var(--rc-accent)' }}>
                <Spinner animation="border" size="sm" />
                <span>{streamState.stageDetail}</span>
              </div>
            </div>
            <Button size="sm" variant="outline-danger" className="d-inline-flex align-items-center gap-1.5 flex-shrink-0" onClick={onStopAsk}>
              <Square size={12} />
              <span>Stop</span>
            </Button>
          </div>

          <div style={{ fontSize: '0.92rem', lineHeight: 1.7, whiteSpace: 'pre-wrap' }}>
            {streamState.partialAnswer
              ? renderAnswerWithClickableCitations(
                  streamState.partialAnswer,
                  new Set(streamState.sources.map((s) => s.citationId)),
                  handleSelectCitation
                )
              : 'Waiting for evidence-grounded generation...'}
          </div>
        </div>
      );
    }

    if (!activeTurn) return null;

    return (
      <div className="d-flex flex-column gap-3" data-tour="answer-citations">
        {turns.length > 1 && (
          <div className="copilot-card p-3">
            <div className="fw-medium mb-2" style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
              Conversation History ({turns.length} turns)
            </div>
            <div className="d-flex flex-column gap-1 overflow-auto" style={{ maxHeight: '150px' }}>
              {turns.map((turn, idx) => {
                const isSelected = turn.id === activeTurn.id;
                return (
                  <button
                    key={turn.id}
                    type="button"
                    onClick={() => {
                      setSelectedTurnId(turn.id);
                      setHighlightedCitationId(null);
                    }}
                    className="btn text-start px-2.5 py-1.5 rounded-2 d-flex justify-content-between align-items-center gap-2"
                    style={{
                      fontSize: '0.8rem',
                      background: isSelected ? 'var(--rc-accent-soft)' : 'transparent',
                      color: isSelected ? 'var(--rc-accent)' : 'var(--rc-text-secondary)',
                      fontWeight: isSelected ? 600 : 400,
                      border: 'none',
                    }}
                  >
                    <span className="text-truncate">
                      <span className="font-mono me-2" style={{ color: 'var(--rc-text-muted)' }}>
                        #{idx + 1}
                      </span>
                      {turn.question}
                    </span>
                    <span className="font-mono flex-shrink-0" style={{ fontSize: '0.72rem', color: 'var(--rc-text-muted)' }}>
                      {turn.response.sources.length} src
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        <div className="copilot-card p-4">
          <div className="pb-3 mb-3 border-bottom d-flex flex-column flex-sm-row justify-content-between gap-2" style={{ borderColor: 'var(--rc-border)' }}>
            <div>
              <div className="fw-medium mb-1" style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
                Question
              </div>
              <h3 className="fs-6 fw-semibold mb-2">{activeTurn.question}</h3>
              <div className="d-flex flex-wrap gap-2 font-mono tabular-nums" style={{ fontSize: '0.74rem', color: 'var(--rc-text-muted)' }}>
                <span>Mode: {activeTurn.response.retrievalMode}</span>
                <span>· Retrieval: {activeTurn.response.timings.retrievalMs} ms</span>
                <span>· Rerank: {activeTurn.response.timings.rerankingMs} ms</span>
                {activeTurn.response.generationAvailable && (
                  <span>· Gen: {activeTurn.response.timings.generationMs} ms</span>
                )}
              </div>
            </div>

            {activeTurn.response.generationAvailable && (
              <div className="d-flex align-items-start gap-1.5 flex-shrink-0">
                <Button
                  size="sm"
                  className="btn-copilot-ghost d-inline-flex align-items-center gap-1"
                  onClick={() => handleCopyAnswer(activeTurn)}
                >
                  {copiedTurnId === activeTurn.id ? <Check size={13} /> : <Copy size={13} />}
                  <span>{copiedTurnId === activeTurn.id ? 'Copied' : 'Copy'}</span>
                </Button>
                <Button
                  size="sm"
                  className="btn-copilot-ghost d-inline-flex align-items-center gap-1"
                  disabled={isAsking}
                  onClick={() => submitQuestion(activeTurn.question)}
                >
                  <RefreshCw size={13} />
                  <span>Regenerate</span>
                </Button>
              </div>
            )}
          </div>

          {!activeTurn.response.generationAvailable ? (
            <Alert variant="warning" className="mb-0 rounded-3">
              <div className="fw-semibold mb-1" style={{ fontSize: '0.86rem' }}>
                {activeTurn.response.preservedEvidenceMessage ||
                  'Answer generation is currently unavailable. Your retrieved evidence is preserved and can still be inspected.'}
              </div>
              <p className="mb-1" style={{ fontSize: '0.82rem' }}>
                {activeTurn.response.generationError || 'No LLM generation provider is active on the server.'}
              </p>
              <p className="mb-0" style={{ fontSize: '0.78rem' }}>
                {activeTurn.response.sources.length} ranked evidence passage(s) were retrieved and remain inspectable in the Evidence panel.
              </p>
            </Alert>
          ) : (
            <div className="d-flex flex-column gap-3">
              {activeTurn.response.abstained && (
                <Alert variant="warning" className="mb-0 rounded-3 d-flex align-items-start gap-2">
                  <ShieldAlert size={18} className="mt-0.5 flex-shrink-0" />
                  <div style={{ fontSize: '0.82rem' }}>
                    <div className="fw-semibold">
                      Abstention Triggered — Insufficient Supporting Evidence
                    </div>
                    {activeTurn.response.suggestedFollowUpTerms &&
                      activeTurn.response.suggestedFollowUpTerms.length > 0 && (
                        <div className="mt-1">
                          Try querying specific terms:{' '}
                          <span className="font-mono">
                            {activeTurn.response.suggestedFollowUpTerms.join(', ')}
                          </span>
                        </div>
                      )}
                  </div>
                </Alert>
              )}

              <div style={{ fontSize: '0.92rem', lineHeight: 1.75, whiteSpace: 'pre-wrap' }}>
                {renderAnswerWithClickableCitations(
                  activeTurn.response.answer,
                  new Set(activeTurn.response.sources.map((s) => s.citationId)),
                  handleSelectCitation
                )}
              </div>

              {/* Section 1: Deterministic Citation Validation */}
              <div className="pt-3 border-top" style={{ borderColor: 'var(--rc-border)' }}>
                <div className="d-flex flex-wrap justify-content-between align-items-center gap-2" style={{ fontSize: '0.8rem' }}>
                  <div className="d-inline-flex align-items-center gap-1.5 fw-semibold">
                    {activeTurn.response.validation.isValid ? (
                      <>
                        <CheckCircle2 size={16} style={{ color: 'var(--rc-teal)' }} />
                        <span style={{ color: 'var(--rc-teal)' }}>
                          Deterministic Citation Validation: Passed
                        </span>
                      </>
                    ) : (
                      <>
                        <AlertTriangle size={16} style={{ color: 'var(--rc-amber)' }} />
                        <span style={{ color: 'var(--rc-amber)' }}>
                          Deterministic Citation Validation: Warning
                        </span>
                      </>
                    )}
                  </div>

                  <div className="font-mono tabular-nums" style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
                    Cited: {activeTurn.response.validation.validCitedIds.length} · Coverage:{' '}
                    {Math.round(activeTurn.response.validation.citationCoverage * 100)}%
                  </div>
                </div>

                {activeTurn.response.validation.warnings.length > 0 && (
                  <Alert variant="warning" className="mt-2 mb-0 py-2 px-3 rounded-3">
                    <ul className="mb-0 ps-3" style={{ fontSize: '0.78rem' }}>
                      {activeTurn.response.validation.warnings.map((w, i) => (
                        <li key={i}>{w}</li>
                      ))}
                    </ul>
                  </Alert>
                )}
              </div>

              {/* Section 2: Semantic Faithfulness Evaluation (LLM Judge, visually separate) */}
              <div className="pt-3 border-top" style={{ borderColor: 'var(--rc-border)' }}>
                <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-2">
                  <div className="fw-semibold" style={{ fontSize: '0.8rem', color: 'var(--rc-text-secondary)' }}>
                    Semantic Faithfulness Evaluation (Atomic Claim Judge)
                  </div>
                  {onEvaluateFaithfulness && !activeTurn.response.faithfulness && (
                    <Button
                      size="sm"
                      className="btn-copilot-ghost"
                      disabled={evaluatingTurnId === activeTurn.id}
                      onClick={async () => {
                        setFaithfulnessError(null);
                        setEvaluatingTurnId(activeTurn.id);
                        try {
                          await onEvaluateFaithfulness(activeTurn.id);
                        } catch (err) {
                          setFaithfulnessError(
                            err instanceof Error ? err.message : 'Faithfulness audit failed.'
                          );
                        } finally {
                          setEvaluatingTurnId(null);
                        }
                      }}
                    >
                      {evaluatingTurnId === activeTurn.id
                        ? 'Evaluating Claims...'
                        : 'Run Semantic Faithfulness Audit'}
                    </Button>
                  )}
                </div>

                {faithfulnessError && (
                  <Alert variant="danger" className="py-2 px-3 mb-2 rounded-3" style={{ fontSize: '0.78rem' }}>
                    {faithfulnessError}
                  </Alert>
                )}

                {activeTurn.response.faithfulness && !activeTurn.response.faithfulness.available && (
                  <div className="copilot-card-subtle p-2.5" style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)' }}>
                    <strong>Semantic faithfulness evaluation unavailable.</strong>{' '}
                    {activeTurn.response.faithfulness.unavailableReason}
                  </div>
                )}

                {activeTurn.response.faithfulness && activeTurn.response.faithfulness.available && (
                  <div className="copilot-card-subtle p-3 d-flex flex-column gap-2" style={{ fontSize: '0.78rem' }}>
                    <div className="d-flex flex-wrap gap-3 font-mono tabular-nums">
                      <span>
                        Support Precision:{' '}
                        <strong>
                          {activeTurn.response.faithfulness.claimSupportPrecision !== null
                            ? `${Math.round(activeTurn.response.faithfulness.claimSupportPrecision * 100)}%`
                            : 'N/A'}
                        </strong>
                      </span>
                      <span>
                        Unsupported Rate:{' '}
                        <strong>
                          {activeTurn.response.faithfulness.unsupportedClaimRate !== null
                            ? `${Math.round(activeTurn.response.faithfulness.unsupportedClaimRate * 100)}%`
                            : 'N/A'}
                        </strong>
                      </span>
                      <span>
                        Citation Precision:{' '}
                        <strong>
                          {activeTurn.response.faithfulness.citationPrecision !== null
                            ? `${Math.round(activeTurn.response.faithfulness.citationPrecision * 100)}%`
                            : 'N/A'}
                        </strong>
                      </span>
                      <span>
                        Completeness:{' '}
                        <strong>
                          {activeTurn.response.faithfulness.answerCompleteness !== null
                            ? `${Math.round(activeTurn.response.faithfulness.answerCompleteness * 100)}%`
                            : 'N/A'}
                        </strong>
                      </span>
                    </div>

                    {activeTurn.response.faithfulness.sameFamilyBiasWarning && (
                      <div style={{ color: 'var(--rc-amber)', fontSize: '0.74rem' }}>
                        {activeTurn.response.faithfulness.sameFamilyBiasWarning}
                      </div>
                    )}

                    {activeTurn.response.faithfulness.claims.length > 0 && (
                      <div className="d-flex flex-column gap-1.5 mt-1">
                        {activeTurn.response.faithfulness.claims.map((claim) => (
                          <div
                            key={claim.claimId}
                            className="p-2 rounded-2 border"
                            style={{ borderColor: 'var(--rc-border)', background: 'var(--rc-surface)' }}
                          >
                            <div className="d-flex justify-content-between align-items-start gap-2">
                              <span>
                                <strong className="font-mono me-1.5">{claim.claimId}</strong>
                                {claim.claimText}
                              </span>
                              <span
                                className="font-mono text-uppercase flex-shrink-0"
                                style={{
                                  fontSize: '0.68rem',
                                  color:
                                    claim.verdict === 'supported'
                                      ? 'var(--rc-teal)'
                                      : claim.verdict === 'partially_supported'
                                        ? 'var(--rc-amber)'
                                        : '#dc3545',
                                  fontWeight: 600,
                                }}
                              >
                                {claim.verdict.replace('_', ' ')}
                              </span>
                            </div>
                            <div style={{ fontSize: '0.72rem', color: 'var(--rc-text-muted)' }}>
                              {claim.rationale}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    );
  };

  return (
    <div className="d-flex flex-column gap-3">
      {/* Toolbar */}
      <div className="copilot-card p-3 p-md-4 d-flex flex-column flex-lg-row gap-3 justify-content-between align-items-lg-center">
        <div className="d-flex flex-wrap align-items-center gap-2">
          <span className="fw-medium" style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)' }}>
            Strategy
          </span>
          <div className="copilot-segment" role="group" aria-label="Retrieval Strategy">
            {MODE_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onRetrievalModeChange(opt.id)}
                className={`copilot-segment-btn ${retrievalMode === opt.id ? 'is-active' : ''}`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="d-flex flex-wrap align-items-center gap-2">
          {documents.length > 0 && (
            <span className="font-mono tabular-nums" style={{ fontSize: '0.76rem', color: 'var(--rc-text-muted)' }}>
              {documents.length} docs · {status.indexHealth.chunkCount} chunks
            </span>
          )}

          {(activeTurn || streamState) && (
            <Button
              size="sm"
              className="btn-copilot-ghost d-none d-lg-inline-flex align-items-center gap-1.5"
              onClick={() => setEvidenceOpen((v) => !v)}
            >
              {evidenceOpen ? <PanelRightClose size={14} /> : <PanelRightOpen size={14} />}
              <span>{evidenceOpen ? 'Hide Evidence' : `Show Evidence (${activeSources.length})`}</span>
            </Button>
          )}

          {turns.length > 0 && (
            <Button
              size="sm"
              className="btn-copilot-ghost d-inline-flex align-items-center gap-1.5"
              onClick={() => {
                onClearConversation();
                setSelectedTurnId(null);
                setHighlightedCitationId(null);
              }}
            >
              <RotateCcw size={14} />
              <span>New Thread</span>
            </Button>
          )}
        </div>
      </div>

      {/* Document Scope Pills */}
      {documents.length > 1 && (
        <div className="d-flex flex-wrap align-items-center gap-1.5" style={{ fontSize: '0.78rem' }}>
          <span className="fw-medium me-1" style={{ color: 'var(--rc-text-muted)' }}>
            Scope:
          </span>
          <Button
            size="sm"
            className={selectedDocIds.length === 0 ? 'btn-copilot-primary' : 'btn-copilot-ghost'}
            style={{ fontSize: '0.76rem', padding: '0.2rem 0.65rem' }}
            onClick={() => setSelectedDocIds([])}
          >
            All Documents
          </Button>
          {documents.map((doc) => {
            const active = selectedDocIds.includes(doc.documentId);
            return (
              <Button
                key={doc.documentId}
                size="sm"
                className={active ? 'btn-copilot-primary' : 'btn-copilot-ghost'}
                style={{ fontSize: '0.76rem', padding: '0.2rem 0.65rem', maxWidth: '240px' }}
                onClick={() => toggleDocFilter(doc.documentId)}
              >
                <span className="text-truncate d-inline-block" style={{ maxWidth: '210px' }}>
                  {doc.documentName}
                </span>
              </Button>
            );
          })}
        </div>
      )}

      {!status.generationAvailable && (
        <Alert variant="warning" className="mb-0 rounded-3 d-flex align-items-start gap-2">
          <AlertTriangle size={18} className="mt-0.5 flex-shrink-0" />
          <div style={{ fontSize: '0.82rem' }}>
            <strong>LLM Generation Unavailable:</strong> {status.providerReason} Asking a question still executes hybrid retrieval and surfaces ranked passages.
          </div>
        </Alert>
      )}

      {documents.length === 0 ? (
        <div className="copilot-card p-5 text-center" data-tour="answer-citations">
          <Database size={30} className="mb-2" style={{ color: 'var(--rc-text-muted)' }} />
          <h3 className="fs-6 fw-semibold mb-1">No Documents Indexed Yet</h3>
          <p className="mb-3 mx-auto" style={{ fontSize: '0.84rem', color: 'var(--rc-text-muted)', maxWidth: '32rem' }}>
            Upload your own PDF or Markdown manuals, or load the built-in 3-document engineering and policy corpus to ask grounded questions.
          </p>
          <div className="d-flex flex-wrap justify-content-center gap-2">
            <Button className="btn-copilot-primary" disabled={isLoadingSamples} onClick={onLoadSampleDocs}>
              {isLoadingSamples ? 'Indexing Sample Documents...' : 'Load Sample Knowledge Base'}
            </Button>
            <Button className="btn-copilot-ghost" onClick={onNavigateToKnowledgeBase}>
              Upload Documents
            </Button>
          </div>
        </div>
      ) : (
        <>
          {/* Composer */}
          <Form onSubmit={handleSubmit} className="copilot-card p-3 p-md-4" data-tour={activeTurn || streamState ? undefined : 'answer-citations'}>
            <Form.Label htmlFor="ask-question-input" className="fw-medium mb-2" style={{ fontSize: '0.82rem', color: 'var(--rc-text-secondary)' }}>
              Ask a technical or policy question grounded in your workspace documents
            </Form.Label>
            <div className="d-flex flex-column flex-sm-row gap-2 align-items-stretch">
              <Form.Control
                as="textarea"
                rows={2}
                id="ask-question-input"
                value={questionInput}
                onChange={(e) => setQuestionInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey || !e.shiftKey)) {
                    e.preventDefault();
                    void submitQuestion(questionInput);
                  }
                }}
                placeholder="e.g., Why does C++ SDK error E-4021 occur and how is it resolved? (Enter or Ctrl/Cmd+Enter to send)"
                style={{
                  background: 'var(--rc-surface-subtle)',
                  borderColor: 'var(--rc-border)',
                  resize: 'vertical',
                  fontSize: '0.9rem',
                }}
              />
              <div className="d-flex flex-sm-column gap-2 justify-content-end">
                {isAsking ? (
                  <Button
                    type="button"
                    variant="outline-danger"
                    className="d-inline-flex align-items-center justify-content-center gap-1.5 px-3 py-2"
                    onClick={onStopAsk}
                  >
                    <Square size={14} />
                    <span>Stop</span>
                  </Button>
                ) : (
                  <Button
                    type="submit"
                    className="btn-copilot-primary d-inline-flex align-items-center justify-content-center gap-1.5 px-3 py-2"
                    disabled={!questionInput.trim()}
                  >
                    <ArrowUp size={16} />
                    <span>Ask Copilot</span>
                  </Button>
                )}
              </div>
            </div>

            {turns.length === 0 && !streamState && (
              <div className="mt-3 pt-2 border-top d-flex flex-wrap align-items-center gap-1.5" style={{ borderColor: 'var(--rc-border)' }}>
                <span style={{ fontSize: '0.76rem', color: 'var(--rc-text-muted)' }}>
                  Suggested queries:
                </span>
                {samplePrompts.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => setQuestionInput(prompt)}
                    className="btn btn-sm text-start border"
                    style={{
                      fontSize: '0.75rem',
                      background: 'var(--rc-surface-subtle)',
                      borderColor: 'var(--rc-border)',
                      color: 'var(--rc-text-secondary)',
                      borderRadius: '8px',
                    }}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            )}
          </Form>

          {errorMessage && (
            <Alert variant="danger" className="mb-0 rounded-3" style={{ fontSize: '0.84rem' }}>
              {errorMessage}
            </Alert>
          )}

          {/* Desktop 65/35 Split + Mobile Answer/Evidence Tabs */}
          {(activeTurn || streamState) && (
            <>
              {/* Desktop Layout */}
              <Row className="g-4 d-none d-lg-flex align-items-start">
                <Col lg={evidenceOpen ? 7 : 12}>{renderAnswerPane()}</Col>
                {evidenceOpen && (
                  <Col lg={5}>
                    <div className="d-flex justify-content-between align-items-center mb-2 px-1">
                      <h4 className="fw-semibold mb-0 d-inline-flex align-items-center gap-1.5" style={{ fontSize: '0.82rem' }}>
                        <BookOpen size={15} style={{ color: 'var(--rc-accent)' }} />
                        <span>Retrieved Evidence ({activeSources.length})</span>
                      </h4>
                      <span className="font-mono" style={{ fontSize: '0.72rem', color: 'var(--rc-text-muted)' }}>
                        {streamState?.rerankerInfo?.engine ||
                          activeTurn?.response.rerankerInfo?.engine ||
                          activeTurn?.response.rerankerEngine}
                      </span>
                    </div>
                    {renderEvidenceList()}
                  </Col>
                )}
              </Row>

              {/* Mobile / Tablet Tabs */}
              <div className="d-lg-none">
                <Tabs
                  activeKey={mobileTab}
                  onSelect={(k) => setMobileTab((k as 'answer' | 'evidence') || 'answer')}
                  className="mb-3"
                >
                  <Tab eventKey="answer" title="Answer">
                    {renderAnswerPane()}
                  </Tab>
                  <Tab eventKey="evidence" title={`Evidence (${activeSources.length})`}>
                    {renderEvidenceList()}
                  </Tab>
                </Tabs>
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
}
