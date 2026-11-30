import { BookOpenCheck, Compass, Keyboard, ShieldCheck } from 'lucide-react';
import React from 'react';
import { Button, Col, Modal, Row } from 'react-bootstrap';

interface HelpModalProps {
  show: boolean;
  onHide: () => void;
  onStartTour: () => void;
}

export function HelpModal({ show, onHide, onStartTour }: HelpModalProps) {
  return (
    <Modal show={show} onHide={onHide} size="lg" centered scrollable>
      <Modal.Header closeButton>
        <Modal.Title className="fs-6 fw-semibold d-flex align-items-center gap-2">
          <BookOpenCheck size={18} style={{ color: 'var(--rc-accent)' }} />
          <span>Help &amp; Architecture Documentation</span>
        </Modal.Title>
      </Modal.Header>
      <Modal.Body className="d-flex flex-column gap-3" style={{ fontSize: '0.85rem' }}>
        <div className="copilot-card-subtle p-3">
          <h4 className="fs-6 fw-semibold mb-1.5">How Hybrid RAG Copilot Works</h4>
          <p className="mb-2" style={{ color: 'var(--rc-text-secondary)' }}>
            Every query runs through a 4-stage evidence pipeline designed to minimize hallucinations on technical manuals and policy documents:
          </p>
          <ol className="mb-0 ps-3 d-flex flex-column gap-1" style={{ color: 'var(--rc-text-secondary)' }}>
            <li>
              <strong>Dense Semantic Retrieval:</strong> L2-normalized embeddings (Gemini Embedding 2 or local 384-d projection, stored in model-isolated vector indexes).
            </li>
            <li>
              <strong>Sparse Okapi BM25:</strong> Exact lexical scoring preserving identifiers like <span className="font-mono">C++</span>, <span className="font-mono">802.11ax</span>, <span className="font-mono">HTTP/2</span>, and <span className="font-mono">E-4021</span>.
            </li>
            <li>
              <strong>Reciprocal Rank Fusion (k=60):</strong> Fuses dense and sparse candidate pools deterministically without score-scale distortion.
            </li>
            <li>
              <strong>Reranking &amp; Citation Validation:</strong> Re-orders top passages, enforces strict inline <span className="font-mono">[S1]</span> citations, checks numeric claims against retrieved text, and triggers abstention when evidence is missing.
            </li>
          </ol>
        </div>

        <Row className="g-3">
          <Col md={6}>
            <div className="copilot-card p-3 h-100">
              <div className="fw-semibold mb-2 d-flex align-items-center gap-1.5">
                <Keyboard size={15} style={{ color: 'var(--rc-accent)' }} />
                <span>Keyboard Shortcuts</span>
              </div>
              <dl className="mb-0 d-flex flex-column gap-1.5" style={{ fontSize: '0.8rem' }}>
                <div className="d-flex justify-content-between">
                  <dt className="fw-normal" style={{ color: 'var(--rc-text-muted)' }}>Command Palette</dt>
                  <dd className="mb-0"><span className="copilot-kbd">Ctrl/⌘ + K</span></dd>
                </div>
                <div className="d-flex justify-content-between">
                  <dt className="fw-normal" style={{ color: 'var(--rc-text-muted)' }}>Submit Question</dt>
                  <dd className="mb-0"><span className="copilot-kbd">Ctrl/⌘ + Enter</span></dd>
                </div>
                <div className="d-flex justify-content-between">
                  <dt className="fw-normal" style={{ color: 'var(--rc-text-muted)' }}>New Line in Composer</dt>
                  <dd className="mb-0"><span className="copilot-kbd">Shift + Enter</span></dd>
                </div>
              </dl>
            </div>
          </Col>

          <Col md={6}>
            <div className="copilot-card p-3 h-100">
              <div className="fw-semibold mb-2 d-flex align-items-center gap-1.5">
                <ShieldCheck size={15} style={{ color: 'var(--rc-teal)' }} />
                <span>Honesty &amp; Grounding Policy</span>
              </div>
              <p className="mb-0" style={{ fontSize: '0.8rem', color: 'var(--rc-text-secondary)' }}>
                Retrieved passages are wrapped in untrusted <span className="font-mono">&lt;evidence&gt;</span> boundaries. Metrics unavailable without an LLM judge (like semantic faithfulness in IR-only runs) are never fabricated and are marked <span className="font-mono">Unavailable</span>.
              </p>
            </div>
          </Col>
        </Row>
      </Modal.Body>
      <Modal.Footer className="justify-content-between">
        <Button
          className="btn-copilot-primary d-inline-flex align-items-center gap-1.5"
          size="sm"
          onClick={() => {
            onHide();
            onStartTour();
          }}
        >
          <Compass size={14} />
          <span>Start Interactive Tour</span>
        </Button>
        <Button className="btn-copilot-ghost" size="sm" onClick={onHide}>
          Close
        </Button>
      </Modal.Footer>
    </Modal>
  );
}
