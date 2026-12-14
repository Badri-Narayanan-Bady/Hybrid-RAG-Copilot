import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Eye,
  FileText,
  Layers,
  RefreshCw,
  Search,
  Trash2,
  Upload,
} from 'lucide-react';
import React, { useMemo, useRef, useState } from 'react';
import {
  Alert,
  Button,
  Col,
  Form,
  InputGroup,
  Modal,
  Pagination,
  Row,
  Spinner,
  Table,
} from 'react-bootstrap';
import { IngestOutcomeClient, ragApi } from '../api/client';
import { ChunkMetadata, DocumentRecord, ProviderStatus } from '../rag/types';

interface KnowledgeBaseViewProps {
  documents: DocumentRecord[];
  status: ProviderStatus;
  onUploadFiles: (files: File[]) => Promise<IngestOutcomeClient[]>;
  onLoadSampleDocs: () => Promise<IngestOutcomeClient[]>;
  onReindexDocument: (documentId: string) => Promise<void>;
  onDeleteDocument: (documentId: string) => Promise<void>;
  onRebuildIndex: () => Promise<void>;
  isBusy: boolean;
}

const PROCESSING_STAGES = [
  '1. Upload',
  '2. Parse PDF/MD',
  '3. Structure Chunk',
  '4. Dense Vectors',
  '5. Sparse BM25',
  '6. Metadata Store',
  '7. Verify Counts',
  '8. Ready',
];

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function KnowledgeBaseView({
  documents,
  status,
  onUploadFiles,
  onLoadSampleDocs,
  onReindexDocument,
  onDeleteDocument,
  onRebuildIndex,
  isBusy,
}: KnowledgeBaseViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<{
    type: 'success' | 'warning' | 'danger';
    messages: string[];
  } | null>(null);

  const [searchQuery, setSearchQuery] = useState('');
  const [typeFilter, setTypeFilter] = useState<'all' | 'pdf' | 'md' | 'warning'>('all');
  const [sortKey, setSortKey] = useState<'uploadedAt' | 'name' | 'chunks' | 'size'>('uploadedAt');
  const [page, setPage] = useState(1);
  const pageSize = 8;

  const [detailModalDoc, setDetailModalDoc] = useState<DocumentRecord | null>(null);
  const [detailChunks, setDetailChunks] = useState<ChunkMetadata[]>([]);
  const [loadingChunks, setLoadingChunks] = useState(false);
  const [chunkSearch, setChunkSearch] = useState('');

  const [deleteTarget, setDeleteTarget] = useState<DocumentRecord | null>(null);

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    setUploadNotice(null);
    try {
      const outcomes = await onUploadFiles(files);
      const msgs: string[] = [];
      let hasWarning = false;
      let hasError = false;
      for (const o of outcomes) {
        if (o.duplicateOf) {
          msgs.push(`${o.document.documentName}: skipped duplicate (matching SHA-256 hash).`);
          hasWarning = true;
        } else if (o.document.status === 'failed') {
          msgs.push(`${o.document.documentName}: ${o.document.errorMessage || 'Ingestion failed.'}`);
          hasError = true;
        } else {
          msgs.push(
            `${o.document.documentName}: ${o.replacedPrevious ? 'replaced & ' : ''}indexed ${o.document.chunkCount} chunks.`
          );
        }
      }
      setUploadNotice({
        type: hasError ? 'danger' : hasWarning ? 'warning' : 'success',
        messages: msgs,
      });
    } catch (err) {
      setUploadNotice({
        type: 'danger',
        messages: [err instanceof Error ? err.message : 'Document upload failed.'],
      });
    }
  };

  const handleLoadSamples = async () => {
    setUploadNotice(null);
    try {
      const outcomes = await onLoadSampleDocs();
      const added = outcomes.filter((o) => !o.duplicateOf && o.document.status !== 'failed').length;
      setUploadNotice({
        type: added > 0 ? 'success' : 'warning',
        messages:
          added > 0
            ? [`Indexed ${added} sample document(s) into this workspace.`]
            : ['Sample knowledge base documents are already indexed in this workspace.'],
      });
    } catch (err) {
      setUploadNotice({
        type: 'danger',
        messages: [err instanceof Error ? err.message : 'Failed to load sample documents.'],
      });
    }
  };

  const openDocumentDetail = async (doc: DocumentRecord) => {
    setDetailModalDoc(doc);
    setDetailChunks([]);
    setChunkSearch('');
    setLoadingChunks(true);
    try {
      const data = await ragApi.getDocumentChunks(doc.documentId);
      setDetailChunks(data.chunks);
    } catch {
      setDetailChunks([]);
    } finally {
      setLoadingChunks(false);
    }
  };

  const filteredDocs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = documents.filter((d) => {
      if (typeFilter === 'pdf' && d.documentType !== 'pdf') return false;
      if (typeFilter === 'md' && d.documentType !== 'md') return false;
      if (typeFilter === 'warning' && d.status === 'indexed') return false;
      if (q && !d.documentName.toLowerCase().includes(q) && !d.sourceHash.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });

    list.sort((a, b) => {
      if (sortKey === 'name') return a.documentName.localeCompare(b.documentName);
      if (sortKey === 'chunks') return b.chunkCount - a.chunkCount;
      if (sortKey === 'size') return b.fileSizeBytes - a.fileSizeBytes;
      return new Date(b.uploadedAt).getTime() - new Date(a.uploadedAt).getTime();
    });

    return list;
  }, [documents, searchQuery, typeFilter, sortKey]);

  const totalPages = Math.max(1, Math.ceil(filteredDocs.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pagedDocs = filteredDocs.slice((safePage - 1) * pageSize, safePage * pageSize);

  const filteredDetailChunks = useMemo(() => {
    const q = chunkSearch.trim().toLowerCase();
    if (!q) return detailChunks;
    return detailChunks.filter(
      (c) =>
        c.section.toLowerCase().includes(q) ||
        c.content.toLowerCase().includes(q) ||
        c.chunkId.toLowerCase().includes(q)
    );
  }, [detailChunks, chunkSearch]);

  return (
    <div className="d-flex flex-column gap-4">
      {/* Header & Summary Strip */}
      <Row className="g-3">
        <Col md={8}>
          <div
            className={`copilot-dropzone p-4 p-lg-5 text-center h-100 d-flex flex-column justify-content-center align-items-center ${
              isDragging ? 'is-dragging' : ''
            }`}
            data-tour="upload-zone"
            role="button"
            tabIndex={0}
            aria-label="Upload PDF or Markdown documents"
            onClick={(e) => {
              if (e.target !== fileInputRef.current && !isBusy) {
                fileInputRef.current?.click();
              }
            }}
            onKeyDown={(e) => {
              if ((e.key === 'Enter' || e.key === ' ') && !isBusy) {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              void handleFiles(e.dataTransfer.files);
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.md,.markdown"
              multiple
              className="d-none"
              onClick={(e) => e.stopPropagation()}
              onChange={(e) => {
                void handleFiles(e.target.files);
                e.target.value = '';
              }}
            />
            <div
              className="rounded-3 d-flex align-items-center justify-content-center mb-3"
              style={{ width: 46, height: 46, background: 'var(--rc-accent-soft)', color: 'var(--rc-accent)' }}
            >
              <Upload size={22} />
            </div>
            <h2 className="fs-6 fw-semibold mb-1">
              Drop PDF or Markdown manuals here, or click to browse
            </h2>
            <p className="mb-3" style={{ fontSize: '0.8rem', color: 'var(--rc-text-muted)', maxWidth: '34rem' }}>
              Accepts <span className="font-mono">.pdf</span>, <span className="font-mono">.md</span>, and{' '}
              <span className="font-mono">.markdown</span> up to 15 MB per file. SHA-256 deduplication prevents duplicate indexing.
            </p>
            <div className="d-flex flex-wrap justify-content-center gap-2" onClick={(e) => e.stopPropagation()}>
              <Button
                className="btn-copilot-primary px-3 py-1.5"
                style={{ fontSize: '0.82rem' }}
                disabled={isBusy}
                onClick={() => fileInputRef.current?.click()}
              >
                {isBusy ? 'Processing...' : 'Select Files'}
              </Button>
              <Button
                className="btn-copilot-ghost px-3 py-1.5"
                style={{ fontSize: '0.82rem' }}
                disabled={isBusy}
                onClick={handleLoadSamples}
              >
                Load Sample Knowledge Base (3 Docs)
              </Button>
            </div>
          </div>
        </Col>

        <Col md={4}>
          <div className="copilot-card p-4 h-100 d-flex flex-column justify-content-between" data-tour="indexing-pipeline">
            <div>
              <div className="d-flex justify-content-between align-items-center mb-2">
                <h3 className="fs-6 fw-semibold mb-0">Dual Index Health</h3>
                <span className="d-inline-flex align-items-center gap-1.5" style={{ fontSize: '0.75rem', color: status.indexHealth.needsRebuild ? 'var(--rc-amber)' : 'var(--rc-teal)' }}>
                  <span className={`status-dot ${status.indexHealth.needsRebuild ? 'status-dot-amber' : 'status-dot-teal'}`} />
                  {status.indexHealth.needsRebuild ? 'Rebuild Suggested' : 'Healthy'}
                </span>
              </div>
              <dl className="d-flex flex-column gap-2 mb-3" style={{ fontSize: '0.8rem' }}>
                <div className="d-flex justify-content-between">
                  <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Documents</dt>
                  <dd className="mb-0 font-mono tabular-nums">{status.indexHealth.documentCount}</dd>
                </div>
                <div className="d-flex justify-content-between">
                  <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Indexed Chunks</dt>
                  <dd className="mb-0 font-mono tabular-nums">{status.indexHealth.chunkCount}</dd>
                </div>
                <div className="d-flex justify-content-between gap-2">
                  <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Vector Model</dt>
                  <dd className="mb-0 font-mono text-truncate">{status.indexHealth.embeddingEngineOnDisk || status.activeEmbeddingEngine}</dd>
                </div>
                <div className="d-flex justify-content-between">
                  <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Dimensions</dt>
                  <dd className="mb-0 font-mono tabular-nums">{status.indexHealth.embeddingDimension}d (L2)</dd>
                </div>
                <div className="d-flex justify-content-between">
                  <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Isolated Indexes</dt>
                  <dd className="mb-0 font-mono tabular-nums">{status.indexHealth.availableVectorIndexes.length}</dd>
                </div>
              </dl>

              <div className="mb-3">
                <div className="fw-medium mb-1.5" style={{ fontSize: '0.74rem', color: 'var(--rc-text-muted)' }}>
                  8-Stage Ingestion Pipeline
                </div>
                <div className="d-flex flex-wrap gap-1">
                  {PROCESSING_STAGES.map((stage) => (
                    <span
                      key={stage}
                      className="font-mono px-1.5 py-0.5 rounded"
                      style={{
                        fontSize: '0.68rem',
                        background: isBusy ? 'var(--rc-accent-soft)' : 'var(--rc-surface-subtle)',
                        color: isBusy ? 'var(--rc-accent)' : 'var(--rc-text-muted)',
                        border: '1px solid var(--rc-border)',
                      }}
                    >
                      {stage}
                    </span>
                  ))}
                </div>
              </div>
            </div>

            <Button
              className="btn-copilot-ghost w-100 d-inline-flex align-items-center justify-content-center gap-2 py-2"
              style={{ fontSize: '0.82rem' }}
              disabled={isBusy || documents.length === 0}
              onClick={onRebuildIndex}
            >
              <RefreshCw size={14} className={isBusy ? 'spin-icon' : ''} />
              <span>Rebuild Dual Index</span>
            </Button>
          </div>
        </Col>
      </Row>

      {status.indexHealth.needsRebuild && status.indexHealth.rebuildReason && (
        <Alert variant="warning" className="mb-0 d-flex align-items-center justify-content-between gap-3 rounded-3">
          <div className="d-flex align-items-center gap-2" style={{ fontSize: '0.84rem' }}>
            <AlertTriangle size={18} />
            <span>{status.indexHealth.rebuildReason}</span>
          </div>
          <Button size="sm" variant="warning" onClick={onRebuildIndex} disabled={isBusy}>
            Rebuild Now
          </Button>
        </Alert>
      )}

      {uploadNotice && (
        <Alert
          variant={uploadNotice.type}
          dismissible
          onClose={() => setUploadNotice(null)}
          className="mb-0 rounded-3"
        >
          <ul className="mb-0 ps-3" style={{ fontSize: '0.82rem' }}>
            {uploadNotice.messages.map((m, i) => (
              <li key={i}>{m}</li>
            ))}
          </ul>
        </Alert>
      )}

      {/* Documents List Card */}
      <div className="copilot-card overflow-hidden">
        <div className="p-3 p-md-4 border-bottom d-flex flex-column flex-lg-row gap-3 justify-content-between align-items-lg-center" style={{ borderColor: 'var(--rc-border)' }}>
          <div>
            <h3 className="fs-6 fw-semibold mb-0">
              Indexed Documents ({filteredDocs.length})
            </h3>
          </div>

          <div className="d-flex flex-wrap gap-2 align-items-center">
            <InputGroup size="sm" style={{ width: '220px' }}>
              <InputGroup.Text style={{ background: 'var(--rc-surface-subtle)', borderColor: 'var(--rc-border)' }}>
                <Search size={14} />
              </InputGroup.Text>
              <Form.Control
                type="search"
                placeholder="Search filename or hash..."
                aria-label="Search documents"
                value={searchQuery}
                onChange={(e) => {
                  setSearchQuery(e.target.value);
                  setPage(1);
                }}
              />
            </InputGroup>

            <Form.Select
              size="sm"
              aria-label="Filter document type"
              value={typeFilter}
              onChange={(e) => {
                setTypeFilter(e.target.value as typeof typeFilter);
                setPage(1);
              }}
              style={{ width: '135px' }}
            >
              <option value="all">All Types</option>
              <option value="pdf">PDF Only</option>
              <option value="md">Markdown Only</option>
              <option value="warning">Warnings/Failed</option>
            </Form.Select>

            <Form.Select
              size="sm"
              aria-label="Sort documents"
              value={sortKey}
              onChange={(e) => setSortKey(e.target.value as typeof sortKey)}
              style={{ width: '145px' }}
            >
              <option value="uploadedAt">Sort: Recent</option>
              <option value="name">Sort: Name</option>
              <option value="chunks">Sort: Chunks</option>
              <option value="size">Sort: Size</option>
            </Form.Select>
          </div>
        </div>

        {documents.length === 0 ? (
          <div className="p-5 text-center">
            <Database size={28} className="mb-2" style={{ color: 'var(--rc-text-muted)' }} />
            <p className="fw-semibold mb-1" style={{ fontSize: '0.92rem' }}>
              No documents in this workspace yet
            </p>
            <p className="mb-3" style={{ fontSize: '0.82rem', color: 'var(--rc-text-muted)' }}>
              Upload a PDF or Markdown file above, or load the 3-document sample dataset to begin.
            </p>
            <Button className="btn-copilot-primary" size="sm" onClick={handleLoadSamples} disabled={isBusy}>
              Load Sample Knowledge Base
            </Button>
          </div>
        ) : filteredDocs.length === 0 ? (
          <div className="p-4 text-center" style={{ fontSize: '0.85rem', color: 'var(--rc-text-muted)' }}>
            No documents match your current search or filter criteria.
          </div>
        ) : (
          <>
            {/* Desktop Table */}
            <div className="table-responsive d-none d-md-block">
              <Table hover className="copilot-table align-middle">
                <thead>
                  <tr>
                    <th>Document</th>
                    <th>Format</th>
                    <th className="text-end">Pages</th>
                    <th className="text-end">Chunks</th>
                    <th className="text-end">Size</th>
                    <th>Status</th>
                    <th className="text-end">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {pagedDocs.map((doc) => (
                    <tr key={doc.documentId}>
                      <td>
                        <div className="d-flex align-items-center gap-2">
                          <FileText size={16} style={{ color: 'var(--rc-accent)' }} className="flex-shrink-0" />
                          <div className="min-w-0">
                            <button
                              type="button"
                              className="btn btn-link p-0 text-start fw-semibold text-decoration-none"
                              style={{ color: 'var(--rc-text-primary)', fontSize: '0.84rem' }}
                              onClick={() => openDocumentDetail(doc)}
                            >
                              {doc.documentName}
                            </button>
                            <div className="font-mono" style={{ fontSize: '0.7rem', color: 'var(--rc-text-muted)' }}>
                              SHA-256: {doc.sourceHash.slice(0, 12)}…{doc.isSample ? ' · Sample' : ''}
                            </div>
                          </div>
                        </div>
                      </td>
                      <td className="font-mono text-uppercase" style={{ fontSize: '0.76rem' }}>
                        {doc.documentType}
                      </td>
                      <td className="text-end font-mono tabular-nums">
                        {doc.pageCount ?? '—'}
                      </td>
                      <td className="text-end font-mono tabular-nums fw-semibold">
                        {doc.chunkCount}
                      </td>
                      <td className="text-end font-mono tabular-nums">
                        {formatBytes(doc.fileSizeBytes)}
                      </td>
                      <td>
                        <span className="d-inline-flex align-items-center gap-1.5" style={{ fontSize: '0.78rem' }}>
                          {doc.status === 'indexed' ? (
                            <>
                              <CheckCircle2 size={14} style={{ color: 'var(--rc-teal)' }} />
                              <span>Indexed</span>
                            </>
                          ) : doc.status === 'warning' ? (
                            <>
                              <AlertTriangle size={14} style={{ color: 'var(--rc-amber)' }} />
                              <span>Warning</span>
                            </>
                          ) : (
                            <>
                              <AlertTriangle size={14} style={{ color: 'var(--rc-danger)' }} />
                              <span>Failed</span>
                            </>
                          )}
                        </span>
                      </td>
                      <td className="text-end">
                        <div className="d-inline-flex gap-1">
                          <Button
                            size="sm"
                            className="btn-copilot-ghost"
                            title="Inspect extracted chunks"
                            onClick={() => openDocumentDetail(doc)}
                          >
                            <Eye size={14} />
                          </Button>
                          <Button
                            size="sm"
                            className="btn-copilot-ghost"
                            title="Re-index document"
                            disabled={isBusy}
                            onClick={() => onReindexDocument(doc.documentId)}
                          >
                            <RefreshCw size={14} />
                          </Button>
                          <Button
                            size="sm"
                            variant="outline-danger"
                            title="Delete document"
                            disabled={isBusy}
                            onClick={() => setDeleteTarget(doc)}
                          >
                            <Trash2 size={14} />
                          </Button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            </div>

            {/* Mobile Card List */}
            <div className="d-md-none p-3 d-flex flex-column gap-2">
              {pagedDocs.map((doc) => (
                <div
                  key={doc.documentId}
                  className="p-3 rounded-3 border"
                  style={{ borderColor: 'var(--rc-border)', background: 'var(--rc-surface-subtle)' }}
                >
                  <div className="d-flex justify-content-between align-items-start gap-2 mb-2">
                    <div className="min-w-0">
                      <div className="fw-semibold text-truncate" style={{ fontSize: '0.86rem' }}>
                        {doc.documentName}
                      </div>
                      <div className="font-mono" style={{ fontSize: '0.72rem', color: 'var(--rc-text-muted)' }}>
                        {doc.documentType.toUpperCase()} · {doc.chunkCount} chunks · {formatBytes(doc.fileSizeBytes)}
                      </div>
                    </div>
                    <span className="font-mono" style={{ fontSize: '0.74rem', color: doc.status === 'indexed' ? 'var(--rc-teal)' : 'var(--rc-amber)' }}>
                      {doc.status}
                    </span>
                  </div>
                  <div className="d-flex gap-2">
                    <Button size="sm" className="btn-copilot-ghost flex-fill" onClick={() => openDocumentDetail(doc)}>
                      Inspect Chunks
                    </Button>
                    <Button size="sm" className="btn-copilot-ghost" disabled={isBusy} onClick={() => onReindexDocument(doc.documentId)}>
                      <RefreshCw size={14} />
                    </Button>
                    <Button size="sm" variant="outline-danger" disabled={isBusy} onClick={() => setDeleteTarget(doc)}>
                      <Trash2 size={14} />
                    </Button>
                  </div>
                </div>
              ))}
            </div>

            {totalPages > 1 && (
              <div className="p-3 border-top d-flex justify-content-end" style={{ borderColor: 'var(--rc-border)' }}>
                <Pagination size="sm" className="mb-0">
                  <Pagination.Prev disabled={safePage <= 1} onClick={() => setPage(safePage - 1)} />
                  {Array.from({ length: totalPages }).map((_, i) => (
                    <Pagination.Item key={i + 1} active={safePage === i + 1} onClick={() => setPage(i + 1)}>
                      {i + 1}
                    </Pagination.Item>
                  ))}
                  <Pagination.Next disabled={safePage >= totalPages} onClick={() => setPage(safePage + 1)} />
                </Pagination>
              </div>
            )}
          </>
        )}
      </div>

      {/* Document Detail & Extracted Chunks Modal */}
      <Modal
        show={Boolean(detailModalDoc)}
        onHide={() => setDetailModalDoc(null)}
        size="lg"
        centered
        scrollable
      >
        <Modal.Header closeButton>
          <Modal.Title className="fs-6 fw-semibold d-flex align-items-center gap-2">
            <Layers size={18} style={{ color: 'var(--rc-accent)' }} />
            <span className="text-truncate">{detailModalDoc?.documentName}</span>
          </Modal.Title>
        </Modal.Header>
        <Modal.Body>
          {detailModalDoc && (
            <div className="d-flex flex-column gap-3">
              <div className="copilot-card-subtle p-3">
                <Row className="g-2 font-mono" style={{ fontSize: '0.76rem' }}>
                  <Col sm={6}>
                    <span style={{ color: 'var(--rc-text-muted)' }}>Document ID: </span>
                    <span>{detailModalDoc.documentId}</span>
                  </Col>
                  <Col sm={6}>
                    <span style={{ color: 'var(--rc-text-muted)' }}>Type / Pages: </span>
                    <span>{detailModalDoc.documentType.toUpperCase()} / {detailModalDoc.pageCount ?? 'N/A'}</span>
                  </Col>
                  <Col sm={6}>
                    <span style={{ color: 'var(--rc-text-muted)' }}>Size / Chunks: </span>
                    <span>{formatBytes(detailModalDoc.fileSizeBytes)} / {detailModalDoc.chunkCount}</span>
                  </Col>
                  <Col sm={6}>
                    <span style={{ color: 'var(--rc-text-muted)' }}>Uploaded: </span>
                    <span>{new Date(detailModalDoc.uploadedAt).toLocaleString()}</span>
                  </Col>
                  <Col xs={12}>
                    <span style={{ color: 'var(--rc-text-muted)' }}>SHA-256: </span>
                    <span className="text-break">{detailModalDoc.sourceHash}</span>
                  </Col>
                </Row>
              </div>

              <InputGroup size="sm">
                <InputGroup.Text>
                  <Search size={14} />
                </InputGroup.Text>
                <Form.Control
                  type="search"
                  placeholder="Filter extracted chunks by section or text..."
                  value={chunkSearch}
                  onChange={(e) => setChunkSearch(e.target.value)}
                />
              </InputGroup>

              {loadingChunks ? (
                <div className="py-4 text-center">
                  <Spinner animation="border" size="sm" className="me-2" />
                  <span style={{ fontSize: '0.84rem' }}>Loading extracted chunks...</span>
                </div>
              ) : filteredDetailChunks.length === 0 ? (
                <div className="py-3 text-center" style={{ fontSize: '0.84rem', color: 'var(--rc-text-muted)' }}>
                  No chunks match your filter.
                </div>
              ) : (
                <div className="d-flex flex-column gap-2">
                  {filteredDetailChunks.map((chunk) => (
                    <div
                      key={chunk.chunkId}
                      className="p-3 rounded-3 border"
                      style={{ borderColor: 'var(--rc-border)' }}
                    >
                      <div className="d-flex flex-wrap justify-content-between gap-2 mb-2 font-mono" style={{ fontSize: '0.74rem' }}>
                        <span className="fw-semibold" style={{ color: 'var(--rc-accent)' }}>
                          Chunk #{chunk.chunkIndex + 1} · {chunk.section}
                        </span>
                        <span style={{ color: 'var(--rc-text-muted)' }}>
                          {chunk.pageStart !== null ? `Page ${chunk.pageStart}` : 'Markdown'} · ~{chunk.tokenEstimate} tokens
                        </span>
                      </div>
                      <div className="copilot-passage-box">{chunk.content}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </Modal.Body>
        <Modal.Footer>
          <Button className="btn-copilot-ghost" onClick={() => setDetailModalDoc(null)}>
            Close
          </Button>
        </Modal.Footer>
      </Modal>

      {/* Delete Confirmation Modal */}
      <Modal show={Boolean(deleteTarget)} onHide={() => setDeleteTarget(null)} centered size="sm">
        <Modal.Header closeButton>
          <Modal.Title className="fs-6 fw-semibold">Delete Document</Modal.Title>
        </Modal.Header>
        <Modal.Body style={{ fontSize: '0.86rem' }}>
          Remove <strong>{deleteTarget?.documentName}</strong> and its {deleteTarget?.chunkCount} indexed chunk(s) from this workspace?
        </Modal.Body>
        <Modal.Footer>
          <Button className="btn-copilot-ghost" size="sm" onClick={() => setDeleteTarget(null)}>
            Cancel
          </Button>
          <Button
            variant="danger"
            size="sm"
            disabled={isBusy}
            onClick={async () => {
              if (!deleteTarget) return;
              const id = deleteTarget.documentId;
              setDeleteTarget(null);
              await onDeleteDocument(id);
            }}
          >
            Delete
          </Button>
        </Modal.Footer>
      </Modal>
    </div>
  );
}
