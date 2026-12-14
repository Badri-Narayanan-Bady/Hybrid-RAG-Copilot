import {
  CheckCircle2,
  Compass,
  Download,
  KeyRound,
  LogOut,
  Moon,
  RefreshCw,
  Save,
  ShieldCheck,
  Sun,
  Upload,
} from 'lucide-react';
import React, { useRef, useState } from 'react';
import { Alert, Button, Col, Form, Row } from 'react-bootstrap';
import { AuthStatusPayload } from '../api/client';
import { AppSettings, ProviderHealthState, ProviderStatus, RetrievalMode } from '../rag/types';

interface SettingsViewProps {
  workspaceId: string;
  settings: AppSettings;
  status: ProviderStatus;
  theme: 'light' | 'dark';
  authStatus: AuthStatusPayload | null;
  onThemeChange: (theme: 'light' | 'dark') => void;
  onSaveSettings: (next: Partial<AppSettings>) => Promise<void>;
  onRebuildIndex: () => Promise<void>;
  onReplayTour: () => void;
  onExportBackup: () => Promise<void>;
  onRestoreBackup: (file: File) => Promise<void>;
  onLogin: (username: string, password: string) => Promise<void>;
  onSetupAccount: (username: string, password: string) => Promise<void>;
  onLogout: () => Promise<void>;
  onRotateTokens: () => Promise<void>;
  isSaving: boolean;
}

function getProviderBadgeMeta(state: ProviderHealthState, configured: boolean): {
  label: string;
  dotClass: string;
  color: string;
} {
  if (!configured && state === 'not_configured') {
    return { label: 'Unconfigured', dotClass: 'status-dot-muted', color: 'var(--rc-text-muted)' };
  }
  switch (state) {
    case 'available':
      return { label: 'Available', dotClass: 'status-dot-teal', color: 'var(--rc-teal)' };
    case 'degraded':
      return { label: 'Degraded', dotClass: 'status-dot-amber', color: 'var(--rc-amber)' };
    case 'rate_limited':
      return { label: 'Rate Limited', dotClass: 'status-dot-amber', color: 'var(--rc-amber)' };
    case 'auth_failure':
      return { label: 'Auth Failure', dotClass: 'status-dot-danger', color: '#dc3545' };
    case 'unavailable':
      return { label: 'Unavailable', dotClass: 'status-dot-danger', color: '#dc3545' };
    default:
      return {
        label: configured ? 'Configured' : 'Unconfigured',
        dotClass: configured ? 'status-dot-teal' : 'status-dot-muted',
        color: configured ? 'var(--rc-teal)' : 'var(--rc-text-muted)',
      };
  }
}

export function SettingsView({
  workspaceId,
  settings,
  status,
  theme,
  authStatus,
  onThemeChange,
  onSaveSettings,
  onRebuildIndex,
  onReplayTour,
  onExportBackup,
  onRestoreBackup,
  onLogin,
  onSetupAccount,
  onLogout,
  onRotateTokens,
  isSaving,
}: SettingsViewProps) {
  const [draft, setDraft] = useState<AppSettings>(settings);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [backupNotice, setBackupNotice] = useState<string | null>(null);
  const [backupError, setBackupError] = useState<string | null>(null);
  const [isBackupBusy, setIsBackupBusy] = useState(false);

  const [authUsername, setAuthUsername] = useState('');
  const [authPassword, setAuthPassword] = useState('');
  const [authNotice, setAuthNotice] = useState<string | null>(null);
  const [authError, setAuthError] = useState<string | null>(null);
  const [isAuthBusy, setIsAuthBusy] = useState(false);
  const restoreInputRef = useRef<HTMLInputElement | null>(null);

  const chunkSettingsChanged =
    draft.chunkSizeTokens !== settings.chunkSizeTokens ||
    draft.chunkOverlapTokens !== settings.chunkOverlapTokens;

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavedNotice(null);
    setError(null);
    try {
      await onSaveSettings(draft);
      setSavedNotice(
        chunkSettingsChanged
          ? 'Settings saved. Rebuild the workspace index so new chunk sizes take effect on existing documents.'
          : 'Workspace retrieval and processing settings saved.'
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save settings.');
    }
  };

  const handleBackupExportClick = async () => {
    setBackupNotice(null);
    setBackupError(null);
    setIsBackupBusy(true);
    try {
      await onExportBackup();
      setBackupNotice('Verified workspace backup bundle exported (SHA-256 checked, zero secrets).');
    } catch (err) {
      setBackupError(err instanceof Error ? err.message : 'Backup export failed.');
    } finally {
      setIsBackupBusy(false);
    }
  };

  const handleBackupFileSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setBackupNotice(null);
    setBackupError(null);
    setIsBackupBusy(true);
    try {
      await onRestoreBackup(file);
      setBackupNotice(`Restored workspace cleanly from "${file.name}".`);
    } catch (err) {
      setBackupError(err instanceof Error ? err.message : 'Backup restore failed.');
    } finally {
      setIsBackupBusy(false);
    }
  };

  const handleAuthSubmit = async (mode: 'login' | 'setup') => {
    setAuthNotice(null);
    setAuthError(null);
    setIsAuthBusy(true);
    try {
      if (mode === 'setup') {
        await onSetupAccount(authUsername, authPassword);
        setAuthNotice('Account created and session token issued.');
      } else {
        await onLogin(authUsername, authPassword);
        setAuthNotice('Signed in and session token issued.');
      }
      setAuthPassword('');
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Authentication failed.');
    } finally {
      setIsAuthBusy(false);
    }
  };

  return (
    <div className="d-flex flex-column gap-4" data-tour="settings-panel">
      {/* Model & Provider Configuration */}
      <div className="copilot-card p-4">
        <div className="d-flex flex-wrap justify-content-between align-items-start gap-2 mb-3">
          <div>
            <h2 className="fs-6 fw-semibold mb-1">Model & Provider Diagnostics</h2>
            <p className="mb-0" style={{ fontSize: '0.82rem', color: 'var(--rc-text-muted)' }}>
              Credentials remain strictly server-side in environment variables. Vector indexes are isolated by embedding model so incompatible dimensions never mix.
            </p>
          </div>
          <span className="font-mono" style={{ fontSize: '0.74rem', color: 'var(--rc-text-muted)' }}>
            Judge: {status.faithfulnessJudgeModel ?? 'Unavailable'}
          </span>
        </div>

        {!status.generationAvailable && (
          <Alert variant="warning" className="py-2.5 px-3 rounded-3 mb-3" style={{ fontSize: '0.8rem' }}>
            <div className="fw-semibold mb-1">Production Setup: LLM Generation Currently Unavailable</div>
            <div>
              To enable grounded generative synthesis and streaming answers, set <code>GEMINI_API_KEY</code> (or <code>GOOGLE_API_KEY</code>) in your environment (for Vercel deployments: <strong>Project Settings → Environment Variables</strong>). Fast model <code>gemini-3.5-flash-lite</code> is used with automatic fallback. Hybrid dense retrieval, Okapi BM25, and local rerankers remain operational.
            </div>
          </Alert>
        )}

        <Row className="g-3 mb-3">
          {status.supportedProviders.map((prov) => {
            const badge = getProviderBadgeMeta(prov.status, prov.configured);
            return (
              <Col md={4} key={prov.id}>
                <div className="copilot-card-subtle p-3 h-100">
                  <div className="d-flex justify-content-between align-items-center mb-1.5">
                    <span className="fw-semibold" style={{ fontSize: '0.84rem' }}>{prov.label}</span>
                    <span
                      className="d-inline-flex align-items-center gap-1"
                      style={{ fontSize: '0.73rem', color: badge.color }}
                    >
                      <span className={`status-dot ${badge.dotClass}`} />
                      {badge.label}
                    </span>
                  </div>
                  <div className="font-mono mb-1" style={{ fontSize: '0.75rem', color: 'var(--rc-accent)' }}>
                    {prov.model}
                  </div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--rc-text-muted)' }}>
                    {prov.notes}
                  </div>
                  {prov.lastErrorCategory && (
                    <div className="font-mono mt-1.5" style={{ fontSize: '0.7rem', color: 'var(--rc-amber)' }}>
                      Last error: {prov.lastErrorCategory}
                    </div>
                  )}
                </div>
              </Col>
            );
          })}
        </Row>

        <div className="d-flex flex-column gap-2">
          <div className="copilot-card-subtle p-3" style={{ fontSize: '0.8rem' }}>
            <strong>Reranker Mode:</strong>{' '}
            <span className="font-mono">{status.rerankerInfo.engine}</span> ({status.rerankerInfo.mode}) —{' '}
            <span style={{ color: 'var(--rc-text-muted)' }}>{status.rerankerInfo.disclosure}</span>
          </div>
          <div className="copilot-card-subtle p-3" style={{ fontSize: '0.8rem' }}>
            <strong>PDF Ingestion Policy:</strong>{' '}
            <span style={{ color: 'var(--rc-text-muted)' }}>{status.ocrPolicy}</span>
          </div>
        </div>
      </div>

      {/* Retrieval & Chunking Form */}
      <Form onSubmit={handleSave} className="copilot-card p-4">
        <div className="d-flex flex-column flex-sm-row justify-content-between align-items-sm-center gap-2 mb-3">
          <div>
            <h3 className="fs-6 fw-semibold mb-1">Retrieval & Document Processing</h3>
            <p className="mb-0" style={{ fontSize: '0.8rem', color: 'var(--rc-text-muted)' }}>
              Tune hybrid RRF parameters, candidate depth, and structure-aware chunking windows.
            </p>
          </div>
          <Button
            type="submit"
            className="btn-copilot-primary d-inline-flex align-items-center gap-1.5"
            disabled={isSaving}
          >
            <Save size={15} />
            <span>{isSaving ? 'Saving...' : 'Save Configuration'}</span>
          </Button>
        </div>

        {savedNotice && (
          <Alert variant="success" className="py-2 px-3 rounded-3 d-flex align-items-center justify-content-between gap-2 mb-3" style={{ fontSize: '0.82rem' }}>
            <span className="d-inline-flex align-items-center gap-2">
              <CheckCircle2 size={16} />
              {savedNotice}
            </span>
            {status.indexHealth.needsRebuild && (
              <Button size="sm" variant="outline-success" onClick={onRebuildIndex}>
                Rebuild Index
              </Button>
            )}
          </Alert>
        )}

        {error && (
          <Alert variant="danger" className="py-2 px-3 rounded-3 mb-3" style={{ fontSize: '0.82rem' }}>
            {error}
          </Alert>
        )}

        <Row className="g-3">
          <Col md={4}>
            <Form.Group controlId="setting-default-mode">
              <Form.Label style={{ fontSize: '0.8rem', fontWeight: 500 }}>
                Default Retrieval Strategy
              </Form.Label>
              <Form.Select
                value={draft.defaultRetrievalMode}
                onChange={(e) =>
                  setDraft({ ...draft, defaultRetrievalMode: e.target.value as RetrievalMode })
                }
              >
                <option value="hybrid_reranked">Hybrid + Rerank (Recommended)</option>
                <option value="hybrid">Hybrid RRF Only</option>
                <option value="dense">Dense Vector Only</option>
                <option value="bm25">Sparse BM25 Only</option>
              </Form.Select>
            </Form.Group>
          </Col>

          <Col md={4}>
            <Form.Group controlId="setting-topk">
              <Form.Label style={{ fontSize: '0.8rem', fontWeight: 500 }}>
                Candidate Pool Depth (Top-K)
              </Form.Label>
              <Form.Control
                type="number"
                min={5}
                max={50}
                value={draft.topKCandidates}
                onChange={(e) => setDraft({ ...draft, topKCandidates: Number(e.target.value) })}
              />
            </Form.Group>
          </Col>

          <Col md={4}>
            <Form.Group controlId="setting-rrf-k">
              <Form.Label style={{ fontSize: '0.8rem', fontWeight: 500 }}>
                RRF Smoothing Constant (k)
              </Form.Label>
              <Form.Control
                type="number"
                min={1}
                max={200}
                value={draft.rrfK}
                onChange={(e) => setDraft({ ...draft, rrfK: Number(e.target.value) })}
              />
            </Form.Group>
          </Col>

          <Col md={4}>
            <Form.Group controlId="setting-final-context">
              <Form.Label style={{ fontSize: '0.8rem', fontWeight: 500 }}>
                Final Context Passages (Top-N)
              </Form.Label>
              <Form.Control
                type="number"
                min={2}
                max={12}
                value={draft.finalContextSize}
                onChange={(e) => setDraft({ ...draft, finalContextSize: Number(e.target.value) })}
              />
            </Form.Group>
          </Col>

          <Col md={4}>
            <Form.Group controlId="setting-chunk-size">
              <Form.Label style={{ fontSize: '0.8rem', fontWeight: 500 }}>
                Target Chunk Size (Tokens)
              </Form.Label>
              <Form.Control
                type="number"
                min={200}
                max={2000}
                step={50}
                value={draft.chunkSizeTokens}
                onChange={(e) => setDraft({ ...draft, chunkSizeTokens: Number(e.target.value) })}
              />
            </Form.Group>
          </Col>

          <Col md={4}>
            <Form.Group controlId="setting-chunk-overlap">
              <Form.Label style={{ fontSize: '0.8rem', fontWeight: 500 }}>
                Chunk Overlap (Tokens)
              </Form.Label>
              <Form.Control
                type="number"
                min={0}
                max={500}
                step={10}
                value={draft.chunkOverlapTokens}
                onChange={(e) => setDraft({ ...draft, chunkOverlapTokens: Number(e.target.value) })}
              />
            </Form.Group>
          </Col>

          <Col xs={12}>
            <Form.Check
              type="switch"
              id="setting-enable-reranker"
              label="Enable reranking stage in Hybrid + Rerank mode"
              checked={draft.enableReranker}
              onChange={(e) => setDraft({ ...draft, enableReranker: e.target.checked })}
              style={{ fontSize: '0.84rem' }}
            />
          </Col>
        </Row>
      </Form>

      {/* Appearance & Tour Replay + Workspace Backup/Security */}
      <Row className="g-4">
        <Col md={6}>
          <div className="copilot-card p-4 h-100 d-flex flex-column justify-content-between gap-3">
            <div>
              <h3 className="fs-6 fw-semibold mb-1">Appearance & Onboarding</h3>
              <p className="mb-3" style={{ fontSize: '0.8rem', color: 'var(--rc-text-muted)' }}>
                Switch between Light and Dark workspace themes or replay the interactive guided tour.
              </p>
              <div className="d-flex flex-wrap gap-2">
                <Button
                  className={theme === 'light' ? 'btn-copilot-primary' : 'btn-copilot-ghost'}
                  size="sm"
                  onClick={() => onThemeChange('light')}
                >
                  <Sun size={14} className="me-1.5" />
                  Light Mode
                </Button>
                <Button
                  className={theme === 'dark' ? 'btn-copilot-primary' : 'btn-copilot-ghost'}
                  size="sm"
                  onClick={() => onThemeChange('dark')}
                >
                  <Moon size={14} className="me-1.5" />
                  Dark Mode
                </Button>
                <Button
                  className="btn-copilot-ghost"
                  size="sm"
                  onClick={onReplayTour}
                >
                  <Compass size={14} className="me-1.5" />
                  Replay Quick Tour
                </Button>
              </div>
            </div>

            <div className="pt-3 border-top" style={{ borderColor: 'var(--rc-border)' }}>
              <h4 className="fw-semibold mb-1" style={{ fontSize: '0.86rem' }}>
                Verified Workspace Backup & Restore
              </h4>
              <p className="mb-2" style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)' }}>
                Export documents, chunks, BM25 index, and model-isolated vectors into a SHA-256 verified archive (excludes all server secrets).
              </p>
              {backupNotice && (
                <Alert variant="success" className="py-1.5 px-2.5 mb-2" style={{ fontSize: '0.76rem' }}>
                  {backupNotice}
                </Alert>
              )}
              {backupError && (
                <Alert variant="danger" className="py-1.5 px-2.5 mb-2" style={{ fontSize: '0.76rem' }}>
                  {backupError}
                </Alert>
              )}
              <div className="d-flex flex-wrap gap-2">
                <Button
                  size="sm"
                  className="btn-copilot-ghost d-inline-flex align-items-center gap-1.5"
                  disabled={isBackupBusy}
                  onClick={() => void handleBackupExportClick()}
                >
                  <Download size={13} />
                  <span>Export Backup</span>
                </Button>
                <Button
                  size="sm"
                  className="btn-copilot-ghost d-inline-flex align-items-center gap-1.5"
                  disabled={isBackupBusy}
                  onClick={() => restoreInputRef.current?.click()}
                >
                  <Upload size={13} />
                  <span>Restore Backup</span>
                </Button>
                <input
                  ref={restoreInputRef}
                  type="file"
                  accept="application/json,.json"
                  className="d-none"
                  aria-label="Restore workspace backup JSON file"
                  onChange={(e) => void handleBackupFileSelected(e)}
                />
              </div>
            </div>
          </div>
        </Col>

        <Col md={6}>
          <div className="copilot-card p-4 h-100 d-flex flex-column justify-content-between gap-3">
            <div>
              <h3 className="fs-6 fw-semibold mb-1 d-flex align-items-center gap-2">
                <ShieldCheck size={17} style={{ color: 'var(--rc-teal)' }} />
                <span>Workspace Isolation & Session Security</span>
              </h3>
              <dl className="mb-3 mt-2 d-flex flex-column gap-1.5" style={{ fontSize: '0.8rem' }}>
                <div className="d-flex justify-content-between gap-2">
                  <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Session Workspace ID</dt>
                  <dd className="mb-0 font-mono">{workspaceId}</dd>
                </div>
                <div className="d-flex justify-content-between gap-2">
                  <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Authentication Policy</dt>
                  <dd className="mb-0 font-mono">
                    {authStatus?.authRequired ? 'Enforced (scrypt + HMAC)' : 'Optional / Capability Bound'}
                  </dd>
                </div>
                <div className="d-flex justify-content-between gap-2">
                  <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Index Schema</dt>
                  <dd className="mb-0 font-mono">v{status.indexHealth.indexVersion} (model-isolated)</dd>
                </div>
                {status.workspaceLifecycle && (
                  <div className="d-flex justify-content-between gap-2">
                    <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Lifecycle State</dt>
                    <dd className="mb-0 font-mono">{status.workspaceLifecycle.state}</dd>
                  </div>
                )}
                {status.storageHealth && (
                  <div className="d-flex justify-content-between gap-2">
                    <dt style={{ color: 'var(--rc-text-muted)', fontWeight: 500 }}>Storage Adapter</dt>
                    <dd className="mb-0 font-mono">
                      {status.storageHealth.adapter} ({status.storageHealth.writable ? 'writable' : 'read-only'})
                    </dd>
                  </div>
                )}
              </dl>

              {status.storageHealth?.durableWarning && (
                <Alert variant="warning" className="py-1.5 px-2.5 mb-2" style={{ fontSize: '0.75rem' }}>
                  {status.storageHealth.durableWarning}
                </Alert>
              )}

              {authNotice && (
                <Alert variant="success" className="py-1.5 px-2.5 mb-2" style={{ fontSize: '0.76rem' }}>
                  {authNotice}
                </Alert>
              )}
              {authError && (
                <Alert variant="danger" className="py-1.5 px-2.5 mb-2" style={{ fontSize: '0.76rem' }}>
                  {authError}
                </Alert>
              )}

              {authStatus?.authenticated && authStatus.user ? (
                <div className="copilot-card-subtle p-3">
                  <div className="d-flex justify-content-between align-items-center mb-2" style={{ fontSize: '0.8rem' }}>
                    <span>
                      Signed in as <strong className="font-mono">{authStatus.user.username}</strong> ({authStatus.user.role})
                    </span>
                  </div>
                  <div className="d-flex flex-wrap gap-2">
                    <Button
                      size="sm"
                      className="btn-copilot-ghost d-inline-flex align-items-center gap-1"
                      onClick={() => void onRotateTokens().then(() => setAuthNotice('Session token version rotated.'))}
                    >
                      <KeyRound size={13} />
                      <span>Rotate Tokens</span>
                    </Button>
                    <Button
                      size="sm"
                      variant="outline-danger"
                      className="d-inline-flex align-items-center gap-1"
                      onClick={() => void onLogout().then(() => setAuthNotice('Signed out cleanly.'))}
                    >
                      <LogOut size={13} />
                      <span>Sign Out</span>
                    </Button>
                  </div>
                </div>
              ) : (
                <div className="copilot-card-subtle p-3">
                  <div className="fw-medium mb-2" style={{ fontSize: '0.8rem' }}>
                    Sign In or Register Account
                  </div>
                  <Row className="g-2 mb-2">
                    <Col sm={6}>
                      <Form.Control
                        size="sm"
                        type="text"
                        placeholder="Username"
                        aria-label="Account username"
                        value={authUsername}
                        onChange={(e) => setAuthUsername(e.target.value)}
                      />
                    </Col>
                    <Col sm={6}>
                      <Form.Control
                        size="sm"
                        type="password"
                        placeholder="Password (8+ chars)"
                        aria-label="Account password"
                        value={authPassword}
                        onChange={(e) => setAuthPassword(e.target.value)}
                      />
                    </Col>
                  </Row>
                  <div className="d-flex flex-wrap gap-2">
                    <Button
                      size="sm"
                      className="btn-copilot-primary"
                      disabled={isAuthBusy || !authUsername.trim() || authPassword.length < 8}
                      onClick={() => void handleAuthSubmit('login')}
                    >
                      Sign In
                    </Button>
                    <Button
                      size="sm"
                      className="btn-copilot-ghost"
                      disabled={isAuthBusy || !authUsername.trim() || authPassword.length < 8}
                      onClick={() => void handleAuthSubmit('setup')}
                    >
                      Register
                    </Button>
                  </div>
                </div>
              )}
            </div>

            <div className="pt-2 border-top" style={{ borderColor: 'var(--rc-border)' }}>
              <Button
                size="sm"
                className="btn-copilot-ghost d-inline-flex align-items-center gap-1.5"
                onClick={onRebuildIndex}
              >
                <RefreshCw size={13} />
                <span>Force Full Workspace Rebuild</span>
              </Button>
            </div>
          </div>
        </Col>
      </Row>
    </div>
  );
}
