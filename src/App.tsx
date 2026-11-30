import {
  AlertTriangle,
  BarChart3,
  BookOpenCheck,
  Compass,
  Database,
  HelpCircle,
  Home,
  Lock,
  Menu,
  MessageSquareText,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Search,
  SearchCode,
  Settings,
  Sun,
} from 'lucide-react';
import { MotionConfig, motion } from 'motion/react';
import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Alert, Button, Form, Modal, Offcanvas, Spinner } from 'react-bootstrap';
import {
  ApiError,
  ApiErrorCategory,
  AuthStatusPayload,
  clearWorkspaceCapToken,
  getOrCreateWorkspaceId,
  getWorkspaceCapToken,
  IngestOutcomeClient,
  ragApi,
} from './api/client';
import type { ActiveStreamState } from './components/AskView';
import { NavSection, OverviewView } from './components/OverviewView';
import {
  loadTourState,
  saveTourState,
  TourSavedState,
  useQuickTour,
} from './components/QuickTour';
import {
  ActivityEvent,
  AppSettings,
  BenchmarkReport,
  ConversationTurn,
  DocumentRecord,
  InspectionResponse,
  OnboardingProgress,
  ProviderStatus,
  RetrievalMode,
  SemanticFaithfulnessResult,
} from './rag/types';

const AskView = lazy(() =>
  import('./components/AskView').then((m) => ({ default: m.AskView }))
);
const KnowledgeBaseView = lazy(() =>
  import('./components/KnowledgeBaseView').then((m) => ({ default: m.KnowledgeBaseView }))
);
const RetrievalInspectorView = lazy(() =>
  import('./components/RetrievalInspectorView').then((m) => ({ default: m.RetrievalInspectorView }))
);
const EvaluationView = lazy(() =>
  import('./components/EvaluationView').then((m) => ({ default: m.EvaluationView }))
);
const SettingsView = lazy(() =>
  import('./components/SettingsView').then((m) => ({ default: m.SettingsView }))
);
const HelpModal = lazy(() =>
  import('./components/HelpModal').then((m) => ({ default: m.HelpModal }))
);
const CommandSearchModal = lazy(() =>
  import('./components/CommandSearchModal').then((m) => ({ default: m.CommandSearchModal }))
);

const THEME_STORAGE_KEY = 'hybrid_rag_theme_v1';

interface NavGroup {
  label: string;
  items: Array<{
    id: string;
    label: string;
    icon: React.ComponentType<{ size?: number; className?: string }>;
    tourAttr?: string;
    section?: NavSection;
    action?: 'tour' | 'help';
  }>;
}

const NAV_GROUPS: NavGroup[] = [
  {
    label: 'Workspace',
    items: [
      { id: 'overview', section: 'overview', label: 'Overview', icon: Home, tourAttr: 'nav-overview' },
      { id: 'ask', section: 'ask', label: 'Ask Documents', icon: MessageSquareText, tourAttr: 'nav-ask' },
      { id: 'knowledge', section: 'knowledge', label: 'Knowledge Base', icon: Database, tourAttr: 'nav-knowledge' },
    ],
  },
  {
    label: 'Intelligence',
    items: [
      { id: 'inspector', section: 'inspector', label: 'Retrieval Inspector', icon: SearchCode, tourAttr: 'nav-inspector' },
      { id: 'evaluation', section: 'evaluation', label: 'Evaluation & Benchmarks', icon: BarChart3, tourAttr: 'nav-evaluation' },
    ],
  },
  {
    label: 'Support',
    items: [
      { id: 'tour', action: 'tour', label: 'Quick Tour', icon: Compass },
      { id: 'help', action: 'help', label: 'Help & Docs', icon: HelpCircle },
    ],
  },
  {
    label: 'Preferences',
    items: [
      { id: 'settings', section: 'settings', label: 'Settings', icon: Settings, tourAttr: 'nav-settings' },
    ],
  },
];

const SECTION_LABELS: Record<NavSection, string> = {
  overview: 'Overview',
  ask: 'Ask Documents',
  knowledge: 'Knowledge Base',
  inspector: 'Retrieval Inspector',
  evaluation: 'Evaluation & Benchmarks',
  settings: 'Settings',
};

type InitPhase =
  | 'initializing'
  | 'connecting'
  | 'restoring'
  | 'recovering'
  | 'retrying'
  | 'ready'
  | 'temporary_failure'
  | 'permanent_failure';

interface InitErrorInfo {
  title: string;
  message: string;
  category: ApiErrorCategory;
  statusCode?: number;
  requestId?: string;
  retryable: boolean;
  suggestion: string;
}

const MAX_AUTO_INIT_RETRIES = 3;
const INIT_RETRY_DELAYS_MS = [800, 1600, 3200];

function classifyInitError(err: unknown): InitErrorInfo {
  if (err instanceof ApiError) {
    switch (err.category) {
      case 'auth_required':
        return {
          title: 'Workspace Authentication Required',
          message: err.message,
          category: err.category,
          statusCode: err.statusCode,
          requestId: err.requestId,
          retryable: false,
          suggestion: 'Sign in with your workspace credentials to restore access.',
        };
      case 'proxy_interstitial':
        return {
          title: 'Preview Session Verification Required',
          message: err.message,
          category: err.category,
          statusCode: err.statusCode,
          requestId: err.requestId,
          retryable: err.retryable,
          suggestion: 'Reload the browser page to refresh your session cookies, then retry.',
        };
      case 'capability_stale':
        return {
          title: 'Session Token Refresh Needed',
          message: err.message,
          category: err.category,
          statusCode: err.statusCode,
          requestId: err.requestId,
          retryable: true,
          suggestion: 'Clear the stale workspace session token and reconnect to the existing workspace.',
        };
      case 'storage_unavailable':
        return {
          title: 'Workspace Storage Temporarily Unavailable',
          message: err.message,
          category: err.category,
          statusCode: err.statusCode,
          requestId: err.requestId,
          retryable: true,
          suggestion: 'Persistent workspace storage is temporarily unreachable. Retry shortly.',
        };
      case 'service_unavailable':
        return {
          title: 'Workspace Service Warming Up',
          message: err.message,
          category: err.category,
          statusCode: err.statusCode,
          requestId: err.requestId,
          retryable: true,
          suggestion: 'The server or container instance is starting up. Retrying automatically.',
        };
      case 'network':
        return {
          title: 'Network Connection Interrupted',
          message: err.message,
          category: err.category,
          statusCode: err.statusCode,
          requestId: err.requestId,
          retryable: true,
          suggestion: 'Check your network connection or wait for the backend server to become reachable.',
        };
      case 'server_error':
        return {
          title: 'Workspace Server Error',
          message: err.message,
          category: err.category,
          statusCode: err.statusCode,
          requestId: err.requestId,
          retryable: true,
          suggestion: 'Retry workspace initialization. If the error persists, share the Support Ref below.',
        };
      case 'config_error':
        return {
          title:
            err.statusCode === 404
              ? 'Workspace API Endpoint Not Found (HTTP 404)'
              : 'Workspace Configuration Error',
          message: err.message,
          category: err.category,
          statusCode: err.statusCode,
          requestId: err.requestId,
          retryable: false,
          suggestion:
            err.statusCode === 404
              ? 'The frontend loaded without a reachable /api backend route. Verify the full-stack Node server is running (npm start) and routing /api/* to Express.'
              : 'Verify workspace configuration or reset your local workspace token.',
        };
      default:
        return {
          title: 'Workspace Configuration or Request Error',
          message: err.message,
          category: err.category,
          statusCode: err.statusCode,
          requestId: err.requestId,
          retryable: false,
          suggestion: 'Verify workspace configuration or reset your local workspace token.',
        };
    }
  }

  return {
    title: 'Unable to Initialize Workspace',
    message: err instanceof Error ? err.message : 'Unable to connect to workspace server.',
    category: 'network',
    retryable: true,
    suggestion: 'Retry connecting to the workspace server.',
  };
}

export default function App() {
  const [activeSection, setActiveSection] = useState<NavSection>('overview');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    try {
      const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
      return saved === 'dark' ? 'dark' : 'light';
    } catch {
      return 'light';
    }
  });

  const [helpOpen, setHelpOpen] = useState(false);
  const [commandOpen, setCommandOpen] = useState(false);
  const [tourState, setTourState] = useState<TourSavedState>(() => loadTourState());

  const [initPhase, setInitPhase] = useState<InitPhase>('initializing');
  const [initRetryAttempt, setInitRetryAttempt] = useState<number>(0);
  const [initError, setInitError] = useState<InitErrorInfo | null>(null);
  const [workspaceNotice, setWorkspaceNotice] = useState<{
    variant: 'warning' | 'info';
    message: string;
    showKnowledgeAction?: boolean;
  } | null>(null);
  const bootstrapInFlightRef = useRef<Promise<void> | null>(null);
  const retryTimerRef = useRef<number | null>(null);
  const isMountedRef = useRef<boolean>(true);

  const [authStatus, setAuthStatus] = useState<AuthStatusPayload | null>(null);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authGateUser, setAuthGateUser] = useState('');
  const [authGatePass, setAuthGatePass] = useState('');
  const [authGateError, setAuthGateError] = useState<string | null>(null);

  const [workspaceId, setWorkspaceId] = useState<string>('');
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [status, setStatus] = useState<ProviderStatus | null>(null);
  const [latestBenchmark, setLatestBenchmark] = useState<BenchmarkReport | null>(null);
  const [benchmarkHistory, setBenchmarkHistory] = useState<BenchmarkReport[]>([]);
  const [activities, setActivities] = useState<ActivityEvent[]>([]);
  const [samplePrompts, setSamplePrompts] = useState<string[]>([]);
  const [evalQuestionCount, setEvalQuestionCount] = useState<number>(42);
  const [expandedEvalQuestionCount, setExpandedEvalQuestionCount] = useState<number>(100);

  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>('hybrid_reranked');
  const [turns, setTurns] = useState<ConversationTurn[]>([]);
  const [isAsking, setIsAsking] = useState(false);
  const [streamState, setStreamState] = useState<ActiveStreamState | null>(null);
  const [askError, setAskError] = useState<string | null>(null);
  const askAbortRef = useRef<AbortController | null>(null);

  const [isDocBusy, setIsDocBusy] = useState(false);
  const [isInspecting, setIsInspecting] = useState(false);
  const [isBenchmarking, setIsBenchmarking] = useState(false);
  const [isSavingSettings, setIsSavingSettings] = useState(false);

  const [hasInspectedCitation, setHasInspectedCitation] = useState(false);
  const [hasInspectedRetrieval, setHasInspectedRetrieval] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute('data-bs-theme', theme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore
    }
  }, [theme]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const { startTour } = useQuickTour({
    onNavigate: (sec) => {
      setMobileNavOpen(false);
      setActiveSection(sec);
    },
    onStateChange: setTourState,
  });

  const refreshAuthStatus = useCallback(async () => {
    try {
      const a = await ragApi.authStatus();
      setAuthStatus(a);
      return a;
    } catch {
      return null;
    }
  }, []);

  const clearPendingRetryTimer = useCallback(() => {
    if (retryTimerRef.current !== null) {
      window.clearTimeout(retryTimerRef.current);
      retryTimerRef.current = null;
    }
  }, []);

  const loadBootstrap = useCallback(
    async (options?: { attempt?: number; resetCapToken?: boolean }) => {
      if (bootstrapInFlightRef.current && (options?.attempt ?? 0) === 0 && !options?.resetCapToken) {
        return bootstrapInFlightRef.current;
      }

      clearPendingRetryTimer();
      const attempt = options?.attempt ?? 0;
      const currentWsId = getOrCreateWorkspaceId();

      if (options?.resetCapToken) {
        clearWorkspaceCapToken(currentWsId);
      }

      const execute = async () => {
        if (!isMountedRef.current) return;
        const hasSavedToken = Boolean(getWorkspaceCapToken(currentWsId));
        setInitRetryAttempt(attempt);
        setInitPhase(attempt > 0 ? 'retrying' : hasSavedToken ? 'restoring' : 'connecting');
        if (attempt === 0) {
          setInitError(null);
        }

        try {
          await refreshAuthStatus();
          const data = await ragApi.bootstrap();
          if (!isMountedRef.current) return;

          setWorkspaceId(data.workspaceId);
          setDocuments(data.documents);
          setSettings(data.settings);
          setRetrievalMode(data.settings.defaultRetrievalMode);
          setStatus(data.status);
          setLatestBenchmark(data.latestBenchmark);
          setBenchmarkHistory(
            data.benchmarkHistory ?? (data.latestBenchmark ? [data.latestBenchmark] : [])
          );
          setActivities(data.activities ?? []);
          setSamplePrompts(data.samplePrompts);
          setEvalQuestionCount(data.evalQuestionCount);
          if (data.expandedEvalQuestionCount) {
            setExpandedEvalQuestionCount(data.expandedEvalQuestionCount);
          }

          if (data.status.workspaceLifecycle?.state === 'DEGRADED' || !data.status.indexHealth.compatible) {
            setWorkspaceNotice({
              variant: 'warning',
              message:
                data.status.workspaceLifecycle?.message ||
                data.status.indexHealth.rebuildReason ||
                'Workspace index artifacts were quarantined or need rebuilding. Stored documents remain intact.',
              showKnowledgeAction: true,
            });
          } else if ((data.recoveredArtifacts?.length ?? 0) > 0) {
            setWorkspaceNotice({
              variant: 'info',
              message: `Recovered workspace index state cleanly (${data.recoveredArtifacts?.join(', ')}).`,
              showKnowledgeAction: false,
            });
          } else {
            setWorkspaceNotice(null);
          }

          setAuthModalOpen(false);
          setInitError(null);
          setInitRetryAttempt(0);
          setInitPhase('ready');
        } catch (err) {
          if (!isMountedRef.current) return;
          const classified = classifyInitError(err);
          setInitError(classified);

          if (classified.category === 'auth_required') {
            setAuthModalOpen(true);
            setInitPhase('permanent_failure');
            return;
          }

          if (classified.retryable && attempt < MAX_AUTO_INIT_RETRIES) {
            const delayMs = INIT_RETRY_DELAYS_MS[attempt] ?? 3200;
            setInitPhase('retrying');
            setInitRetryAttempt(attempt + 1);
            retryTimerRef.current = window.setTimeout(() => {
              retryTimerRef.current = null;
              void loadBootstrap({ attempt: attempt + 1 });
            }, delayMs);
            return;
          }

          setInitPhase(classified.retryable ? 'temporary_failure' : 'permanent_failure');
        }
      };

      const promise = execute().finally(() => {
        if (bootstrapInFlightRef.current === promise) {
          bootstrapInFlightRef.current = null;
        }
      });
      bootstrapInFlightRef.current = promise;
      return promise;
    },
    [clearPendingRetryTimer, refreshAuthStatus]
  );

  useEffect(() => {
    isMountedRef.current = true;
    void loadBootstrap({ attempt: 0 });
    return () => {
      isMountedRef.current = false;
      clearPendingRetryTimer();
    };
  }, [clearPendingRetryTimer, loadBootstrap]);

  const handleLoadSampleDocs = async (): Promise<IngestOutcomeClient[]> => {
    setIsDocBusy(true);
    try {
      const res = await ragApi.loadSampleDocs();
      setDocuments(res.documents);
      setStatus(res.status);
      if (res.activities) setActivities(res.activities);
      return res.outcomes;
    } finally {
      setIsDocBusy(false);
    }
  };

  const handleUploadFiles = async (files: File[]): Promise<IngestOutcomeClient[]> => {
    setIsDocBusy(true);
    try {
      const res = await ragApi.uploadDocuments(files);
      setDocuments(res.documents);
      setStatus(res.status);
      if (res.activities) setActivities(res.activities);
      return res.outcomes;
    } finally {
      setIsDocBusy(false);
    }
  };

  const handleReindexDocument = async (documentId: string) => {
    setIsDocBusy(true);
    try {
      const res = await ragApi.reindexDocument(documentId);
      setDocuments(res.documents);
      setStatus(res.status);
      if (res.activities) setActivities(res.activities);
    } finally {
      setIsDocBusy(false);
    }
  };

  const handleDeleteDocument = async (documentId: string) => {
    setIsDocBusy(true);
    try {
      const res = await ragApi.deleteDocument(documentId);
      setDocuments(res.documents);
      setStatus(res.status);
      if (res.activities) setActivities(res.activities);
    } finally {
      setIsDocBusy(false);
    }
  };

  const handleRebuildIndex = async () => {
    setIsDocBusy(true);
    try {
      const res = await ragApi.rebuildIndex();
      setDocuments(res.documents);
      setStatus(res.status);
      if (res.activities) setActivities(res.activities);
    } finally {
      setIsDocBusy(false);
    }
  };

  const handleStopAsk = () => {
    askAbortRef.current?.abort();
    askAbortRef.current = null;
    setIsAsking(false);
    setStreamState(null);
  };

  const handleAsk = async (question: string, selectedDocIds: string[]) => {
    askAbortRef.current?.abort();
    const controller = new AbortController();
    askAbortRef.current = controller;

    setIsAsking(true);
    setAskError(null);
    setStreamState({
      question,
      stage: 'searching',
      stageDetail: 'Initializing retrieval pipeline...',
      partialAnswer: '',
      sources: [],
      retrievalMode,
    });

    try {
      const historyPayload = turns.map((t) => ({
        question: t.question,
        answer: t.response.answer,
      }));

      let completedTurn: ConversationTurn | null = null;

      await ragApi.askStream(
        {
          question,
          retrievalMode,
          documentIds: selectedDocIds.length > 0 ? selectedDocIds : undefined,
          history: historyPayload,
          signal: controller.signal,
        },
        (evt) => {
          if (evt.type === 'stage') {
            setStreamState((prev) =>
              prev ? { ...prev, stage: evt.stage, stageDetail: evt.detail } : prev
            );
          } else if (evt.type === 'evidence') {
            setStreamState((prev) =>
              prev
                ? {
                    ...prev,
                    sources: evt.sources,
                    embeddingEngine: evt.embeddingEngine,
                    rerankerInfo: evt.rerankerInfo,
                    retrievalMs: evt.retrievalMs,
                    rerankingMs: evt.rerankingMs,
                  }
                : prev
            );
          } else if (evt.type === 'token') {
            setStreamState((prev) =>
              prev ? { ...prev, partialAnswer: prev.partialAnswer + evt.delta } : prev
            );
          } else if (evt.type === 'complete') {
            completedTurn = {
              id: `turn_${Date.now()}`,
              question,
              createdAt: new Date().toISOString(),
              response: evt.response,
            };
          } else if (evt.type === 'error') {
            setAskError(evt.message);
          }
        }
      );

      if (completedTurn) {
        setTurns((prev) => [...prev, completedTurn!]);
        ragApi
          .bootstrap()
          .then((b) => setActivities(b.activities ?? []))
          .catch(() => {});
      }
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setAskError(err instanceof Error ? err.message : 'Question answering failed.');
      }
    } finally {
      askAbortRef.current = null;
      setStreamState(null);
      setIsAsking(false);
    }
  };

  const handleEvaluateFaithfulness = async (
    turnId: string
  ): Promise<SemanticFaithfulnessResult> => {
    const target = turns.find((t) => t.id === turnId);
    if (!target) {
      throw new Error('Conversation turn not found.');
    }
    const result = await ragApi.evaluateFaithfulness({
      question: target.question,
      answer: target.response.answer,
      sources: target.response.sources,
      generationProviderLabel: target.response.generationProvider,
    });
    setTurns((prev) =>
      prev.map((t) =>
        t.id === turnId ? { ...t, response: { ...t.response, faithfulness: result } } : t
      )
    );
    return result;
  };

  const handleInspect = async (query: string): Promise<InspectionResponse> => {
    setIsInspecting(true);
    try {
      const res = await ragApi.inspect({ query });
      setHasInspectedRetrieval(true);
      return res;
    } finally {
      setIsInspecting(false);
    }
  };

  const handleRunBenchmark = async (
    includeGenerationEval: boolean,
    dataset: 'standard' | 'expanded' = 'standard'
  ) => {
    setIsBenchmarking(true);
    try {
      const res = await ragApi.runBenchmark(includeGenerationEval, dataset);
      setLatestBenchmark(res.report);
      if (res.benchmarkHistory) setBenchmarkHistory(res.benchmarkHistory);
      setDocuments(res.documents);
      setStatus(res.status);
      if (res.activities) setActivities(res.activities);
    } finally {
      setIsBenchmarking(false);
    }
  };

  const handleSaveSettings = async (next: Partial<AppSettings>) => {
    setIsSavingSettings(true);
    try {
      const res = await ragApi.updateSettings(next);
      setSettings(res.settings);
      setStatus(res.status);
    } finally {
      setIsSavingSettings(false);
    }
  };

  const handleExportBackup = async () => {
    const bundle = await ragApi.exportBackup();
    const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `hybrid_rag_backup_${workspaceId || 'workspace'}.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  const handleRestoreBackup = async (file: File) => {
    const text = await file.text();
    const bundle = JSON.parse(text);
    await ragApi.restoreBackup(bundle);
    await loadBootstrap();
  };

  const handleLogin = async (username: string, password: string) => {
    await ragApi.login({ username, password });
    await loadBootstrap();
  };

  const handleSetupAccount = async (username: string, password: string) => {
    await ragApi.setupAccount({ username, password });
    await loadBootstrap();
  };

  const handleLogout = async () => {
    await ragApi.logout();
    await loadBootstrap();
  };

  const handleRotateTokens = async () => {
    await ragApi.rotateToken();
    await refreshAuthStatus();
  };

  const onboarding: OnboardingProgress = useMemo(
    () => ({
      hasUploadedOrLoadedDocs: documents.length > 0,
      hasIndexedDocs:
        documents.some((d) => d.status === 'indexed' || d.status === 'warning') &&
        (status?.indexHealth.chunkCount ?? 0) > 0,
      hasAskedQuestion: turns.length > 0 || activities.some((a) => a.type === 'ask'),
      hasInspectedCitation,
      hasInspectedRetrieval,
      hasRunBenchmark: Boolean(latestBenchmark) || activities.some((a) => a.type === 'benchmark'),
    }),
    [documents, status, turns, activities, hasInspectedCitation, hasInspectedRetrieval, latestBenchmark]
  );

  const renderNavItems = (collapsed = false) => (
    <div className="d-flex flex-column gap-1">
      {NAV_GROUPS.map((group) => (
        <div key={group.label} className="mb-1">
          {!collapsed && <div className="copilot-nav-section-label">{group.label}</div>}
          <div className="d-flex flex-column gap-1 px-2">
            {group.items.map((item) => {
              const Icon = item.icon;
              const isActive = Boolean(item.section && activeSection === item.section);
              return (
                <button
                  key={item.id}
                  type="button"
                  title={collapsed ? item.label : undefined}
                  data-tour={item.tourAttr}
                  onClick={() => {
                    setMobileNavOpen(false);
                    if (item.section) {
                      setActiveSection(item.section);
                    } else if (item.action === 'tour') {
                      void startTour(0);
                    } else if (item.action === 'help') {
                      setHelpOpen(true);
                    }
                  }}
                  className={`copilot-nav-btn ${isActive ? 'is-active' : ''}`}
                >
                  <Icon size={17} className="flex-shrink-0" />
                  {!collapsed && <span className="text-truncate">{item.label}</span>}
                </button>
              );
            })}
          </div>
        </div>
      ))}
    </div>
  );

  return (
    <MotionConfig reducedMotion="user">
      <a href="#main-content" className="skip-to-main">
        Skip to main content
      </a>

      <div className="app-shell">
        {/* Desktop Sidebar */}
        <aside
          className={`copilot-sidebar d-none d-lg-flex ${sidebarCollapsed ? 'is-collapsed' : ''}`}
          aria-label="Primary Sidebar"
        >
          <div
            className="px-3 py-3 border-bottom d-flex align-items-center justify-content-between gap-2"
            style={{ borderColor: 'var(--rc-border)' }}
          >
            <div className="d-flex align-items-center gap-2 min-w-0">
              <div
                className="rounded-3 d-flex align-items-center justify-content-center flex-shrink-0"
                style={{ width: 34, height: 34, background: 'var(--rc-accent)', color: '#fff' }}
              >
                <BookOpenCheck size={18} />
              </div>
              {!sidebarCollapsed && (
                <div className="min-w-0">
                  <div className="fw-bold text-truncate" style={{ fontSize: '0.88rem', letterSpacing: '-0.01em' }}>
                    Hybrid RAG Copilot
                  </div>
                  <div className="text-truncate" style={{ fontSize: '0.7rem', color: 'var(--rc-text-muted)' }}>
                    Verifiable evidence
                  </div>
                </div>
              )}
            </div>
            <button
              type="button"
              className="btn btn-sm p-1 border-0"
              style={{ color: 'var(--rc-text-muted)' }}
              aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              onClick={() => setSidebarCollapsed((c) => !c)}
            >
              {sidebarCollapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
            </button>
          </div>

          <nav className="flex-grow-1 overflow-auto py-2" aria-label="Main Navigation">
            {renderNavItems(sidebarCollapsed)}
          </nav>

          {!sidebarCollapsed && status && (
            <div className="p-3 border-top" style={{ borderColor: 'var(--rc-border)', fontSize: '0.74rem' }}>
              <div className="fw-semibold mb-1">Workspace Status</div>
              <div className="font-mono tabular-nums" style={{ color: 'var(--rc-text-muted)' }}>
                {status.indexHealth.documentCount} docs · {status.indexHealth.chunkCount} chunks
              </div>
              <div className="d-flex align-items-center gap-1.5 mt-1 text-truncate" style={{ color: 'var(--rc-text-muted)' }}>
                <span className={`status-dot ${status.generationAvailable ? 'status-dot-teal' : 'status-dot-amber'}`} />
                <span className="text-truncate">
                  {status.generationAvailable ? status.activeLlmModel : 'Retrieval Only Mode'}
                </span>
              </div>
            </div>
          )}
        </aside>

        {/* Mobile Offcanvas Navigation */}
        <Offcanvas
          show={mobileNavOpen}
          onHide={() => setMobileNavOpen(false)}
          placement="start"
          style={{ width: '275px' }}
        >
          <Offcanvas.Header closeButton>
            <Offcanvas.Title className="fs-6 fw-bold d-flex align-items-center gap-2">
              <BookOpenCheck size={18} style={{ color: 'var(--rc-accent)' }} />
              <span>Hybrid RAG Copilot</span>
            </Offcanvas.Title>
          </Offcanvas.Header>
          <Offcanvas.Body className="p-0 py-2">
            {renderNavItems(false)}
          </Offcanvas.Body>
        </Offcanvas>

        {/* Main Workspace */}
        <div className="copilot-main">
          {/* Top Navigation Bar */}
          <header className="copilot-topbar px-3 px-lg-4 py-2.5 d-flex align-items-center justify-content-between gap-3">
            <div className="d-flex align-items-center gap-2 min-w-0">
              <button
                type="button"
                className="btn btn-sm btn-copilot-ghost d-lg-none p-1.5"
                aria-label="Open navigation menu"
                onClick={() => setMobileNavOpen(true)}
              >
                <Menu size={18} />
              </button>

              <nav aria-label="Breadcrumb" className="min-w-0">
                <ol className="breadcrumb mb-0 flex-nowrap" style={{ fontSize: '0.84rem' }}>
                  <li className="breadcrumb-item d-none d-sm-block" style={{ color: 'var(--rc-text-muted)' }}>
                    <button
                      type="button"
                      className="btn btn-link p-0 text-decoration-none"
                      style={{ color: 'var(--rc-text-muted)', fontSize: '0.84rem' }}
                      onClick={() => setActiveSection('overview')}
                    >
                      Workspace
                    </button>
                  </li>
                  <li className="breadcrumb-item active fw-semibold text-truncate" aria-current="page" style={{ color: 'var(--rc-text-primary)' }}>
                    {SECTION_LABELS[activeSection]}
                  </li>
                </ol>
              </nav>
            </div>

            <div className="d-flex align-items-center gap-2 flex-shrink-0">
              <button
                type="button"
                className="btn btn-sm btn-copilot-ghost d-inline-flex align-items-center gap-2"
                onClick={() => setCommandOpen(true)}
                aria-label="Open quick command search"
              >
                <Search size={14} />
                <span className="d-none d-md-inline" style={{ fontSize: '0.78rem', color: 'var(--rc-text-muted)' }}>
                  Search
                </span>
                <span className="copilot-kbd d-none d-md-inline">Ctrl+K</span>
              </button>

              {workspaceId && (
                <span
                  className="font-mono d-none d-xl-inline px-2 py-1 rounded-2 border"
                  style={{
                    fontSize: '0.72rem',
                    color: 'var(--rc-text-muted)',
                    background: 'var(--rc-surface-subtle)',
                    borderColor: 'var(--rc-border)',
                  }}
                >
                  {workspaceId}
                </span>
              )}

              <button
                type="button"
                className="btn btn-sm btn-copilot-ghost p-1.5"
                aria-label={theme === 'light' ? 'Switch to Dark Mode' : 'Switch to Light Mode'}
                title={theme === 'light' ? 'Switch to Dark Mode' : 'Switch to Light Mode'}
                onClick={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
              >
                {theme === 'light' ? <Moon size={16} /> : <Sun size={16} />}
              </button>

              <button
                type="button"
                className="btn btn-sm btn-copilot-ghost p-1.5 d-none d-sm-inline-flex"
                aria-label="Help and architecture documentation"
                title="Help & Docs"
                onClick={() => setHelpOpen(true)}
              >
                <HelpCircle size={16} />
              </button>
            </div>
          </header>

          {/* Main View Content */}
          <main id="main-content" className="copilot-content-wrap" data-tour="app-main">
            {tourState.status === 'unseen' && initPhase === 'ready' && !initError && (
              <Alert
                variant="light"
                className="copilot-card mb-4 p-3 d-flex flex-column flex-sm-row justify-content-between align-items-sm-center gap-2"
                style={{ borderColor: 'var(--rc-accent)' }}
              >
                <div className="d-flex align-items-center gap-2.5" style={{ fontSize: '0.84rem' }}>
                  <Compass size={18} style={{ color: 'var(--rc-accent)' }} className="flex-shrink-0" />
                  <span>
                    <strong>New here?</strong> Take the 9-step interactive tour across Knowledge Base, Grounded Answers, Retrieval Inspector, and Benchmarks.
                  </span>
                </div>
                <div className="d-flex gap-2 flex-shrink-0">
                  <Button
                    size="sm"
                    className="btn-copilot-primary"
                    onClick={() => void startTour(0)}
                  >
                    Start Tour
                  </Button>
                  <Button
                    size="sm"
                    className="btn-copilot-ghost"
                    onClick={() => {
                      const dismissed: TourSavedState = { status: 'dismissed', lastStepIndex: 0 };
                      saveTourState(dismissed);
                      setTourState(dismissed);
                    }}
                  >
                    Dismiss
                  </Button>
                </div>
              </Alert>
            )}

            {workspaceNotice && initPhase === 'ready' && (
              <Alert
                variant={workspaceNotice.variant}
                dismissible
                onClose={() => setWorkspaceNotice(null)}
                className="rounded-3 mb-4 py-2.5 px-3 d-flex flex-column flex-sm-row justify-content-between align-items-sm-center gap-2"
                style={{ fontSize: '0.83rem' }}
              >
                <div className="d-flex align-items-center gap-2">
                  <AlertTriangle size={16} className="flex-shrink-0" />
                  <span>{workspaceNotice.message}</span>
                </div>
                {workspaceNotice.showKnowledgeAction && (
                  <Button
                    size="sm"
                    variant="outline-warning"
                    onClick={() => setActiveSection('knowledge')}
                  >
                    Open Knowledge Base
                  </Button>
                )}
              </Alert>
            )}

            {initPhase === 'initializing' ||
            initPhase === 'connecting' ||
            initPhase === 'restoring' ||
            initPhase === 'recovering' ||
            initPhase === 'retrying' ? (
              <div className="copilot-card p-5 text-center d-flex flex-column align-items-center gap-2" style={{ fontSize: '0.88rem', color: 'var(--rc-text-muted)' }}>
                <Spinner animation="border" size="sm" />
                <div className="fw-medium" style={{ color: 'var(--rc-text-primary)' }}>
                  {initPhase === 'retrying'
                    ? `Reconnecting to workspace (retry ${initRetryAttempt} of ${MAX_AUTO_INIT_RETRIES})...`
                    : initPhase === 'restoring'
                      ? 'Restoring workspace session, document manifest, and dual indexes...'
                      : initPhase === 'recovering'
                        ? 'Recovering workspace artifacts safely...'
                        : 'Initializing workspace dual index and provider status...'}
                </div>
                {initError && initPhase === 'retrying' && (
                  <div style={{ fontSize: '0.78rem' }}>{initError.message}</div>
                )}
              </div>
            ) : initPhase === 'temporary_failure' || initPhase === 'permanent_failure' || !status || !settings ? (
              <Alert
                variant={initPhase === 'temporary_failure' ? 'warning' : 'danger'}
                className="rounded-3 p-4"
              >
                <div className="fw-semibold mb-1">
                  {initError?.title || 'Workspace Initialization Failed'}
                </div>
                <p className="mb-2" style={{ fontSize: '0.84rem' }}>
                  {initError?.message || 'Unable to establish workspace session with the server.'}
                </p>
                {initError?.suggestion && (
                  <p className="mb-3" style={{ fontSize: '0.8rem', opacity: 0.9 }}>
                    {initError.suggestion}
                  </p>
                )}
                {(initError?.requestId || workspaceId) && (
                  <div className="font-mono mb-3" style={{ fontSize: '0.74rem', opacity: 0.85 }}>
                    {initError?.requestId ? `Support Ref: ${initError.requestId}` : ''}
                    {initError?.requestId && workspaceId ? ' · ' : ''}
                    {workspaceId ? `Workspace: ${workspaceId}` : ''}
                  </div>
                )}
                <div className="d-flex flex-wrap gap-2">
                  <Button
                    size="sm"
                    variant={initPhase === 'temporary_failure' ? 'outline-dark' : 'outline-danger'}
                    className="d-inline-flex align-items-center gap-1.5"
                    onClick={() => void loadBootstrap({ attempt: 0 })}
                  >
                    <RefreshCw size={13} />
                    <span>Retry Connection</span>
                  </Button>
                  <Button
                    size="sm"
                    className="btn-copilot-ghost"
                    onClick={() => void loadBootstrap({ attempt: 0, resetCapToken: true })}
                  >
                    Refresh Session Token
                  </Button>
                  {initError?.category === 'proxy_interstitial' && (
                    <Button
                      size="sm"
                      className="btn-copilot-primary"
                      onClick={() => window.location.reload()}
                    >
                      Reload Page
                    </Button>
                  )}
                  {(authStatus?.authRequired || initError?.category === 'auth_required') && (
                    <Button size="sm" className="btn-copilot-primary" onClick={() => setAuthModalOpen(true)}>
                      Sign In
                    </Button>
                  )}
                </div>
              </Alert>
            ) : (
              <motion.div
                key={activeSection}
                initial={{ opacity: 0, y: 4 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.14 }}
              >
                <Suspense
                  fallback={
                    <div className="copilot-card p-5 text-center d-flex align-items-center justify-content-center gap-2" style={{ fontSize: '0.86rem', color: 'var(--rc-text-muted)' }}>
                      <Spinner animation="border" size="sm" />
                      <span>Loading view...</span>
                    </div>
                  }
                >
                  {activeSection === 'overview' && (
                    <OverviewView
                      documents={documents}
                      status={status}
                      latestBenchmark={latestBenchmark}
                      activities={activities}
                      onboarding={onboarding}
                      evalQuestionCount={evalQuestionCount}
                      isDocBusy={isDocBusy}
                      onNavigate={setActiveSection}
                      onLoadSampleDocs={async () => {
                        await handleLoadSampleDocs();
                      }}
                      onStartTour={() => void startTour(0)}
                    />
                  )}

                  {activeSection === 'ask' && (
                    <AskView
                      documents={documents}
                      status={status}
                      samplePrompts={samplePrompts}
                      turns={turns}
                      retrievalMode={retrievalMode}
                      onRetrievalModeChange={setRetrievalMode}
                      onAsk={handleAsk}
                      onStopAsk={handleStopAsk}
                      onClearConversation={() => setTurns([])}
                      onLoadSampleDocs={async () => {
                        await handleLoadSampleDocs();
                      }}
                      onNavigateToKnowledgeBase={() => setActiveSection('knowledge')}
                      onCitationInspected={() => setHasInspectedCitation(true)}
                      onEvaluateFaithfulness={handleEvaluateFaithfulness}
                      isAsking={isAsking}
                      streamState={streamState}
                      isLoadingSamples={isDocBusy}
                      errorMessage={askError}
                    />
                  )}

                  {activeSection === 'knowledge' && (
                    <KnowledgeBaseView
                      documents={documents}
                      status={status}
                      onUploadFiles={handleUploadFiles}
                      onLoadSampleDocs={handleLoadSampleDocs}
                      onReindexDocument={handleReindexDocument}
                      onDeleteDocument={handleDeleteDocument}
                      onRebuildIndex={handleRebuildIndex}
                      isBusy={isDocBusy}
                    />
                  )}

                  {activeSection === 'inspector' && (
                    <RetrievalInspectorView
                      documents={documents}
                      onInspect={handleInspect}
                      isInspecting={isInspecting}
                      onInspected={() => setHasInspectedRetrieval(true)}
                    />
                  )}

                  {activeSection === 'evaluation' && (
                    <EvaluationView
                      report={latestBenchmark}
                      benchmarkHistory={benchmarkHistory}
                      status={status}
                      evalQuestionCount={evalQuestionCount}
                      expandedEvalQuestionCount={expandedEvalQuestionCount}
                      onRunBenchmark={handleRunBenchmark}
                      isRunning={isBenchmarking}
                    />
                  )}

                  {activeSection === 'settings' && (
                    <SettingsView
                      workspaceId={workspaceId}
                      settings={settings}
                      status={status}
                      theme={theme}
                      authStatus={authStatus}
                      onThemeChange={setTheme}
                      onSaveSettings={handleSaveSettings}
                      onRebuildIndex={handleRebuildIndex}
                      onReplayTour={() => void startTour(0)}
                      onExportBackup={handleExportBackup}
                      onRestoreBackup={handleRestoreBackup}
                      onLogin={handleLogin}
                      onSetupAccount={handleSetupAccount}
                      onLogout={handleLogout}
                      onRotateTokens={handleRotateTokens}
                      isSaving={isSavingSettings}
                    />
                  )}
                </Suspense>
              </motion.div>
            )}
          </main>
        </div>
      </div>

      {/* Authentication Gate Modal when AUTH_REQUIRED=true */}
      <Modal show={authModalOpen} onHide={() => setAuthModalOpen(false)} centered>
        <Modal.Header closeButton>
          <Modal.Title className="fs-6 fw-bold d-flex align-items-center gap-2">
            <Lock size={16} style={{ color: 'var(--rc-accent)' }} />
            <span>Workspace Authentication Required</span>
          </Modal.Title>
        </Modal.Header>
        <Modal.Body>
          {authGateError && (
            <Alert variant="danger" className="py-2 px-3" style={{ fontSize: '0.8rem' }}>
              {authGateError}
            </Alert>
          )}
          <Form.Group className="mb-2">
            <Form.Label style={{ fontSize: '0.82rem' }}>Username</Form.Label>
            <Form.Control
              value={authGateUser}
              onChange={(e) => setAuthGateUser(e.target.value)}
              placeholder="Enter username"
            />
          </Form.Group>
          <Form.Group>
            <Form.Label style={{ fontSize: '0.82rem' }}>Password</Form.Label>
            <Form.Control
              type="password"
              value={authGatePass}
              onChange={(e) => setAuthGatePass(e.target.value)}
              placeholder="Minimum 8 characters"
            />
          </Form.Group>
        </Modal.Body>
        <Modal.Footer>
          <Button
            className="btn-copilot-ghost"
            onClick={async () => {
              setAuthGateError(null);
              try {
                await handleSetupAccount(authGateUser, authGatePass);
              } catch (err) {
                setAuthGateError(err instanceof Error ? err.message : 'Account setup failed.');
              }
            }}
          >
            Create Account
          </Button>
          <Button
            className="btn-copilot-primary"
            onClick={async () => {
              setAuthGateError(null);
              try {
                await handleLogin(authGateUser, authGatePass);
              } catch (err) {
                setAuthGateError(err instanceof Error ? err.message : 'Sign-in failed.');
              }
            }}
          >
            Sign In
          </Button>
        </Modal.Footer>
      </Modal>

      <Suspense fallback={null}>
        {helpOpen && (
          <HelpModal
            show={helpOpen}
            onHide={() => setHelpOpen(false)}
            onStartTour={() => void startTour(0)}
          />
        )}

        {commandOpen && (
          <CommandSearchModal
            show={commandOpen}
            onHide={() => setCommandOpen(false)}
            theme={theme}
            onNavigate={setActiveSection}
            onToggleTheme={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
            onStartTour={() => void startTour(0)}
            onOpenHelp={() => setHelpOpen(true)}
            onLoadSampleDocs={() => void handleLoadSampleDocs()}
          />
        )}
      </Suspense>
    </MotionConfig>
  );
}
