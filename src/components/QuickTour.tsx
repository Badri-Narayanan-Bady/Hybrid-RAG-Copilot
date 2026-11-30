import type { Driver, DriveStep } from 'driver.js';
import { useCallback, useEffect, useRef } from 'react';
import { NavSection } from './OverviewView';

export const TOUR_STORAGE_KEY = 'hybrid_rag_tour_state_v1';

export interface TourSavedState {
  status: 'unseen' | 'completed' | 'dismissed' | 'in_progress';
  lastStepIndex: number;
}

export function loadTourState(): TourSavedState {
  try {
    const raw = window.localStorage.getItem(TOUR_STORAGE_KEY);
    if (!raw) return { status: 'unseen', lastStepIndex: 0 };
    const parsed = JSON.parse(raw) as Partial<TourSavedState>;
    return {
      status: parsed.status ?? 'unseen',
      lastStepIndex: typeof parsed.lastStepIndex === 'number' ? parsed.lastStepIndex : 0,
    };
  } catch {
    return { status: 'unseen', lastStepIndex: 0 };
  }
}

export function saveTourState(state: TourSavedState): void {
  try {
    window.localStorage.setItem(TOUR_STORAGE_KEY, JSON.stringify(state));
  } catch {
    // ignore storage errors
  }
}

interface TourRouteStep {
  section: NavSection;
  selector: string;
  title: string;
  description: string;
  side?: 'top' | 'bottom' | 'left' | 'right';
}

const TOUR_STEPS: TourRouteStep[] = [
  {
    section: 'overview',
    selector: '[data-tour="overview-hero"]',
    title: '1. Welcome to Hybrid RAG Copilot',
    description:
      'Your evidence-grounded workspace for technical manuals and policy documents. Answers are backed by dual retrieval and verifiable inline citations.',
    side: 'bottom',
  },
  {
    section: 'overview',
    selector: '[data-tour="nav-knowledge"]',
    title: '2. Navigate to Knowledge Base',
    description:
      'Next we step into your Knowledge Base, where PDF and Markdown files are parsed, structure-chunked, and dual-indexed.',
    side: 'right',
  },
  {
    section: 'knowledge',
    selector: '[data-tour="upload-zone"]',
    title: '3. Upload Documents or Load Samples',
    description:
      'Drag and drop PDF/Markdown manuals here, or load the built-in 3-document engineering and policy corpus with SHA-256 deduplication.',
    side: 'bottom',
  },
  {
    section: 'knowledge',
    selector: '[data-tour="indexing-pipeline"]',
    title: '4. 8-Stage Indexing & Vector Health',
    description:
      'Every document passes through structure-aware chunking, model-isolated dense vectorization, and Okapi BM25 sparse indexing.',
    side: 'left',
  },
  {
    section: 'ask',
    selector: '[data-tour="nav-ask"]',
    title: '5. Ask Documents Workspace',
    description:
      'Use Ask Documents to stream grounded answers using Hybrid + Rerank, Hybrid RRF, Dense Vector, or Sparse BM25.',
    side: 'right',
  },
  {
    section: 'ask',
    selector: '[data-tour="answer-citations"]',
    title: '6. Grounded Answers & Clickable Citations',
    description:
      'Submit a question here. Inline [S1] markers link directly to exact source passages, document sections, and page numbers — or trigger abstention when evidence is absent.',
    side: 'top',
  },
  {
    section: 'inspector',
    selector: '[data-tour="inspector-workbench"]',
    title: '7. 4-Stage Retrieval Inspector',
    description:
      'Trace Dense cosine scores, BM25 matched technical tokens, RRF (k=60) fusion, and neural cross-encoder rank movements step by step.',
    side: 'bottom',
  },
  {
    section: 'evaluation',
    selector: '[data-tour="evaluation-dashboard"]',
    title: '8. Reproducible Evaluation & Benchmarks',
    description:
      'Run the comparative benchmark suites (42-question core or 100-question expanded) across all 4 retrieval modes, inspect Recall@K, MRR, and nDCG, and export JSON or CSV reports.',
    side: 'bottom',
  },
  {
    section: 'settings',
    selector: '[data-tour="settings-panel"]',
    title: '9. Settings, Backups & Tour Replay',
    description:
      'Inspect live provider diagnostics, configure retrieval parameters, export/restore verified workspace backups, switch Light/Dark themes, or replay this tour anytime.',
    side: 'top',
  },
];

async function waitForVisibleElement(selector: string, timeoutMs = 1500): Promise<Element | null> {
  const start = performance.now();
  while (performance.now() - start < timeoutMs) {
    const el = document.querySelector(selector);
    if (el) {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        return el;
      }
    }
    await new Promise((r) => setTimeout(r, 40));
  }
  return document.querySelector(selector);
}

export function useQuickTour(params: {
  onNavigate: (section: NavSection) => void;
  onStateChange?: (state: TourSavedState) => void;
}) {
  const driverRef = useRef<Driver | null>(null);
  const { onNavigate, onStateChange } = params;

  const stopTour = useCallback(() => {
    if (driverRef.current) {
      driverRef.current.destroy();
      driverRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      stopTour();
    };
  }, [stopTour]);

  const startTour = useCallback(
    async (startIndex = 0) => {
      stopTour();
      const { driver } = await import('driver.js');
      const clampedStart = Math.max(0, Math.min(TOUR_STEPS.length - 1, startIndex));

      const reducedMotion =
        typeof window !== 'undefined' &&
        window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

      onNavigate(TOUR_STEPS[clampedStart].section);
      await waitForVisibleElement(TOUR_STEPS[clampedStart].selector);

      let isMoving = false;
      const moveToStep = async (targetIdx: number) => {
        if (isMoving || targetIdx < 0 || targetIdx >= TOUR_STEPS.length) return;
        isMoving = true;
        try {
          const stepMeta = TOUR_STEPS[targetIdx];
          onNavigate(stepMeta.section);
          await new Promise((r) => requestAnimationFrame(() => r(undefined)));
          await waitForVisibleElement(stepMeta.selector);
          saveTourState({ status: 'in_progress', lastStepIndex: targetIdx });
          onStateChange?.({ status: 'in_progress', lastStepIndex: targetIdx });
          driverRef.current?.moveTo(targetIdx);
        } finally {
          isMoving = false;
        }
      };

      const steps: DriveStep[] = TOUR_STEPS.map((step, idx) => ({
        element: () =>
          document.querySelector(step.selector) ??
          document.querySelector('[data-tour="app-main"]') ??
          document.body,
        popover: {
          title: step.title,
          description: step.description,
          side: step.side ?? 'bottom',
          align: 'start',
          onNextClick: () => {
            if (isMoving) return;
            if (idx === TOUR_STEPS.length - 1) {
              const doneState: TourSavedState = { status: 'completed', lastStepIndex: idx };
              saveTourState(doneState);
              onStateChange?.(doneState);
              driverRef.current?.destroy();
              driverRef.current = null;
              return;
            }
            void moveToStep(idx + 1);
          },
          onPrevClick: () => {
            if (isMoving) return;
            if (idx > 0) {
              void moveToStep(idx - 1);
            }
          },
          onCloseClick: () => {
            const dismissedState: TourSavedState = { status: 'dismissed', lastStepIndex: idx };
            saveTourState(dismissedState);
            onStateChange?.(dismissedState);
            driverRef.current?.destroy();
            driverRef.current = null;
          },
        },
      }));

      const drv = driver({
        showProgress: true,
        animate: !reducedMotion,
        allowClose: true,
        overlayOpacity: 0.45,
        stagePadding: 8,
        stageRadius: 12,
        popoverClass: 'copilot-tour-popover',
        nextBtnText: 'Next',
        prevBtnText: 'Back',
        doneBtnText: 'Finish',
        steps,
        onDestroyed: () => {
          driverRef.current = null;
        },
      });

      driverRef.current = drv;
      saveTourState({ status: 'in_progress', lastStepIndex: clampedStart });
      onStateChange?.({ status: 'in_progress', lastStepIndex: clampedStart });
      drv.drive(clampedStart);
    },
    [onNavigate, onStateChange, stopTour]
  );

  return { startTour, stopTour };
}
