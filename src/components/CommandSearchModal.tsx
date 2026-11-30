import {
  BarChart3,
  Compass,
  Database,
  HelpCircle,
  Home,
  MessageSquareText,
  Moon,
  Search,
  SearchCode,
  Settings,
  Sun,
} from 'lucide-react';
import React, { useMemo, useState } from 'react';
import { Form, InputGroup, Modal } from 'react-bootstrap';
import { NavSection } from './OverviewView';

interface CommandSearchModalProps {
  show: boolean;
  onHide: () => void;
  theme: 'light' | 'dark';
  onNavigate: (section: NavSection) => void;
  onToggleTheme: () => void;
  onStartTour: () => void;
  onOpenHelp: () => void;
  onLoadSampleDocs: () => void;
}

export function CommandSearchModal({
  show,
  onHide,
  theme,
  onNavigate,
  onToggleTheme,
  onStartTour,
  onOpenHelp,
  onLoadSampleDocs,
}: CommandSearchModalProps) {
  const [query, setQuery] = useState('');

  const actions = useMemo(
    () => [
      { id: 'nav-overview', label: 'Go to Overview Dashboard', category: 'Navigation', icon: Home, run: () => onNavigate('overview') },
      { id: 'nav-ask', label: 'Go to Ask Documents', category: 'Navigation', icon: MessageSquareText, run: () => onNavigate('ask') },
      { id: 'nav-knowledge', label: 'Go to Knowledge Base', category: 'Navigation', icon: Database, run: () => onNavigate('knowledge') },
      { id: 'nav-inspector', label: 'Go to Retrieval Inspector', category: 'Navigation', icon: SearchCode, run: () => onNavigate('inspector') },
      { id: 'nav-evaluation', label: 'Go to Evaluation & Benchmarks', category: 'Navigation', icon: BarChart3, run: () => onNavigate('evaluation') },
      { id: 'nav-settings', label: 'Go to Settings', category: 'Navigation', icon: Settings, run: () => onNavigate('settings') },
      { id: 'act-tour', label: 'Start Interactive Quick Tour (9 steps)', category: 'Support', icon: Compass, run: onStartTour },
      { id: 'act-help', label: 'Open Help & Architecture Documentation', category: 'Support', icon: HelpCircle, run: onOpenHelp },
      { id: 'act-samples', label: 'Load Sample Engineering & Policy Corpus', category: 'Action', icon: Database, run: onLoadSampleDocs },
      {
        id: 'act-theme',
        label: `Switch to ${theme === 'light' ? 'Dark' : 'Light'} Mode`,
        category: 'Preferences',
        icon: theme === 'light' ? Moon : Sun,
        run: onToggleTheme,
      },
    ],
    [theme, onNavigate, onStartTour, onOpenHelp, onLoadSampleDocs, onToggleTheme]
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions;
    return actions.filter(
      (a) => a.label.toLowerCase().includes(q) || a.category.toLowerCase().includes(q)
    );
  }, [actions, query]);

  return (
    <Modal
      show={show}
      onHide={() => {
        setQuery('');
        onHide();
      }}
      centered
      aria-label="Command search palette"
    >
      <Modal.Body className="p-3">
        <InputGroup className="mb-3">
          <InputGroup.Text style={{ background: 'var(--rc-surface-subtle)', borderColor: 'var(--rc-border)' }}>
            <Search size={15} />
          </InputGroup.Text>
          <Form.Control
            autoFocus
            type="search"
            placeholder="Jump to view, action, or preference..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && filtered.length > 0) {
                e.preventDefault();
                filtered[0].run();
                setQuery('');
                onHide();
              }
            }}
          />
        </InputGroup>

        <div className="d-flex flex-column gap-1" style={{ maxHeight: '320px', overflowY: 'auto' }}>
          {filtered.length === 0 ? (
            <div className="py-3 text-center" style={{ fontSize: '0.84rem', color: 'var(--rc-text-muted)' }}>
              No matching commands.
            </div>
          ) : (
            filtered.map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.id}
                  type="button"
                  className="btn text-start px-3 py-2 rounded-3 d-flex align-items-center justify-content-between gap-2"
                  style={{
                    background: 'transparent',
                    color: 'var(--rc-text-primary)',
                    fontSize: '0.84rem',
                    border: 'none',
                  }}
                  onClick={() => {
                    item.run();
                    setQuery('');
                    onHide();
                  }}
                >
                  <span className="d-inline-flex align-items-center gap-2">
                    <Icon size={15} style={{ color: 'var(--rc-accent)' }} />
                    <span>{item.label}</span>
                  </span>
                  <span className="font-mono" style={{ fontSize: '0.72rem', color: 'var(--rc-text-muted)' }}>
                    {item.category}
                  </span>
                </button>
              );
            })
          )}
        </div>
      </Modal.Body>
    </Modal>
  );
}
