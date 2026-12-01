import {
  Activity,
  ArrowRight,
  BarChart3,
  Check,
  ChevronRight,
  CircleDot,
  Clock3,
  GitBranch,
  History,
  Radio,
  ShieldCheck,
  Sparkles,
  Workflow,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import { useEffect, useState } from 'react';

import { fetchHealth } from './lib/api';
import type { HealthResponse } from './types/neuroroute';
import SavingsTicker from './components/SavingsTicker';

type PanelId = 'live' | 'adversarial' | 'pareto' | 'replay';
type ConnectionState = 'checking' | 'connected' | 'offline';

interface TabDefinition {
  id: PanelId;
  label: string;
  icon: LucideIcon;
}

const tabs: TabDefinition[] = [
  { id: 'live', label: 'Live Mission Control', icon: Activity },
  { id: 'adversarial', label: 'Adversarial Escalation', icon: ShieldCheck },
  { id: 'pareto', label: 'Pareto Frontier', icon: BarChart3 },
  { id: 'replay', label: 'Replay & Audit Log', icon: History },
];

const placeholders: Record<
  Exclude<PanelId, 'live'>,
  { eyebrow: string; title: string; description: string; checkpoint: string; icon: LucideIcon }
> = {
  adversarial: {
    eyebrow: 'VERIFICATION WORKBENCH',
    title: 'Adversarial escalation',
    description:
      'A dedicated space for stress prompts, independent verification, and visible one-hop rescue traces.',
    checkpoint: 'CP-22',
    icon: ShieldCheck,
  },
  pareto: {
    eyebrow: 'COST · QUALITY · LATENCY',
    title: 'Pareto frontier',
    description:
      'Compare routing strategies across measured quality, response time, and spend without hiding the trade-offs.',
    checkpoint: 'CP-21',
    icon: BarChart3,
  },
  replay: {
    eyebrow: 'TRACE ARCHIVE',
    title: 'Replay & audit log',
    description:
      'Search persisted runs, inspect node-level usage, and revisit the exact answer and route decisions.',
    checkpoint: 'CP-21',
    icon: History,
  },
};

function BackendIndicator({
  state,
  health,
}: {
  state: ConnectionState;
  health: HealthResponse | null;
}) {
  const label =
    state === 'connected'
      ? 'Backend connected'
      : state === 'checking'
        ? 'Connecting'
        : 'Backend offline';
  const dotClass =
    state === 'connected'
      ? 'bg-[var(--accent-cyan)] shadow-[0_0_10px_rgba(80,227,194,0.55)]'
      : state === 'checking'
        ? 'bg-[var(--accent-amber)]'
        : 'bg-[var(--accent-crimson)]';

  return (
    <div
      aria-live="polite"
      className="flex items-center gap-2 rounded-[6px] border border-[var(--hairline)] bg-white/[0.025] px-2.5 py-1.5"
      title={
        health
          ? `${health.project} · ${health.location}`
          : 'The API will reconnect automatically when available.'
      }
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dotClass} ${state === 'connected' ? 'status-pulse' : ''}`} />
      <span className="text-[11px] font-medium text-[var(--ink-secondary)]">
        {label}
      </span>
    </div>
  );
}

function StageLabel({
  number,
  checkpoint,
  title,
}: {
  number: string;
  checkpoint: string;
  title: string;
}) {
  return (
    <div className="flex items-center justify-between gap-3">
      <div className="flex items-center gap-2.5">
        <span className="technical text-[10px] text-[var(--ink-muted)]">{number}</span>
        <h2 className="text-[13px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
          {title}
        </h2>
      </div>
      <span className="technical rounded-[6px] border border-[var(--hairline)] px-1.5 py-1 text-[9px] text-[var(--ink-muted)]">
        {checkpoint}
      </span>
    </div>
  );
}

function LiveMissionControl() {
  const graphNodes = [
    { title: 'Request intake', kind: 'INPUT', icon: Radio },
    { title: 'Capability estimate', kind: 'ROUTER', icon: Sparkles },
    { title: 'Generation', kind: 'MODEL', icon: Activity },
    { title: 'Confidence gate', kind: 'VERIFY', icon: ShieldCheck },
    { title: 'Final response', kind: 'OUTPUT', icon: Check },
  ];

  return (
    <section
      aria-label="Live mission control stages"
      className="grid grid-cols-1 gap-3 lg:grid-cols-12 lg:gap-4"
    >
      <div className="space-y-3 lg:col-span-5">
        <article className="geist-glass rounded-[12px] p-4 sm:p-5">
          <StageLabel number="01" checkpoint="CP-17" title="Request composer" />
          <div className="mt-5 rounded-[8px] border border-[var(--hairline)] bg-black/35 p-4">
            <div className="flex items-center justify-between">
              <span className="technical text-[9px] uppercase tracking-[0.12em] text-[var(--ink-muted)]">
                Prompt ingress
              </span>
              <span className="technical text-[9px] text-[var(--ink-muted)]">
                0 / 8,000
              </span>
            </div>
            <p className="mt-5 max-w-sm text-[13px] leading-6 text-[var(--ink-secondary)]">
              The request composer and live routing controls will appear here.
            </p>
            <div className="mt-6 flex items-center justify-between border-t border-[var(--hairline)] pt-3">
              <span className="technical text-[10px] text-[var(--ink-muted)]">
                tau · cost ceiling · media
              </span>
              <button
                type="button"
                disabled
                className="inline-flex items-center gap-2 rounded-[6px] bg-[#ededed] px-3 py-2 text-[11px] font-medium text-[#0a0a0a] opacity-45"
              >
                Run request <ArrowRight aria-hidden="true" size={13} />
              </button>
            </div>
          </div>
          <div className="mt-3 flex items-start gap-2 text-[11px] leading-5 text-[var(--ink-muted)]">
            <CircleDot aria-hidden="true" size={13} className="mt-0.5 shrink-0" />
            <span>Control surface reserved for the next checkpoint.</span>
          </div>
        </article>

        <article className="geist-glass rounded-[12px] p-4 sm:p-5">
          <StageLabel number="02" checkpoint="CP-17" title="Route preview" />
          <div className="mt-5 flex min-h-36 flex-col items-center justify-center rounded-[8px] border border-dashed border-[var(--hairline-strong)] bg-black/20 px-5 text-center">
            <GitBranch aria-hidden="true" size={18} className="text-[var(--ink-muted)]" />
            <p className="mt-3 text-[12px] font-medium text-[var(--ink-secondary)]">
              Routing intelligence, ready to inspect
            </p>
            <p className="mt-1 max-w-xs text-[11px] leading-5 text-[var(--ink-muted)]">
              Capability scores, shortfall margin, and the Eco / Bal / Perf ladder will render here.
            </p>
          </div>
        </article>
      </div>

      <div className="space-y-3 lg:col-span-7">
        <article className="geist-glass rounded-[12px] p-4 sm:p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <StageLabel number="03" checkpoint="CP-18" title="Execution topology" />
            <span className="technical inline-flex items-center gap-1.5 rounded-[6px] border border-[var(--hairline)] px-2 py-1 text-[9px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
              <span className="h-1.5 w-1.5 rounded-full bg-[var(--ink-muted)]" />
              Awaiting stream
            </span>
          </div>

          <div className="hairline-grid relative mt-5 flex min-h-[310px] flex-col justify-center overflow-hidden rounded-[8px] border border-[var(--hairline)] bg-black/25 p-4 sm:p-6">
            <div className="pointer-events-none absolute inset-x-10 top-1/2 hidden h-px -translate-y-1/2 bg-gradient-to-r from-transparent via-white/15 to-transparent lg:block" />
            <div className="relative grid gap-2 sm:grid-cols-2 lg:grid-cols-5">
              {graphNodes.map(({ title, kind, icon: Icon }, index) => (
                <div
                  key={kind}
                  className="rounded-[8px] border border-[var(--hairline)] bg-[#0b0b0b]/90 p-3"
                >
                  <div className="flex items-center justify-between gap-2">
                    <Icon
                      aria-hidden="true"
                      size={14}
                      className={index === 0 ? 'text-[var(--accent-blue)]' : 'text-[var(--ink-muted)]'}
                    />
                    <span className="technical text-[8px] tracking-[0.08em] text-[var(--ink-muted)]">
                      {kind}
                    </span>
                  </div>
                  <p className="mt-3 text-[11px] font-medium leading-4 text-[var(--ink-secondary)]">
                    {title}
                  </p>
                  <p className="technical mt-2 text-[8px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
                    Not started
                  </p>
                </div>
              ))}
            </div>
            <div className="relative mx-auto mt-7 flex w-fit items-center gap-2 rounded-[6px] border border-[var(--hairline)] bg-black/60 px-3 py-2">
              <Workflow aria-hidden="true" size={13} className="text-[var(--accent-cyan)]" />
              <span className="technical text-[9px] text-[var(--ink-secondary)]">
                DAG stream surface · CP-18
              </span>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
            <p className="text-[11px] text-[var(--ink-muted)]">
              Live node state and token deltas will populate this canvas.
            </p>
            <div className="flex items-center gap-3">
              <span className="technical text-[9px] text-[var(--ink-muted)]">
                0 NODES
              </span>
              <span className="h-3 w-px bg-[var(--hairline-strong)]" />
              <span className="technical text-[9px] text-[var(--ink-muted)]">
                0 TOKENS
              </span>
            </div>
          </div>
        </article>

        <article className="geist-glass rounded-[12px] p-4 sm:p-5">
          <StageLabel number="04" checkpoint="CP-19" title="Stream events" />
          <div className="mt-4 flex min-h-16 items-center gap-3 rounded-[8px] border border-[var(--hairline)] bg-black/25 px-4">
            <Clock3 aria-hidden="true" size={14} className="text-[var(--ink-muted)]" />
            <p className="text-[11px] text-[var(--ink-muted)]">
              The event timeline is idle until a request is submitted.
            </p>
            <span className="technical ml-auto text-[9px] text-[var(--ink-muted)]">
              SSE · READY
            </span>
          </div>
        </article>
      </div>
    </section>
  );
}

function UpcomingPanel({
  panel,
}: {
  panel: Exclude<PanelId, 'live'>;
}) {
  const content = placeholders[panel];
  const Icon = content.icon;

  return (
    <section className="geist-glass relative min-h-[420px] overflow-hidden rounded-[12px] p-6 sm:p-10">
      <div className="pointer-events-none absolute -right-10 -top-20 h-64 w-64 rounded-full border border-white/[0.04]" />
      <div className="pointer-events-none absolute -right-2 -top-12 h-48 w-48 rounded-full border border-white/[0.04]" />
      <div className="relative flex min-h-[340px] flex-col justify-between">
        <div>
          <div className="flex h-10 w-10 items-center justify-center rounded-[8px] border border-[var(--hairline-strong)] bg-white/[0.035]">
            <Icon aria-hidden="true" size={17} className="text-[var(--accent-cyan)]" />
          </div>
          <p className="technical mt-8 text-[10px] uppercase tracking-[0.16em] text-[var(--ink-muted)]">
            {content.eyebrow}
          </p>
          <h2 className="mt-3 max-w-2xl text-3xl font-semibold tracking-[-0.04em] text-[var(--ink-primary)] sm:text-4xl">
            {content.title}
          </h2>
          <p className="mt-4 max-w-xl text-[13px] leading-6 text-[var(--ink-secondary)]">
            {content.description}
          </p>
        </div>
        <div className="flex flex-wrap items-center justify-between gap-4 border-t border-[var(--hairline)] pt-5">
          <span className="technical text-[10px] uppercase tracking-[0.12em] text-[var(--ink-muted)]">
            Interface slot reserved
          </span>
          <span className="technical rounded-[6px] border border-[var(--hairline)] px-2 py-1.5 text-[10px] text-[var(--ink-secondary)]">
            {content.checkpoint} · UPCOMING
          </span>
        </div>
      </div>
    </section>
  );
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [connection, setConnection] = useState<ConnectionState>('checking');
  const [activePanel, setActivePanel] = useState<PanelId>('live');

  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;

    const refreshHealth = async (): Promise<void> => {
      try {
        const result = await fetchHealth(controller.signal);
        setHealth(result);
        setConnection('connected');
      } catch {
        if (!controller.signal.aborted) {
          setConnection('offline');
        }
      } finally {
        if (!controller.signal.aborted) {
          timer = window.setTimeout(() => {
            void refreshHealth();
          }, 15_000);
        }
      }
    };

    void refreshHealth();
    return () => {
      controller.abort();
      if (timer !== undefined) {
        window.clearTimeout(timer);
      }
    };
  }, []);

  return (
    <div className="relative min-h-screen overflow-hidden bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      <div aria-hidden="true" className="mesh-atmosphere" />
      <header className="sticky top-0 z-30 border-b border-[var(--hairline)] bg-black/75 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-[1600px] items-center gap-3 px-4 sm:px-6 lg:px-8">
          <div className="flex h-8 w-8 items-center justify-center rounded-[6px] border border-[var(--hairline-strong)] bg-white/[0.045]">
            <Workflow aria-hidden="true" size={16} className="text-[var(--ink-primary)]" />
          </div>
          <div className="flex items-baseline gap-2.5">
            <span className="text-[15px] font-semibold tracking-[-0.03em] text-[var(--ink-primary)]">
              NeuroRoute
            </span>
            <span className="technical hidden text-[9px] uppercase tracking-[0.12em] text-[var(--ink-muted)] sm:inline">
              Mission Control
            </span>
          </div>
          <span className="technical ml-1 rounded-[6px] border border-[var(--hairline)] px-1.5 py-1 text-[9px] text-[var(--ink-muted)]">
            SNH-AI-02
          </span>
          <div className="ml-auto">
            <BackendIndicator state={connection} health={health} />
          </div>
        </div>
        <div className="border-t border-[var(--hairline)] bg-[#050505]/80">
          <div className="mx-auto max-w-[1600px] px-4 sm:px-6 lg:px-8">
            <SavingsTicker />
          </div>
        </div>
      </header>

      <main className="relative mx-auto max-w-[1600px] px-4 pb-12 pt-8 sm:px-6 sm:pt-10 lg:px-8">
        <div className="mb-7 flex flex-wrap items-end justify-between gap-5">
          <div>
            <div className="technical flex items-center gap-2 text-[10px] uppercase tracking-[0.16em] text-[var(--accent-cyan)]">
              <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent-cyan)]" />
              Routing systems · operational shell
            </div>
            <h1 className="mt-3 text-[32px] font-semibold leading-tight tracking-[-0.04em] text-[var(--ink-primary)] sm:text-[38px]">
              {activePanel === 'live'
                ? 'Live mission control'
                : placeholders[activePanel].title}
            </h1>
            <p className="mt-2 max-w-2xl text-[13px] leading-6 text-[var(--ink-secondary)]">
              Orchestrate model selection, verification, and spend from one live surface.
            </p>
          </div>
          <div className="technical flex items-center gap-2 rounded-[6px] border border-[var(--hairline)] bg-white/[0.025] px-2.5 py-2 text-[9px] uppercase tracking-[0.1em] text-[var(--ink-muted)]">
            <CircleDot aria-hidden="true" size={12} />
            Vertex AI · global
          </div>
        </div>

        <nav
          aria-label="Mission control sections"
          className="mb-4 flex w-full max-w-full gap-1 overflow-x-auto rounded-[8px] border border-[var(--hairline)] bg-[#080808] p-1"
          role="tablist"
        >
          {tabs.map(({ id, label, icon: Icon }) => {
            const selected = id === activePanel;
            return (
              <button
                key={id}
                id={`tab-${id}`}
                type="button"
                role="tab"
                aria-selected={selected}
                aria-controls={`panel-${id}`}
                onClick={() => setActivePanel(id)}
                className={`inline-flex shrink-0 items-center gap-2 rounded-[6px] px-3 py-2.5 text-[11px] font-medium transition-colors ${
                  selected
                    ? 'bg-[#ededed] text-[#0a0a0a] shadow-sm'
                    : 'text-[var(--ink-muted)] hover:bg-white/[0.045] hover:text-[var(--ink-secondary)]'
                }`}
              >
                <Icon aria-hidden="true" size={14} />
                {label}
              </button>
            );
          })}
        </nav>

        <div
          id={`panel-${activePanel}`}
          role="tabpanel"
          aria-labelledby={`tab-${activePanel}`}
        >
          {activePanel === 'live' ? (
            <LiveMissionControl />
          ) : (
            <UpcomingPanel panel={activePanel} />
          )}
        </div>

        <footer className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--hairline)] pt-4">
          <div className="flex items-center gap-2 text-[10px] text-[var(--ink-muted)]">
            <span className="technical">NEUROROUTE</span>
            <span className="h-1 w-1 rounded-full bg-[var(--ink-muted)]" />
            <span>Routing with measurable confidence</span>
          </div>
          <div className="technical flex items-center gap-2 text-[9px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
            <span>Backend</span>
            <span className={connection === 'connected' ? 'text-[var(--accent-cyan)]' : 'text-[var(--ink-muted)]'}>
              {connection}
            </span>
            <ChevronRight aria-hidden="true" size={12} />
            <span>{health?.active_models.tier3 ?? 'MODEL UNAVAILABLE'}</span>
          </div>
        </footer>
      </main>
    </div>
  );
}
