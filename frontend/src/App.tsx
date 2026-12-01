import {
  Activity,
  BarChart3,
  ChevronRight,
  CircleDot,
  Clock3,
  GitBranch,
  History,
  ShieldCheck,
  Workflow,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import { useEffect, useState } from 'react';

import { fetchHealth, fetchPresets, previewRoute } from './lib/api';
import type {
  DAGPlan,
  HealthResponse,
  InferRequest,
  RoutePreviewResponse,
  ScenarioCard,
} from './types/neuroroute';
import PromptComposer, { type AttachedMedia } from './components/PromptComposer';
import ScenarioChips from './components/ScenarioChips';
import SavingsTicker from './components/SavingsTicker';
import TauDial from './components/TauDial';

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

interface LiveMissionControlProps {
  scenarios: ScenarioCard[];
  scenariosLoading: boolean;
  scenariosError: string | null;
  activeScenarioId: string | null;
  onScenarioSelect: (scenario: ScenarioCard) => void;
  activeScenario: ScenarioCard | null;
  prompt: string;
  onPromptChange: (value: string) => void;
  tau: number;
  onTauChange: (value: number) => void;
  maxCostUsd: number;
  onMaxCostUsdChange: (value: number) => void;
  maxLatencyMs: number;
  onMaxLatencyMsChange: (value: number) => void;
  forceAdversarialCheck: boolean;
  onForceAdversarialCheckChange: (value: boolean) => void;
  attachedMedia: AttachedMedia | null;
  onMediaAttached: (media: AttachedMedia) => void;
  onMediaRemoved: () => void;
  preview: RoutePreviewResponse | null;
  previewLoading: boolean;
  previewError: string | null;
  actionNotice: string | null;
  onRun: () => void;
  onRace: () => void;
}

function RoutePlanSummary({ plan }: { plan: DAGPlan | null }) {
  if (!plan) {
    return (
      <div className="mt-4 flex min-h-24 flex-col items-center justify-center rounded-[8px] border border-dashed border-[var(--hairline-strong)] bg-black/20 px-4 text-center">
        <GitBranch aria-hidden="true" size={16} className="text-[var(--ink-muted)]" />
        <p className="mt-2 text-[11px] text-[var(--ink-muted)]">
          Enter a prompt to compile its route and execution graph.
        </p>
      </div>
    );
  }

  return (
    <div className="mt-4">
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {[
          { label: 'Pathway', value: plan.pathway },
          { label: 'Model', value: plan.selected_model },
          { label: 'Estimated cost', value: `$${plan.est_cost_usd.toFixed(4)}` },
          { label: 'Estimated latency', value: `${plan.est_latency_ms} ms` },
        ].map((item) => (
          <div
            key={item.label}
            className="min-w-0 rounded-[6px] border border-[var(--hairline)] bg-black/25 px-2.5 py-2"
          >
            <p className="technical text-[8px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
              {item.label}
            </p>
            <p className="technical mt-1 truncate text-[9px] text-[var(--ink-primary)]">
              {item.value}
            </p>
          </div>
        ))}
      </div>

      <div className="mt-3 grid gap-2 sm:grid-cols-[minmax(0,1fr)_minmax(0,0.8fr)]">
        <div className="space-y-1">
          {plan.nodes.map((node, index) => (
            <div
              key={node.id}
              className="flex min-w-0 items-center gap-2 rounded-[6px] border border-[var(--hairline)] bg-black/25 px-2.5 py-2"
            >
              <span className="technical w-5 shrink-0 text-[8px] text-[var(--ink-muted)]">
                {String(index + 1).padStart(2, '0')}
              </span>
              <div className="min-w-0 flex-1">
                <p className="truncate text-[10px] font-medium text-[var(--ink-secondary)]">
                  {node.label}
                </p>
                <p className="technical mt-0.5 truncate text-[8px] uppercase text-[var(--ink-muted)]">
                  {node.kind}
                  {node.model_id ? ` · ${node.model_id}` : ''}
                </p>
              </div>
              <span className="technical shrink-0 text-[8px] text-[var(--ink-muted)]">
                {node.est_latency_ms} ms
              </span>
            </div>
          ))}
        </div>

        <div className="rounded-[6px] border border-[var(--hairline)] bg-black/25 p-2.5">
          <div className="flex items-center justify-between gap-2">
            <p className="technical text-[8px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
              DAG edges
            </p>
            <span className="technical text-[8px] text-[var(--ink-muted)]">
              {plan.edges.length} TOTAL
            </span>
          </div>
          {plan.edges.length > 0 ? (
            <div className="mt-2 space-y-1">
              {plan.edges.map(([source, target], index) => (
                <div
                  key={`${source}-${target}-${index}`}
                  className="flex min-w-0 items-center gap-1.5 text-[9px] text-[var(--ink-secondary)]"
                >
                  <span className="technical min-w-0 truncate">{source}</span>
                  <ChevronRight aria-hidden="true" size={10} className="shrink-0 text-[var(--ink-muted)]" />
                  <span className="technical min-w-0 truncate">{target}</span>
                </div>
              ))}
            </div>
          ) : (
            <p className="mt-2 text-[9px] text-[var(--ink-muted)]">No dependency edges.</p>
          )}
        </div>
      </div>
    </div>
  );
}

function LiveMissionControl({
  scenarios,
  scenariosLoading,
  scenariosError,
  activeScenarioId,
  onScenarioSelect,
  activeScenario,
  prompt,
  onPromptChange,
  tau,
  onTauChange,
  maxCostUsd,
  onMaxCostUsdChange,
  maxLatencyMs,
  onMaxLatencyMsChange,
  forceAdversarialCheck,
  onForceAdversarialCheckChange,
  attachedMedia,
  onMediaAttached,
  onMediaRemoved,
  preview,
  previewLoading,
  previewError,
  actionNotice,
  onRun,
  onRace,
}: LiveMissionControlProps) {
  return (
    <section
      aria-label="Live mission control stages"
      className="grid grid-cols-1 gap-3 lg:grid-cols-12 lg:gap-4"
    >
      <div className="space-y-3 lg:col-span-5">
        <ScenarioChips
          scenarios={scenarios}
          activeScenarioId={activeScenarioId}
          onSelect={onScenarioSelect}
          loading={scenariosLoading}
          error={scenariosError}
        />
        <PromptComposer
          prompt={prompt}
          onPromptChange={onPromptChange}
          tau={tau}
          maxCostUsd={maxCostUsd}
          onMaxCostUsdChange={onMaxCostUsdChange}
          maxLatencyMs={maxLatencyMs}
          onMaxLatencyMsChange={onMaxLatencyMsChange}
          forceAdversarialCheck={forceAdversarialCheck}
          onForceAdversarialCheckChange={onForceAdversarialCheckChange}
          scenario={activeScenario}
          attachedMedia={attachedMedia}
          onMediaAttached={onMediaAttached}
          onMediaRemoved={onMediaRemoved}
          preview={preview}
          previewLoading={previewLoading}
          isRunning={false}
          onRun={onRun}
          onRace={onRace}
        />
        <TauDial
          tau={tau}
          onTauChange={onTauChange}
          preview={preview}
          previewLoading={previewLoading}
          previewError={previewError}
        />
      </div>

      <div className="space-y-3 lg:col-span-7">
        <article className="geist-glass rounded-[12px] p-4 sm:p-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <StageLabel number="01" checkpoint="CP-17" title="Compiled route preview" />
              <p className="mt-2 max-w-lg text-[10px] leading-4 text-[var(--ink-muted)]">
                Routing plan updates as the prompt, τ tolerance, and guardrails change.
              </p>
            </div>
            <span className="technical inline-flex items-center gap-1.5 rounded-[6px] border border-[var(--hairline)] px-2 py-1 text-[9px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  previewLoading ? 'bg-[var(--accent-amber)]' : 'bg-[var(--accent-cyan)]'
                }`}
              />
              {previewLoading ? 'Compiling' : preview ? 'Preview ready' : '$0 preview'}
            </span>
          </div>
          {previewError && (
            <p
              role="alert"
              className="mt-3 rounded-[6px] border border-[rgba(238,0,0,0.2)] bg-[rgba(238,0,0,0.055)] px-3 py-2 text-[10px] leading-4 text-[#ff8c8c]"
            >
              Preview unavailable · {previewError}
            </p>
          )}
          <RoutePlanSummary plan={preview?.dag_plan ?? null} />
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--hairline)] pt-3">
            <p className="flex items-center gap-1.5 text-[10px] text-[var(--ink-muted)]">
              <CircleDot aria-hidden="true" size={11} />
              Route preview does not invoke a generation model.
            </p>
            <span className="technical text-[9px] text-[var(--ink-muted)]">
              {preview?.dag_plan.nodes.length ?? 0} NODES · {preview?.dag_plan.edges.length ?? 0} EDGES
            </span>
          </div>
        </article>

        <article className="geist-glass rounded-[12px] p-4 sm:p-5">
          <StageLabel number="02" checkpoint="CP-18" title="Interactive DAG" />
          <div className="hairline-grid relative mt-4 flex min-h-32 flex-col justify-center overflow-hidden rounded-[8px] border border-dashed border-[var(--hairline-strong)] bg-black/20 px-4 py-5">
            {preview?.dag_plan.nodes.length ? (
              <div className="relative flex flex-wrap items-center justify-center gap-2">
                {preview.dag_plan.nodes.map((node, index) => (
                  <div key={node.id} className="flex items-center gap-2">
                    <span className="max-w-[150px] truncate rounded-[6px] border border-white/10 bg-[#0a0a0a]/90 px-2.5 py-2 text-[9px] text-[var(--ink-secondary)]">
                      <span className="technical block text-[7px] uppercase text-[var(--ink-muted)]">
                        {node.kind}
                      </span>
                      {node.label}
                    </span>
                    {index < preview.dag_plan.nodes.length - 1 && (
                      <ChevronRight
                        aria-hidden="true"
                        size={12}
                        className="text-[var(--ink-muted)]"
                      />
                    )}
                  </div>
                ))}
              </div>
            ) : (
              <div className="flex items-center justify-center gap-2 text-[10px] text-[var(--ink-muted)]">
                <Workflow aria-hidden="true" size={13} />
                <span>Interactive node graph is reserved for CP-18.</span>
              </div>
            )}
          </div>
          <div className="mt-3 flex items-center justify-between gap-2">
            <p className="text-[10px] text-[var(--ink-muted)]">
              Static route topology is shown above; drag, inspect, and live node state arrive in CP-18.
            </p>
            <span className="technical shrink-0 text-[8px] text-[var(--ink-muted)]">
              {preview?.dag_plan.nodes.length ?? 0} NODES
            </span>
          </div>
        </article>

        <article className="geist-glass rounded-[12px] p-4 sm:p-5">
          <StageLabel number="03" checkpoint="CP-19" title="Streaming output" />
          <div className="mt-4 flex min-h-16 items-center gap-3 rounded-[8px] border border-[var(--hairline)] bg-black/25 px-4">
            <Clock3 aria-hidden="true" size={14} className="text-[var(--ink-muted)]" />
            <p className="text-[10px] leading-5 text-[var(--ink-muted)]">
              {actionNotice ??
                'Run and frontier actions are staged for the CP-19 stream and comparison surfaces.'}
            </p>
            <span className="technical ml-auto shrink-0 text-[9px] text-[var(--ink-muted)]">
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
  const [scenarios, setScenarios] = useState<ScenarioCard[]>([]);
  const [scenariosLoading, setScenariosLoading] = useState(true);
  const [scenariosError, setScenariosError] = useState<string | null>(null);
  const [activeScenarioId, setActiveScenarioId] = useState<string | null>(null);
  const [prompt, setPrompt] = useState('');
  const [tau, setTau] = useState(0.04);
  const [maxCostUsd, setMaxCostUsd] = useState(0.08);
  const [maxLatencyMs, setMaxLatencyMs] = useState(25_000);
  const [forceAdversarialCheck, setForceAdversarialCheck] = useState(false);
  const [attachedMedia, setAttachedMedia] = useState<AttachedMedia | null>(null);
  const [preview, setPreview] = useState<RoutePreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [actionNotice, setActionNotice] = useState<string | null>(null);
  const activeScenario =
    scenarios.find((scenario) => scenario.id === activeScenarioId) ?? null;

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

  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;

    const refreshPresets = async (): Promise<void> => {
      try {
        const result = await fetchPresets(controller.signal);
        setScenarios(result.scenarios);
        setScenariosError(null);
      } catch (error) {
        if (!controller.signal.aborted) {
          setScenariosError(
            error instanceof Error ? error.message : 'Unable to load pathway presets.',
          );
        }
      } finally {
        if (!controller.signal.aborted) {
          setScenariosLoading(false);
          timer = window.setTimeout(() => {
            void refreshPresets();
          }, 15_000);
        }
      }
    };

    void refreshPresets();
    return () => {
      controller.abort();
      if (timer !== undefined) {
        window.clearTimeout(timer);
      }
    };
  }, []);

  useEffect(() => {
    const normalizedPrompt = prompt.trim();
    if (normalizedPrompt.length === 0) {
      setPreview(null);
      setPreviewError(null);
      setPreviewLoading(false);
      return;
    }

    const controller = new AbortController();
    const request: InferRequest = {
      prompt: normalizedPrompt,
      tau,
      max_cost_usd: maxCostUsd,
      max_latency_ms: maxLatencyMs,
      media_id: attachedMedia?.media_id ?? null,
      force_adversarial_check: forceAdversarialCheck,
    };
    setPreviewLoading(true);
    setPreviewError(null);

    const timer = window.setTimeout(() => {
      void previewRoute(request, controller.signal)
        .then((result) => {
          setPreview(result);
        })
        .catch((error: unknown) => {
          if (!controller.signal.aborted) {
            setPreviewError(
              error instanceof Error ? error.message : 'Unable to compile route preview.',
            );
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) {
            setPreviewLoading(false);
          }
        });
    }, 120);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [
    prompt,
    tau,
    maxCostUsd,
    maxLatencyMs,
    attachedMedia?.media_id,
    forceAdversarialCheck,
  ]);

  useEffect(
    () => () => {
      if (attachedMedia) {
        URL.revokeObjectURL(attachedMedia.object_url);
      }
    },
    [attachedMedia],
  );

  const selectScenario = (scenario: ScenarioCard): void => {
    setActiveScenarioId(scenario.id);
    setPrompt(scenario.prompt);
    setTau(scenario.default_tau);
    setForceAdversarialCheck(scenario.force_adversarial_check);
    setActionNotice(null);
  };

  const attachMedia = (media: AttachedMedia): void => {
    setAttachedMedia(media);
    setActionNotice(null);
  };

  const runRequest = (): void => {
    setActionNotice(
      'Execution will connect to the live SSE stream in CP-19. The current route preview is ready.',
    );
  };

  const raceRequest = (): void => {
    setActionNotice(
      'Frontier comparison will connect to the dual-lane surface in CP-19.',
    );
  };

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
            <LiveMissionControl
              scenarios={scenarios}
              scenariosLoading={scenariosLoading}
              scenariosError={scenariosError}
              activeScenarioId={activeScenarioId}
              onScenarioSelect={selectScenario}
              activeScenario={activeScenario}
              prompt={prompt}
              onPromptChange={(value) => {
                setPrompt(value);
                setActionNotice(null);
              }}
              tau={tau}
              onTauChange={setTau}
              maxCostUsd={maxCostUsd}
              onMaxCostUsdChange={(value) =>
                setMaxCostUsd(Math.min(0.25, Math.max(0.005, value)))
              }
              maxLatencyMs={maxLatencyMs}
              onMaxLatencyMsChange={(value) =>
                setMaxLatencyMs(Math.min(120_000, Math.max(1_000, value)))
              }
              forceAdversarialCheck={forceAdversarialCheck}
              onForceAdversarialCheckChange={setForceAdversarialCheck}
              attachedMedia={attachedMedia}
              onMediaAttached={attachMedia}
              onMediaRemoved={() => setAttachedMedia(null)}
              preview={preview}
              previewLoading={previewLoading}
              previewError={previewError}
              actionNotice={actionNotice}
              onRun={runRequest}
              onRace={raceRequest}
            />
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
