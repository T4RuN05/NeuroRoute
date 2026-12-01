import {
  Activity,
  BarChart3,
  ChevronRight,
  CircleDot,
  History,
  ShieldCheck,
  Workflow,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import { ApiError, fetchHealth, fetchPresets, previewRoute } from './lib/api';
import { SSEHttpError, streamPostSSE } from './lib/sse';
import type {
  ConfidenceBreakdown,
  DAGPlan,
  DeltaSummaryData,
  HealthResponse,
  InferRequest,
  NeuroRouteSSEEvent,
  ReplayRecord,
  RoutePreviewResponse,
  ScenarioCard,
  VerifierResult,
} from './types/neuroroute';
import PromptComposer, { type AttachedMedia } from './components/PromptComposer';
import FrontierCompare, { type ComparisonLaneState } from './components/FrontierCompare';
import StreamPanel, { type StreamPanelStatus } from './components/StreamPanel';
import ScenarioChips from './components/ScenarioChips';
import SavingsTicker from './components/SavingsTicker';
import TauDial from './components/TauDial';
import ExecutionDAG from './components/ExecutionDAG';
import type {
  EscalationOverlay,
  NodeExecutionStatus,
  NodeRuntimeState,
} from './components/dag/dagLayout';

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

type RunView = 'single' | 'race';

interface StreamFailure {
  message: string;
  status: number | null;
  cachedReplaysCount?: number | null;
}

const EMPTY_LANE: ComparisonLaneState = {
  answer: '',
  activeNodeId: null,
  modelId: null,
  startedAtMs: null,
  latencyMs: null,
  costUsd: null,
  completed: false,
  error: null,
};

function numberOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function runtimeFromReplay(record: ReplayRecord): Record<string, NodeRuntimeState> {
  return record.nodes.reduce<Record<string, NodeRuntimeState>>(
    (runtimeByNodeId, node) => {
      const status: NodeExecutionStatus =
        node.status === 'failed'
          ? 'failed'
          : node.status === 'escalated'
            ? 'escalated'
            : 'completed';
      runtimeByNodeId[node.node_id] = {
        status,
        latencyMs: node.latency_ms,
        costUsd: node.usage?.cost_usd,
        modelId: node.model_id,
        usage: node.usage,
        metadata: node.metadata,
      };
      return runtimeByNodeId;
    },
    {},
  );
}

function runtimeFromNodeComplete(
  data: Extract<NeuroRouteSSEEvent, { event: 'node_complete' }>['data'],
): NodeRuntimeState {
  const metadata: Record<string, unknown> = {};
  const omitted = new Set([
    'node_id',
    'kind',
    'status',
    'model_id',
    'latency_ms',
    'cost_usd',
    'usage',
    'lane',
  ]);
  for (const [key, value] of Object.entries(data)) {
    if (!omitted.has(key)) {
      metadata[key] = value;
    }
  }
  return {
    status: data.status === 'failed' || typeof data.error === 'string' ? 'failed' : 'completed',
    latencyMs: numberOrNull(data.latency_ms) ?? undefined,
    costUsd: numberOrNull(data.cost_usd) ?? data.usage?.cost_usd ?? undefined,
    modelId: data.model_id ?? null,
    usage: data.usage ?? null,
    metadata,
  };
}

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
  activePlan: DAGPlan | null;
  runtimeByNodeId: Record<string, NodeRuntimeState>;
  escalation: EscalationOverlay | null;
  runView: RunView;
  isRunning: boolean;
  streamStatus: StreamPanelStatus;
  activeNodeId: string | null;
  activeModel: string | null;
  answer: string;
  preEscalationAnswer: string | null;
  budgetGuardrail: string | null;
  runFailure: StreamFailure | null;
  record: ReplayRecord | null;
  confidence: ConfidenceBreakdown | null;
  verifierResult: VerifierResult | null;
  verifierModel: string | null;
  comparisonStartedAtMs: number | null;
  neurorouteLane: ComparisonLaneState;
  frontierLane: ComparisonLaneState;
  comparisonSummary: DeltaSummaryData | null;
  onRun: () => void;
  onRace: () => void;
  onStop: () => void;
  onComparisonBack: () => void;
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
  activePlan,
  runtimeByNodeId,
  escalation,
  runView,
  isRunning,
  streamStatus,
  activeNodeId,
  activeModel,
  answer,
  preEscalationAnswer,
  budgetGuardrail,
  runFailure,
  record,
  confidence,
  verifierResult,
  verifierModel,
  comparisonStartedAtMs,
  neurorouteLane,
  frontierLane,
  comparisonSummary,
  onRun,
  onRace,
  onStop,
  onComparisonBack,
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
          isRunning={isRunning}
          onRun={onRun}
          onStop={onStop}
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
        {previewError && (
          <p
            role="alert"
            className="rounded-[8px] border border-[rgba(238,0,0,0.2)] bg-[rgba(238,0,0,0.055)] px-3 py-2 text-[10px] leading-4 text-[#ff8c8c]"
          >
            Preview unavailable · {previewError}
          </p>
        )}
        <ExecutionDAG
          plan={activePlan ?? preview?.dag_plan ?? null}
          runtimeByNodeId={runtimeByNodeId}
          escalation={escalation}
        />
        {runView === 'single' ? (
          <StreamPanel
            status={streamStatus}
            isRunning={isRunning}
            activeNodeId={activeNodeId}
            activeModel={activeModel}
            answer={answer}
            preEscalationAnswer={preEscalationAnswer}
            budgetGuardrail={budgetGuardrail}
            error={runFailure?.message ?? null}
            errorStatus={runFailure?.status ?? null}
            record={record}
            confidenceBreakdown={confidence}
            verifierResult={verifierResult}
            verifierModel={verifierModel}
            primaryModel={
              activePlan?.selected_model ??
              preview?.dag_plan.selected_model ??
              record?.selected_model ??
              activeModel
            }
            confidenceThreshold={
              numberOrNull(activePlan?.decisions.stop_confidence_threshold) ??
              numberOrNull(preview?.dag_plan.decisions.stop_confidence_threshold) ??
              0.78
            }
            terminationReason={
              record?.termination_reason ??
              (budgetGuardrail ? 'budget_guardrail' : null)
            }
            cachedReplaysCount={runFailure?.cachedReplaysCount ?? null}
            runtimeByNodeId={runtimeByNodeId}
            onStop={onStop}
          />
        ) : (
          <FrontierCompare
            isRunning={isRunning}
            startedAtMs={comparisonStartedAtMs}
            pathway={activePlan?.pathway ?? preview?.dag_plan.pathway ?? null}
            neuroroute={neurorouteLane}
            frontier={frontierLane}
            preEscalationAnswer={preEscalationAnswer}
            summary={comparisonSummary}
            error={runFailure?.message ?? null}
            errorStatus={runFailure?.status ?? null}
            stopped={streamStatus === 'stopped'}
            onStop={onStop}
            onBack={onComparisonBack}
          />
        )}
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
  const [healthRefreshKey, setHealthRefreshKey] = useState(0);
  const [telemetryRefreshKey, setTelemetryRefreshKey] = useState(0);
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
  const [runView, setRunView] = useState<RunView>('single');
  const [isRunning, setIsRunning] = useState(false);
  const [streamStatus, setStreamStatus] = useState<StreamPanelStatus>('idle');
  const [activePlan, setActivePlan] = useState<DAGPlan | null>(null);
  const [runtimeByNodeId, setRuntimeByNodeId] = useState<
    Record<string, NodeRuntimeState>
  >({});
  const [escalation, setEscalation] = useState<EscalationOverlay | null>(null);
  const [activeNodeId, setActiveNodeId] = useState<string | null>(null);
  const [activeModel, setActiveModel] = useState<string | null>(null);
  const [answer, setAnswer] = useState('');
  const [preEscalationAnswer, setPreEscalationAnswer] = useState<string | null>(null);
  const [budgetGuardrail, setBudgetGuardrail] = useState<string | null>(null);
  const [runFailure, setRunFailure] = useState<StreamFailure | null>(null);
  const [record, setRecord] = useState<ReplayRecord | null>(null);
  const [confidence, setConfidence] = useState<ConfidenceBreakdown | null>(null);
  const [verifierResult, setVerifierResult] = useState<VerifierResult | null>(null);
  const [verifierModel, setVerifierModel] = useState<string | null>(null);
  const [comparisonStartedAtMs, setComparisonStartedAtMs] = useState<number | null>(null);
  const [neurorouteLane, setNeurorouteLane] =
    useState<ComparisonLaneState>(EMPTY_LANE);
  const [frontierLane, setFrontierLane] =
    useState<ComparisonLaneState>(EMPTY_LANE);
  const [comparisonSummary, setComparisonSummary] =
    useState<DeltaSummaryData | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  const answerRef = useRef('');
  const preEscalationAnswerRef = useRef<string | null>(null);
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
  }, [healthRefreshKey]);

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

  const clearRunArtifacts = (): void => {
    if (controllerRef.current) {
      return;
    }
    setRunView('single');
    setStreamStatus('idle');
    setActivePlan(null);
    setRuntimeByNodeId({});
    setEscalation(null);
    setActiveNodeId(null);
    setActiveModel(null);
    setAnswer('');
    answerRef.current = '';
    setPreEscalationAnswer(null);
    preEscalationAnswerRef.current = null;
    setBudgetGuardrail(null);
    setRunFailure(null);
    setRecord(null);
    setConfidence(null);
    setVerifierResult(null);
    setVerifierModel(null);
    setComparisonStartedAtMs(null);
    setNeurorouteLane(EMPTY_LANE);
    setFrontierLane(EMPTY_LANE);
    setComparisonSummary(null);
  };

  const handleStreamEvent = (
    event: NeuroRouteSSEEvent,
    mode: RunView,
  ): boolean => {
    switch (event.event) {
      case 'dag_compiled':
        setActivePlan(event.data.dag_plan);
        return false;
      case 'node_start': {
        const { node_id: nodeId, model_id: modelId, thinking_level: thinkingLevel } =
          event.data;
        const lane = mode === 'race' ? event.data.lane ?? 'neuroroute' : 'neuroroute';
        if (lane === 'frontier') {
          setFrontierLane((current) => ({
            ...current,
            activeNodeId: nodeId,
            modelId: modelId ?? current.modelId,
            startedAtMs: current.startedAtMs ?? Date.now(),
          }));
          return false;
        }
        setActiveNodeId(nodeId);
        setActiveModel(modelId ?? null);
        setRuntimeByNodeId((current) => ({
          ...current,
          [nodeId]: {
            ...current[nodeId],
            status: 'running',
            modelId: modelId ?? current[nodeId]?.modelId ?? null,
            thinkingLevel: thinkingLevel ?? current[nodeId]?.thinkingLevel ?? null,
          },
        }));
        if (nodeId === 'escalate_execute') {
          setEscalation((current) =>
            current
              ? {
                  ...current,
                  status: 'running',
                  toModel: modelId ?? current.toModel,
                  thinkingLevel: thinkingLevel ?? current.thinkingLevel,
                }
              : current,
          );
        }
        setNeurorouteLane((current) => ({
          ...current,
          activeNodeId: nodeId,
          modelId: modelId ?? current.modelId,
          startedAtMs: current.startedAtMs ?? Date.now(),
        }));
        return false;
      }
      case 'token_delta': {
        const lane = mode === 'race' ? event.data.lane ?? 'neuroroute' : 'neuroroute';
        if (lane === 'frontier') {
          setFrontierLane((current) => ({
            ...current,
            answer: current.answer + event.data.delta,
            modelId: event.data.model_id,
          }));
          return false;
        }
        if (event.data.is_escalation && preEscalationAnswerRef.current === null) {
          preEscalationAnswerRef.current = answerRef.current;
          setPreEscalationAnswer(answerRef.current);
        }
        answerRef.current += event.data.delta;
        setAnswer(answerRef.current);
        setActiveModel(event.data.model_id);
        setNeurorouteLane((current) => ({
          ...current,
          answer: current.answer + event.data.delta,
          modelId: event.data.model_id,
        }));
        return false;
      }
      case 'node_complete': {
        const lane = mode === 'race' ? event.data.lane ?? 'neuroroute' : 'neuroroute';
        if (lane === 'frontier') {
          setFrontierLane((current) => ({
            ...current,
            activeNodeId: null,
            modelId: event.data.model_id ?? current.modelId,
          }));
          return false;
        }
        const runtime = runtimeFromNodeComplete(event.data);
        setRuntimeByNodeId((current) => ({
          ...current,
          [event.data.node_id]: {
            ...current[event.data.node_id],
            ...runtime,
          },
        }));
        setActiveNodeId((current) =>
          current === event.data.node_id ? null : current,
        );
        if (event.data.node_id === 'escalate_execute') {
          setEscalation((current) =>
            current
              ? {
                  ...current,
                  status: runtime.status,
                  latencyMs: runtime.latencyMs,
                  costUsd: runtime.costUsd,
                  usage: runtime.usage,
                  metadata: runtime.metadata,
                }
              : current,
          );
        }
        return false;
      }
      case 'confidence_scored':
        setConfidence(event.data.breakdown);
        setVerifierResult(event.data.verifier_result);
        setVerifierModel(event.data.verifier_model);
        return false;
      case 'escalation_triggered': {
        const toModel = event.data.to_model;
        if (toModel) {
          setEscalation({
            fromNodeId: 'confidence_check',
            fromModel: event.data.from_model,
            toModel,
            thinkingLevel: event.data.thinking_level,
            status: 'escalated',
            reasons: [...event.data.reasons, ...event.data.reasoning_gaps],
            metadata: {
              budget_downgraded: event.data.budget_downgraded,
              composite_confidence: event.data.composite_confidence,
              threshold: event.data.threshold,
              est_next_cost_usd: event.data.est_next_cost_usd,
            },
          });
        }
        setStreamStatus('escalated');
        return false;
      }
      case 'budget_guardrail': {
        if ('termination_reason' in event.data) {
          const reasons = event.data.reasons.join('; ');
          setBudgetGuardrail(
            reasons
              ? `${event.data.termination_reason} · ${reasons}`
              : event.data.termination_reason,
          );
          setStreamStatus('blocked');
        } else if (event.data.status === 'blocked') {
          setBudgetGuardrail(
            `Daily budget blocked · $${event.data.daily_spend_usd.toFixed(4)} of $${event.data.daily_cap_usd.toFixed(4)} spent.`,
          );
          setStreamStatus('blocked');
        } else if (event.data.status === 'economy_override') {
          setBudgetGuardrail('Economy override active for this run.');
        }
        return false;
      }
      case 'run_complete':
        setRecord(event.data);
        setActivePlan(event.data.dag_plan);
        setRuntimeByNodeId(runtimeFromReplay(event.data));
        setAnswer(event.data.answer);
        answerRef.current = event.data.answer;
        setPreEscalationAnswer(event.data.pre_escalation_answer);
        preEscalationAnswerRef.current = event.data.pre_escalation_answer;
        setConfidence(event.data.confidence);
        setActiveModel(event.data.final_model);
        setActiveNodeId(null);
        setNeurorouteLane((current) => ({
          ...current,
          answer: event.data.answer,
          modelId: event.data.final_model,
          costUsd:
            mode === 'single' ? event.data.total_cost_usd : current.costUsd,
          latencyMs:
            mode === 'single' ? event.data.total_latency_ms : current.latencyMs,
          completed: mode === 'single' || current.completed,
          activeNodeId: null,
        }));
        if (mode === 'single') {
          setStreamStatus('completed');
          setHealthRefreshKey((current) => current + 1);
          setTelemetryRefreshKey((current) => current + 1);
          return true;
        }
        return false;
      case 'lane_complete': {
        const complete = (current: ComparisonLaneState): ComparisonLaneState => ({
          ...current,
          activeNodeId: null,
          modelId: event.data.model,
          costUsd: event.data.cost_usd,
          latencyMs: event.data.latency_ms,
          completed: true,
        });
        if (event.data.lane === 'frontier') {
          setFrontierLane(complete);
        } else {
          setNeurorouteLane(complete);
        }
        return false;
      }
      case 'delta_summary':
        setComparisonSummary(event.data);
        setNeurorouteLane((current) => ({
          ...current,
          modelId: event.data.neuroroute_model,
          costUsd: event.data.neuroroute_cost_usd,
          latencyMs: event.data.neuroroute_latency_ms,
          completed: true,
          activeNodeId: null,
        }));
        setFrontierLane((current) => ({
          ...current,
          modelId: event.data.frontier_model,
          costUsd: event.data.frontier_cost_usd,
          latencyMs: event.data.frontier_latency_ms,
          completed: true,
          activeNodeId: null,
        }));
        setStreamStatus('completed');
        setHealthRefreshKey((current) => current + 1);
        setTelemetryRefreshKey((current) => current + 1);
        return true;
      case 'error':
        setRunFailure({ message: event.data.message, status: null });
        setStreamStatus('error');
        if (event.data.lane === 'frontier') {
          setFrontierLane((current) => ({
            ...current,
            error: event.data.message,
          }));
        } else if (mode === 'race') {
          setNeurorouteLane((current) => ({
            ...current,
            error: event.data.message,
          }));
        }
        const failedNodeId = event.data.node_id;
        if (failedNodeId) {
          setRuntimeByNodeId((current) => ({
            ...current,
            [failedNodeId]: {
              ...current[failedNodeId],
              status: 'failed',
              metadata: { error: event.data.message },
            },
          }));
        }
        return false;
    }
  };

  const startRun = (mode: RunView): void => {
    if (controllerRef.current || prompt.trim().length === 0) {
      return;
    }
    clearRunArtifacts();
    const controller = new AbortController();
    controllerRef.current = controller;
    const startedAt = Date.now();
    const request: InferRequest = {
      prompt: prompt.trim(),
      tau,
      max_cost_usd: maxCostUsd,
      max_latency_ms: maxLatencyMs,
      media_id: attachedMedia?.media_id ?? null,
      force_adversarial_check: forceAdversarialCheck,
    };
    let terminalEventReceived = false;
    let serverErrorReceived = false;
    setRunView(mode);
    setIsRunning(true);
    setStreamStatus('streaming');
    setRunFailure(null);
    setComparisonStartedAtMs(mode === 'race' ? startedAt : null);
    if (mode === 'race') {
      setNeurorouteLane({ ...EMPTY_LANE, startedAtMs: startedAt });
      setFrontierLane({ ...EMPTY_LANE, startedAtMs: startedAt });
    }

    void streamPostSSE(
      mode === 'race' ? '/api/compare/frontier' : '/api/infer/stream',
      request,
      {
        signal: controller.signal,
        onEvent: (event) => {
          if (event.event === 'error') {
            serverErrorReceived = true;
          }
          if (handleStreamEvent(event, mode)) {
            terminalEventReceived = true;
          }
        },
      },
    )
      .then(() => {
        if (
          !controller.signal.aborted &&
          !terminalEventReceived &&
          !serverErrorReceived
        ) {
          const expected = mode === 'race' ? 'delta_summary' : 'run_complete';
          setRunFailure({
            message: `The stream ended before the ${expected} event arrived.`,
            status: null,
          });
          setStreamStatus('error');
        }
      })
      .catch((caught: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        const failure: StreamFailure = {
          message:
            caught instanceof Error
              ? caught.message
              : 'Unable to start the inference stream.',
          status:
            caught instanceof SSEHttpError
              ? caught.status
              : caught instanceof ApiError
                ? caught.status
                : null,
          cachedReplaysCount:
            caught instanceof SSEHttpError
              ? caught.cachedReplaysCount ?? null
              : null,
        };
        setRunFailure(failure);
        setStreamStatus(failure.status === 429 ? 'blocked' : 'error');
        if (mode === 'race') {
          setNeurorouteLane((current) => ({ ...current, error: failure.message }));
          setFrontierLane((current) => ({ ...current, error: failure.message }));
        }
      })
      .finally(() => {
        if (controllerRef.current === controller) {
          controllerRef.current = null;
        }
        setIsRunning(false);
      });
  };

  const stopRun = (): void => {
    if (controllerRef.current) {
      setStreamStatus('stopped');
      controllerRef.current.abort();
    }
  };

  const selectScenario = (scenario: ScenarioCard): void => {
    clearRunArtifacts();
    setActiveScenarioId(scenario.id);
    setPrompt(scenario.prompt);
    setTau(scenario.default_tau);
    setForceAdversarialCheck(scenario.force_adversarial_check);
  };

  const attachMedia = (media: AttachedMedia): void => {
    clearRunArtifacts();
    setAttachedMedia(media);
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
            <SavingsTicker refreshKey={telemetryRefreshKey} />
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
                clearRunArtifacts();
                setPrompt(value);
              }}
              tau={tau}
              onTauChange={(value) => {
                clearRunArtifacts();
                setTau(value);
              }}
              maxCostUsd={maxCostUsd}
              onMaxCostUsdChange={(value) => {
                clearRunArtifacts();
                setMaxCostUsd(Math.min(0.25, Math.max(0.005, value)));
              }}
              maxLatencyMs={maxLatencyMs}
              onMaxLatencyMsChange={(value) => {
                clearRunArtifacts();
                setMaxLatencyMs(Math.min(120_000, Math.max(1_000, value)));
              }}
              forceAdversarialCheck={forceAdversarialCheck}
              onForceAdversarialCheckChange={(value) => {
                clearRunArtifacts();
                setForceAdversarialCheck(value);
              }}
              attachedMedia={attachedMedia}
              onMediaAttached={attachMedia}
              onMediaRemoved={() => {
                clearRunArtifacts();
                setAttachedMedia(null);
              }}
              preview={preview}
              previewLoading={previewLoading}
              previewError={previewError}
              activePlan={activePlan}
              runtimeByNodeId={runtimeByNodeId}
              escalation={escalation}
              runView={runView}
              isRunning={isRunning}
              streamStatus={streamStatus}
              activeNodeId={activeNodeId}
              activeModel={activeModel}
              answer={answer}
              preEscalationAnswer={preEscalationAnswer}
              budgetGuardrail={budgetGuardrail}
              runFailure={runFailure}
              record={record}
              confidence={confidence}
              verifierResult={verifierResult}
              verifierModel={verifierModel}
              comparisonStartedAtMs={comparisonStartedAtMs}
              neurorouteLane={neurorouteLane}
              frontierLane={frontierLane}
              comparisonSummary={comparisonSummary}
              onRun={() => startRun('single')}
              onRace={() => startRun('race')}
              onStop={stopRun}
              onComparisonBack={() => setRunView('single')}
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
