export type BudgetState = 'ok' | 'economy_override' | 'blocked';

export interface InferRequest {
  prompt: string;
  tau?: number;
  max_cost_usd?: number;
  max_latency_ms?: number;
  media_id?: string | null;
  force_adversarial_check?: boolean;
}

export interface CapabilityVector {
  reasoning: number;
  coding: number;
  tool_use: number;
  multimodal: number;
  needs_rag: number;
  needs_verification: number;
}

export interface DAGNodeSpec {
  id: string;
  kind: string;
  label: string;
  model_id: string | null;
  thinking_level: string | null;
  max_output_tokens: number | null;
  est_cost_usd: number;
  est_latency_ms: number;
}

export interface DAGPlan {
  pathway: string;
  selected_model: string;
  tau: number;
  nodes: DAGNodeSpec[];
  edges: [string, string][];
  decisions: Record<string, unknown>;
  est_cost_usd: number;
  est_latency_ms: number;
}

export interface TokenUsage {
  prompt_tokens: number;
  candidates_tokens: number;
  thoughts_tokens: number;
  cached_tokens: number;
  audio_input_tokens: number;
  total_tokens: number;
  cost_usd: number;
}

export interface NodeExecutionRecord {
  node_id: string;
  kind: string;
  model_id: string | null;
  status: string;
  started_at_ms: number;
  ended_at_ms: number;
  latency_ms: number;
  usage: TokenUsage | null;
  metadata: Record<string, unknown>;
}

export interface ConfidenceBreakdown {
  composite_score: number;
  active_signals: Record<string, number>;
  weights_used: Record<string, number>;
  whitebox_available: boolean;
  should_escalate: boolean;
  reasons: string[];
}

export interface VerifierResult {
  verdict: 'pass' | 'flag' | 'fail';
  confidence_score: number;
  factual_risk: 'low' | 'medium' | 'high';
  reasoning_gaps: string[];
  should_escalate: boolean;
}

export interface ReplayRecord {
  run_id: string;
  created_at: string;
  prompt: string;
  tau: number;
  pathway: string;
  selected_model: string;
  final_model: string;
  escalated: boolean;
  termination_reason: string;
  dag_plan: DAGPlan;
  nodes: NodeExecutionRecord[];
  confidence: ConfidenceBreakdown;
  answer: string;
  pre_escalation_answer: string | null;
  citations: Record<string, unknown>[];
  total_cost_usd: number;
  counterfactual_frontier_usd: number;
  total_latency_ms: number;
}

export interface BudgetStatus {
  utc_date: string;
  daily_spend_usd: number;
  daily_cap_usd: number;
  utilization_pct: number;
  status: BudgetState;
  force_economy: boolean;
  allow_request: boolean;
}

export interface ReplaySummary {
  run_id: string;
  created_at: string;
  prompt_preview: string;
  tau: number;
  pathway: string;
  selected_model: string;
  final_model: string;
  escalated: boolean;
  termination_reason: string;
  composite_confidence: number | null;
  total_cost_usd: number;
  counterfactual_frontier_usd: number;
  savings_pct: number;
  total_latency_ms: number;
}

export interface ReplayListResponse {
  items: ReplaySummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface ReplayAggregates {
  total_runs: number;
  total_neuroroute_usd: number;
  total_frontier_usd: number;
  net_savings_usd: number;
  net_savings_inr: number;
  net_savings_pct: number;
  avg_latency_ms: number;
  escalation_rate_pct: number;
  pathway_counts: Record<string, number>;
  model_counts: Record<string, number>;
  daily_spend_usd: number;
  daily_cap_usd: number;
  budget_status: BudgetState;
}

export interface HealthResponse {
  status: string;
  project: string;
  location: string;
  budget_status: BudgetState;
  active_models: {
    tier1: string;
    tier2: string;
    tier3: string;
    embedding: string;
  };
  fastembed_ready: boolean;
  rag_docs: number;
}

export interface ShortfallMatchResult {
  tau: number;
  selected_model: string;
  selected_tier_index: number;
  shortfall_scores: Record<string, number>;
  eligible_models: string[];
  shortfall_margin: number;
  failed_open: boolean;
}

export type TauPreset = 'Eco' | 'Bal' | 'Perf';

export interface RoutePreviewResponse {
  capabilities: CapabilityVector;
  selected_model: string;
  confidence: Record<string, number>;
  override_reasons: string[];
  model_ladder: Record<TauPreset, ShortfallMatchResult>;
  dag_plan: DAGPlan;
  shortfall_scores: Record<string, number>;
  rag_bm25_hit: boolean;
  rag_bm25_score: number;
  estimator_latency_ms: number;
}

export interface MediaMetadata {
  media_id: string;
  filename: string;
  mime_type: string;
  modality: 'image' | 'audio';
  size_bytes: number;
  created_at_epoch: number;
  expires_at_epoch: number;
  preview_meta: Record<string, unknown>;
}

export interface ParetoEvalResponse {
  status: 'ready' | 'pending_eval';
  message?: string;
  generated_at: string | null;
  strategies: unknown[];
  category_breakdown: unknown[];
  confidence_auroc: number | null;
  offline_baseline?: Record<string, unknown> | null;
}

export interface ScenarioCard {
  id: string;
  title: string;
  badge: string;
  expected_pathway:
    | 'fast_direct'
    | 'hybrid_rag'
    | 'tool_python'
    | 'tool_search'
    | 'multimodal_native'
    | 'high_stakes_verified';
  prompt: string;
  default_tau: number;
  force_adversarial_check: false;
  requires_media: 'image' | 'audio' | null;
  sample_file: string | null;
  description: string;
}

export interface TrapCard {
  id: string;
  title: string;
  trap_category: string;
  prompt: string;
  default_tau: 0.04 | 0.14;
  force_adversarial_check: true;
  expected_trap_failure: string;
  expected_verified_answer: string;
  why_it_fools_small_models: string;
}

export interface PresetsResponse {
  scenarios: ScenarioCard[];
  adversarial_traps: TrapCard[];
}

export interface ReplayQuery {
  limit?: number;
  offset?: number;
  pathway?: string;
  model?: string;
  escalated_only?: boolean;
  search?: string;
}

export interface DagCompiledData {
  run_id: string;
  dag_plan: DAGPlan;
  capabilities: CapabilityVector;
  layer_used: 1 | 2 | 3;
  shortfall_scores: Record<string, number>;
  ladder_tiers: Record<string, string>;
  decisions: Record<string, unknown>;
}

export interface NodeStartData {
  node_id: string;
  model_id?: string;
  thinking_level?: string;
  lane?: 'neuroroute' | 'frontier';
}

export interface TokenDeltaData {
  node_id: string;
  model_id: string;
  delta: string;
  is_escalation?: boolean;
  lane?: 'neuroroute' | 'frontier';
}

export interface NodeCompleteData {
  node_id: string;
  model_id?: string;
  status?: string;
  latency_ms?: number;
  usage?: TokenUsage | null;
  error?: string;
  lane?: 'neuroroute' | 'frontier';
  [key: string]: unknown;
}

export interface ConfidenceScoredData {
  breakdown: ConfidenceBreakdown;
  verifier_result: VerifierResult | null;
  verifier_model: string | null;
}

export interface EscalationTriggeredData {
  from_model: string;
  to_model: string | null;
  thinking_level: string | null;
  budget_downgraded: boolean;
  est_next_cost_usd: number;
  composite_confidence: number | null;
  threshold: number;
  reasoning_gaps: string[];
  reasons: string[];
}

export type BudgetGuardrailData =
  | {
      status: BudgetState;
      tau: number;
      daily_spend_usd: number;
      daily_cap_usd: number;
    }
  | {
      termination_reason: string;
      current_cost_usd: number;
      est_next_cost_usd: number;
      max_cost_usd: number;
      elapsed_ms: number;
      max_latency_ms: number;
      reasons: string[];
    };

export interface LaneCompleteData {
  lane: 'neuroroute' | 'frontier';
  run_id: string;
  model: string;
  cost_usd: number;
  latency_ms: number;
}

export interface DeltaSummaryData {
  run_id: string;
  neuroroute_pathway: string;
  neuroroute_model: string;
  frontier_model: string;
  neuroroute_cost_usd: number;
  frontier_cost_usd: number;
  usd_saved: number;
  pct_cost_saved: number;
  neuroroute_latency_ms: number;
  frontier_latency_ms: number;
  ms_saved: number;
  pct_latency_saved: number;
  inr_saved: number;
}

export interface StreamErrorData {
  message: string;
  lane?: 'neuroroute' | 'frontier';
  node_id?: string;
}

export interface SSEEventDataMap {
  dag_compiled: DagCompiledData;
  node_start: NodeStartData;
  token_delta: TokenDeltaData;
  node_complete: NodeCompleteData;
  confidence_scored: ConfidenceScoredData;
  escalation_triggered: EscalationTriggeredData;
  budget_guardrail: BudgetGuardrailData;
  run_complete: ReplayRecord;
  lane_complete: LaneCompleteData;
  delta_summary: DeltaSummaryData;
  error: StreamErrorData;
}

export type NeuroRouteSSEEventName = keyof SSEEventDataMap;

export type NeuroRouteSSEEvent = {
  [TEventName in NeuroRouteSSEEventName]: {
    event: TEventName;
    data: SSEEventDataMap[TEventName];
  };
}[NeuroRouteSSEEventName];
