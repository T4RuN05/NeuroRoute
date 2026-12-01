import dagre from '@dagrejs/dagre';
import type { Edge, Node } from '@xyflow/react';

import type { DAGNodeSpec, DAGPlan, TokenUsage } from '../../types/neuroroute';

export type NodeExecutionStatus =
  | 'pending'
  | 'running'
  | 'completed'
  | 'escalated'
  | 'failed';

export interface NodeRuntimeState {
  status: NodeExecutionStatus;
  latencyMs?: number;
  costUsd?: number;
  modelId?: string | null;
  thinkingLevel?: string | null;
  usage?: TokenUsage | null;
  metadata?: Record<string, unknown>;
}

export interface EscalationOverlay {
  fromNodeId: string;
  fromModel: string;
  toModel: string;
  thinkingLevel?: string | null;
  status: NodeExecutionStatus;
  latencyMs?: number;
  costUsd?: number;
  usage?: TokenUsage | null;
  reasons?: string[];
  metadata?: Record<string, unknown>;
}

export interface NeuroNodeData extends Record<string, unknown> {
  spec: DAGNodeSpec;
  status: NodeExecutionStatus;
  runtime?: NodeRuntimeState;
  escalation?: EscalationOverlay;
}

export type NeuroFlowNode = Node<NeuroNodeData, 'neuroNode'>;

const NODE_WIDTH = 212;
const NODE_HEIGHT = 92;
const PENDING_STROKE = 'rgba(255, 255, 255, 0.22)';

function nodeData(
  spec: DAGNodeSpec,
  runtime: NodeRuntimeState | undefined,
  escalation?: EscalationOverlay,
): NeuroNodeData {
  return {
    spec,
    status: runtime?.status ?? 'pending',
    runtime,
    escalation,
  };
}

function edgeForStatus(
  source: string,
  target: string,
  index: number,
  runtimeByNodeId: Record<string, NodeRuntimeState>,
  escalationNode: NodeRuntimeState | undefined,
): Edge {
  const sourceStatus = runtimeByNodeId[source]?.status;
  const targetStatus =
    target === 'escalate_execute'
      ? escalationNode?.status
      : runtimeByNodeId[target]?.status;

  let stroke = PENDING_STROKE;
  let strokeWidth = 1;
  let strokeOpacity = 1;
  let strokeDasharray: string | undefined;
  let animated = false;

  if (targetStatus === 'running') {
    stroke = '#0070f3';
    strokeWidth = 2;
    animated = true;
  } else if (targetStatus === 'escalated') {
    stroke = '#f5a623';
    strokeWidth = 2;
    strokeDasharray = '6 4';
    animated = true;
  } else if (targetStatus === 'failed') {
    stroke = '#ee0000';
    strokeWidth = 2;
  } else if (sourceStatus === 'completed' && targetStatus === 'completed') {
    stroke = '#50e3c2';
    strokeOpacity = 0.75;
  }

  return {
    id: `${source}-${target}-${index}`,
    source,
    target,
    type: 'smoothstep',
    animated,
    style: {
      stroke,
      strokeWidth,
      strokeOpacity,
      ...(strokeDasharray ? { strokeDasharray } : {}),
    },
    markerEnd: {
      type: 'arrowclosed',
      color: stroke,
      width: 14,
      height: 14,
    },
  };
}

export function buildDagFlowElements(
  plan: DAGPlan | null,
  runtimeByNodeId: Record<string, NodeRuntimeState> = {},
  escalation: EscalationOverlay | null = null,
): { nodes: NeuroFlowNode[]; edges: Edge[] } {
  if (!plan) {
    return { nodes: [], edges: [] };
  }

  const specs = [...plan.nodes];
  const effectiveRuntime: Record<string, NodeRuntimeState> = {
    ...runtimeByNodeId,
  };
  let escalationRuntime: NodeRuntimeState | undefined;

  if (escalation) {
    escalationRuntime = {
      status: escalation.status,
      latencyMs: escalation.latencyMs,
      costUsd: escalation.costUsd,
      modelId: escalation.toModel,
      thinkingLevel: escalation.thinkingLevel,
      usage: escalation.usage,
      metadata: escalation.metadata,
    };
    effectiveRuntime.escalate_execute = escalationRuntime;
    specs.push({
      id: 'escalate_execute',
      kind: 'escalate',
      label: '1-Hop Escalation',
      model_id: escalation.toModel,
      thinking_level: escalation.thinkingLevel ?? null,
      max_output_tokens: null,
      est_cost_usd: escalation.costUsd ?? 0,
      est_latency_ms: escalation.latencyMs ?? 0,
    });
  }

  const graph = new dagre.graphlib.Graph();
  graph.setGraph({ rankdir: 'LR', nodesep: 36, ranksep: 58 });
  graph.setDefaultEdgeLabel(() => ({}));

  for (const spec of specs) {
    graph.setNode(spec.id, { width: NODE_WIDTH, height: NODE_HEIGHT });
  }

  const planEdges = [...plan.edges];
  for (const [source, target] of planEdges) {
    if (graph.hasNode(source) && graph.hasNode(target)) {
      graph.setEdge(source, target);
    }
  }

  if (escalation && specs.length > 0) {
    const requestedSourceExists = specs.some(
      (spec) => spec.id === escalation.fromNodeId && spec.id !== 'escalate_execute',
    );
    const confidenceNodeExists = specs.some((spec) => spec.id === 'confidence_check');
    const lastPlanNode = plan.nodes[plan.nodes.length - 1];
    const sourceNodeId = requestedSourceExists
      ? escalation.fromNodeId
      : confidenceNodeExists
        ? 'confidence_check'
        : lastPlanNode?.id;

    if (sourceNodeId && graph.hasNode(sourceNodeId)) {
      graph.setEdge(sourceNodeId, 'escalate_execute');
    }
  }

  dagre.layout(graph);

  const nodes: NeuroFlowNode[] = specs.map((spec) => {
    const center = graph.node(spec.id);
    const runtime =
      spec.id === 'escalate_execute'
        ? escalationRuntime
        : runtimeByNodeId[spec.id];

    return {
      id: spec.id,
      type: 'neuroNode',
      position: {
        x: center.x - NODE_WIDTH / 2,
        y: center.y - NODE_HEIGHT / 2,
      },
      data: nodeData(spec, runtime, spec.id === 'escalate_execute' ? escalation ?? undefined : undefined),
    };
  });

  const edges = planEdges.flatMap(([source, target], index) =>
    graph.hasNode(source) && graph.hasNode(target)
      ? [edgeForStatus(source, target, index, runtimeByNodeId, escalationRuntime)]
      : [],
  );

  if (escalation) {
    const escalationSource = graph.inEdges('escalate_execute')?.[0]?.v;
    if (escalationSource) {
      edges.push(
        edgeForStatus(
          escalationSource,
          'escalate_execute',
          edges.length,
          runtimeByNodeId,
          escalationRuntime,
        ),
      );
      const edge = edges[edges.length - 1];
      const escalationColor =
        escalation.status === 'failed' ? '#ee0000' : '#f5a623';
      edge.animated = true;
      edge.style = {
        stroke: escalationColor,
        strokeWidth: 2,
        strokeDasharray: '6 4',
      };
      edge.markerEnd = {
        type: 'arrowclosed',
        color: escalationColor,
        width: 14,
        height: 14,
      };
    }
  }

  return { nodes, edges };
}
