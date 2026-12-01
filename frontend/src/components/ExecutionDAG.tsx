import {
  Background,
  BackgroundVariant,
  Controls,
  MarkerType,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Edge,
  type NodeMouseHandler,
} from '@xyflow/react';
import { RotateCcw } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import type { DAGPlan } from '../types/neuroroute';
import NeuroNode from './dag/NeuroNode';
import NodeInspector from './dag/NodeInspector';
import {
  buildDagFlowElements,
  type EscalationOverlay,
  type NeuroFlowNode,
  type NodeRuntimeState,
} from './dag/dagLayout';

const NODE_TYPES = { neuroNode: NeuroNode } as const;

interface ExecutionDAGProps {
  plan: DAGPlan | null;
  runtimeByNodeId?: Record<string, NodeRuntimeState>;
  escalation?: EscalationOverlay | null;
}

function topologyKey(
  plan: DAGPlan | null,
  escalation: EscalationOverlay | null,
): string {
  if (!plan) {
    return 'empty';
  }
  return [
    plan.pathway,
    plan.nodes.map((node) => node.id).join(','),
    escalation ? 'escalation' : 'preview',
  ].join('|');
}

function AutoFitController({ graphKey }: { graphKey: string }) {
  const { fitView } = useReactFlow<NeuroFlowNode, Edge>();

  useEffect(() => {
    const frame = window.requestAnimationFrame(() => {
      void fitView({ padding: 0.22, duration: 220 });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [fitView, graphKey]);

  return null;
}

function FlowCanvas({
  plan,
  runtimeByNodeId,
  escalation,
}: ExecutionDAGProps) {
  const elements = useMemo(
    () => buildDagFlowElements(plan, runtimeByNodeId, escalation),
    [plan, runtimeByNodeId, escalation],
  );
  const graphKey = useMemo(
    () => topologyKey(plan, escalation ?? null),
    [plan, escalation],
  );
  const [nodes, setNodes, onNodesChange] =
    useNodesState<NeuroFlowNode>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const previousGraphKey = useRef<string | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const { fitView } = useReactFlow<NeuroFlowNode, Edge>();

  useEffect(() => {
    const topologyChanged = previousGraphKey.current !== graphKey;

    setNodes((currentNodes) => {
      if (topologyChanged) {
        return elements.nodes;
      }

      const currentById = new Map(currentNodes.map((node) => [node.id, node]));
      return elements.nodes.map((nextNode) => {
        const currentNode = currentById.get(nextNode.id);
        return currentNode
          ? {
              ...nextNode,
              position: currentNode.position,
              selected: currentNode.selected,
            }
          : nextNode;
      });
    });
    setEdges(elements.edges);
    previousGraphKey.current = graphKey;

    if (
      selectedNodeId &&
      !elements.nodes.some((node) => node.id === selectedNodeId)
    ) {
      setSelectedNodeId(null);
    }
  }, [elements, graphKey, selectedNodeId, setEdges, setNodes]);

  const handleNodeClick: NodeMouseHandler<NeuroFlowNode> = useCallback(
    (_event, node) => setSelectedNodeId(node.id),
    [],
  );

  const closeInspector = useCallback(() => {
    setSelectedNodeId(null);
    setNodes((currentNodes) =>
      currentNodes.map((node) =>
        node.selected ? { ...node, selected: false } : node,
      ),
    );
  }, [setNodes]);

  const resetView = useCallback(() => {
    void fitView({ padding: 0.22, duration: 220 });
  }, [fitView]);

  const selectedNode =
    nodes.find((node) => node.id === selectedNodeId) ?? null;

  return (
    <article className="geist-glass rounded-[12px] p-4 sm:p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2.5">
            <span className="technical text-[10px] text-[var(--ink-muted)]">01</span>
            <h2 className="text-[13px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
              Execution topology
            </h2>
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-1.5">
            <span className="technical rounded-[6px] border border-[var(--hairline)] bg-black/25 px-2 py-1 text-[8px] uppercase text-[var(--ink-secondary)]">
              {plan?.pathway ?? 'NO ROUTE'}
            </span>
            <span className="technical max-w-[190px] truncate rounded-[6px] border border-[var(--hairline)] bg-black/25 px-2 py-1 text-[8px] text-[var(--ink-muted)]">
              {plan?.selected_model ?? 'Select a scenario'}
            </span>
            <span className="technical text-[8px] text-[var(--ink-muted)]">
              {elements.nodes.length} NODES · {elements.edges.length} EDGES
            </span>
          </div>
        </div>
        <button
          type="button"
          disabled={!plan || elements.nodes.length === 0}
          onClick={resetView}
          className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-[6px] border border-white/10 bg-white/[0.025] px-2.5 text-[9px] font-medium text-[var(--ink-secondary)] transition-colors hover:border-white/20 hover:bg-white/[0.05] disabled:cursor-not-allowed disabled:opacity-40"
        >
          <RotateCcw aria-hidden="true" size={11} />
          Reset view
        </button>
      </div>

      <div className="relative mt-4 h-[320px] w-full overflow-hidden rounded-[8px] border border-[var(--hairline)] bg-black/35 sm:h-[360px]">
        {plan && nodes.length > 0 ? (
          <ReactFlow<NeuroFlowNode, Edge>
            nodes={nodes}
            edges={edges}
            nodeTypes={NODE_TYPES}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onNodeClick={handleNodeClick}
            nodesConnectable={false}
            edgesReconnectable={false}
            fitView
            fitViewOptions={{ padding: 0.22 }}
            minZoom={0.15}
            maxZoom={1.6}
            panOnDrag
            zoomOnScroll
            proOptions={{ hideAttribution: false }}
            defaultEdgeOptions={{
              markerEnd: {
                type: MarkerType.ArrowClosed,
                color: 'rgba(255,255,255,0.22)',
              },
            }}
          >
            <Background
              variant={BackgroundVariant.Dots}
              gap={18}
              size={1}
              color="rgba(255,255,255,0.08)"
            />
            <Controls showInteractive={false} position="bottom-right" />
          </ReactFlow>
        ) : (
          <div className="flex h-full flex-col items-center justify-center px-6 text-center">
            <span className="technical text-[8px] uppercase tracking-[0.14em] text-[var(--ink-muted)]">
              Dag visualizer · idle
            </span>
            <p className="mt-2 max-w-sm text-[11px] leading-5 text-[var(--ink-secondary)]">
              Select a scenario or enter a prompt to compile the live execution DAG.
            </p>
          </div>
        )}
      </div>

      {plan && (
        <AutoFitController graphKey={graphKey} />
      )}
      <NodeInspector node={selectedNode} onClose={closeInspector} />
    </article>
  );
}

export default function ExecutionDAG(props: ExecutionDAGProps) {
  return (
    <ReactFlowProvider>
      <FlowCanvas {...props} />
    </ReactFlowProvider>
  );
}
