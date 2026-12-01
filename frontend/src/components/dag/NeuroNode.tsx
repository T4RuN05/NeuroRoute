import { memo } from 'react';
import {
  ArrowUpRight,
  Check,
  CircleAlert,
} from 'lucide-react';
import {
  Handle,
  Position,
  type NodeProps,
} from '@xyflow/react';

import type { NeuroFlowNode, NodeExecutionStatus } from './dagLayout';

const STATUS_LABELS: Record<NodeExecutionStatus, string> = {
  pending: 'PENDING',
  running: 'RUNNING',
  completed: 'COMPLETED',
  escalated: 'ESCALATED',
  failed: 'FAILED',
};

function shortModelName(modelId: string): string {
  const shortNames: Record<string, string> = {
    'gemini-3.1-flash-lite': '3.1-flash-lite',
    'gemini-3.8-flash': '3.8-flash',
    'gemini-3.1-pro-preview': '3.1-pro-preview',
    'gemini-embedding-001': 'embedding-001',
    'local-sandbox': 'local-sandbox',
  };
  return shortNames[modelId] ?? modelId;
}

function statusBorder(status: NodeExecutionStatus): string {
  switch (status) {
    case 'running':
      return 'border-[#0070f3]/70';
    case 'completed':
      return 'border-[#50e3c2]/45';
    case 'escalated':
      return 'border-[#f5a623]/70';
    case 'failed':
      return 'border-[#ee0000]/70';
    default:
      return 'border-white/10';
  }
}

function statusColor(status: NodeExecutionStatus): string {
  switch (status) {
    case 'running':
      return 'text-[#50a5ff]';
    case 'completed':
      return 'text-[#50e3c2]';
    case 'escalated':
      return 'text-[#f5a623]';
    case 'failed':
      return 'text-[#ff6b6b]';
    default:
      return 'text-[var(--ink-muted)]';
  }
}

function statusGlow(status: NodeExecutionStatus): string {
  if (status === 'running') {
    return '0 0 18px rgba(0, 112, 243, 0.16)';
  }
  if (status === 'escalated') {
    return '0 0 18px rgba(245, 166, 35, 0.16)';
  }
  return 'none';
}

function StatusMark({ status }: { status: NodeExecutionStatus }) {
  if (status === 'completed') {
    return <Check aria-hidden="true" size={12} />;
  }
  if (status === 'escalated') {
    return <ArrowUpRight aria-hidden="true" size={12} />;
  }
  if (status === 'failed') {
    return <CircleAlert aria-hidden="true" size={12} />;
  }
  if (status === 'running') {
    return <span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-[#0070f3]" />;
  }
  return <span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-white/25" />;
}

function NeuroNodeView({ data, selected }: NodeProps<NeuroFlowNode>) {
  const { spec, runtime, status } = data;
  const modelId = runtime?.modelId ?? spec.model_id;
  const thinkingLevel = runtime?.thinkingLevel ?? spec.thinking_level;
  const latency = runtime?.latencyMs;
  const cost = runtime?.costUsd;
  const isRunning = status === 'running';
  const isEscalated = status === 'escalated';

  return (
    <div
      className={`relative flex h-[92px] w-[212px] flex-col justify-between rounded-[8px] border p-2.5 text-left shadow-[0_8px_24px_rgba(0,0,0,0.38)] transition-[border-color,box-shadow] ${
        statusBorder(status)
      } ${selected ? 'ring-1 ring-white/40' : ''}`}
      style={{
        background: 'rgba(14, 14, 14, 0.88)',
        backdropFilter: 'blur(12px)',
        boxShadow:
          statusGlow(status) === 'none'
            ? '0 8px 24px rgba(0, 0, 0, 0.38)'
            : `0 8px 24px rgba(0, 0, 0, 0.38), ${statusGlow(status)}`,
      }}
    >
      <Handle
        type="target"
        position={Position.Left}
        className="!h-1.5 !w-1.5 !border-black !bg-white/30"
        style={{ top: '56%' }}
      />
      <div className="flex items-center justify-between gap-2">
        <span className="technical truncate text-[8px] uppercase tracking-[0.1em] text-[var(--ink-muted)]">
          {spec.kind}
        </span>
        <span className={`technical inline-flex shrink-0 items-center gap-1 text-[7px] ${statusColor(status)}`}>
          <span className={isRunning ? 'dag-running-pulse rounded-full' : isEscalated ? 'rounded-full' : ''}>
            <StatusMark status={status} />
          </span>
          {STATUS_LABELS[status]}
        </span>
      </div>

      <div className="flex min-w-0 items-center gap-1.5">
        <p className="min-w-0 flex-1 truncate text-[12px] font-medium text-[#ededed]">
          {spec.label}
        </p>
        {modelId && (
          <span className="technical max-w-[86px] shrink-0 truncate rounded-[4px] border border-white/10 bg-white/[0.035] px-1 py-0.5 text-[7px] text-[var(--ink-secondary)]">
            {shortModelName(modelId)}
          </span>
        )}
      </div>

      <div className="flex min-w-0 items-center justify-between gap-1.5">
        {thinkingLevel ? (
          <span className="technical shrink-0 text-[7px] uppercase tracking-[0.06em] text-[var(--ink-muted)]">
            {thinkingLevel}
          </span>
        ) : (
          <span className="technical shrink-0 text-[7px] text-[var(--ink-muted)]">
            {runtime ? STATUS_LABELS[status] : 'PREVIEW'}
          </span>
        )}
        <span className="technical min-w-0 truncate text-right text-[9px] tabular-nums text-[var(--ink-secondary)]">
          {latency !== undefined ? `${latency.toFixed(0)} ms` : `~${spec.est_latency_ms} ms`}
          <span className="mx-1 text-white/20">·</span>
          {cost !== undefined
            ? `$${cost.toFixed(4)}`
            : `~$${spec.est_cost_usd.toFixed(4)}`}
        </span>
      </div>
      <Handle
        type="source"
        position={Position.Right}
        className="!h-1.5 !w-1.5 !border-black !bg-white/30"
        style={{ top: '44%' }}
      />
    </div>
  );
}

const NeuroNode = memo(NeuroNodeView);

export default NeuroNode;
