import { X } from 'lucide-react';
import { useEffect } from 'react';

import type { NeuroFlowNode, NodeExecutionStatus } from './dagLayout';

interface NodeInspectorProps {
  node: NeuroFlowNode | null;
  onClose: () => void;
}

const INR_PER_USD = 92.29;

const STATUS_TONES: Record<NodeExecutionStatus, string> = {
  pending: 'border-white/10 bg-white/[0.035] text-[var(--ink-muted)]',
  running: 'border-[rgba(0,112,243,0.3)] bg-[rgba(0,112,243,0.08)] text-[#50a5ff]',
  completed: 'border-[rgba(80,227,194,0.25)] bg-[rgba(80,227,194,0.07)] text-[var(--accent-cyan)]',
  escalated: 'border-[rgba(245,166,35,0.25)] bg-[rgba(245,166,35,0.07)] text-[var(--accent-amber)]',
  failed: 'border-[rgba(238,0,0,0.25)] bg-[rgba(238,0,0,0.07)] text-[#ff7070]',
};

function formatValue(value: unknown): string {
  if (typeof value === 'string') {
    return value;
  }
  return JSON.stringify(value, null, 2) ?? String(value);
}

function firstValue(
  metadata: Record<string, unknown>,
  keys: string[],
): { key: string; value: unknown } | null {
  for (const key of keys) {
    if (metadata[key] !== undefined && metadata[key] !== null) {
      return { key, value: metadata[key] };
    }
  }
  return null;
}

function MetadataBlock({ label, value }: { label: string; value: unknown }) {
  return (
    <div className="min-w-0 rounded-[8px] border border-[var(--hairline)] bg-black/25 p-3">
      <p className="technical text-[8px] uppercase tracking-[0.1em] text-[var(--ink-muted)]">
        {label}
      </p>
      <pre className="technical mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-words text-[9px] leading-4 text-[var(--ink-secondary)]">
        {formatValue(value)}
      </pre>
    </div>
  );
}

export default function NodeInspector({ node, onClose }: NodeInspectorProps) {
  useEffect(() => {
    if (!node) {
      return;
    }

    const handleKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        onClose();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [node, onClose]);

  if (!node) {
    return null;
  }

  const { spec, runtime, status, escalation } = node.data;
  const metadata = runtime?.metadata ?? escalation?.metadata ?? {};
  const modelId = runtime?.modelId ?? spec.model_id;
  const thinkingLevel = runtime?.thinkingLevel ?? spec.thinking_level;
  const usage = runtime?.usage ?? escalation?.usage ?? null;
  const latency = runtime?.latencyMs;
  const cost = runtime?.costUsd;
  const actualCost = cost !== undefined;
  const actualLatency = latency !== undefined;

  const prompt = firstValue(metadata, ['prompt', 'input_prompt']);
  const output = firstValue(metadata, ['output', 'response', 'answer', 'result']);
  const stdout = firstValue(metadata, ['stdout']);
  const stderr = firstValue(metadata, ['stderr']);
  const documentIds = firstValue(metadata, [
    'retrieved_doc_ids',
    'retrieved_ids',
    'doc_ids',
  ]);
  const citations = firstValue(metadata, ['citation_count', 'citations']);
  const verdict = firstValue(metadata, ['verdict']);
  const reasoningGaps = firstValue(metadata, ['reasoning_gaps']);
  const knownKeys = new Set([
    prompt?.key,
    output?.key,
    stdout?.key,
    stderr?.key,
    documentIds?.key,
    citations?.key,
    verdict?.key,
    reasoningGaps?.key,
  ]);
  const additionalMetadata = Object.fromEntries(
    Object.entries(metadata).filter(([key]) => !knownKeys.has(key)),
  );
  const citationCount =
    typeof citations?.value === 'number'
      ? citations.value
      : Array.isArray(citations?.value)
        ? citations.value.length
        : undefined;
  const latencyValue = latency ?? spec.est_latency_ms;
  const costValue = cost ?? spec.est_cost_usd;

  return (
    <section
      aria-labelledby="node-inspector-title"
      className="geist-glass mt-3 rounded-[12px] p-4"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="technical text-[8px] uppercase tracking-[0.12em] text-[var(--ink-muted)]">
            Node telemetry
          </p>
          <h3
            id="node-inspector-title"
            className="mt-1 truncate text-[13px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]"
          >
            {spec.label}
          </h3>
        </div>
        <button
          type="button"
          aria-label="Close node inspector"
          onClick={onClose}
          className="flex h-7 w-7 shrink-0 items-center justify-center rounded-[6px] border border-white/10 text-[var(--ink-muted)] transition-colors hover:border-white/20 hover:text-[var(--ink-primary)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent-cyan)]"
        >
          <X aria-hidden="true" size={13} />
        </button>
      </div>

      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
        <div className="min-w-0 rounded-[8px] border border-[var(--hairline)] bg-black/25 px-2.5 py-2">
          <p className="technical text-[8px] uppercase text-[var(--ink-muted)]">Node ID</p>
          <p className="technical mt-1 truncate text-[9px] text-[var(--ink-primary)]">
            {spec.id}
          </p>
        </div>
        <div className="min-w-0 rounded-[8px] border border-[var(--hairline)] bg-black/25 px-2.5 py-2">
          <p className="technical text-[8px] uppercase text-[var(--ink-muted)]">Kind</p>
          <p className="technical mt-1 truncate text-[9px] text-[var(--ink-primary)]">
            {spec.kind}
          </p>
        </div>
        <div className="min-w-0 rounded-[8px] border border-[var(--hairline)] bg-black/25 px-2.5 py-2">
          <p className="technical text-[8px] uppercase text-[var(--ink-muted)]">Status</p>
          <span
            className={`technical mt-1 inline-flex rounded-[6px] border px-1.5 py-0.5 text-[8px] uppercase ${STATUS_TONES[status]}`}
          >
            {status}
          </span>
        </div>
        <div className="min-w-0 rounded-[8px] border border-[var(--hairline)] bg-black/25 px-2.5 py-2">
          <p className="technical text-[8px] uppercase text-[var(--ink-muted)]">Model ID</p>
          <p className="technical mt-1 truncate text-[9px] text-[var(--ink-primary)]">
            {modelId ?? '—'}
          </p>
        </div>
        <div className="min-w-0 rounded-[8px] border border-[var(--hairline)] bg-black/25 px-2.5 py-2">
          <p className="technical text-[8px] uppercase text-[var(--ink-muted)]">
            Thinking level
          </p>
          <p className="technical mt-1 truncate text-[9px] text-[var(--ink-primary)]">
            {thinkingLevel ?? '—'}
          </p>
        </div>
        <div className="min-w-0 rounded-[8px] border border-[var(--hairline)] bg-black/25 px-2.5 py-2">
          <p className="technical text-[8px] uppercase text-[var(--ink-muted)]">
            Max output tokens
          </p>
          <p className="technical mt-1 text-[9px] text-[var(--ink-primary)]">
            {spec.max_output_tokens ?? '—'}
          </p>
        </div>
      </div>

      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
        <div className="rounded-[8px] border border-[var(--hairline)] bg-black/25 px-2.5 py-2">
          <p className="technical text-[8px] uppercase text-[var(--ink-muted)]">Latency</p>
          <p className="technical mt-1 text-[10px] tabular-nums text-[var(--ink-primary)]">
            {actualLatency ? '' : '~'}
            {latencyValue.toFixed(1)} ms
          </p>
          <p className="technical mt-0.5 text-[7px] uppercase text-[var(--ink-muted)]">
            {actualLatency ? 'Actual' : 'Estimated'}
          </p>
        </div>
        <div className="rounded-[8px] border border-[var(--hairline)] bg-black/25 px-2.5 py-2">
          <p className="technical text-[8px] uppercase text-[var(--ink-muted)]">Cost</p>
          <p className="technical mt-1 text-[10px] tabular-nums text-[var(--ink-primary)]">
            {actualCost ? '' : '~'}${costValue.toFixed(4)}
          </p>
          <p className="technical mt-0.5 text-[7px] uppercase text-[var(--ink-muted)]">
            {actualCost ? 'Actual · ' : 'Estimated · '}
            ₹{(costValue * INR_PER_USD).toFixed(2)}
          </p>
        </div>
        <div className="rounded-[8px] border border-[var(--hairline)] bg-black/25 px-2.5 py-2">
          <p className="technical text-[8px] uppercase text-[var(--ink-muted)]">Token usage</p>
          {usage ? (
            <p className="technical mt-1 text-[9px] tabular-nums text-[var(--ink-primary)]">
              {usage.prompt_tokens} / {usage.candidates_tokens} / {usage.thoughts_tokens}
            </p>
          ) : (
            <p className="technical mt-1 text-[9px] text-[var(--ink-muted)]">Not recorded</p>
          )}
          <p className="technical mt-0.5 text-[7px] uppercase text-[var(--ink-muted)]">
            Prompt / candidates / thoughts
          </p>
        </div>
      </div>

      {escalation?.reasons && escalation.reasons.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {escalation.reasons.map((reason) => (
            <span
              key={reason}
              className="technical rounded-[6px] border border-[rgba(245,166,35,0.2)] bg-[rgba(245,166,35,0.05)] px-2 py-1 text-[8px] text-[var(--accent-amber)]"
            >
              {reason}
            </span>
          ))}
        </div>
      )}

      {(prompt ||
        output ||
        stdout ||
        stderr ||
        documentIds ||
        citations ||
        verdict ||
        reasoningGaps ||
        Object.keys(additionalMetadata).length > 0) && (
        <div className="mt-3 grid gap-2 sm:grid-cols-2">
          {prompt && <MetadataBlock label="Prompt" value={prompt.value} />}
          {output && <MetadataBlock label="Output" value={output.value} />}
          {stdout && <MetadataBlock label="stdout" value={stdout.value} />}
          {stderr && <MetadataBlock label="stderr" value={stderr.value} />}
          {documentIds && (
            <MetadataBlock label="Retrieved RAG document IDs" value={documentIds.value} />
          )}
          {citations && (
            <MetadataBlock
              label="Search citations"
              value={citationCount ?? citations.value}
            />
          )}
          {verdict && <MetadataBlock label="Verifier verdict" value={verdict.value} />}
          {reasoningGaps && (
            <MetadataBlock label="Verifier reasoning gaps" value={reasoningGaps.value} />
          )}
          {Object.keys(additionalMetadata).length > 0 && (
            <MetadataBlock label="Additional metadata" value={additionalMetadata} />
          )}
        </div>
      )}

      {!runtime && !escalation && (
        <p className="mt-3 text-[9px] leading-4 text-[var(--ink-muted)]">
          No runtime telemetry is attached yet; shown values are compiled estimates.
        </p>
      )}
    </section>
  );
}
