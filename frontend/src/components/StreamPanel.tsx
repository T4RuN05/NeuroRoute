import { AlertCircle, Check, Copy, LoaderCircle, Square } from 'lucide-react';
import ReactMarkdown, { type Components } from 'react-markdown';
import { useState } from 'react';

import type {
  ConfidenceBreakdown,
  ReplayRecord,
  VerifierResult,
} from '../types/neuroroute';
import ConfidenceRadar from './ConfidenceRadar';
import type { NodeRuntimeState } from './dag/dagLayout';

export type StreamPanelStatus =
  | 'idle'
  | 'streaming'
  | 'escalated'
  | 'completed'
  | 'stopped'
  | 'blocked'
  | 'error';

const MARKDOWN_COMPONENTS: Components = {
  h1: ({ node: _node, ...props }) => (
    <h1 className="mb-3 mt-5 text-[18px] font-semibold tracking-[-0.03em] text-[#ededed]" {...props} />
  ),
  h2: ({ node: _node, ...props }) => (
    <h2 className="mb-2 mt-4 text-[15px] font-semibold tracking-[-0.02em] text-[#ededed]" {...props} />
  ),
  h3: ({ node: _node, ...props }) => (
    <h3 className="mb-2 mt-3 text-[13px] font-medium text-[#ededed]" {...props} />
  ),
  p: ({ node: _node, ...props }) => (
    <p className="my-2 text-[11px] leading-6 text-[var(--ink-secondary)]" {...props} />
  ),
  ul: ({ node: _node, ...props }) => (
    <ul className="my-2 list-disc space-y-1 pl-5 text-[11px] leading-5 text-[var(--ink-secondary)]" {...props} />
  ),
  ol: ({ node: _node, ...props }) => (
    <ol className="my-2 list-decimal space-y-1 pl-5 text-[11px] leading-5 text-[var(--ink-secondary)]" {...props} />
  ),
  li: ({ node: _node, ...props }) => <li className="pl-0.5" {...props} />,
  blockquote: ({ node: _node, ...props }) => (
    <blockquote className="my-3 border-l-2 border-[var(--accent-cyan)]/40 pl-3 text-[var(--ink-muted)]" {...props} />
  ),
  a: ({ node: _node, ...props }) => (
    <a
      className="text-[var(--accent-cyan)] underline decoration-white/20 underline-offset-2 hover:decoration-white/50"
      target="_blank"
      rel="noreferrer noopener"
      {...props}
    />
  ),
  pre: ({ node: _node, ...props }) => (
    <pre className="my-3 max-w-full overflow-x-auto rounded-[8px] border border-white/10 bg-black/50 p-3 text-[10px] leading-5 text-[#d4d4d4]" {...props} />
  ),
  code: ({ node: _node, ...props }) => (
    <code className="rounded-[4px] bg-white/[0.06] px-1 py-0.5 font-mono text-[0.92em] text-[#e5e5e5]" {...props} />
  ),
  table: ({ node: _node, ...props }) => (
    <div className="my-3 max-w-full overflow-x-auto">
      <table className="w-full border-collapse text-left text-[10px]" {...props} />
    </div>
  ),
  th: ({ node: _node, ...props }) => (
    <th className="border-b border-white/15 px-2 py-1.5 font-medium text-[#ededed]" {...props} />
  ),
  td: ({ node: _node, ...props }) => (
    <td className="border-b border-white/[0.07] px-2 py-1.5 text-[var(--ink-secondary)]" {...props} />
  ),
};

export function MarkdownAnswer({ children }: { children: string }) {
  return <ReactMarkdown components={MARKDOWN_COMPONENTS}>{children}</ReactMarkdown>;
}

interface StreamPanelProps {
  status: StreamPanelStatus;
  isRunning: boolean;
  activeNodeId: string | null;
  activeModel: string | null;
  answer: string;
  preEscalationAnswer: string | null;
  budgetGuardrail: string | null;
  error: string | null;
  errorStatus: number | null;
  record: ReplayRecord | null;
  confidenceBreakdown: ConfidenceBreakdown | null;
  verifierResult: VerifierResult | null;
  verifierModel: string | null;
  primaryModel: string | null;
  confidenceThreshold: number | null;
  terminationReason: string | null;
  cachedReplaysCount: number | null;
  runtimeByNodeId: Record<string, NodeRuntimeState>;
  onStop: () => void;
}

function formatUsd(value: number): string {
  return `$${value.toFixed(4)}`;
}

function formatMilliseconds(value: number): string {
  return `${Math.round(value).toLocaleString('en-US')} ms`;
}

function recordString(record: Record<string, unknown>, key: string): string | null {
  const value = record[key];
  return typeof value === 'string' ? value : null;
}

function recordNumber(record: Record<string, unknown>, key: string): number | null {
  const value = record[key];
  return typeof value === 'number' ? value : null;
}

function Citations({ citations }: { citations: Record<string, unknown>[] }) {
  if (citations.length === 0) {
    return null;
  }

  return (
    <section className="mt-4 border-t border-[var(--hairline)] pt-3">
      <p className="technical text-[9px] uppercase tracking-[0.12em] text-[var(--ink-muted)]">
        Sources · {citations.length}
      </p>
      <div className="mt-2 space-y-2">
        {citations.map((citation, index) => {
          const type = recordString(citation, 'type');
          const title = recordString(citation, 'title') ?? 'Untitled source';
          const docId = recordString(citation, 'doc_id');
          const section = recordString(citation, 'section');
          const excerpt = recordString(citation, 'excerpt');
          const url = recordString(citation, 'url');
          const domain = recordString(citation, 'domain');
          const score = recordNumber(citation, 'rrf_score');
          const isHttpUrl = url?.startsWith('https://') || url?.startsWith('http://');

          return (
            <article
              key={`${docId ?? url ?? title}-${index}`}
              className="rounded-[6px] border border-white/[0.07] bg-black/25 px-2.5 py-2"
            >
              <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                <span className="technical rounded-[4px] border border-white/10 px-1 py-0.5 text-[8px] uppercase text-[var(--ink-muted)]">
                  {type ?? 'source'}
                </span>
                {docId && (
                  <span className="technical text-[9px] text-[var(--accent-cyan)]">{docId}</span>
                )}
                {isHttpUrl ? (
                  <a
                    href={url ?? undefined}
                    target="_blank"
                    rel="noreferrer noopener"
                    className="min-w-0 flex-1 truncate text-[10px] text-[var(--ink-primary)] hover:underline"
                  >
                    {title}
                  </a>
                ) : (
                  <span className="min-w-0 flex-1 truncate text-[10px] text-[var(--ink-primary)]">
                    {title}
                  </span>
                )}
                {domain && <span className="technical text-[8px] text-[var(--ink-muted)]">{domain}</span>}
                {section && <span className="technical text-[8px] text-[var(--ink-muted)]">{section}</span>}
                {score !== null && (
                  <span className="technical tabular-nums text-[8px] text-[var(--ink-muted)]">
                    RRF {score.toFixed(3)}
                  </span>
                )}
              </div>
              {excerpt && (
                <p className="mt-1.5 line-clamp-3 text-[9px] leading-4 text-[var(--ink-muted)]">
                  {excerpt}
                </p>
              )}
            </article>
          );
        })}
      </div>
    </section>
  );
}

export default function StreamPanel({
  status,
  isRunning,
  activeNodeId,
  activeModel,
  answer,
  preEscalationAnswer,
  budgetGuardrail,
  error,
  errorStatus,
  record,
  confidenceBreakdown,
  verifierResult,
  verifierModel,
  primaryModel,
  confidenceThreshold,
  terminationReason,
  cachedReplaysCount,
  runtimeByNodeId,
  onStop,
}: StreamPanelProps) {
  const [copyMessage, setCopyMessage] = useState<string | null>(null);
  const displayedAnswer = record?.answer ?? answer;
  const pythonMetadata = runtimeByNodeId.python_sandbox?.metadata;
  const stdout = pythonMetadata ? recordString(pythonMetadata, 'stdout') : null;
  const stderr = pythonMetadata ? recordString(pythonMetadata, 'stderr') : null;
  const exitCode = pythonMetadata ? recordNumber(pythonMetadata, 'exit_code') : null;
  const badgeLabel =
    status === 'streaming'
      ? 'STREAMING'
      : status === 'escalated'
        ? 'ESCALATED'
        : status === 'completed'
          ? 'COMPLETE'
          : status === 'stopped'
            ? 'STOPPED'
          : status === 'blocked'
            ? 'BLOCKED'
            : status === 'error'
              ? 'ERROR'
              : 'READY';
  const badgeTone =
    status === 'completed'
      ? 'border-[rgba(80,227,194,0.22)] bg-[rgba(80,227,194,0.07)] text-[var(--accent-cyan)]'
      : status === 'error' || status === 'blocked'
        ? 'border-[rgba(238,0,0,0.25)] bg-[rgba(238,0,0,0.08)] text-[#ff7070]'
        : status === 'escalated'
          ? 'border-[rgba(245,166,35,0.25)] bg-[rgba(245,166,35,0.08)] text-[var(--accent-amber)]'
          : 'border-white/10 bg-white/[0.035] text-[var(--ink-muted)]';

  const copyAnswer = async (): Promise<void> => {
    if (!displayedAnswer) {
      return;
    }
    if (!navigator.clipboard) {
      setCopyMessage('Clipboard access is unavailable.');
      return;
    }
    try {
      await navigator.clipboard.writeText(displayedAnswer);
      setCopyMessage('Copied');
    } catch (caught) {
      setCopyMessage(
        caught instanceof Error ? caught.message : 'Unable to copy the response.',
      );
    }
  };

  return (
    <article className="geist-glass rounded-[12px] p-4 sm:p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="technical text-[9px] uppercase tracking-[0.14em] text-[var(--ink-muted)]">
            02 / Live Response
          </p>
          <h2 className="mt-1 text-[13px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
            NeuroRoute execution
          </h2>
        </div>
        <div className="flex items-center gap-2">
          <span className={`technical rounded-[6px] border px-2 py-1 text-[8px] tracking-[0.08em] ${badgeTone}`}>
            {isRunning && status === 'streaming' && (
              <LoaderCircle aria-hidden="true" size={10} className="mr-1 inline animate-spin" />
            )}
            {badgeLabel}
          </span>
          {isRunning && (
            <button
              type="button"
              onClick={onStop}
              className="inline-flex items-center gap-1.5 rounded-[6px] border border-white/10 bg-white/[0.025] px-2 py-1 text-[9px] text-[var(--ink-secondary)] hover:border-white/20"
            >
              <Square aria-hidden="true" size={9} />
              Stop
            </button>
          )}
        </div>
      </div>

      {(error || budgetGuardrail) && (
        <div
          role="alert"
          className="mt-3 rounded-[8px] border border-[rgba(238,0,0,0.28)] bg-[rgba(238,0,0,0.07)] px-3 py-2.5"
        >
          <div className="flex items-start gap-2">
            <AlertCircle aria-hidden="true" size={13} className="mt-0.5 shrink-0 text-[#ff7070]" />
            <div className="min-w-0">
              <p className="technical text-[9px] uppercase tracking-[0.08em] text-[#ff8c8c]">
                {errorStatus === 429 ? 'Budget / request blocked' : error ? 'Execution error' : 'Guardrail'}
              </p>
              {error && <p className="mt-1 break-words text-[10px] leading-4 text-[#ffb0b0]">{error}</p>}
              {errorStatus === 429 && cachedReplaysCount !== null && (
                <p className="technical mt-1 text-[9px] leading-4 text-[var(--ink-secondary)]">
                  {cachedReplaysCount} cached replays available in Replay &amp; Audit Log
                </p>
              )}
              {budgetGuardrail && (
                <p className="mt-1 break-words text-[10px] leading-4 text-[#ffb0b0]">
                  {budgetGuardrail}
                </p>
              )}
            </div>
          </div>
        </div>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 border-y border-[var(--hairline)] py-2">
        <span className="technical text-[8px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
          Model
        </span>
        <span className="technical max-w-full truncate text-[9px] text-[var(--ink-primary)]">
          {record?.final_model ?? activeModel ?? 'Awaiting execution'}
        </span>
        {activeNodeId && (
          <span className="technical ml-auto max-w-full truncate text-[8px] text-[var(--accent-blue)]">
            {activeNodeId} · running
          </span>
        )}
      </div>

      {preEscalationAnswer && (
        <details className="mt-3 rounded-[8px] border border-[rgba(245,166,35,0.18)] bg-[rgba(245,166,35,0.035)] p-3">
          <summary className="cursor-pointer text-[10px] font-medium text-[var(--accent-amber)]">
            Pre-escalation draft
          </summary>
          <div className="mt-2 border-t border-[rgba(245,166,35,0.12)] pt-2">
            <MarkdownAnswer>{preEscalationAnswer}</MarkdownAnswer>
          </div>
        </details>
      )}

      <div className="mt-3 min-h-24">
        {displayedAnswer ? (
          <div className="break-words">
            <MarkdownAnswer>{displayedAnswer}</MarkdownAnswer>
          </div>
        ) : isRunning ? (
          <div className="flex min-h-24 items-center gap-2 text-[10px] text-[var(--ink-muted)]">
            <LoaderCircle aria-hidden="true" size={13} className="animate-spin text-[var(--accent-blue)]" />
            Waiting for streamed tokens…
          </div>
        ) : (
          <p className="flex min-h-24 items-center text-[10px] leading-5 text-[var(--ink-muted)]">
            Run a prompt to stream the response, route events, and verified telemetry.
          </p>
        )}
      </div>

      {(stdout || stderr) && (
        <details className="mt-3 rounded-[8px] border border-white/[0.08] bg-black/30 p-3">
          <summary className="cursor-pointer text-[10px] font-medium text-[var(--ink-secondary)]">
            Python sandbox output
            {exitCode !== null && (
              <span className="technical ml-2 text-[9px] text-[var(--ink-muted)]">
                exit {exitCode}
              </span>
            )}
          </summary>
          <div className="mt-2 space-y-2">
            {stdout && (
              <pre className="max-w-full overflow-x-auto whitespace-pre-wrap rounded-[6px] bg-black/50 p-2 text-[9px] leading-4 text-[var(--ink-secondary)]">
                {stdout}
              </pre>
            )}
            {stderr && (
              <pre className="max-w-full overflow-x-auto whitespace-pre-wrap rounded-[6px] bg-[rgba(238,0,0,0.05)] p-2 text-[9px] leading-4 text-[#ff9a9a]">
                {stderr}
              </pre>
            )}
          </div>
        </details>
      )}

      {record && (
        <>
          <Citations citations={record.citations} />
          <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {[
              { label: 'Pathway', value: record.pathway },
              { label: 'Actual cost', value: formatUsd(record.total_cost_usd) },
              { label: 'Frontier estimate', value: formatUsd(record.counterfactual_frontier_usd) },
              { label: 'Latency', value: formatMilliseconds(record.total_latency_ms) },
            ].map((item) => (
              <div key={item.label} className="min-w-0 rounded-[6px] border border-white/[0.07] bg-black/25 px-2 py-1.5">
                <p className="technical text-[8px] uppercase tracking-[0.06em] text-[var(--ink-muted)]">
                  {item.label}
                </p>
                <p className="technical mt-1 truncate tabular-nums text-[9px] text-[var(--ink-primary)]">
                  {item.value}
                </p>
              </div>
            ))}
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[9px] text-[var(--ink-muted)]">
            <span className="technical">Run {record.run_id}</span>
            <span className="technical">End · {record.termination_reason}</span>
            {confidenceBreakdown && (
              <span className="technical tabular-nums">
                Confidence {confidenceBreakdown.composite_score.toFixed(3)}
              </span>
            )}
            {verifierResult && (
              <span className="technical">
                Verifier · {verifierResult.verdict.toUpperCase()}
              </span>
            )}
          </div>
        </>
      )}

      {confidenceBreakdown && (
        <div className="mt-3">
          <ConfidenceRadar
            breakdown={confidenceBreakdown}
            verifierResult={verifierResult}
            verifierModel={verifierModel}
            primaryModel={primaryModel}
            threshold={confidenceThreshold}
            terminationReason={terminationReason ?? record?.termination_reason}
            compact
          />
        </div>
      )}

      {displayedAnswer && (
        <div className="mt-3 flex items-center justify-between gap-2 border-t border-[var(--hairline)] pt-2">
          <span className="text-[9px] text-[var(--ink-muted)]">
            {copyMessage ?? (isRunning ? 'Live response · output may continue' : 'Markdown response')}
          </span>
          <button
            type="button"
            onClick={() => void copyAnswer()}
            className="inline-flex items-center gap-1.5 rounded-[6px] border border-white/10 px-2 py-1 text-[9px] text-[var(--ink-secondary)] hover:border-white/20"
          >
            {copyMessage === 'Copied' ? (
              <Check aria-hidden="true" size={11} />
            ) : (
              <Copy aria-hidden="true" size={11} />
            )}
            Copy
          </button>
        </div>
      )}
    </article>
  );
}
