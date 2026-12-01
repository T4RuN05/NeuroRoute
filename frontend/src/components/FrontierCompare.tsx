import { ArrowLeft, AlertCircle, LoaderCircle, Square } from 'lucide-react';
import { useEffect, useState } from 'react';

import type { DeltaSummaryData } from '../types/neuroroute';
import { MarkdownAnswer } from './StreamPanel';

export interface ComparisonLaneState {
  answer: string;
  activeNodeId: string | null;
  modelId: string | null;
  startedAtMs: number | null;
  latencyMs: number | null;
  costUsd: number | null;
  completed: boolean;
  error: string | null;
}

interface FrontierCompareProps {
  isRunning: boolean;
  startedAtMs: number | null;
  pathway: string | null;
  neuroroute: ComparisonLaneState;
  frontier: ComparisonLaneState;
  preEscalationAnswer: string | null;
  summary: DeltaSummaryData | null;
  error: string | null;
  errorStatus: number | null;
  stopped: boolean;
  onStop: () => void;
  onBack: () => void;
}

function formatUsd(value: number | null): string {
  return value === null ? '—' : `$${value.toFixed(4)}`;
}

function formatDuration(value: number): string {
  return `${(value / 1000).toFixed(1)} s`;
}

function LaneCard({
  title,
  tone,
  lane,
  elapsedMs,
  preEscalationAnswer,
}: {
  title: string;
  tone: 'cyan' | 'blue';
  lane: ComparisonLaneState;
  elapsedMs: number;
  preEscalationAnswer?: string | null;
}) {
  const accent = tone === 'cyan' ? 'var(--accent-cyan)' : 'var(--accent-blue)';
  const borderTone =
    tone === 'cyan'
      ? 'border-[rgba(80,227,194,0.18)]'
      : 'border-[rgba(0,112,243,0.22)]';

  return (
    <article className={`geist-glass min-w-0 rounded-[8px] border ${borderTone} p-3 sm:p-4`}>
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="technical text-[9px] uppercase tracking-[0.12em]" style={{ color: accent }}>
            {title}
          </p>
          <p className="technical mt-1 truncate text-[9px] text-[var(--ink-primary)]">
            {lane.modelId ?? 'Waiting for model'}
          </p>
        </div>
        <span className="technical shrink-0 rounded-[6px] border border-white/10 px-1.5 py-1 text-[8px] tabular-nums text-[var(--ink-muted)]">
          {lane.completed ? 'COMPLETE' : lane.error ? 'ERROR' : lane.activeNodeId ?? 'QUEUED'}
        </span>
      </div>

      {lane.error && (
        <p role="alert" className="mt-3 break-words text-[9px] leading-4 text-[#ff8c8c]">
          {lane.error}
        </p>
      )}

      {preEscalationAnswer && (
        <details className="mt-3 rounded-[6px] border border-[rgba(245,166,35,0.16)] bg-[rgba(245,166,35,0.035)] p-2">
          <summary className="cursor-pointer text-[9px] font-medium text-[var(--accent-amber)]">
            Pre-escalation draft
          </summary>
          <div className="mt-1 border-t border-[rgba(245,166,35,0.12)] pt-1">
            <MarkdownAnswer>{preEscalationAnswer}</MarkdownAnswer>
          </div>
        </details>
      )}

      <div className="mt-2 min-h-40 border-y border-[var(--hairline)] py-2">
        {lane.answer ? (
          <div className="max-h-[360px] overflow-y-auto break-words pr-1">
            <MarkdownAnswer>{lane.answer}</MarkdownAnswer>
          </div>
        ) : lane.error ? (
          <p className="text-[9px] leading-5 text-[var(--ink-muted)]">This lane did not return a response.</p>
        ) : (
          <p className="flex min-h-36 items-center text-[9px] text-[var(--ink-muted)]">
            Waiting for streamed output…
          </p>
        )}
      </div>

      <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
        <span className="technical text-[8px] text-[var(--ink-muted)]">
          {lane.activeNodeId ? `Node · ${lane.activeNodeId}` : 'Lane telemetry'}
        </span>
        <div className="technical flex items-center gap-2 text-[9px] tabular-nums text-[var(--ink-secondary)]">
          <span>{formatUsd(lane.costUsd)}</span>
          <span>{formatDuration(lane.latencyMs ?? elapsedMs)}</span>
        </div>
      </div>
    </article>
  );
}

export default function FrontierCompare({
  isRunning,
  startedAtMs,
  pathway,
  neuroroute,
  frontier,
  preEscalationAnswer,
  summary,
  error,
  errorStatus,
  stopped,
  onStop,
  onBack,
}: FrontierCompareProps) {
  const [now, setNow] = useState(Date.now());

  useEffect(() => {
    if (!isRunning) {
      return;
    }
    const timer = window.setInterval(() => setNow(Date.now()), 100);
    return () => window.clearInterval(timer);
  }, [isRunning]);

  const elapsedFor = (lane: ComparisonLaneState): number => {
    if (lane.latencyMs !== null) {
      return lane.latencyMs;
    }
    const start = lane.startedAtMs ?? startedAtMs;
    return start === null ? 0 : Math.max(0, now - start);
  };

  return (
    <article className="geist-glass rounded-[12px] p-4 sm:p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="technical text-[9px] uppercase tracking-[0.14em] text-[var(--ink-muted)]">
            02 / Live comparison
          </p>
          <h2 className="mt-1 text-[13px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
            NeuroRoute vs Frontier
          </h2>
          <p className="technical mt-1 text-[8px] text-[var(--ink-muted)]">
            {pathway ?? 'Route pending'} · independent lanes
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onBack}
            className="inline-flex items-center gap-1.5 rounded-[6px] border border-white/10 px-2 py-1.5 text-[9px] text-[var(--ink-secondary)] hover:border-white/20"
          >
            <ArrowLeft aria-hidden="true" size={11} />
            Single run
          </button>
          {isRunning && (
            <button
              type="button"
              onClick={onStop}
              className="inline-flex items-center gap-1.5 rounded-[6px] border border-white/10 bg-white/[0.025] px-2 py-1.5 text-[9px] text-[var(--ink-secondary)] hover:border-white/20"
            >
              <Square aria-hidden="true" size={9} />
              Stop
            </button>
          )}
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="mt-3 flex items-start gap-2 rounded-[8px] border border-[rgba(238,0,0,0.28)] bg-[rgba(238,0,0,0.07)] px-3 py-2.5 text-[10px] leading-4 text-[#ff9a9a]"
        >
          <AlertCircle aria-hidden="true" size={13} className="mt-0.5 shrink-0 text-[#ff7070]" />
          <div>
            <p className="technical mb-1 text-[9px] uppercase tracking-[0.08em] text-[#ff8c8c]">
              {errorStatus === 429 ? 'Budget / request blocked' : 'Comparison error'}
            </p>
            <p className="break-words">{error}</p>
          </div>
        </div>
      )}

      <div className="mt-4 grid min-w-0 gap-3 xl:grid-cols-2">
        <LaneCard
          title="NeuroRoute · adaptive"
          tone="cyan"
          lane={neuroroute}
          elapsedMs={elapsedFor(neuroroute)}
          preEscalationAnswer={preEscalationAnswer}
        />
        <LaneCard
          title="Frontier · fixed tier 3"
          tone="blue"
          lane={frontier}
          elapsedMs={elapsedFor(frontier)}
        />
      </div>

      <section
        aria-live="polite"
        className="mt-3 rounded-[8px] border border-white/[0.08] bg-black/25 p-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="technical text-[9px] uppercase tracking-[0.1em] text-[var(--ink-muted)]">
            Live delta summary
          </p>
          {isRunning && !summary && (
            <span className="technical inline-flex items-center gap-1.5 text-[8px] text-[var(--ink-muted)]">
              <LoaderCircle aria-hidden="true" size={10} className="animate-spin" />
              Awaiting both lanes
            </span>
          )}
        </div>
        {summary ? (
          <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {[
              { label: 'Pathway', value: summary.neuroroute_pathway },
              { label: 'Cost saved', value: `${formatUsd(summary.usd_saved)} · ${summary.pct_cost_saved.toFixed(1)}%` },
              { label: 'Time saved', value: `${summary.ms_saved.toLocaleString('en-US')} ms · ${summary.pct_latency_saved.toFixed(1)}%` },
              { label: 'INR saved', value: `₹${summary.inr_saved.toFixed(4)}` },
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
            <p className="col-span-2 text-[8px] text-[var(--ink-muted)] sm:col-span-4">
              {summary.neuroroute_model} vs {summary.frontier_model}
            </p>
          </div>
        ) : (
          <p className="mt-2 text-[9px] leading-4 text-[var(--ink-muted)]">
            {isRunning
              ? 'Savings and latency deltas appear when both lanes complete.'
              : error
                ? 'A lane did not finish, so no complete delta is available.'
                : stopped || neuroroute.answer || frontier.answer
                  ? 'Comparison stopped before both lanes completed.'
                  : 'Run a frontier race to compare cost and latency.'}
          </p>
        )}
      </section>
    </article>
  );
}
