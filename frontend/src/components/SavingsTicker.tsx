import { ArrowDownRight, ArrowUpRight, CircleDollarSign } from 'lucide-react';
import { useEffect, useState } from 'react';

import { fetchReplayAggregates } from '../lib/api';
import type { ReplayAggregates } from '../types/neuroroute';

const REFRESH_INTERVAL_MS = 15_000;

function formatAmount(value: number, digits = 4): string {
  return value.toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function formatCount(value: number): string {
  return new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 }).format(value);
}

function budgetLabel(status: ReplayAggregates['budget_status']): string {
  if (status === 'economy_override') {
    return 'Economy override';
  }
  if (status === 'blocked') {
    return 'Blocked';
  }
  return 'OK';
}

function budgetTone(status: ReplayAggregates['budget_status']): string {
  if (status === 'blocked') {
    return 'border-[rgba(238,0,0,0.25)] bg-[rgba(238,0,0,0.08)] text-[#ff7070]';
  }
  if (status === 'economy_override') {
    return 'border-[rgba(245,166,35,0.25)] bg-[rgba(245,166,35,0.08)] text-[var(--accent-amber)]';
  }
  return 'border-[rgba(80,227,194,0.22)] bg-[rgba(80,227,194,0.07)] text-[var(--accent-cyan)]';
}

export default function SavingsTicker({ refreshKey = 0 }: { refreshKey?: number }) {
  const [aggregates, setAggregates] = useState<ReplayAggregates | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;

    const refresh = async (): Promise<void> => {
      try {
        const result = await fetchReplayAggregates('all', controller.signal);
        setAggregates(result);
        setError(null);
      } catch (caught) {
        if (!controller.signal.aborted) {
          setError(
            caught instanceof Error
              ? caught.message
              : 'Unable to load savings telemetry.',
          );
        }
      } finally {
        if (!controller.signal.aborted) {
          timer = window.setTimeout(() => {
            void refresh();
          }, REFRESH_INTERVAL_MS);
        }
      }
    };

    void refresh();
    return () => {
      controller.abort();
      if (timer !== undefined) {
        window.clearTimeout(timer);
      }
    };
  }, [refreshKey]);

  const saved = aggregates?.net_savings_usd ?? 0;
  const savedInr = aggregates?.net_savings_inr ?? 0;
  const budgetStatus = aggregates?.budget_status ?? 'ok';

  return (
    <section
      aria-label="Live cost and budget telemetry"
      aria-live="polite"
      className="grid grid-cols-2 gap-2 py-2 md:grid-cols-4 md:gap-3"
    >
      <div className="rounded-[8px] border border-[var(--hairline)] bg-white/[0.025] px-3 py-2.5">
        <p className="technical text-[9px] uppercase tracking-[0.12em] text-[var(--ink-muted)]">
          Total runs
        </p>
        <p className="technical mt-1 text-[15px] leading-none text-[var(--ink-primary)]">
          {aggregates ? formatCount(aggregates.total_runs) : '—'}
        </p>
      </div>

      <div className="rounded-[8px] border border-[var(--hairline)] bg-white/[0.025] px-3 py-2.5">
        <p className="technical text-[9px] uppercase tracking-[0.12em] text-[var(--ink-muted)]">
          Spend · cumulative
        </p>
        <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="technical text-[11px] text-[var(--ink-secondary)]">
            NR <span className="text-[var(--ink-primary)]">${formatAmount(aggregates?.total_neuroroute_usd ?? 0)}</span>
          </span>
          <span className="technical text-[11px] text-[var(--ink-secondary)]">
            <span className="text-[var(--ink-muted)]">PRO</span>{' '}
            <span className="text-[var(--ink-primary)]">${formatAmount(aggregates?.total_frontier_usd ?? 0)}</span>
          </span>
        </div>
      </div>

      <div className="rounded-[8px] border border-[var(--hairline)] bg-white/[0.025] px-3 py-2.5">
        <p className="technical text-[9px] uppercase tracking-[0.12em] text-[var(--ink-muted)]">
          Net saved
        </p>
        <div className="mt-1 flex items-baseline gap-2">
          {saved >= 0 ? (
            <ArrowDownRight aria-hidden="true" size={13} className="text-[var(--accent-cyan)]" />
          ) : (
            <ArrowUpRight aria-hidden="true" size={13} className="text-[var(--accent-amber)]" />
          )}
          <span className="technical text-[13px] text-[var(--ink-primary)]">
            ${formatAmount(Math.abs(saved))}
          </span>
          <span className="technical text-[10px] text-[var(--ink-muted)]">
            ₹{formatAmount(Math.abs(savedInr))} · {formatAmount(aggregates?.net_savings_pct ?? 0, 1)}%
          </span>
        </div>
      </div>

      <div className="rounded-[8px] border border-[var(--hairline)] bg-white/[0.025] px-3 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <p className="technical text-[9px] uppercase tracking-[0.12em] text-[var(--ink-muted)]">
            Daily budget guard
          </p>
          <CircleDollarSign aria-hidden="true" size={13} className="text-[var(--ink-muted)]" />
        </div>
        <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1">
          <span
            className={`rounded-[6px] border px-1.5 py-0.5 text-[9px] font-medium uppercase tracking-[0.06em] ${budgetTone(budgetStatus)}`}
          >
            {aggregates ? budgetLabel(budgetStatus) : 'Loading'}
          </span>
          <span className="technical text-[10px] text-[var(--ink-secondary)]">
            ${formatAmount(aggregates?.daily_spend_usd ?? 0)} / ${formatAmount(aggregates?.daily_cap_usd ?? 0)}
          </span>
        </div>
      </div>

      {error && (
        <p className="col-span-2 px-1 text-[10px] text-[var(--ink-muted)] md:col-span-4">
          Telemetry unavailable · {error}
        </p>
      )}
    </section>
  );
}
