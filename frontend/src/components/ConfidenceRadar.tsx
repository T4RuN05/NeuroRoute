import {
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from 'recharts';

import type {
  ConfidenceBreakdown,
  VerifierResult,
} from '../types/neuroroute';

export interface ConfidenceRadarProps {
  breakdown: ConfidenceBreakdown | null;
  verifierResult?: VerifierResult | null;
  verifierModel?: string | null;
  primaryModel?: string | null;
  threshold?: number | null;
  terminationReason?: string | null;
  compact?: boolean;
}

const SIGNALS = [
  {
    key: 'whitebox_logprobs',
    label: 'White-Box Logprobs',
    chartLabel: 'White-Box',
  },
  {
    key: 'deterministic_grounding',
    label: 'Deterministic Grounding',
    chartLabel: 'Deterministic',
  },
  {
    key: 'blackbox_consistency',
    label: 'Black-Box Consistency',
    chartLabel: 'Black-Box',
  },
  {
    key: 'cross_tier_verifier',
    label: 'Cross-Tier Verifier',
    chartLabel: 'Cross-Tier',
  },
] as const;

type SignalKey = (typeof SIGNALS)[number]['key'];

interface RadarDatum {
  signal: string;
  score: number;
}

function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function unitScore(value: unknown): number | null {
  const score = finiteNumber(value);
  return score === null ? null : Math.max(0, Math.min(1, score));
}

function signalStatus(
  key: SignalKey,
  breakdown: ConfidenceBreakdown,
): 'Active' | 'Bypassed' | 'Idle' {
  if (
    key === 'whitebox_logprobs' &&
    breakdown.whitebox_available === false
  ) {
    return 'Bypassed';
  }
  return Object.prototype.hasOwnProperty.call(breakdown.active_signals, key)
    ? 'Active'
    : 'Idle';
}

function statusTone(status: 'Active' | 'Bypassed' | 'Idle'): string {
  if (status === 'Active') {
    return 'text-[var(--accent-cyan)]';
  }
  if (status === 'Bypassed') {
    return 'text-[var(--accent-amber)]';
  }
  return 'text-[var(--ink-muted)]';
}

function modelLabel(model: string | null | undefined): string {
  return model?.trim() || '—';
}

export default function ConfidenceRadar({
  breakdown,
  verifierResult,
  verifierModel,
  primaryModel,
  threshold,
  terminationReason,
  compact = false,
}: ConfidenceRadarProps) {
  if (breakdown === null) {
    return null;
  }

  const thresholdValue = finiteNumber(threshold) ?? 0.78;
  const compositeScore = unitScore(breakdown.composite_score) ?? 0;
  const isPass =
    !breakdown.should_escalate && compositeScore >= thresholdValue;
  const isEscalating = breakdown.should_escalate;
  const verdictLabel = isEscalating
    ? 'Escalate Triggered'
    : isPass
      ? 'Pass'
      : 'Review';
  const verdictTone = isEscalating
    ? 'border-[rgba(245,166,35,0.28)] bg-[rgba(245,166,35,0.08)] text-[var(--accent-amber)]'
    : isPass
      ? 'border-[rgba(80,227,194,0.25)] bg-[rgba(80,227,194,0.07)] text-[var(--accent-cyan)]'
      : 'border-[rgba(238,0,0,0.25)] bg-[rgba(238,0,0,0.08)] text-[#ff7070]';
  const fastExitScore = unitScore(breakdown.active_signals.fast_exit_prior);
  const isFastExit = fastExitScore !== null;
  const radarData: RadarDatum[] = SIGNALS.map((signal) => ({
    signal: signal.chartLabel,
    score: (unitScore(breakdown.active_signals[signal.key]) ?? 0) * 100,
  }));
  const weightSum = Object.values(breakdown.weights_used).reduce(
    (total, weight) => total + (finiteNumber(weight) ?? 0),
    0,
  );
  const crossTierVerified =
    Boolean(verifierModel && primaryModel) && verifierModel !== primaryModel;

  return (
    <section
      aria-label="Hybrid confidence and verifier audit"
      className={`geist-glass border border-white/[0.07] ${
        compact ? 'rounded-[8px] p-3' : 'rounded-[12px] p-4'
      }`}
    >
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="technical text-[9px] uppercase tracking-[0.12em] text-[var(--ink-muted)]">
            Hybrid Confidence · 4-Signal Engine
          </p>
          <div className="mt-1.5 flex flex-wrap items-baseline gap-x-2 gap-y-1">
            <span className="technical tabular-nums text-[20px] text-[#ededed]">
              {compositeScore.toFixed(3)}
            </span>
            <span className="technical tabular-nums text-[11px] text-[var(--ink-secondary)]">
              {(compositeScore * 100).toFixed(1)}%
            </span>
            <span className="technical tabular-nums text-[9px] text-[var(--ink-muted)]">
              Threshold ≥ {thresholdValue.toFixed(2)}
            </span>
          </div>
        </div>
        <span
          className={`technical rounded-[6px] border px-2 py-1 text-[9px] uppercase tracking-[0.06em] ${verdictTone}`}
        >
          {verdictLabel}
        </span>
      </header>

      <div
        className="mt-3 h-1.5 overflow-hidden rounded-full bg-white/[0.07]"
        role="progressbar"
        aria-label="Composite confidence"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Number((compositeScore * 100).toFixed(1))}
      >
        <div
          className={`h-full rounded-full transition-[width] duration-300 ${
            isPass
              ? 'bg-[#50e3c2]'
              : isEscalating
                ? 'bg-[#f5a623]'
                : 'bg-[#ee0000]'
          }`}
          style={{ width: `${compositeScore * 100}%` }}
        />
      </div>

      {breakdown.whitebox_available === false && (
        <div className="mt-3 rounded-[6px] border border-[rgba(245,166,35,0.2)] bg-[rgba(245,166,35,0.055)] px-2.5 py-2">
          <p className="technical text-[9px] text-[var(--accent-amber)]">
            White-Box Logprobs: Bypassed (Gemini 3.x/4.x)
          </p>
          <p className="mt-1 text-[9px] leading-4 text-[var(--ink-muted)]">
            <code className="font-mono">response_logprobs</code> is unsupported on
            these models; active signal weights are dynamically renormalized to
            100%.
          </p>
        </div>
      )}

      <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-[minmax(0,0.95fr)_minmax(0,1.05fr)]">
        <div className="min-w-0">
          <p className="technical mb-1 text-[8px] uppercase tracking-[0.1em] text-[var(--ink-muted)]">
            Signal Profile
          </p>
          {isFastExit ? (
            <div className="flex h-[210px] items-center justify-center rounded-[6px] border border-white/[0.07] bg-black/20 px-4">
              <div className="text-center">
                <p className="technical text-[10px] text-[var(--accent-cyan)]">
                  Fast-Exit Prior ({fastExitScore.toFixed(2)}) — Zero-Overhead Pass
                </p>
                <p className="mt-1.5 text-[9px] leading-4 text-[var(--ink-muted)]">
                  No verifier or tool signals were needed for this route.
                </p>
                <p className="technical mt-1 text-[8px] text-[var(--ink-muted)]">
                  Active prior weight · {(weightSum * 100).toFixed(1)}%
                </p>
              </div>
            </div>
          ) : (
            <div
              className="h-[210px] w-full min-w-0"
              role="img"
              aria-label="Four-signal confidence radar chart"
            >
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart data={radarData} outerRadius="66%">
                  <PolarGrid stroke="rgba(255,255,255,0.10)" />
                  <PolarAngleAxis
                    dataKey="signal"
                    tick={{
                      fill: '#8a8a8a',
                      fontSize: 8,
                      fontFamily: '"Geist Mono", ui-monospace, monospace',
                    }}
                  />
                  <PolarRadiusAxis
                    angle={90}
                    domain={[0, 100]}
                    tickCount={3}
                    axisLine={false}
                    tickLine={false}
                    tick={{
                      fill: '#686868',
                      fontSize: 8,
                      fontFamily: '"Geist Mono", ui-monospace, monospace',
                    }}
                  />
                  <Radar
                    dataKey="score"
                    stroke="#0070f3"
                    strokeWidth={1.5}
                    fill="rgba(0, 112, 243, 0.22)"
                    fillOpacity={1}
                    isAnimationActive={false}
                  />
                  <Tooltip
                    cursor={false}
                    formatter={(value) => [
                      `${Number(value).toFixed(1)}`,
                      'Score',
                    ]}
                    contentStyle={{
                      background: 'rgba(14, 14, 14, 0.96)',
                      border: '1px solid rgba(255,255,255,0.12)',
                      borderRadius: 6,
                      color: '#ededed',
                      fontFamily: '"Geist Mono", ui-monospace, monospace',
                      fontSize: 9,
                    }}
                  />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="min-w-0">
          <p className="technical mb-1 text-[8px] uppercase tracking-[0.1em] text-[var(--ink-muted)]">
            Renormalized Weight Matrix
          </p>
          <div className="overflow-x-auto">
            <table className="w-full border-separate border-spacing-y-1 text-left">
              <thead>
                <tr className="technical text-[8px] uppercase text-[var(--ink-muted)]">
                  <th scope="col" className="pb-1 pr-1 font-medium">Signal</th>
                  <th scope="col" className="pb-1 px-1 font-medium">State</th>
                  <th scope="col" className="pb-1 px-1 text-right font-medium">Score</th>
                  <th scope="col" className="pb-1 pl-1 text-right font-medium">Weight</th>
                </tr>
              </thead>
              <tbody>
                {SIGNALS.map((signal) => {
                  const score = unitScore(breakdown.active_signals[signal.key]);
                  const weight = finiteNumber(breakdown.weights_used[signal.key]);
                  const state = signalStatus(signal.key, breakdown);

                  return (
                    <tr
                      key={signal.key}
                      className="rounded-[4px] bg-white/[0.025] text-[9px]"
                    >
                      <th
                        scope="row"
                        className="max-w-[130px] truncate rounded-l-[4px] py-1.5 pr-1 font-medium text-[var(--ink-secondary)]"
                      >
                        {signal.label}
                      </th>
                      <td className={`technical px-1 py-1.5 ${statusTone(state)}`}>
                        {state}
                      </td>
                      <td className="technical tabular-nums px-1 py-1.5 text-right text-[var(--ink-secondary)]">
                        {score === null ? '—' : score.toFixed(3)}
                      </td>
                      <td className="technical tabular-nums rounded-r-[4px] py-1.5 pl-1 text-right text-[#ededed]">
                        {weight === null ? '0.0%' : `${(weight * 100).toFixed(1)}%`}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
              <tfoot>
                <tr className="technical tabular-nums text-[9px] text-[var(--ink-secondary)]">
                  <th scope="row" colSpan={3} className="pt-1 text-left font-medium">
                    Weight Sum
                  </th>
                  <td className="pt-1 text-right text-[var(--accent-cyan)]">
                    {(weightSum * 100).toFixed(1)}%
                  </td>
                </tr>
              </tfoot>
            </table>
          </div>
        </div>
      </div>

      {verifierResult && (
        <section className="mt-3 border-t border-[var(--hairline)] pt-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0">
              <p className="technical text-[8px] uppercase tracking-[0.1em] text-[var(--ink-muted)]">
                Independent Cross-Tier Verifier Audit
              </p>
              <p className="technical mt-1 truncate text-[9px] text-[var(--ink-secondary)]">
                Primary: {modelLabel(primaryModel)} <span className="text-[var(--ink-muted)]">→</span>{' '}
                Auditor: {modelLabel(verifierModel)}
              </p>
            </div>
            {crossTierVerified && (
              <span className="technical rounded-[6px] border border-[rgba(80,227,194,0.22)] bg-[rgba(80,227,194,0.06)] px-2 py-1 text-[8px] text-[var(--accent-cyan)]">
                Cross-Tier Verified (≠ Primary)
              </span>
            )}
          </div>

          <div className="mt-2 flex flex-wrap gap-1.5">
            <span className="technical rounded-[6px] border border-white/[0.08] bg-black/20 px-2 py-1 text-[8px] text-[var(--ink-secondary)]">
              Verdict · {verifierResult.verdict}
            </span>
            <span className="technical rounded-[6px] border border-white/[0.08] bg-black/20 px-2 py-1 text-[8px] text-[var(--ink-secondary)]">
              Factual Risk · {verifierResult.factual_risk}
            </span>
            <span className="technical rounded-[6px] border border-white/[0.08] bg-black/20 px-2 py-1 text-[8px] text-[var(--ink-secondary)]">
              Escalation Flag · {verifierResult.should_escalate ? 'Yes' : 'No'}
            </span>
          </div>

          <p className="mt-2 text-[9px] leading-4 text-[var(--ink-muted)]">
            Independent audit returned a {verifierResult.verdict} verdict with{' '}
            {verifierResult.factual_risk} factual risk
            {finiteNumber(verifierResult.confidence_score) !== null
              ? ` at ${(verifierResult.confidence_score * 100).toFixed(1)}% confidence.`
              : '.'}
          </p>

          {verifierResult.reasoning_gaps.length > 0 && (
            <ul className="mt-2 list-disc space-y-1 pl-4 text-[9px] leading-4 text-[var(--ink-secondary)]">
              {verifierResult.reasoning_gaps.map((gap, index) => (
                <li key={`${gap}-${index}`}>{gap}</li>
              ))}
            </ul>
          )}
        </section>
      )}

      {breakdown.reasons.length > 0 && (
        <details className="mt-3 border-t border-[var(--hairline)] pt-2">
          <summary className="technical cursor-pointer text-[8px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
            Confidence reasons · {breakdown.reasons.length}
          </summary>
          <ul className="mt-2 list-disc space-y-1 pl-4 text-[9px] leading-4 text-[var(--ink-secondary)]">
            {breakdown.reasons.map((reason, index) => (
              <li key={`${reason}-${index}`}>{reason}</li>
            ))}
          </ul>
        </details>
      )}

      {terminationReason && (
        <p className="technical mt-2 text-[8px] text-[var(--ink-muted)]">
          Termination · {terminationReason}
        </p>
      )}
    </section>
  );
}
