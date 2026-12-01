import { AlertCircle, LoaderCircle, Sparkles } from 'lucide-react';

import type { ScenarioCard } from '../types/neuroroute';

interface ScenarioChipsProps {
  scenarios: ScenarioCard[];
  activeScenarioId: string | null;
  onSelect: (scenario: ScenarioCard) => void;
  loading: boolean;
  error: string | null;
}

const PATHWAY_ORDER: ScenarioCard['expected_pathway'][] = [
  'fast_direct',
  'hybrid_rag',
  'tool_python',
  'tool_search',
  'multimodal_native',
  'high_stakes_verified',
];

const PATHWAY_COLORS: Record<ScenarioCard['expected_pathway'], string> = {
  fast_direct: 'var(--accent-cyan)',
  hybrid_rag: 'var(--accent-blue)',
  tool_python: 'var(--accent-amber)',
  tool_search: 'var(--accent-blue)',
  multimodal_native: '#7928ca',
  high_stakes_verified: '#7928ca',
};

function orderedScenarios(scenarios: ScenarioCard[]): ScenarioCard[] {
  return [...scenarios].sort(
    (left, right) =>
      PATHWAY_ORDER.indexOf(left.expected_pathway) -
      PATHWAY_ORDER.indexOf(right.expected_pathway),
  );
}

export default function ScenarioChips({
  scenarios,
  activeScenarioId,
  onSelect,
  loading,
  error,
}: ScenarioChipsProps) {
  const visibleScenarios = orderedScenarios(scenarios);

  return (
    <section aria-labelledby="scenario-chips-title" className="geist-glass rounded-[12px] p-4">
      <div className="flex items-center justify-between gap-3">
        <div>
          <p className="technical text-[9px] uppercase tracking-[0.14em] text-[var(--ink-muted)]">
            Start with a pathway
          </p>
          <h2
            id="scenario-chips-title"
            className="mt-1 text-[13px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]"
          >
            Scenario showcase
          </h2>
        </div>
        <span className="technical rounded-[6px] border border-[var(--hairline)] px-1.5 py-1 text-[9px] text-[var(--ink-muted)]">
          {loading ? 'SYNCING' : `${visibleScenarios.length} PATHWAYS`}
        </span>
      </div>

      {loading && visibleScenarios.length === 0 ? (
        <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3" aria-busy="true">
          {Array.from({ length: 6 }, (_, index) => (
            <div
              key={index}
              className="min-h-[82px] animate-pulse rounded-[8px] border border-[var(--hairline)] bg-white/[0.025]"
            />
          ))}
        </div>
      ) : visibleScenarios.length > 0 ? (
        <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
          {visibleScenarios.map((scenario) => {
            const active = scenario.id === activeScenarioId;
            return (
              <button
                key={scenario.id}
                type="button"
                aria-pressed={active}
                aria-label={`${scenario.title}, ${scenario.expected_pathway}, tau ${scenario.default_tau.toFixed(2)}`}
                title={scenario.description}
                onClick={() => onSelect(scenario)}
                className={`group min-w-0 rounded-[8px] border px-2.5 py-2 text-left transition-colors ${
                  active
                    ? 'border-white/25 bg-white/[0.06]'
                    : 'border-[var(--hairline)] bg-black/25 hover:border-white/15 hover:bg-white/[0.035]'
                }`}
              >
                <span className="flex min-w-0 items-center gap-1.5">
                  <span
                    aria-hidden="true"
                    className="h-1.5 w-1.5 shrink-0 rounded-full"
                    style={{ backgroundColor: PATHWAY_COLORS[scenario.expected_pathway] }}
                  />
                  <span className="technical truncate text-[8px] uppercase tracking-[0.04em] text-[var(--ink-muted)]">
                    {scenario.expected_pathway}
                  </span>
                </span>
                <span className="mt-2 flex min-w-0 items-start justify-between gap-1">
                  <span className="line-clamp-2 min-h-8 text-[12px] font-medium leading-4 text-[#ededed]">
                    {scenario.title}
                  </span>
                  <span className="technical shrink-0 rounded-[6px] border border-[var(--hairline)] px-1 py-0.5 text-[8px] text-[var(--ink-muted)]">
                    τ {scenario.default_tau.toFixed(2)}
                  </span>
                </span>
              </button>
            );
          })}
        </div>
      ) : (
        <div
          role={error ? 'alert' : 'status'}
          className="mt-3 flex min-h-20 items-center gap-2 rounded-[8px] border border-dashed border-[var(--hairline-strong)] px-3 text-[11px] leading-5 text-[var(--ink-muted)]"
        >
          {error ? (
            <AlertCircle aria-hidden="true" size={14} className="shrink-0 text-[var(--accent-amber)]" />
          ) : (
            <LoaderCircle aria-hidden="true" size={14} className="shrink-0" />
          )}
          <span>
            {error
              ? 'Showcase presets are unavailable while the backend is offline.'
              : 'No pathway presets are available yet.'}
          </span>
        </div>
      )}

      {error && visibleScenarios.length > 0 && (
        <p className="mt-2 flex items-center gap-1.5 text-[10px] text-[var(--ink-muted)]">
          <Sparkles aria-hidden="true" size={11} />
          Showing the last loaded showcase.
        </p>
      )}
    </section>
  );
}
