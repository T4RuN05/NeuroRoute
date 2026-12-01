import { Activity, Check, ChevronRight, Gauge, LoaderCircle } from 'lucide-react';

import type {
  CapabilityVector,
  RoutePreviewResponse,
  TauPreset,
} from '../types/neuroroute';

interface TauDialProps {
  tau: number;
  onTauChange: (value: number) => void;
  preview: RoutePreviewResponse | null;
  previewLoading: boolean;
  previewError: string | null;
}

const PRESETS: { label: TauPreset; value: number; mode: string }[] = [
  { label: 'Eco', value: 0.14, mode: 'LOWER COST' },
  { label: 'Bal', value: 0.04, mode: 'BALANCED' },
  { label: 'Perf', value: 0.01, mode: 'HIGHER CAPABILITY' },
];

const MODEL_TIERS = [
  'gemini-3.1-flash-lite',
  'gemini-3.8-flash',
  'gemini-3.1-pro-preview',
] as const;

const CAPABILITY_LABELS: {
  key: keyof CapabilityVector;
  label: string;
  color: string;
}[] = [
  { key: 'reasoning', label: 'Reasoning', color: 'var(--accent-cyan)' },
  { key: 'coding', label: 'Coding', color: 'var(--accent-blue)' },
  { key: 'tool_use', label: 'Tool use', color: 'var(--accent-amber)' },
  { key: 'multimodal', label: 'Multimodal', color: '#7928ca' },
  { key: 'needs_rag', label: 'RAG', color: 'var(--accent-cyan)' },
  { key: 'needs_verification', label: 'Verification', color: 'var(--accent-blue)' },
];

export default function TauDial({
  tau,
  onTauChange,
  preview,
  previewLoading,
  previewError,
}: TauDialProps) {
  return (
    <section aria-labelledby="tau-dial-title" className="geist-glass rounded-[12px] p-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Gauge aria-hidden="true" size={14} className="text-[var(--accent-cyan)]" />
            <p className="technical text-[9px] uppercase tracking-[0.14em] text-[var(--ink-muted)]">
              HyDRA · capability shortfall
            </p>
          </div>
          <h2
            id="tau-dial-title"
            className="mt-1 text-[13px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]"
          >
            Tolerance dial
          </h2>
        </div>
        <div className="technical rounded-[6px] border border-white/10 bg-black/30 px-2 py-1.5 text-[11px] text-[var(--ink-primary)]">
          τ = {tau.toFixed(2)}
        </div>
      </div>

      <div className="mt-3 grid grid-cols-3 gap-1.5">
        {PRESETS.map((preset) => {
          const active = Math.abs(tau - preset.value) < 0.0001;
          return (
            <button
              key={preset.label}
              type="button"
              aria-pressed={active}
              onClick={() => onTauChange(preset.value)}
              className={`rounded-[6px] border px-2 py-2 text-left transition-colors ${
                active
                  ? 'border-white/25 bg-[#ededed] text-[#0a0a0a]'
                  : 'border-white/10 bg-black/25 text-[var(--ink-secondary)] hover:border-white/20 hover:bg-white/[0.035]'
              }`}
            >
              <span className="flex items-center justify-between gap-1">
                <span className="text-[11px] font-medium">{preset.label}</span>
                <span className="technical text-[9px]">τ {preset.value.toFixed(2)}</span>
              </span>
              <span className={`technical mt-1 block text-[7px] tracking-[0.04em] ${active ? 'text-black/55' : 'text-[var(--ink-muted)]'}`}>
                {preset.mode}
              </span>
            </button>
          );
        })}
      </div>

      <div className="mt-4">
        <div className="flex items-center justify-between">
          <label
            htmlFor="tau-range"
            className="technical text-[9px] uppercase tracking-[0.08em] text-[var(--ink-muted)]"
          >
            Shortfall tolerance
          </label>
          <span className="technical text-[9px] text-[var(--ink-muted)]">
            0.00 <span className="mx-1 text-white/20">—</span> 0.25
          </span>
        </div>
        <input
          id="tau-range"
          type="range"
          min={0}
          max={0.25}
          step={0.01}
          value={tau}
          onChange={(event) => onTauChange(Number(event.currentTarget.value))}
          className="mt-2 h-1.5 w-full cursor-pointer appearance-none rounded-full bg-white/10 accent-[#ededed]"
        />
        <div className="mt-1 flex justify-between">
          <span className="technical text-[8px] text-[var(--ink-muted)]">STRICTER · MORE CAPABLE</span>
          <span className="technical text-[8px] text-[var(--ink-muted)]">MORE TOLERANT · LOWER COST</span>
        </div>
      </div>

      <div className="mt-4 border-t border-[var(--hairline)] pt-3">
        <div className="flex items-center justify-between gap-3">
          <p className="technical text-[9px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
            Monotonic model ladder
          </p>
          {previewLoading ? (
            <span className="technical inline-flex items-center gap-1 text-[9px] text-[var(--ink-muted)]">
              <LoaderCircle aria-hidden="true" size={11} className="animate-spin" />
              UPDATING
            </span>
          ) : (
            <span className="technical text-[9px] text-[var(--accent-cyan)]">
              $0 PREVIEW
            </span>
          )}
        </div>
        <div className="mt-2 grid grid-cols-3 gap-1.5">
          {PRESETS.map((preset) => {
            const result = preview?.model_ladder[preset.label];
            const isCurrentTier =
              result !== undefined &&
              result.selected_model === preview?.selected_model;
            const activePreset = Math.abs(tau - preset.value) < 0.0001;
            return (
              <div
                key={preset.label}
                className={`min-w-0 rounded-[6px] border p-2 ${
                  isCurrentTier
                    ? 'border-white/25 bg-white/[0.06]'
                    : activePreset
                      ? 'border-[var(--hairline-strong)] bg-white/[0.035]'
                      : 'border-[var(--hairline)] bg-black/20'
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="technical text-[8px] text-[var(--ink-muted)]">
                    {preset.label} · {preset.value.toFixed(2)}
                  </span>
                  {isCurrentTier && (
                    <Check aria-label="Current selected model" size={10} className="text-[var(--accent-cyan)]" />
                  )}
                </div>
                <p className="technical mt-1 truncate text-[8px] leading-4 text-[var(--ink-secondary)]">
                  {result?.selected_model ?? '—'}
                </p>
              </div>
            );
          })}
        </div>
      </div>

      {preview && (
        <>
          <div className="mt-3 grid grid-cols-2 gap-1.5">
            <div className="rounded-[6px] border border-[var(--hairline)] bg-black/20 px-2.5 py-2">
              <p className="technical text-[8px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
                Selected model
              </p>
              <p className="technical mt-1 truncate text-[9px] text-[var(--ink-primary)]">
                {preview.selected_model}
              </p>
            </div>
            <div className="rounded-[6px] border border-[var(--hairline)] bg-black/20 px-2.5 py-2">
              <p className="technical text-[8px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
                Compiled pathway
              </p>
              <p className="technical mt-1 truncate text-[9px] text-[var(--ink-primary)]">
                {preview.dag_plan.pathway}
              </p>
            </div>
            <div className="rounded-[6px] border border-[var(--hairline)] bg-black/20 px-2.5 py-2">
              <p className="technical text-[8px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
                Estimator
              </p>
              <p className="technical mt-1 text-[9px] text-[var(--ink-primary)]">
                {preview.estimator_latency_ms.toFixed(1)} ms
              </p>
            </div>
            <div className="rounded-[6px] border border-[var(--hairline)] bg-black/20 px-2.5 py-2">
              <p className="technical text-[8px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
                Estimate · latency
              </p>
              <p className="technical mt-1 text-[9px] text-[var(--ink-primary)]">
                ${preview.dag_plan.est_cost_usd.toFixed(4)} · {preview.dag_plan.est_latency_ms} ms
              </p>
            </div>
          </div>

          <div className="mt-4 border-t border-[var(--hairline)] pt-3">
            <div className="flex items-center justify-between">
              <p className="technical text-[9px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
                Capability heads
              </p>
              <span className="technical text-[8px] text-[var(--ink-muted)]">0–100%</span>
            </div>
            <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-2.5">
              {CAPABILITY_LABELS.map(({ key, label, color }) => {
                const value = preview.capabilities[key];
                const percent = Math.max(0, Math.min(100, value * 100));
                return (
                  <div key={key}>
                    <div className="mb-1 flex items-center justify-between gap-2">
                      <span className="text-[9px] text-[var(--ink-secondary)]">{label}</span>
                      <span className="technical text-[8px] text-[var(--ink-muted)]">
                        {percent.toFixed(0)}%
                      </span>
                    </div>
                    <div className="h-1 overflow-hidden rounded-full bg-white/[0.07]">
                      <div
                        className="h-full rounded-full transition-[width] duration-150"
                        style={{ width: `${percent}%`, backgroundColor: color }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="mt-4 border-t border-[var(--hairline)] pt-3">
            <div className="flex items-center justify-between gap-3">
              <p className="technical text-[9px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
                Shortfall · sₘ(r) ≤ τ
              </p>
              <span className="technical text-[8px] text-[var(--ink-muted)]">
                τ {tau.toFixed(2)}
              </span>
            </div>
            <div className="mt-2 space-y-1">
              {MODEL_TIERS.map((model, index) => {
                const score = preview.shortfall_scores[model];
                const eligible = typeof score === 'number' && score <= tau;
                const selected = model === preview.selected_model;
                return (
                  <div
                    key={model}
                    className={`grid grid-cols-[minmax(0,1fr)_48px_55px] items-center gap-2 rounded-[6px] border px-2 py-1.5 ${
                      selected
                        ? 'border-white/20 bg-white/[0.045]'
                        : 'border-transparent bg-black/15'
                    }`}
                  >
                    <span className="technical flex min-w-0 items-center gap-1.5 truncate text-[8px] text-[var(--ink-secondary)]">
                      <span className="text-[var(--ink-muted)]">T{index + 1}</span>
                      {model}
                    </span>
                    <span className="technical text-right text-[9px] text-[var(--ink-primary)]">
                      {typeof score === 'number' ? score.toFixed(3) : '—'}
                    </span>
                    <span
                      className={`technical text-right text-[8px] ${
                        selected
                          ? 'text-[var(--accent-cyan)]'
                          : eligible
                            ? 'text-[var(--ink-secondary)]'
                            : 'text-[var(--ink-muted)]'
                      }`}
                    >
                      {selected ? 'WINNER' : eligible ? 'ELIGIBLE' : 'OVER τ'}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          {preview.override_reasons.length > 0 && (
            <div className="mt-3 flex flex-wrap gap-1.5">
              {preview.override_reasons.map((reason) => (
                <span
                  key={reason}
                  className="technical rounded-[6px] border border-[rgba(245,166,35,0.18)] bg-[rgba(245,166,35,0.045)] px-2 py-1 text-[8px] text-[var(--accent-amber)]"
                >
                  {reason}
                </span>
              ))}
            </div>
          )}
        </>
      )}

      {!preview && (
        <div
          role={previewError ? 'alert' : 'status'}
          className="mt-3 flex items-center gap-2 rounded-[6px] border border-dashed border-[var(--hairline)] px-3 py-2.5 text-[10px] text-[var(--ink-muted)]"
        >
          {previewError ? (
            <Activity aria-hidden="true" size={12} className="shrink-0 text-[var(--accent-amber)]" />
          ) : (
            <LoaderCircle aria-hidden="true" size={12} className="shrink-0" />
          )}
          <span>{previewError ?? 'Enter a prompt to compile a zero-cost route preview.'}</span>
        </div>
      )}

      <div className="mt-3 flex items-center gap-1.5 text-[9px] text-[var(--ink-muted)]">
        <ChevronRight aria-hidden="true" size={11} />
        <span className="technical">Preview only · no Vertex AI generation</span>
      </div>
    </section>
  );
}
