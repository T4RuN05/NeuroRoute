import {
  AudioLines,
  ImagePlus,
  Mic,
  Paperclip,
  Radio,
  ShieldCheck,
  Square,
  X,
  Zap,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import { uploadMedia } from '../lib/api';
import type {
  MediaMetadata,
  RoutePreviewResponse,
  ScenarioCard,
} from '../types/neuroroute';

export interface AttachedMedia extends MediaMetadata {
  object_url: string;
}

interface PromptComposerProps {
  prompt: string;
  onPromptChange: (value: string) => void;
  tau: number;
  maxCostUsd: number;
  onMaxCostUsdChange: (value: number) => void;
  maxLatencyMs: number;
  onMaxLatencyMsChange: (value: number) => void;
  forceAdversarialCheck: boolean;
  onForceAdversarialCheckChange: (value: boolean) => void;
  scenario: ScenarioCard | null;
  attachedMedia: AttachedMedia | null;
  onMediaAttached: (media: AttachedMedia) => void;
  onMediaRemoved: () => void;
  preview: RoutePreviewResponse | null;
  previewLoading: boolean;
  isRunning: boolean;
  onRun: () => void;
  onStop: () => void;
  onRace: () => void;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Media upload failed.';
}

function formatSize(bytes: number): string {
  return `${(bytes / 1024).toFixed(bytes < 1024 * 1024 ? 1 : 0)} KB`;
}

function formatDuration(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) {
    return 'AUDIO';
  }
  const wholeSeconds = Math.floor(seconds);
  const minutes = Math.floor(wholeSeconds / 60);
  return `${String(minutes).padStart(2, '0')}:${String(wholeSeconds % 60).padStart(2, '0')}`;
}

const ACCEPTED_MEDIA_TYPES =
  'image/png,image/jpeg,image/webp,audio/wav,audio/mpeg,audio/mp3,audio/webm,audio/ogg';

export default function PromptComposer({
  prompt,
  onPromptChange,
  tau,
  maxCostUsd,
  onMaxCostUsdChange,
  maxLatencyMs,
  onMaxLatencyMsChange,
  forceAdversarialCheck,
  onForceAdversarialCheckChange,
  scenario,
  attachedMedia,
  onMediaAttached,
  onMediaRemoved,
  preview,
  previewLoading,
  isRunning,
  onRun,
  onStop,
  onRace,
}: PromptComposerProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const discardRecordingRef = useRef(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [microphoneError, setMicrophoneError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [audioDuration, setAudioDuration] = useState<number | null>(null);

  useEffect(() => {
    if (!recording) {
      return;
    }
    const timer = window.setInterval(() => {
      setRecordingSeconds((seconds) => seconds + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [recording]);

  useEffect(() => {
    setAudioDuration(null);
  }, [attachedMedia?.media_id]);

  useEffect(
    () => () => {
      discardRecordingRef.current = true;
      if (recorderRef.current?.state === 'recording') {
        recorderRef.current.stop();
      }
      streamRef.current?.getTracks().forEach((track) => track.stop());
    },
    [],
  );

  const handleFile = async (file: File): Promise<void> => {
    setUploadError(null);
    setMicrophoneError(null);
    setUploading(true);
    try {
      const metadata = await uploadMedia(file);
      const objectUrl = URL.createObjectURL(file);
      onMediaAttached({ ...metadata, object_url: objectUrl });
    } catch (error) {
      setUploadError(errorMessage(error));
    } finally {
      setUploading(false);
    }
  };

  const handleFileSelection = (file: File | undefined): void => {
    if (file) {
      void handleFile(file);
    }
  };

  const startRecording = async (): Promise<void> => {
    setMicrophoneError(null);
    setUploadError(null);
    discardRecordingRef.current = false;

    try {
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
        throw new Error('Voice recording is not supported in this browser.');
      }

      const mimeType = [
        'audio/webm;codecs=opus',
        'audio/ogg;codecs=opus',
        'audio/webm',
        'audio/ogg',
      ].find((candidate) => MediaRecorder.isTypeSupported(candidate));
      if (!mimeType) {
        throw new Error('No supported WebM or Ogg recording format is available.');
      }

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      const recorder = new MediaRecorder(stream, { mimeType });
      recorderRef.current = recorder;
      chunksRef.current = [];

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };
      recorder.onerror = () => {
        setMicrophoneError('The microphone recording stopped unexpectedly.');
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
        recorderRef.current = null;
        setRecording(false);
        if (discardRecordingRef.current) {
          return;
        }

        const recordingType = mimeType.split(';', 1)[0];
        const extension = recordingType.includes('ogg') ? 'ogg' : 'webm';
        const file = new File(
          chunksRef.current,
          `voice-note-${Date.now()}.${extension}`,
          { type: recordingType },
        );
        if (file.size === 0) {
          setMicrophoneError('No audio was captured. Please try recording again.');
          return;
        }
        void handleFile(file);
      };

      recorder.start(250);
      setRecordingSeconds(0);
      setRecording(true);
    } catch (error) {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      setMicrophoneError(errorMessage(error));
    }
  };

  const stopRecording = (): void => {
    if (recorderRef.current?.state === 'recording') {
      recorderRef.current.stop();
    }
  };

  const runDisabled =
    prompt.trim().length === 0 || isRunning || uploading || recording;
  const mediaHint = scenario?.requires_media
    ? scenario.sample_file
      ? `This scenario needs an ${scenario.requires_media}. Attach media or use ${scenario.sample_file}.`
      : `This scenario needs an ${scenario.requires_media}. Attach one before running.`
    : null;

  return (
    <section aria-labelledby="prompt-composer-title" className="geist-glass rounded-[12px] p-4">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="technical text-[9px] uppercase tracking-[0.14em] text-[var(--ink-muted)]">
            Request ingress · tau {tau.toFixed(2)}
          </p>
          <h2
            id="prompt-composer-title"
            className="mt-1 text-[13px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]"
          >
            Prompt composer
          </h2>
        </div>
        <span className="technical rounded-[6px] border border-[var(--hairline)] px-1.5 py-1 text-[9px] text-[var(--ink-muted)]">
          {prompt.length.toLocaleString('en-US')} / 8,000
        </span>
      </div>

      <div
        className={`relative mt-3 rounded-[8px] transition-colors ${
          dragging ? 'ring-1 ring-white/25' : ''
        }`}
        onDragEnter={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragOver={(event) => event.preventDefault()}
        onDragLeave={(event) => {
          const nextTarget = event.relatedTarget;
          if (!(nextTarget instanceof Node) || !event.currentTarget.contains(nextTarget)) {
            setDragging(false);
          }
        }}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          handleFileSelection(event.dataTransfer.files[0]);
        }}
      >
        <textarea
          aria-label="Prompt"
          maxLength={8000}
          value={prompt}
          onChange={(event) => onPromptChange(event.currentTarget.value)}
          onKeyDown={(event) => {
            if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
              event.preventDefault();
              if (!runDisabled) {
                onRun();
              }
            }
          }}
          placeholder="Ask a question, describe a task, or drop an image or audio file…"
          className="min-h-[116px] w-full resize-y rounded-[6px] border border-white/10 bg-black/40 px-3.5 py-3 text-[13px] leading-6 text-[var(--ink-primary)] outline-none transition-colors placeholder:text-[var(--ink-muted)] focus:border-white/25"
        />
        {dragging && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center rounded-[6px] border border-dashed border-white/25 bg-black/80">
            <span className="flex items-center gap-2 text-[12px] text-[var(--ink-secondary)]">
              <Paperclip aria-hidden="true" size={14} />
              Drop image or audio
            </span>
          </div>
        )}
      </div>

      {mediaHint && (
        <p className="mt-2 rounded-[6px] border border-[rgba(245,166,35,0.16)] bg-[rgba(245,166,35,0.045)] px-2.5 py-2 text-[10px] leading-4 text-[var(--ink-secondary)]">
          {mediaHint}
        </p>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <input
          ref={fileInputRef}
          type="file"
          accept={ACCEPTED_MEDIA_TYPES}
          aria-label="Attach an image or audio file"
          className="sr-only"
          onChange={(event) => {
            handleFileSelection(event.currentTarget.files?.[0]);
            event.currentTarget.value = '';
          }}
        />
        <button
          type="button"
          disabled={uploading || recording}
          onClick={() => fileInputRef.current?.click()}
          className="inline-flex items-center gap-1.5 rounded-[6px] border border-white/10 bg-white/[0.025] px-2.5 py-2 text-[10px] font-medium text-[var(--ink-secondary)] transition-colors hover:border-white/20 hover:bg-white/[0.045] disabled:cursor-not-allowed disabled:opacity-45"
        >
          <ImagePlus aria-hidden="true" size={13} />
          Attach Image / Audio
        </button>
        <button
          type="button"
          disabled={uploading}
          onClick={recording ? stopRecording : () => void startRecording()}
          className={`inline-flex items-center gap-1.5 rounded-[6px] border px-2.5 py-2 text-[10px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-45 ${
            recording
              ? 'border-[rgba(238,0,0,0.25)] bg-[rgba(238,0,0,0.07)] text-[#ff8585]'
              : 'border-white/10 bg-white/[0.025] text-[var(--ink-secondary)] hover:border-white/20 hover:bg-white/[0.045]'
          }`}
        >
          {recording ? (
            <Square aria-hidden="true" size={11} fill="currentColor" />
          ) : (
            <Mic aria-hidden="true" size={13} />
          )}
          {recording ? (
            <span className="technical">Stop · {formatDuration(recordingSeconds)}</span>
          ) : (
            'Record Voice'
          )}
        </button>
        {(uploading || recording) && (
          <span className="technical ml-auto inline-flex items-center gap-1.5 text-[9px] text-[var(--ink-muted)]">
            <Radio aria-hidden="true" size={11} className={recording ? 'text-[var(--accent-crimson)]' : ''} />
            {uploading ? 'UPLOADING' : 'RECORDING'}
          </span>
        )}
      </div>

      {attachedMedia && (
        <div className="mt-3 flex items-center gap-3 rounded-[8px] border border-white/10 bg-black/35 p-2.5">
          {attachedMedia.modality === 'image' ? (
            <img
              src={attachedMedia.object_url}
              alt={attachedMedia.filename}
              className="h-11 w-11 rounded-[6px] border border-[var(--hairline)] object-cover"
            />
          ) : (
            <div className="flex h-11 w-11 items-center justify-center rounded-[6px] border border-[var(--hairline)] bg-white/[0.035]">
              <AudioLines aria-hidden="true" size={17} className="text-[var(--accent-cyan)]" />
            </div>
          )}
          <div className="min-w-0 flex-1">
            <p className="truncate text-[11px] font-medium text-[var(--ink-primary)]">
              {attachedMedia.filename}
            </p>
            <div className="mt-1 flex items-center gap-2">
              <span className="technical text-[9px] uppercase text-[var(--ink-muted)]">
                {attachedMedia.modality}
              </span>
              <span className="h-1 w-1 rounded-full bg-[var(--ink-muted)]" />
              <span className="technical text-[9px] text-[var(--ink-muted)]">
                {formatSize(attachedMedia.size_bytes)}
              </span>
              {attachedMedia.modality === 'audio' && (
                <>
                  <span className="h-1 w-1 rounded-full bg-[var(--ink-muted)]" />
                  <span className="technical text-[9px] text-[var(--accent-cyan)]">
                    {formatDuration(audioDuration)}
                  </span>
                </>
              )}
            </div>
          </div>
          {attachedMedia.modality === 'audio' && (
            <audio
              src={attachedMedia.object_url}
              preload="metadata"
              className="sr-only"
              onLoadedMetadata={(event) => {
                const duration = event.currentTarget.duration;
                setAudioDuration(Number.isFinite(duration) ? duration : null);
              }}
            />
          )}
          <button
            type="button"
            aria-label="Remove attached media"
            onClick={onMediaRemoved}
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-[6px] border border-white/10 text-[var(--ink-muted)] transition-colors hover:border-white/20 hover:text-[var(--ink-primary)]"
          >
            <X aria-hidden="true" size={13} />
          </button>
        </div>
      )}

      {(uploadError || microphoneError) && (
        <div
          role="alert"
          className="mt-3 rounded-[6px] border border-[rgba(238,0,0,0.2)] bg-[rgba(238,0,0,0.055)] px-3 py-2 text-[11px] leading-5 text-[#ff8c8c]"
        >
          {uploadError ?? microphoneError}
        </div>
      )}

      <div className="mt-4 border-t border-[var(--hairline)] pt-3">
        <div className="flex flex-wrap items-end gap-3">
          <label className="flex flex-col gap-1.5">
            <span className="technical text-[9px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
              Max cost · USD
            </span>
            <span className="relative">
              <span className="technical absolute left-2.5 top-1/2 -translate-y-1/2 text-[10px] text-[var(--ink-muted)]">
                $
              </span>
              <input
                type="number"
                min={0.005}
                max={0.25}
                step={0.005}
                value={maxCostUsd}
                onChange={(event) => {
                  const value = event.currentTarget.valueAsNumber;
                  if (Number.isFinite(value)) {
                    onMaxCostUsdChange(value);
                  }
                }}
                className="technical h-8 w-[92px] rounded-[6px] border border-white/10 bg-black/40 pl-6 pr-2 text-[11px] text-[var(--ink-primary)] outline-none focus:border-white/25"
              />
            </span>
          </label>
          <label className="flex flex-col gap-1.5">
            <span className="technical text-[9px] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
              Max latency · ms
            </span>
            <input
              type="number"
              min={1000}
              max={120000}
              step={1000}
              value={maxLatencyMs}
              onChange={(event) => {
                const value = event.currentTarget.valueAsNumber;
                if (Number.isFinite(value)) {
                  onMaxLatencyMsChange(value);
                }
              }}
              className="technical h-8 w-[108px] rounded-[6px] border border-white/10 bg-black/40 px-2 text-[11px] text-[var(--ink-primary)] outline-none focus:border-white/25"
            />
          </label>
          <label className="ml-auto inline-flex h-8 cursor-pointer select-none items-center gap-2 rounded-[6px] border border-white/10 px-2.5 text-[10px] text-[var(--ink-secondary)] transition-colors hover:border-white/20">
            <input
              type="checkbox"
              role="switch"
              checked={forceAdversarialCheck}
              onChange={(event) =>
                onForceAdversarialCheckChange(event.currentTarget.checked)
              }
              className="peer sr-only"
            />
            <ShieldCheck aria-hidden="true" size={13} />
            <span>Adversarial audit</span>
            <span
              className={`relative h-4 w-7 shrink-0 rounded-full transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-[var(--accent-cyan)] peer-focus-visible:ring-offset-2 peer-focus-visible:ring-offset-[#111] ${
                forceAdversarialCheck ? 'bg-[var(--accent-cyan)]' : 'bg-white/15'
              }`}
            >
              <span
                className={`absolute top-0.5 h-3 w-3 rounded-full bg-[#0a0a0a] transition-transform ${
                  forceAdversarialCheck ? 'translate-x-3' : 'translate-x-0.5'
                }`}
              />
            </span>
          </label>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--hairline)] pt-3">
        <div className="min-w-0 flex-1">
          {preview ? (
            <p className="technical truncate text-[9px] uppercase tracking-[0.05em] text-[var(--ink-muted)]">
              {previewLoading ? 'Updating · ' : 'Route · '}
              {preview.dag_plan.pathway}
              <span className="mx-1.5 text-white/15">/</span>
              {preview.selected_model}
            </p>
          ) : (
            <p className="technical text-[9px] uppercase tracking-[0.05em] text-[var(--ink-muted)]">
              {previewLoading ? 'Compiling zero-cost preview…' : 'Preview updates as you type'}
            </p>
          )}
        </div>
        <div className="flex w-full items-center gap-2 sm:w-auto">
          <button
            type="button"
            disabled={isRunning ? false : runDisabled}
            onClick={isRunning ? onStop : onRun}
            className="inline-flex flex-1 items-center justify-center gap-2 rounded-[6px] bg-[#ededed] px-3.5 py-2.5 text-[11px] font-medium text-[#0a0a0a] transition-colors hover:bg-white disabled:cursor-not-allowed disabled:opacity-40 sm:flex-none"
          >
            {isRunning ? <Square aria-hidden="true" size={12} /> : <Zap aria-hidden="true" size={13} />}
            {isRunning ? 'Stop run' : 'Run NeuroRoute'}
          </button>
          <button
            type="button"
            disabled={runDisabled}
            onClick={onRace}
            className="inline-flex flex-1 items-center justify-center gap-2 rounded-[6px] border border-white/10 bg-white/[0.025] px-3 py-2.5 text-[10px] font-medium text-[var(--ink-secondary)] transition-colors hover:border-white/20 hover:bg-white/[0.045] disabled:cursor-not-allowed disabled:opacity-40 sm:flex-none"
          >
            Race vs Frontier
          </button>
        </div>
      </div>
      <p className="mt-2 text-right text-[9px] text-[var(--ink-muted)]">
        ⌘ / Ctrl + Enter to run
      </p>
      {scenario?.requires_media && (
        <span className="sr-only">
          Attach an {scenario.requires_media} for the selected scenario.
        </span>
      )}
    </section>
  );
}
