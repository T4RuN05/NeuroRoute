import { ApiError } from './api';
import type {
  InferRequest,
  NeuroRouteSSEEvent,
  NeuroRouteSSEEventName,
} from '../types/neuroroute';

export interface StreamPostSSEOptions<
  TEvent extends NeuroRouteSSEEvent = NeuroRouteSSEEvent,
> {
  onEvent: (event: TEvent) => void;
  onComment?: (comment: string) => void;
  signal?: AbortSignal;
}

interface SSEFrame {
  eventName: string;
  data: string[];
}

const knownEventNames = new Set<string>([
  'dag_compiled',
  'node_start',
  'token_delta',
  'node_complete',
  'confidence_scored',
  'escalation_triggered',
  'budget_guardrail',
  'run_complete',
  'lane_complete',
  'delta_summary',
  'error',
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isEventName(value: string): value is NeuroRouteSSEEventName {
  return knownEventNames.has(value);
}

function messageFromPayload(
  payload: Record<string, unknown> | null,
  body: string,
  status: number,
): string {
  if (payload === null) {
    return body.trim() || `Request failed with status ${status}`;
  }

  const detail = payload.detail;
  if (typeof detail === 'string') {
    return detail;
  }
  if (Array.isArray(detail)) {
    const messages = detail.flatMap((item) =>
      isRecord(item) && typeof item.msg === 'string' ? [item.msg] : [],
    );
    if (messages.length > 0) {
      return messages.join('; ');
    }
  }
  if (detail !== undefined && detail !== null) {
    return JSON.stringify(detail);
  }
  return `Request failed with status ${status}`;
}

export class SSEHttpError extends Error {
  readonly status: number;
  readonly payload: Record<string, unknown> | null;
  readonly budgetStatus?: string;
  readonly cachedReplaysCount?: number;

  constructor(
    status: number,
    payload: Record<string, unknown> | null,
    message: string,
  ) {
    super(message);
    this.name = 'SSEHttpError';
    this.status = status;
    this.payload = payload;

    if (typeof payload?.budget_status === 'string') {
      this.budgetStatus = payload.budget_status;
    }
    if (Array.isArray(payload?.cached_replays)) {
      this.cachedReplaysCount = payload.cached_replays.length;
    } else if (
      typeof payload?.cached_replays === 'number' &&
      Number.isFinite(payload.cached_replays)
    ) {
      this.cachedReplaysCount = payload.cached_replays;
    }
  }
}

async function ensureSSEResponse(response: Response): Promise<void> {
  if (response.ok) {
    return;
  }

  const body = await response.text();
  let payload: Record<string, unknown> | null = null;
  let validJson = false;
  if (body.trim()) {
    try {
      const parsed: unknown = JSON.parse(body);
      validJson = true;
      if (isRecord(parsed)) {
        payload = parsed;
      }
    } catch {
      payload = null;
    }
  }

  throw new SSEHttpError(
    response.status,
    payload,
    messageFromPayload(
      payload,
      validJson && payload === null ? '' : body,
      response.status,
    ),
  );
}

export async function streamPostSSE<
  TEvent extends NeuroRouteSSEEvent = NeuroRouteSSEEvent,
>(
  url: string,
  body: InferRequest,
  { onEvent, onComment, signal }: StreamPostSSEOptions<TEvent>,
): Promise<void> {
  const response = await fetch(url, {
    method: 'POST',
    headers: {
      Accept: 'text/event-stream',
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(body),
    signal,
  });

  await ensureSSEResponse(response);

  if (!response.body) {
    throw new ApiError('The streaming response has no readable body.', response.status);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let frame: SSEFrame = { eventName: 'message', data: [] };

  const dispatchFrame = (): void => {
    if (frame.data.length === 0) {
      frame = { eventName: 'message', data: [] };
      return;
    }

    if (!isEventName(frame.eventName)) {
      throw new Error(`Unsupported NeuroRoute SSE event: ${frame.eventName}`);
    }

    const parsed: unknown = JSON.parse(frame.data.join('\n'));
    if (!isRecord(parsed)) {
      throw new Error(`SSE event "${frame.eventName}" must contain a JSON object.`);
    }

    const event = {
      event: frame.eventName,
      data: parsed,
    } as NeuroRouteSSEEvent;
    onEvent(event as TEvent);
    frame = { eventName: 'message', data: [] };
  };

  const processLine = (line: string): void => {
    const normalizedLine = line.endsWith('\r') ? line.slice(0, -1) : line;
    if (normalizedLine === '') {
      dispatchFrame();
      return;
    }

    if (normalizedLine.startsWith(':')) {
      onComment?.(normalizedLine.slice(1).trimStart());
      return;
    }

    const separator = normalizedLine.indexOf(':');
    const field =
      separator === -1
        ? normalizedLine
        : normalizedLine.slice(0, separator);
    let value = separator === -1 ? '' : normalizedLine.slice(separator + 1);
    if (value.startsWith(' ')) {
      value = value.slice(1);
    }

    if (field === 'event') {
      frame.eventName = value || 'message';
    } else if (field === 'data') {
      frame.data.push(value);
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });

      let newlineIndex = buffer.indexOf('\n');
      while (newlineIndex !== -1) {
        processLine(buffer.slice(0, newlineIndex));
        buffer = buffer.slice(newlineIndex + 1);
        newlineIndex = buffer.indexOf('\n');
      }

      if (done) {
        if (buffer.length > 0) {
          processLine(buffer);
          buffer = '';
        }
        dispatchFrame();
        return;
      }
    }
  } catch (error) {
    await reader.cancel(error);
    throw error;
  } finally {
    reader.releaseLock();
  }
}
