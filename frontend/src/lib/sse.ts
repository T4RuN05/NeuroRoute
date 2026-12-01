import { ApiError, ensureApiResponse } from './api';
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

  await ensureApiResponse(response);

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
