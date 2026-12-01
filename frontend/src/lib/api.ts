import type {
  HealthResponse,
  InferRequest,
  MediaMetadata,
  ParetoEvalResponse,
  PresetsResponse,
  ReplayAggregates,
  ReplayListResponse,
  ReplayQuery,
  ReplayRecord,
  RoutePreviewResponse,
} from '../types/neuroroute';

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function messageFromDetail(detail: unknown, status: number): string {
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

export async function ensureApiResponse(response: Response): Promise<void> {
  if (response.ok) {
    return;
  }

  const body = await response.text();
  if (!body.trim()) {
    throw new ApiError(`Request failed with status ${response.status}`, response.status);
  }

  let payload: unknown;
  try {
    payload = JSON.parse(body) as unknown;
  } catch {
    throw new ApiError(body.trim(), response.status);
  }

  const detail = isRecord(payload) ? payload.detail : undefined;
  throw new ApiError(messageFromDetail(detail, response.status), response.status);
}

async function requestJson<T>(
  url: string,
  init: RequestInit,
): Promise<T> {
  const response = await fetch(url, init);
  await ensureApiResponse(response);

  const body = await response.text();
  if (!body.trim()) {
    throw new ApiError('The API returned an empty response.', response.status);
  }

  try {
    return JSON.parse(body) as T;
  } catch {
    throw new ApiError('The API returned invalid JSON.', response.status);
  }
}

function jsonRequest(
  method: 'GET' | 'POST',
  signal?: AbortSignal,
  body?: unknown,
): RequestInit {
  const init: RequestInit = {
    method,
    signal,
    headers: {
      Accept: 'application/json',
    },
  };

  if (body !== undefined) {
    init.headers = {
      ...init.headers,
      'Content-Type': 'application/json',
    };
    init.body = JSON.stringify(body);
  }

  return init;
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson('/api/health', jsonRequest('GET', signal));
}

export function previewRoute(
  payload: InferRequest,
  signal?: AbortSignal,
): Promise<RoutePreviewResponse> {
  return requestJson(
    '/api/route/preview',
    jsonRequest('POST', signal, payload),
  );
}

export function uploadMedia(
  file: File,
  signal?: AbortSignal,
): Promise<MediaMetadata> {
  const body = new FormData();
  body.append('file', file);
  return requestJson('/api/infer/upload', {
    method: 'POST',
    signal,
    headers: {
      Accept: 'application/json',
    },
    body,
  });
}

export function fetchReplays(
  query: ReplayQuery = {},
  signal?: AbortSignal,
): Promise<ReplayListResponse> {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined) {
      search.set(key, String(value));
    }
  }
  const suffix = search.size > 0 ? `?${search.toString()}` : '';
  return requestJson(
    `/api/replay${suffix}`,
    jsonRequest('GET', signal),
  );
}

export function fetchReplayDetail(
  runId: string,
  signal?: AbortSignal,
): Promise<ReplayRecord> {
  return requestJson(
    `/api/replay/${encodeURIComponent(runId)}`,
    jsonRequest('GET', signal),
  );
}

export function fetchReplayAggregates(
  window: 'all' | 'session' | 'today' = 'all',
  signal?: AbortSignal,
): Promise<ReplayAggregates> {
  const search = new URLSearchParams({ window });
  return requestJson(
    `/api/replay/aggregate?${search.toString()}`,
    jsonRequest('GET', signal),
  );
}

export function fetchParetoEval(
  signal?: AbortSignal,
): Promise<ParetoEvalResponse> {
  return requestJson('/api/eval/pareto', jsonRequest('GET', signal));
}

export function fetchPresets(
  signal?: AbortSignal,
): Promise<PresetsResponse> {
  return requestJson('/api/presets/adversarial', jsonRequest('GET', signal));
}
