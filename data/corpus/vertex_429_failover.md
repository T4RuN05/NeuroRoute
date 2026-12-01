# Vertex AI 429 Handling and Regional Failover Runbook

## Classify the response before retrying

HTTP 429 with `RESOURCE_EXHAUSTED` indicates a quota or capacity condition. Record the model, endpoint location, request class, retry count, and provider error details without logging credentials or sensitive prompt text. A 429 is not interchangeable with 400 invalid input, 401/403 authorization, 404 model or endpoint errors, or a 5xx service failure. Retrying a permanent validation or permission error adds latency without restoring service.

Use exponential backoff with jitter and a finite attempt budget for requests that are safe to retry. Honor `Retry-After` when supplied. Apply a retry budget per request and per project so a rising error rate cannot trigger an unbounded retry storm. For streaming generation, do not transparently restart after any text has reached the user; otherwise duplicate content can appear. Before the first emitted token, a bounded retry can be considered if the request remains valid.

## Gemini 4 regional path

This application starts Gemini 4 generation at the configured `global` endpoint. For a `RESOURCE_EXHAUSTED` response on a Gemini 4 model, its client tries regional endpoints in the order `us`, then `eu`, using cached clients. A regional success must be recorded with `location_used`, because endpoint choice affects observability and the configured price estimate. The local registry applies a 1.10 pricing multiplier to non-global Gemini 4 calls. Do not apply that fallback to unrelated model families or to non-capacity errors.

Regional availability, quota, and eligible geography are provider-controlled and can change. A failure at one regional endpoint may continue to the next only when it is also a capacity response. A permission or request error in the region should be raised immediately, not hidden by another attempt. The final failure should preserve the last meaningful API error.

## Runbook checklist

Check Cloud quota metrics and per-model limits, verify the project and billing state, and inspect the location reported by successful requests. Reduce concurrency if requests are saturating quota. Retry with bounded exponential delay, not synchronized fixed intervals. Alert on sustained 429 rates, repeated regional failures, and retry amplification. Validate recovery with a low-volume synthetic request and confirm that the actual location is captured. Never switch to a retired model as an undocumented fallback.

## References

Google Cloud quotas: https://cloud.google.com/vertex-ai/generative-ai/docs/quotas
NeuroRoute endpoint and pricing rules: `backend/app/services/vertex_client.py`, `backend/app/core/model_registry.py`

Maintain a per-model and per-region error dashboard, and distinguish initial-location failures from regional retry failures. A successful failover should not erase the first 429 from telemetry. During an incident, compare observed quota and latency across locations, reduce client concurrency if necessary, and communicate whether the service is degraded even when a fallback endpoint continues to succeed.
