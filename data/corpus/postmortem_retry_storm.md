# Illustrative Postmortem: Retry Storm and Thundering Herd

## Summary of the failure

This is a fictional engineering scenario used to explain a common distributed-systems failure pattern. A dependent inference service began returning elevated latency during a brief quota event. Several application instances retried each failed request immediately. The retry traffic multiplied the original load, exhausted the dependency's remaining capacity, and caused more requests to fail. A scheduled cache refresh then released many waiting workers at once, creating a thundering herd on recovery.

Users saw timeouts even after the initial quota event ended. The service's dashboard counted successful retries but did not show attempts per logical request. Operators scaled the caller fleet, unintentionally increasing retry concurrency. The apparent capacity solution therefore amplified pressure on the already constrained dependency.

## Root cause and contributing factors

The root cause was an unbounded retry policy with no randomized delay, no shared retry budget, and no per-dependency concurrency limit. The caller treated 429, 5xx, connection reset, and permanent validation errors as equivalent transient failures. Several retries were launched concurrently, and every new instance applied the same fixed backoff schedule. This synchronized retry wave caused repeated bursts.

Other contributors were long timeouts that held request slots, a cache refresh that bypassed normal request-rate limits, and incomplete telemetry. The system recorded final status but not attempt count, backoff duration, or error class. Alerts fired only after user-facing latency rose, leaving operators uncertain whether the bottleneck was compute, quota, or a retry loop.

## Corrective actions

Classify errors before retrying. Retry only transient, idempotent operations, use bounded exponential backoff with jitter, honor `Retry-After`, and cap attempts per request. A project-wide or dependency-scoped retry budget prevents retries from consuming the entire load envelope. Add semaphores and rate limits to bound concurrent work. For operations with uncertain completion, use an idempotency key and check authoritative status before repeating a side effect.

Use circuit breakers to stop calls after a defined failure window. During recovery, a half-open state should admit only a small number of probes instead of releasing every queued request. Cache refresh should be staggered with jitter, and stale values can be served temporarily when policy allows.

## Detection and prevention

Track logical requests separately from attempts. Alert on retry amplification, 429 rates, queue depth, timeout counts, and dependency saturation. Test synchronized failures in load tests and verify that the system sheds load rather than multiplying it. A retry is a new piece of traffic, not a free correction; the resilience design must account for its cost, latency, and quota impact.

This scenario is illustrative and does not describe an actual company incident.
