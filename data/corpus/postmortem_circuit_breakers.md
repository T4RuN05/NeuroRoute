# Circuit Breaker Recovery and Token-Bucket Rate Limiting

## Failure isolation

A circuit breaker protects a caller and a struggling dependency from repeated work. In the closed state, calls proceed while the system observes outcomes. When failures exceed a configured threshold over a defined window, the breaker opens and rejects or degrades calls quickly. After a cooldown, it enters half-open and permits a small number of probes. Successful probes can close the breaker; continued failure returns it to open.

The breaker needs a clear failure classifier. A 429 capacity response, network timeout, or selected 5xx may count as transient failure; a 400 validation error should normally not. Record the model, region, operation, status, and breaker state. Do not use a single global breaker for unrelated dependencies if that would unnecessarily disable healthy services.

## Half-open discipline

Half-open must be deliberately sparse. If every queued request probes at once, recovery recreates the overload that triggered the breaker. Use one or a small bounded number of probes, jitter the recovery interval, and shed or queue the rest within strict limits. When an upstream system provides `Retry-After`, incorporate it into the cooldown. The breaker should not hide permanent authorization or schema errors; those should remain visible to operators.

## Token-bucket admission control

A token bucket models a permitted average rate with a limited burst. Tokens are added at a configured refill rate up to a capacity. Each request consumes one or more tokens; if none are available, the service rejects, delays, or degrades the request according to policy. Use separate buckets by project, tenant, model, or expensive operation when quotas differ. A per-process bucket does not enforce a global limit across multiple Cloud Run instances; shared enforcement requires coordinated state or conservative per-instance allocation.

Rate limiting and circuit breaking solve related but distinct problems. The bucket controls admitted traffic under normal operation and bursts. The breaker reacts to observed dependency health. Both need bounded queues, metrics, and explicit error responses. Do not allow waiting requests to accumulate without a deadline.

## Test and operations

Test open, half-open, and closed transitions with deterministic clocks or controlled failures. Ensure the breaker recovers without a thundering herd, that rejected calls do not issue upstream traffic, and that alerts distinguish intentional shedding from application faults. Choose thresholds from quota and latency measurements rather than arbitrary constants.

Expose breaker state through a low-cardinality metric and an operator-readable status endpoint. Avoid putting user IDs or raw prompts into metric labels. During a real incident, document which error classes count toward the threshold, the cooldown, and the number of half-open probes; otherwise separate teams may interpret the same graph differently.
