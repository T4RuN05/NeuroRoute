# Illustrative Postmortem: Tail-Latency Amplification in Fan-Out

## Incident summary

This fictional service handled one user request by calling several downstream systems in parallel, then combining their responses. Most requests completed quickly, but P95 and P99 latency rose sharply after the team added optional enrichment calls. A dashboard showed acceptable average latency, masking the fact that a small fraction of requests waited for one unusually slow dependency. A retry on that dependency made the tail even longer.

The request's latency was determined by the slowest required branch, not by the average branch. With fan-out, even a small probability of a slow subrequest becomes more likely that at least one branch is slow. Increasing the number of dependencies or retries can therefore degrade tail behavior while average component metrics still look healthy.

## Root cause

The orchestration layer used one shared deadline for a multi-step workflow but did not allocate time budgets to individual calls. Several branches had independent long timeouts, and a retry started without checking the remaining request deadline. Results that arrived after the caller had disconnected still consumed resources. Some optional enrichment was treated as mandatory, so a non-critical slow branch blocked the final response.

Observability focused on mean duration and total request success. It lacked per-node spans, fan-out width, queue time, cancellation metrics, and percentiles segmented by pathway. The team could not tell whether the long tail came from cold starts, downstream queueing, network delay, or model generation.

## Corrective actions

Propagate an absolute deadline through every node and derive each child timeout from remaining time. Reserve time for synthesis and response delivery. Cancel work when the client disconnects or when the result is no longer needed. Make optional branches truly optional and define a clear degraded response when a non-critical dependency misses its budget. Limit fan-out and concurrency to protect downstream systems.

Retries should consume the same deadline and a shared retry budget. Avoid retrying non-idempotent operations or requests that have already emitted streaming output. Use hedged requests only when their extra traffic is acceptable and the operation is safe to duplicate.

## Monitoring

Measure P50, P95, and P99 at both whole-request and node level. Track time spent in queues, cold-start time, fan-out size, cancellation delay, retry count, and critical-path nodes. Compare pathways rather than one global average. This example is illustrative; actual timeout and service-level targets must come from measured workload and product requirements.

Use traces to distinguish service time from queueing and transport delay. Aggregate percentiles from raw observations or a histogram with suitable buckets; averaging per-instance P95 values is not equivalent to calculating the fleet-wide P95. Segment the results by model tier, region, and pathway while keeping labels bounded to avoid high-cardinality telemetry.
