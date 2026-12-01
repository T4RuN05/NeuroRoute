# Cache Stampede and Stale-While-Revalidate

## Failure pattern

A cache stampede occurs when many requests observe the same expired or missing key and all regenerate the value concurrently. The backing service receives a burst that would not have occurred if requests were coalesced. The overload can make regeneration slower, keeping the key absent longer and causing more callers to join the burst. A synchronized expiration across many keys creates a related thundering-herd pattern.

This illustrative incident often begins after a deployment flushes a cache, changes a key version, or causes a popular entry to expire at a round-number boundary. The first request becomes the accidental cache refresher, while every other request independently calls the expensive provider. If the provider is a model endpoint, stampede traffic consumes quota and API spend in addition to increasing latency.

## Mitigation patterns

Use request coalescing or a single-flight mechanism so concurrent callers for the same key share one refresh operation. Add randomized expiration jitter to avoid mass expiry. Bound refresh concurrency and apply a circuit breaker to the backing service. For suitable data, stale-while-revalidate can serve a previously cached value during a short refresh window while one worker obtains an updated result. Mark stale data clearly when freshness is material; never serve stale financial or regulatory values as current without a timestamp.

A distributed lock can coordinate refreshes across instances, but it introduces its own lease, clock, and failure semantics. Keep lock ownership bounded and make refresh idempotent. Do not hold a lock while waiting indefinitely for a remote API. If a refresh fails, retain the previous value only within a documented staleness policy and surface the failure to monitoring.

## Cache correctness and privacy

Cache keys should include all inputs that affect the result, including model version, retrieval task type, embedding dimension, tenant boundary, and relevant policy configuration. Avoid sharing sensitive or personalized results across users. Use explicit TTLs and purge behavior for data deletion requirements. Store provenance with cached retrieval content so a cached answer can still identify its source.

Measure hit rate, stale-served rate, refresh queue depth, refresh failures, and provider calls per key. A high hit rate can conceal stale data; a low hit rate may reflect stampedes or poor key normalization. Test expiration storms and provider outages. These are general patterns, not a report of an actual incident.

For high-value keys, consider a refresh-ahead policy with a randomized window rather than waiting until every reader sees an expired entry. Keep cache invalidation explicit during schema or model upgrades, and warm only bounded, measured key sets. A cache entry should carry its creation time, expiry, version, and provenance so the caller can make a deliberate freshness decision.
