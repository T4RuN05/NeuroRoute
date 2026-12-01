# Illustrative Postmortem: Reverse-Proxy SSE Buffering

## What users observed

This fictional incident involved an API that generated text incrementally and returned Server-Sent Events. In local tests, clients saw token deltas arrive continuously. After deployment behind a reverse proxy, the browser received no visible output for several seconds, followed by a large burst of events. The final answer was complete, so basic request-success metrics remained green even though time-to-first-token and perceived responsiveness had regressed.

The proxy buffered the upstream response rather than forwarding each event as it arrived. A compression layer also waited to accumulate enough bytes before flushing. Some clients retried after appearing idle, creating duplicate work while the original generation continued. The service did not distinguish a delayed stream from a failed stream.

## Root cause and contributing factors

The route emitted valid event data but did not explicitly flush at each boundary, and deployment headers did not disable transformations or proxy buffering where those controls were applicable. A developer assumed that enabling HTTP/2 implied streaming semantics end to end. In fact, transport protocol alone does not determine when application data is flushed through every hop.

The test suite checked only final response content. It did not measure the arrival time of the first event, inter-event gaps, or behavior through the deployed proxy chain. There was no heartbeat for quiet periods, and disconnect cancellation was not propagated to the upstream generation request.

## Corrective actions

Set `Content-Type: text/event-stream` and suitable cache controls such as `Cache-Control: no-cache, no-transform`. When an Nginx-compatible proxy is present, `X-Accel-Buffering: no` may communicate that buffering should be disabled; it is not a universal Cloud Run configuration switch. Ensure the application flushes complete SSE frames and avoid compression settings that coalesce small deltas.

Use heartbeats during long quiet intervals, handle disconnects, and define a terminal event for completion or failure. Do not retry after emitting user-visible text unless the protocol includes a safe resume cursor. Add production-path tests that record time to first event, chunk spacing, final usage metadata, and client cancellation.

## Prevention

Instrument streaming separately from ordinary request latency. Report first-event latency, stream duration, bytes per event, disconnects, and upstream cancellation. Validate every CDN, proxy, load balancer, and client library in the route. This is an illustrative postmortem, not a claim about a named deployment.

A reliable test should parse event frames rather than search the response body for a token string. Exercise heartbeat comments, Unicode payloads, multiline `data:` fields, and a client that closes the socket mid-generation. Confirm that the server releases its request slot and that billing usage is still recorded for work already completed.
