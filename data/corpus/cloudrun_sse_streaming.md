# Cloud Run Server-Sent Events and Streaming Responses

## Preserve the event stream

Server-Sent Events (SSE) carry a long-lived HTTP response as a sequence of UTF-8 text events. Each event should follow the SSE framing rules, including a `data:` field and a blank line terminator. A client can receive partial text deltas, structured progress messages, and a final usage event without waiting for the entire model response. The application must flush incremental output and avoid constructing one large response buffer.

Useful response headers include `Content-Type: text/event-stream`, `Cache-Control: no-cache, no-transform`, and `X-Accel-Buffering: no` where an Nginx-compatible reverse proxy is in the path. The latter is a proxy hint, not a Cloud Run switch. Check every proxy, load balancer, browser, and client library for buffering behavior. HTTP/2 can multiplex transport streams but does not by itself guarantee that application chunks are flushed. Test the deployed endpoint with a client that measures time to first event and inter-event gaps.

## Lifecycle and failure handling

Send heartbeat comments during quiet intervals when the route needs to keep intermediaries from treating the connection as idle. Use bounded connect and read timeouts, respect client disconnects, and cancel upstream generation when cancellation is safe. Emit an explicit terminal event for completion or a structured error event for failure; do not send a success event after a partial upstream failure. Avoid retrying a model stream once user-visible content has already been emitted, because replay can duplicate or contradict text.

The final SSE event can carry prompt, candidate, and thought-token counts, cost, model, and the DAG node status. Keep usage metadata out of ordinary text deltas so clients can distinguish content from telemetry. Ensure that each event is independently parseable and that a disconnect does not corrupt persisted execution state.

Run a browser test and a command-line test against the same deployed revision. Confirm that intermediate chunks arrive before model completion, that the final event occurs once, and that response headers are preserved through the public endpoint. Record a trace ID in each event so support can correlate a client report with server-side node spans without exposing prompt content.

## Cloud Run deployment considerations

Configure request and container timeouts for the expected workflow, but keep them within platform limits. Streaming responses consume a request slot and instance resources for their entire duration; concurrency therefore affects memory and tail latency. Use an HTTP/1 health endpoint when configuring Cloud Run probes, even if the public client uses HTTP/2. Confirm that the deployed service, not just a local development server, returns the first event promptly and continues to flush chunks under concurrency.

## References

Cloud Run health checks: https://cloud.google.com/run/docs/configuring/healthchecks
SSE standard: https://html.spec.whatwg.org/multipage/server-sent-events.html
