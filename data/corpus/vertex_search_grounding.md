# Isolated Google Search Grounding and Evidence Handling

## Separate retrieval from structured verification

Grounded generation uses a model request configured with Google Search as a tool. Treat that operation as a distinct DAG step from subsequent verification. Search grounding can return text together with grounding metadata, search queries, grounding chunks, and support records. Keeping this evidence attached to the search result makes later synthesis and audit more reliable than flattening citations into an untraceable answer string.

Do not combine a Search-grounded request with a JSON response schema unless the exact service and SDK combination explicitly supports it. The documented Vertex integration has constraints around grounded search and structured response schemas. A robust pathway first performs the search-enabled text request, captures the answer and grounding metadata, and then passes that evidence to a separate downstream verifier that returns a constrained schema. This separation makes the source of evidence inspectable and keeps schema failures from obscuring whether search actually ran.

## Parse metadata defensively

Read `grounding_metadata.grounding_supports` and associated grounding chunks only when the fields are present. A valid response can have no grounding chunks or an empty support list, even when the generation request succeeded. Empty evidence is not proof that the answer is grounded. Preserve the raw response or a safe, structured subset of metadata, and represent missing grounding as unavailable or low confidence rather than assigning a high score.

For each claim or cited segment, retain its text range, supporting chunk indices, URI, title, and any provider confidence score. Validate indices before dereferencing chunks. URLs returned by a provider are untrusted data: display them safely and do not fetch them from the server without an explicit allowlist and network policy. A verifier should compare material claims with the retrieved evidence and flag claims that lack support.

## Operational controls

A search tool node should have explicit latency, cost, timeout, and error telemetry. Search may fail due to quota, unavailable results, or provider-side policy; these cases should not be converted into fabricated citations. If no usable evidence is returned, the application can ask for clarification, provide a clearly labeled non-grounded answer if policy permits, or stop. Keep the query and source metadata needed for replay while applying the project's data-retention controls.

Test a mix of fresh and stable questions. Verify that citations actually correspond to the returned evidence, that empty chunks are handled, and that structured verification occurs in a separate call. Never let the model create a citation merely because the UI expects one.

## Reference

Google Cloud grounding with Search: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/grounding/grounding-with-google-search
