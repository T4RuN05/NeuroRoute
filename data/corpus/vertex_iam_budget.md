# Vertex AI Least-Privilege IAM and Billing Circuit Breakers

## Least-privilege service access

The service identity should receive only the permissions needed to call Vertex AI and access the explicitly required project resources. `roles/aiplatform.user` is the project role used by this architecture for model operations; assess whether a narrower custom role is practical before broadening it. Bind roles to a dedicated service account rather than an individual developer, and keep human debugging credentials separate from the deployed runtime identity.

Do not bake service-account keys into a container image, repository, or `.env` file. Prefer workload identity or the platform's attached service account and Application Default Credentials. Rotate or revoke credentials through the identity system, audit IAM policy changes, and use separate development and production projects where feasible. Restrict who can impersonate the runtime identity and who can modify model, quota, and billing configuration.

## Billing alerts are not request caps

Cloud Billing budgets and alerts provide spend monitoring and notifications, but an alert threshold is not automatically a synchronous API-level circuit breaker. A service still needs a local or shared spend guard. Track measured usage from provider metadata, apply a daily or per-user limit, reserve estimated cost before dispatch, and reconcile actual cost after completion. Avoid allowing concurrent requests to all observe the same remaining balance and overspend it; use an atomic reservation or conservative concurrency margin.

When a request would exceed its budget, lower the output-token ceiling and choose a supported lower thinking level where policy permits. If expected input cost alone exceeds the cap, stop before generation and report a clear budget error. Do not fabricate a zero-cost result or silently route to an unsupported endpoint. Record a decision such as `budget_tightened` with the resulting estimate so operators can explain the change.

## Operational protections

Set project quotas and per-service concurrency intentionally. Alert on daily cost, unusual token growth, repeated retries, and regional failover volume. Use a kill switch that can disable expensive tiers or stop dispatch while preserving health and status endpoints. Test the circuit breaker with deterministic mocked usage before enabling it in production. Keep budget policy, IAM, and model allowlists under review because a valid service account can still generate substantial spend if exposed to untrusted callers.

## References

Vertex AI IAM roles: https://cloud.google.com/vertex-ai/docs/general/iam
Cloud Billing budgets: https://cloud.google.com/billing/docs/how-to/budgets

Separate monitoring permissions from deployment permissions where feasible. Alert policies should identify the project, model family, billing period, and responsible service, while avoiding sensitive request contents. Review service-account bindings periodically and remove obsolete principals. A spend guard should fail closed for an unknown model price rather than defaulting to zero, because an unpriced call is not a free call.
