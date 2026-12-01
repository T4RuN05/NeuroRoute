# Gemini Thinking Levels and Additive Token Billing

## Configure supported levels

Gemini 3 and later models expose a discrete `thinking_level` setting through the generation configuration. NeuroRoute's active registry allows `MINIMAL`, `LOW`, `MEDIUM`, and `HIGH` on Gemini 3.1 Flash-Lite. Gemini 3.8 Flash and Gemini 4 Argon do not accept `MINIMAL` in this project: the registry clamps that request to `LOW`. The compiler should call `clamp_thinking_level(model_id, requested_level)` for every generative node rather than copying a level from a different model.

The application uses `MINIMAL` for inexpensive direct work, `LOW` for routine Tier 2 calls and independent audits, and `MEDIUM` for ordinary frontier reasoning. A deliberately difficult frontier path can request `HIGH` when its latency and budget allow it. These are routing defaults, not a claim that every response will contain a visible reasoning trace. Thinking configuration controls model behavior; it does not expose private chain-of-thought for application logging.

## Estimate total token cost

Generation usage can report prompt tokens, candidate tokens, and thought tokens separately. Billing estimation must not treat thought tokens as free or omit them because they are not rendered in the final answer. The registry cost function adds `thoughts_token_count` to the output-token quantity, applies any modality-specific input rate to audio tokens, and applies the configured regional multiplier for Gemini 4 when appropriate. For example, an output estimate with 120 candidate tokens and 40 thinking tokens bills on 160 output tokens at the selected model's output rate.

When usage metadata is present, preserve the provider's raw counts and calculated cost in telemetry. If a provider response has no usage metadata, do not report a success-shaped zero-cost result; surface an explicit error or mark the measurement unavailable. A pre-execution DAG estimate is necessarily approximate because actual prompt length, model reasoning, retries, and returned output differ. Budgets should include a margin and compare actual usage after execution.

## Latency and policy

More reasoning may improve performance on multi-step analysis but can increase latency and output-side cost. Choose the lowest supported level compatible with the path, then let evaluation measure quality and tail latency. Do not silently downgrade an unsafe or legally sensitive task merely to meet an economic target; instead, record `budget_tightened`, use bounded output tokens, and expose when an estimate still exceeds the configured budget.

Thinking configuration is independent of temperature and output-token limits. Keep these controls explicit at each node, validate the selected level before issuing the request, and test every active model. Avoid obsolete `thinking_budget` parameters when the current model uses `thinking_level`.

## Reference

Google Cloud, Gemini thinking configuration: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/thinking
