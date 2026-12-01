# Vertex AI Gemini Model Tiers and Pricing Snapshot

## Purpose and catalog

This note records the model catalog used by NeuroRoute's December 2026 routing configuration. It is an engineering snapshot, not a promise that a provider price or model identifier will remain unchanged. The active generative tiers are Gemini 3.1 Flash-Lite, Gemini 3.8 Flash, and Gemini 4 Argon. Gemini Embedding 001 is the separate vector model; it is not a chat tier and should not be passed to text-generation endpoints.

The local registry models capability as four bounded values: reasoning, coding, tool use, and multimodal handling. In the configured profiles, Flash-Lite is the inexpensive baseline, 3.8 Flash provides stronger general capabilities, and 4 Argon is the frontier fallback. The routing layer compares requested capability with each profile rather than hard-coding prompt categories to model IDs. The tier order is valid only while both price and capability ordering remain true; a registry update should validate those invariants and run routing tests.

## Configured global prices

The application registry snapshot assigns Gemini 3.1 Flash-Lite input pricing of $0.25 per million text tokens and $1.50 per million output tokens. Its audio-input rate is $0.50 per million input tokens. Gemini 3.8 Flash is listed at $0.75 per million input tokens and $3.75 per million output tokens, with $0.75 per million audio-input tokens. Gemini 4 Argon is listed at $4.00 per million input tokens and $20.00 per million output tokens; its audio-input rate is $4.00 per million tokens. Gemini Embedding 001 is budgeted at $0.15 per million input tokens and has no generated output-token charge in the local estimator.

For Gemini 4 models, this project applies a 1.10 multiplier outside the global endpoint. The resulting local estimate for Argon is $4.40 input and $22.00 output per million tokens in regional `us` or `eu` failover. This multiplier describes the application's registry rule, not a universal billing guarantee. Verify current provider pricing, region eligibility, and any prompt-caching or modality-specific terms before production billing.

## Accounting and operational use

The cost function counts ordinary prompt tokens, audio tokens at the audio rate, candidate output tokens, and thinking tokens as output. It rejects negative token counts and audio counts greater than total prompt tokens. Estimates should retain the selected model and endpoint location so usage can be reconciled against provider records. A model change should update the registry, routing tests, and budget projections together. Do not infer price from a display name or assume a preview model shares a stable rate with a GA model.

Useful operational checks include recording token counts by modality, comparing daily spend with the configured application cap, and testing that a regional Argon retry is charged at the regional multiplier. Budgets in Cloud Billing notify or constrain administrative spending; they do not automatically stop every individual API request. The service therefore also needs a per-request cost ceiling and a clear failure mode when a request cannot fit its allowed budget.

## Reference

Project registry: `backend/app/core/model_registry.py`. Provider model and pricing documentation should be checked immediately before changing this snapshot.
