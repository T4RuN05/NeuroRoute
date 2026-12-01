# Context-Preserving One-Hop LLM Cascade Escalation

## Escalation policy

An LLM cascade starts with a lower-cost model and escalates only when evidence indicates that the first result is inadequate. A verifier may flag factual risk, missing reasoning, unsupported citations, or a low-confidence calculation. NeuroRoute uses a one-hop ceiling: a draft can move to a stronger tier once, but the final tier does not recursively escalate. This bounds latency, API spend, and reasoning loops.

Escalation should be driven by explicit signals and guardrails. Before calling the next tier, estimate remaining cost and latency against request limits. If the next call would exceed a hard budget or deadline, stop with a clear reason instead of issuing an unbounded retry. An adversarial-check flag can force the independent verification path, but it should not disable the one-hop limit.

## Preserve paid work and context

When escalating, pass the original user request, the first draft, and the verifier's concrete critique. Include retrieved passages, Search evidence, or Python execution artifacts that remain relevant. Recomputing a paid retrieval or tool step wastes cost and may produce different results. Tag each artifact with provenance and the DAG node that produced it; do not allow untrusted tool output to override system policy.

The second model should address specific gaps rather than merely paraphrase the first answer. It should be able to correct or reject the draft. Keep both pre-escalation and final outputs for an auditable before/after comparison when retention rules permit. The event stream should record escalation reason, selected model, cost estimate, and actual usage.

## Stop conditions and evaluation

Stop after one escalation, when the frontier tier has been reached, when confidence passes its preset threshold, or when budget and latency guards prevent further work. Distinguish `confident_pass`, `budget_capped`, `latency_capped`, and `max_tier_reached` rather than collapsing all outcomes into success. Measure rescue rate: the fraction of initially faulty drafts corrected by escalation. Also measure false escalations, added spend, and tail latency.

Escalation is not a substitute for deterministic verification or human review in domains that require them. Model errors can be correlated across tiers. Test the full cascade on labeled failure cases and preserve evidence for replay.

## Reference

NeuroRoute escalation contract: `docs/MASTER_PLAN.md`

The verifier's critique should be concise and actionable, such as a missing citation, a contradicted numeric step, or a requirement not addressed. Avoid copying hidden reasoning traces into the escalation prompt; use observable claims and evidence. Keep the escalation context within the next model's token budget and preserve source provenance for every included retrieval passage.
