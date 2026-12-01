# Synthetic Consensus Traps and Correlated Model Errors

## Agreement can be misleading

Multiple generated answers can agree and still be wrong. If samples share a model, prompt, evidence gap, or training bias, their errors are correlated. Treating repeated agreement as independent votes exaggerates confidence. This failure mode is sometimes described as a synthetic consensus trap: a system manufactures apparent corroboration by sampling from the same uncertain process.

Temperature changes can create surface variation without adding independent evidence. Parallel responses may repeat the same false premise, and a self-judge can reward fluent consistency rather than factual support. A consensus score is meaningful only when the samples' error dependence and the decision threshold have been evaluated on representative data. Do not equate sample count with independent sources.

## Combine orthogonal evidence

Use deterministic checks where possible: schema validation, arithmetic recomputation, sandbox exit status, citation coverage, source identity, or provider grounding metadata. These checks fail differently from free-form generation and can reveal a contradiction that several model samples miss. For a numerical result, calculate it independently with trusted code. For retrieved claims, verify that the cited passage contains the asserted fact and is current enough for the task.

An independent cross-tier verifier can add another view, but it may still share correlated errors. Keep the verifier distinct from the primary model, provide relevant sources, and ask it to flag unsupported claims rather than simply rate plausibility. If independent evidence is unavailable or contradictory, communicate uncertainty or escalate to a human instead of manufacturing confidence.

## Calibration and monitoring

Measure confidence against labeled correct and incorrect answers. Track false acceptance, false rejection, calibration error, and performance by pathway. Evaluate adversarial prompts designed to trigger common traps and test whether the router escalates. Avoid tuning on the same synthetic examples used to report final performance. Include the source of each confidence signal so operators can explain why a response passed.

The goal is not to eliminate model disagreement; it is to avoid hiding uncertainty behind repeated outputs. Confidence should rise when genuinely independent evidence agrees and fall when evidence is missing, stale, or inconsistent. No consensus mechanism alone establishes truth.

## Reference

NeuroRoute's confidence and escalation contracts: `docs/MASTER_PLAN.md`

When designing an ensemble, document which signals are genuinely distinct: separate evidence sources, deterministic computation, another model family, or a human review process. Rephrasing the same prompt several times is not equivalent to independent verification. If sampling is used for a narrow numeric or adversarial check, bound the sample count and evaluate both its marginal quality gain and its added latency.
