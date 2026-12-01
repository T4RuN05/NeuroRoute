# HyDRA Capability-Shortfall Matching and Monotonic Tolerance

## Capability-based selection

HyDRA (Hybrid Dynamic Routing Architecture) separates the capabilities a query needs from the capabilities a particular model provides. A router estimates a requirement vector for a prompt, then compares it with a catalog of model profiles. This separation makes the routing policy easier to update when model IDs or prices change: the capability estimator can remain stable while the registry is revised and reevaluated.

NeuroRoute uses four weighted dimensions for its shortfall calculation: reasoning, coding, tool use, and multimodal handling. For capability requirement \(r_k\), model capability \(c_{m,k}\), and weight \(w_k\), the shortfall is \(s_m(r)=\sum_k w_k\max(0,r_k-c_{m,k})\). Negative differences are clipped before summing. Therefore a model's surplus coding capability cannot erase a reasoning deficit. The score is a weighted aggregate, not a probability that the answer is correct.

## Tolerance and selection

A tolerance \(\tau\) defines which models are eligible: a model qualifies when its shortfall is less than or equal to \(\tau\). Select the least expensive eligible model in the configured cost order. If no model is eligible, fail open to the model with the lowest shortfall, which is the frontier tier for the current ordered profiles. The result should retain every model's score, eligibility, selected tier, and distance to the decision boundary.

NeuroRoute's preset tolerances are Eco 0.14, Bal 0.04, and Perf 0.01. Lower tolerance is stricter, so the selected tier must be nondecreasing as the dial moves from Eco to Bal to Perf. If model capability profiles are ordered componentwise and price order matches tier order, this monotonic property follows from the decreasing shortfall values. Tests should verify the premise and the output rather than rely only on intuition.

## Operating safeguards

The shortfall matcher does not decide whether a task is legally safe, whether retrieval evidence exists, or whether a requested tool is available. Deterministic pathway rules and verification controls remain separate. A model can satisfy capability thresholds and still produce a wrong answer; confidence assessment and independent verification address different risks.

Keep the weights, catalog values, and thresholds explicit and versioned. Evaluate changes on representative workloads, report accuracy and cost separately, and test boundary cases where a score equals \(\tau\). A zero-retraining routing update is useful only when the new catalog is measured and its assumptions remain valid.

## Reference

Garg et al., “HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous LLM Pools,” EMNLP 2026 Industry Track: https://aclanthology.org/2026.emnlp-industry.82/
