# RouterBench Evaluation Metrics: AvgAcc, PerfGain, CostSave, and Gap@O

## Evaluation setup

RouterBench-style evaluation compares routing policies across prompts with recorded model outcomes and token costs. A fair comparison uses the same held-out examples, model candidates, scoring rules, and price assumptions for each strategy. Split data before fitting preprocessing or model parameters; never use test labels to tune thresholds. Report dataset sources and task distributions so an aggregate score does not hide a weak domain.

`AvgAcc` is the average answer-quality or correctness score under the evaluation's chosen scoring method. The method can be exact match, deterministic numeric checks, or a judge rubric, but it must be disclosed because scales are not automatically comparable. `PerfGain` usually measures relative performance improvement over a named baseline, often the cheapest single model. A zero denominator needs explicit handling; do not print infinity as a meaningful gain.

`CostSave` measures relative average-cost reduction against a named reference such as the strongest single model. Its formula is \(100 \times (C_{reference}-C_{strategy})/C_{reference}\), when the reference cost is positive. `Gap@O` or gap to oracle compares a strategy's average quality with an oracle that selects the best eligible outcome per test example. It is an upper-bound comparison, not a deployable policy, because an oracle uses outcome knowledge unavailable at request time.

## Interpret the trade-offs

A router can improve cost while reducing average quality, or increase quality while raising P95 latency. These metrics answer different questions and should not be collapsed into one unqualified win. Compare cost and quality together, include latency distributions, and state whether verifier and tool calls are included. Count thoughts tokens in model output cost when usage metadata provides them.

Random routing is a useful sanity baseline but is not a production recommendation. Cheapest Single and Strongest Single reveal the fixed-model endpoints. Oracle provides an optimistic ceiling. A capability router should be evaluated on the same held-out requests and report its tier distribution, failed-open rate, and cost by pathway.

## Reproducibility

Record seed, split method, artifact version, candidate model IDs, prices, token-count assumptions, score transformations, and confidence intervals where feasible. Report per-task and per-head measurements alongside macro averages. Use a held-out live evaluation for behavior not represented in offline logs. Avoid selecting a threshold based on the test set and then presenting that same test score as unbiased evidence.

For each strategy, publish the number of evaluated examples and missing outcomes. If a model call failed, define whether that example counts as incorrect, is retried, or is excluded before looking at comparative results. Keep that policy fixed across arms. Sensitivity analysis over plausible token prices and judge thresholds can show whether a claimed cost-quality advantage depends on one narrow assumption.

## Reference

LLMRouterBench official repository and metric definitions: https://github.com/ynulihao/LLMRouterBench
