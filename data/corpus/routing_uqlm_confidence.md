# White-Box Logprobs and Black-Box Semantic Consistency

## White-box signals

A white-box confidence signal uses token probabilities or log probabilities returned by the model. Common summaries include length-normalized sequence probability and minimum token probability. These statistics can identify low-probability continuations, but they are not calibrated truth probabilities. A fluent hallucination may have high likelihood, and a correct rare name may have low likelihood.

Model APIs differ in whether they expose logprobs. NeuroRoute's active Gemini 3.x and Gemini 4 registry entries set `supports_logprobs=False`, so the service must not request unsupported response-logprob fields. A capability flag should guard the code path. If logprob metadata is absent, mark the white-box signal unavailable rather than substitute a synthetic value or treat the omission as high confidence.

## Black-box consistency

A black-box signal compares multiple samples or perturbed formulations without token probabilities. Semantic similarity, numeric agreement, or answer consistency can identify unstable responses. However, samples from the same model can share biases and repeat the same incorrect claim. Additional calls also add cost and latency, so this signal is best reserved for adversarial or borderline decisions.

Use a controlled perturbation that preserves the task and evidence. Compare normalized claims rather than raw wording, and separately check facts against sources or deterministic tools. An empty or malformed sample is not a positive vote. Keep sample prompts and outputs only as permitted by the application's privacy and retention policy.

## Hybrid confidence

A confidence engine can combine active, calibrated signals such as white-box probabilities when available, deterministic grounding or execution, semantic consistency, and a distinct cross-tier verifier. Renormalize weights only across signals actually present. Keep the component values, weights, availability flags, and reasons for escalation in the result. A missing signal must not silently become zero or one.

Calibrate thresholds on held-out examples and report false-pass and false-flag rates by task class. Monitor drift when models, prompt templates, or provider response formats change. Confidence supports a routing decision; it does not guarantee factual correctness or replace domain oversight.

## References

UQLM confidence framework: https://github.com/cvs-health/uqlm
NeuroRoute model logprob capability: `backend/app/core/model_registry.py`

Calibration should match the production population and account for selective verification: examples sent to an auditor may differ from easy requests that are not sampled. Keep a separate audit set for checking calibration and refresh it when user traffic or model behavior changes. Store only the minimum fields needed to reproduce a confidence decision, with retention and access controls appropriate to the prompt data.
