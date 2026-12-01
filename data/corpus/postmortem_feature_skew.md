# Schema Drift and Training-Serving Feature Skew

## Incident description

This fictional machine-learning incident involved a request router trained on a fixed set of prompt features. A refactor changed a regular expression and reordered two features in the online service, but the model artifact was not retrained or versioned. The online vector still had the expected length, so no shape error occurred. The model instead interpreted a freshness flag as a code flag and quietly routed some requests to an inappropriate path.

Offline evaluation remained healthy because it used the training extractor. Production metrics degraded only for prompts containing particular terms. The team initially blamed model drift, while the root cause was a mismatch between training-time and serving-time transformations.

## Contributing factors

Feature names and order were maintained separately in code and the artifact manifest. The model loader checked array dimensions but did not compare the manifest's ordered feature list with the runtime list. Tests used a few typical prompts but omitted boundary cases such as URLs, multiple questions, code fences, and date terms. The deployment also lacked a model-artifact version and did not retain the extracted feature vector for sampled safe diagnostics.

Schema drift can also occur when input columns change type, normalization changes, a tokenization library updates, or missing values receive a new default. Silent coercion may preserve a valid tensor shape while changing semantics.

## Corrective actions

Treat preprocessing as part of the model contract. Export the exact feature names, order, normalization parameters, tokenizer or regex version, embedding model, and dimensions with the artifact. At runtime, validate every field and reject incompatible artifacts during startup. Build parity tests that run the training and serving extractors on a diverse fixed prompt set and assert exact equality for deterministic signals.

Use versioned, immutable artifacts and deploy a model with its compatible preprocessing implementation. Shadow new transformations before switching traffic. Keep a rollback path and monitor routing distributions, per-pathway outcomes, missing features, and calibration. When collecting diagnostic examples, redact sensitive prompt content and retain only the minimum feature telemetry required.

## Prevention

Add schema compatibility checks to CI, test serialization round trips, and make changes to feature order or normalization explicit migrations. A model checksum alone is not enough if runtime code has changed. This postmortem is illustrative and does not describe an actual production incident.

A useful release gate runs the old and new feature extractors on identical inputs and diffs named values, not just tensor shapes. Include Unicode text, punctuation, missing metadata, and boundary-length examples. If a change is intentional, train and evaluate a compatible artifact, update the manifest, and roll out the pair atomically so no instance serves mismatched preprocessing.
