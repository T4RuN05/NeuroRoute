# FastEmbed ONNX CPU Serving Versus PyTorch Runtime Weight

## Lightweight local inference

FastEmbed provides a path to run text-embedding models with ONNX Runtime on CPU. For a routing service that needs a small semantic representation, this can avoid shipping a full deep-learning training stack such as PyTorch in the production container. The intended split is offline training with heavier development dependencies and online inference with a compact, pinned embedding runtime.

A `TextEmbedding` instance should be process-scoped and reused. Loading model weights for every request wastes time and memory. Preload or warm the model during application startup, set a deliberate ONNX thread count, and measure latency under the actual container CPU quota. Too many native threads can cause oversubscription when requests are concurrent. A local model cache should be baked into or mounted for the image when licensing, supply-chain, and deployment policies allow it.

## Reproducibility and security

Pin the model name and version, verify model artifact provenance, and control cache updates. A first-run network download during a production request creates nondeterministic cold starts and an uncontrolled dependency on external availability. Build the image through a trusted process, scan its packages and model files, and avoid storing user prompt embeddings longer than required.

The embedding output's dimension, normalization, and preprocessing are part of the serving contract. If a training pipeline used one tokenizer or model version and production uses another, feature vectors can drift even when their shape remains the same. Record the embedding model and dimension in the router manifest and fail startup on a mismatch.

## Operational trade-offs

CPU inference can be cost-efficient for low-volume routing signals, but benchmark it against the service's latency and memory budget. Measure cold-start, warm P50/P95/P99, memory after warmup, and concurrent throughput. A process singleton reduces duplicate copies within one worker but does not share weights across separate containers. Container scaling therefore multiplies model memory.

Keep heavy training tools out of runtime dependencies unless online training is an explicit product requirement. The architecture benefits from an offline/online boundary: versioned NumPy model weights, a small runtime feature extractor, and focused parity tests. This is a deployment pattern, not a guarantee that every ONNX model will be faster on every CPU.

## References

FastEmbed: https://github.com/qdrant/fastembed
NeuroRoute runtime dependencies and feature manifest: `backend/pyproject.toml`, `data/artifacts/manifest.json`

Build reproducibility also depends on the ONNX Runtime provider selected at startup. Log the model name, package versions, CPU thread configuration, and whether the expected cache was loaded, but never log user text to diagnose initialization. A missing model file should fail readiness clearly rather than trigger an unbounded download in the request handler.
