# Gemini Embedding 001 Retrieval Task Types and Regional Use

## Asymmetric retrieval encoding

NeuroRoute uses Gemini Embedding 001 to encode curated passages and incoming questions. The document side is embedded with task type `RETRIEVAL_DOCUMENT`; the query side is embedded with `RETRIEVAL_QUERY`. These task labels tell the embedding service which side of an information-retrieval pair it is processing. Use the same model, output dimensionality, and compatible preprocessing for both sides. Mixing document and query roles or silently changing dimensions makes vector comparisons invalid even if both API calls succeed.

The provider's full Gemini Embedding 001 vector has 3072 dimensions. The project explicitly requests 768 dimensions to reduce storage and matrix-computation cost. Every stored corpus vector and every query vector must therefore have shape `(768,)`. The Vertex response may use a regional embedding endpoint: this repository's `VertexClient` sends embedding requests to `us-central1` independently of the configured generation location. Record that behavior in deployment and cost diagnostics rather than assuming the generation endpoint controls embedding location.

## Normalize and compare

The embedding API may return normalized vectors, but the index builder should explicitly L2-normalize each vector before persistence. At runtime, validate that the query vector is finite, has 768 components, and has non-zero norm; normalize it with NumPy and compute dot products against the normalized matrix. For unit vectors, dot product is cosine similarity. These dense scores capture semantic similarity but can miss rare identifiers, exact regulatory terms, and product names, so they complement rather than replace lexical retrieval.

Embeddings are numerical representations, not citations or proof. Keep the original text and provenance beside the vector. The vector index should include a stable chunk ID array aligned row-for-row with embedding rows. On load, validate row counts, dimensions, and norms before answering queries. A rebuild should be deterministic in filename order so an artifact change can be reviewed and reproduced.

## Quotas, limits, and cost

The text embedding API limits inputs per request and total tokens, and an individual input can be truncated if it exceeds the model limit. Keep chunks comfortably bounded, batch requests, and inspect token usage. The builder uses a semaphore capped at four concurrent batches to reduce quota pressure; this is an application control, not a provider quota guarantee. The client returns both vectors and `TokenUsage`, which lets the build process report exact measured API spend rather than estimate it from document count.

## References

Google Cloud text embeddings: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/embeddings/get-text-embeddings
Task types: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/embeddings/task-types
