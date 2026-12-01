# Hybrid Dense Retrieval and BM25 Reciprocal Rank Fusion

## Complementary retrieval signals

Dense retrieval represents a query and document passage as vectors and ranks passages by semantic similarity. It can match a question to a passage that uses different wording. Lexical retrieval such as BM25 ranks documents using token overlap and term statistics. It is useful for exact acronyms, model IDs, section names, regulatory terms, and rare product identifiers that a dense model may blur.

A hybrid system can combine rankings with Reciprocal Rank Fusion (RRF). For a document with rank \(r_i\) in each result list, its contribution is \(1/(k+r_i)\). NeuroRoute uses \(k=60\) and adds the dense and BM25 contributions. The score depends on rank, not on the raw score scale, so a cosine score and a BM25 score do not need to be normalized onto the same numeric range.

## Deterministic implementation

Tokenize lexical text consistently, build BM25 over title, section, and passage text, and retain stable chunk IDs. Compute dense query similarity against unit-normalized passage vectors. Assign one-indexed ranks across all chunks. Resolve tied ranks deterministically, for example by score and then chunk ID, so a rebuild or replay gives the same order. Fuse both rank lists, then sort by descending RRF score, descending dense score, and stable chunk ID as a final tie-break.

Return provenance with every result: document ID, title, section, text, dense and lexical scores, ranks, and RRF score. A retrieval result is evidence for further answer generation, not automatically a factual citation. A downstream answer should cite the exact selected passage and avoid claims unsupported by it.

## Gate and evaluation

A fast BM25-only gate can identify whether a query contains strong corpus vocabulary before making an embedding request. Tune its threshold on both representative in-corpus questions and off-corpus prompts; a high lexical score is a routing hint, not proof that the answer exists. Keep the gate under a measured latency bound and avoid a hidden API call.

Evaluate dense recall, BM25 recall, and fused top-k recall separately. Use held-out queries with known document targets across each domain. Report top-3 recall, fusion latency, total latency including embedding, and API spend. Examine failures where acronyms, word morphology, or a stale passage affect ranking; tune content and retrieval logic without leaking target labels into evaluation.

## Reference

Reciprocal Rank Fusion: Cormack, Clarke, and Buettcher, "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods," SIGIR 2009.

Chunk size and overlap influence both ranking and the amount of duplicated evidence in the result set. Keep a stable document ID and section label through indexing, then inspect whether the top results cover distinct relevant sections. Deduplicate near-identical passages when they add no evidence, but preserve their source identity so citations and audit records remain accurate.
