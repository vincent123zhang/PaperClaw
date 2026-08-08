# External service contracts

PaperClaw calls embedding, Qdrant, and reranking services over HTTP. Model servers are deliberately not bundled: deployments may use local models, hosted APIs behind a compatible adapter, or another implementation with the same contract.

## Embedding

Configured by `paper_search.vector_sidecar_embedding_url`.

Request:

```http
POST /encode
Content-Type: application/json

{"texts":["first text","second text"]}
```

Response:

```json
{"embeddings":[[0.1,0.2],[0.3,0.4]]}
```

The runtime uses the first returned vector for a HyDE query. The example Qdrant indexer uses the same endpoint for title-and-abstract documents. The contract does not currently send an embedding task name, so the service configuration must keep document and query vectors compatible.

## Qdrant

Configured by `paper_search.vector_sidecar_qdrant_url` and `paper_search.vector_sidecar_collection`.

PaperClaw sends:

```http
POST /collections/{collection}/points/query
Content-Type: application/json

{"query":[0.1,0.2],"limit":2000,"with_payload":true,"params":{"exact":true}}
```

Accepted responses contain either `result.points` or a list in `result`. Each point should provide this payload:

```json
{
  "paper_id": "stable-paper-id",
  "title": "Paper title",
  "abstract": "Paper abstract"
}
```

The vector represents title and abstract. Full text must not be stored in this payload for PaperClaw's default metadata-first design; it is joined later from `corpus_full.tsv`.

## Reranker

Configured by `paper_search.rerank_profiles` (or the legacy `rerank_base_url`). If the configured base URL does not end in `/rerank`, PaperClaw appends it.

Request:

```http
POST /rerank
Content-Type: application/json

{"query":"research question","texts":["candidate A","candidate B"]}
```

The simplest response is:

```json
{"scores":[0.9,0.1]}
```

PaperClaw also accepts a `results` or `data` list. Each item can identify the original input with `index`, `document_index`, or `doc_index`; relevance can be in `score`, `relevance_score`, or `rerank_score`.

```json
{
  "results": [
    {"index": 0, "relevance_score": 0.9},
    {"index": 1, "relevance_score": 0.1}
  ]
}
```

When the configured width threshold is crossed, broad paper sets are reranked from title and abstract. When a paper has enough candidate full-text windows to cross the snippet threshold, the same endpoint ranks those local windows around actual regular-expression matches. Reranking is conditional, not part of every GrepRank call.

## Optional Jina checkpoints and licensing

- [jinaai/jina-embeddings-v3](https://huggingface.co/jinaai/jina-embeddings-v3)
- [jinaai/jina-reranker-v3](https://huggingface.co/jinaai/jina-reranker-v3)

At the time of writing, both model cards identify the checkpoint license as **CC BY-NC 4.0**. Check the current model card and terms before use, especially for commercial deployments. PaperClaw's MIT license applies only to this repository's source code.
