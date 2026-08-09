# PaperClaw

> Bounded agentic paper retrieval: metadata-first candidate discovery, then query-aware full-text evidence search inside a Top-1000 sandbox.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status: Research Prototype](https://img.shields.io/badge/status-research%20prototype-F59E0B)](#current-limitations)

PaperClaw is a CLI paper-search agent built around two task-specific tools: `research_plan` tracks which parts of a research question have been investigated, while `grep_search` implements **GrepRank** over a bounded local corpus. The harness adds lifecycle guards and task-aware compaction so that long tool traces do not grow without control.

> [!IMPORTANT]
> **Candidate discovery is not full-text retrieval.** The default BM25 branches and Qdrant dense branch retrieve from **title and abstract only**. After weighted RRF selects the default Top-1000 papers, PaperClaw joins their original full text by `paper_id`. GrepRank can then search that attached text. PaperClaw does not claim that BM25 or vector search indexes the full text.

![PaperClaw architecture](assets/paperclaw_architecture.svg)

## What PaperClaw adds

- **Query-conditioned sandbox.** BM25 on the original query, BM25 on an LLM rewrite, and HyDE dense retrieval are fused with weighted reciprocal rank fusion (RRF). The default sandbox contains 1,000 papers.
- **GrepRank.** The agent proposes a ripgrep-compatible regular expression. The harness aggregates hits by paper, blocks truncated over-broad searches, returns bounded windows around actual full-text matches, and applies query-aware reranking only when paper or window counts cross the configured thresholds.
- **Compact agent surface.** The model sees only `research_plan` and `grep_search`, keeping tool routing focused on coverage planning and evidence search.
- **Runtime controls.** Hooks enforce per-direction search limits and plan completion. When the agent moves to a new research direction and requests new evidence, prior tool observations can be compacted while retaining paper IDs, titles, patterns, and match statistics.
- **Auditable output.** Runs stream plan/tool events, write a JSONL trace under `cache/`, and end with a machine-readable `<PAPER_SEARCH_RESULTS>` block.

## Quickstart

### 1. Install PaperClaw

Prerequisites: Python 3.11+, [ripgrep](https://github.com/BurntSushi/ripgrep), and an OpenAI- or Anthropic-compatible LLM endpoint configured in `config/settings.yaml`.

```bash
git clone https://github.com/vincent123zhang/PaperClaw.git
cd PaperClaw
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Set the API key required by the active LLM profile in `.env`. For the default GLM profile:

```dotenv
OPENAI_API_KEY=your-provider-key
```

### 2. Prepare the two TSV corpora

PaperClaw expects a metadata corpus and a separate full-text lookup. The included rows are synthetic and intended only to demonstrate the schema.

```bash
mkdir -p data
cp examples/corpus.tsv data/corpus.tsv
cp examples/corpus_full.tsv data/corpus_full.tsv
```

Required schemas:

```text
# data/corpus.tsv
paper_id<TAB>title<TAB>abstract

# data/corpus_full.tsv
paper_id<TAB>full_text
```

Each paper must use the same `paper_id` in both files. Tabs and newlines inside a field should be normalized before writing TSV. PaperClaw does not download, parse, or redistribute papers.

### 3. Smoke-test the agent without the hybrid sandbox

This path needs the LLM and ripgrep, but not embedding, Qdrant, or reranking services:

```bash
python -m src.main --no-sidecar \
  "papers about controlled evidence exposure in scientific retrieval"
```

This is a wiring check over the small synthetic metadata corpus. It does **not** exercise the full PaperClaw pipeline or produce a meaningful benchmark result.

### 4. Start Qdrant and connect retrieval services

Start a local Qdrant instance:

```bash
docker run --rm --name paperclaw-qdrant \
  -p 6333:6333 \
  -v "$PWD/.qdrant:/qdrant/storage" \
  qdrant/qdrant
```

PaperClaw does not bundle model servers. Provide two HTTP services:

| Service | Default URL | Request | Minimum accepted response |
|---|---|---|---|
| Embedding | `http://127.0.0.1:8001/encode` | `{"texts":["..."]}` | `{"embeddings":[[0.1, ...]]}` |
| Reranker | `http://127.0.0.1:8004/rerank` | `{"query":"...","texts":["...", "..."]}` | `{"scores":[0.8, 0.2]}` |

Confirm the contracts before running PaperClaw:

```bash
curl -s http://127.0.0.1:8001/encode \
  -H 'content-type: application/json' \
  -d '{"texts":["scientific paper retrieval"]}'

curl -s http://127.0.0.1:8004/rerank \
  -H 'content-type: application/json' \
  -d '{"query":"paper retrieval","texts":["relevant text","unrelated text"]}'
```

The reranker client also accepts ranked `results`/`data` items containing an input `index` (or `document_index`/`doc_index`) and a relevance score. See [the full service contract](examples/service_contracts.md).

The default collection name is `litsearch_papers_jina_1024`. Create and populate it externally with **title-and-abstract embeddings** and payload fields `paper_id`, `title`, and `abstract`. For a 1,024-dimensional embedding service, the collection contract begins with:

```bash
curl -s -X PUT http://127.0.0.1:6333/collections/litsearch_papers_jina_1024 \
  -H 'content-type: application/json' \
  -d '{"vectors":{"size":1024,"distance":"Cosine"}}'
```

Adjust `size` if you use a different embedding dimension. This repository does not include a corpus-ingestion or Qdrant-indexing program; your external indexing process must use the same embedding configuration as query-time encoding. [The service contract](examples/service_contracts.md) documents the exact query endpoint and required payload.

Example model checkpoints for a local wrapper are [jina-embeddings-v3](https://huggingface.co/jinaai/jina-embeddings-v3) and [jina-reranker-v3](https://huggingface.co/jinaai/jina-reranker-v3). They are references, not bundled dependencies, and PaperClaw is not tied to them.

> [!CAUTION]
> At the time of writing, both linked Jina model cards identify their license as **CC BY-NC 4.0**. That license restricts commercial use. Review the current model card and license for your deployment; the MIT license for PaperClaw's source code does not change the license of external models or corpora.

### 5. Run the full pipeline

With the LLM, embedding service, Qdrant collection, reranker, and both corpora ready:

```bash
python -m src.main --sidecar --sidecar-full-text \
  "papers that retrieve scientific literature using executable regular expressions"
```

Start the interactive CLI with:

```bash
python -m src.main
```

`paper_search.vector_sidecar_fail_mode` defaults to `fallback`: if sandbox construction fails, the runtime falls back to `data/corpus.tsv`. Set it to `error` when you want missing retrieval infrastructure to fail loudly instead of silently changing the retrieval path.

## How the pipeline works

1. **Candidate discovery on metadata.** PaperClaw runs BM25 over title and abstract for the original and rewritten query. A HyDE text is embedded and searched against a Qdrant collection whose payload represents title and abstract.
2. **Weighted RRF sandbox.** The three ranked lists are fused with default weights `1 : 1 : 2` and RRF constant `60`. The default Top-1000 paper IDs form the query sandbox.
3. **Full-text attachment.** Only after selection, PaperClaw joins `data/corpus_full.tsv` by `paper_id` and writes a query-specific sidecar under `data/vector_sidecar_runtime/`.
4. **Agent investigation.** `research_plan` externalizes coverage. GrepRank searches sidecar rows with ripgrep and returns bounded hit windows, with conditional query-aware reranking for broad paper sets or multiple candidate windows.
5. **Finalization.** A completion hook prevents early termination while plan items remain unresolved. The final IDs and scores are validated, deduplicated, sorted, and hydrated from local metadata.

## Output contract

The final model response must contain one JSON block:

```text
<PAPER_SEARCH_RESULTS>
{"results":[{"paper_id":"demo-001","score":0.93}]}
</PAPER_SEARCH_RESULTS>
```

Scores are agent-produced relevance scores clamped to `[0, 1]`; they are not calibrated probabilities. Hydration adds title and abstract from the local metadata corpus. IDs missing from that corpus are reported separately.

## Results

> [!NOTE]
> The following values come from author-provided local experiment logs and have not been independently reproduced from this sanitized release snapshot. See [benchmarks/README.md](benchmarks/README.md) before citing them.

![LitSearch controlled agent comparison](assets/litsearch_agent_comparison_v2.png)

| System | Sandbox R@1000 | R@5 | R@10 | NDCG@5 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| Raw Ripgrep Agent | 97.52 | 61.93 | 65.77 | 52.64 | 53.37 | 56.35 |
| Codex + Retrieval Skill (local setup) | 97.52 | 64.23 | 71.60 | 54.02 | 55.22 | 56.26 |
| PaSa Selector (local run) | 97.52 | 65.32 | 74.85 | 55.04 | 56.57 | 59.43 |
| **PaperClaw** | **97.52** | **87.52** | **90.72** | **70.34** | **70.89** | **72.72** |

These are percentage points. In particular, “Codex + Retrieval Skill” names a local experimental setup and is **not** an official OpenAI result. The complete cutoff metrics for the reported PaperClaw run are available in [`benchmarks/paperclaw_litsearch_full_metrics.csv`](benchmarks/paperclaw_litsearch_full_metrics.csv), and aggregate context-compaction measurements are available in [`benchmarks/context_compaction.csv`](benchmarks/context_compaction.csv).

## Evaluation

The evaluator expects a LitSearch-style JSONL file at `dataset/queries.jsonl` unless `--queries-file` is supplied. Dataset files are not distributed in this repository.

```bash
pip install -e '.[dev]'
python evaluate_your_system_on_litsearch.py \
  --queries-file /path/to/queries.jsonl \
  --workers 1
```

Run artifacts are written under `eval_logs/` by default. For comparable reporting, archive the query split, corpus snapshot, config, LLM/model identifiers, embedding and reranker revisions, service code, concurrency, and raw traces.

## Configuration

All runtime settings live in `config/settings.yaml`. The most important groups are:

- `llm`: provider profile, model name, endpoint, token limit, and retries.
- `paper_search`: corpus paths, candidate depths, RRF settings, external retrieval endpoints, reranker profile, and fallback behavior.
- `limits`: maximum turns/searches, plan enforcement, task-level grep limits, and compaction.
- `tools`: ripgrep path controls, broad-result thresholds, and full-text window selection.

Environment overrides include `PAPERCLAW_LLM_PROFILE` and `PAPERCLAW_RERANK_PROFILE`. Secrets belong in `.env` or the process environment, never in YAML or committed traces.

## Current limitations

- The repository does not ship paper corpora, LitSearch queries, model weights, Qdrant snapshots, model-serving code, or a Qdrant ingestion pipeline.
- Candidate discovery uses title and abstract. Full text is searchable only for papers admitted to the bounded sandbox.
- Full-text quality depends on the user-supplied extraction/OCR pipeline; PaperClaw does not recover document layout or citations from PDFs.
- The current embedding contract carries only `texts`, not a task identifier. Keep indexing and query-time encoding compatible, or update both client and service together.
- Local benchmark numbers depend on external models, prompts, corpora, and service revisions. The published CSVs are provenance summaries, not a turnkey reproducibility bundle.
- The system is a research prototype. Validate retrieved papers and quoted evidence before using outputs in a literature review.

## Repository layout

```text
src/main.py                         CLI entry point
src/core/loop.py                    Synchronous agent loop and compaction
src/tools/grep_search.py            GrepRank / bounded ripgrep observations
src/tools/research_plan.py          Structured retrieval task state
src/hooks/                          Lifecycle guards
src/retrieval/vector_sidecar.py     Metadata retrieval, RRF, full-text join
src/retrieval/rerank.py             Rerank HTTP client
config/settings.yaml                Public runtime configuration
examples/                           Synthetic corpora and service contracts
benchmarks/                         Result tables and provenance notes
```

## License

PaperClaw source code is released under the [MIT License](LICENSE). External models, APIs, datasets, paper texts, and benchmark resources keep their own licenses and terms.
