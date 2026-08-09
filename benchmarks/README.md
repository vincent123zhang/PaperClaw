# Benchmark provenance

This directory records the values displayed in the project README. It does not constitute a complete reproduction package.

## What is included

- `litsearch_agent_comparison.csv`: controlled LitSearch comparison reported in percentage points.
- `paperclaw_litsearch_full_metrics.csv`: complete cutoff metrics for the latest author-provided PaperClaw LitSearch run.
- `context_compaction.csv`: author-provided aggregate trajectory/runtime measurements with and without context compaction.

## Source status

The values were supplied from local experiment logs by the project author. The sanitized public snapshot does not include the underlying paper corpus, LitSearch query split, Qdrant snapshot, model servers, full prompts, or raw per-query logs required to independently recompute every number.

The labels must therefore be interpreted carefully:

- **PaperClaw**, **Raw Ripgrep Agent**, and **PaSa Selector** refer to the author's local implementations/configurations.
- **Codex + Retrieval Skill** refers to a local experimental setup. It is not an official OpenAI benchmark result and should not be cited as one.
- `Sandbox R@1000` is gold-paper coverage before agent interaction. Equal coverage controls candidate availability; it does not imply that every system observes or ranks evidence identically.
- Metrics in CSV files are percentage points (`87.52` means `0.8752`).

## Minimum information for a reproducible claim

A future archival release should bind every result to:

1. query IDs and dataset version/split;
2. metadata and full-text corpus snapshots, including paper-ID mapping;
3. exact PaperClaw commit and configuration;
4. system prompt and harness settings;
5. LLM provider/model revision and decoding parameters;
6. embedding/reranker model revisions and serving code;
7. Qdrant collection construction parameters;
8. concurrency, retries, seeds where applicable, and raw traces;
9. the evaluation command and metric implementation.

Until those artifacts are available, treat these files as transparent provenance for reported local results, not as independently verified leaderboards.
