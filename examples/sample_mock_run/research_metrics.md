> **MOCK RUN.** Token counts below come from the mock transport (no real model was called); they demonstrate the accounting only.

# Research metrics

Run `20261115-012701-the-future-of-solid-state-batter-25f1` - generated 2026-11-15T01:27:06Z

## Overview

| Metric | Value |
|---|---|
| Topic | The future of solid-state batteries for electric vehicles |
| Mode | mock |
| Status | completed |
| Active run time | 5.1 s |
| Run sessions (starts + resumes) | 1 |
| Book length | 18,466 words / ~61.6 pages (target 60 pages) |
| PDF pages | 61 |
| Search phase stopped because | diminishing_returns: last iteration added only 0 new source(s) |
| Retrieval mode | lexical (FTS5/BM25) |
| Peak process memory | 200 MB of 2048 MB budget (0 batch-size reductions) |

## Time per node

| Node | Batches | Items | Seconds | Errors |
|---|---|---|---|---|
| intake_and_validate | 1 | 0 | 0.21 | 0 |
| scope_topic | 1 | 0 | 0.01 | 0 |
| build_research_plan | 1 | 0 | 0.0 | 0 |
| generate_search_queries | 2 | 0 | 0.01 | 0 |
| search_provider_batches | 7 | 32 | 0.19 | 0 |
| normalize_deduplicate_results | 3 | 256 | 0.08 | 0 |
| extract_source_batches | 21 | 80 | 1.11 | 0 |
| evaluate_source_quality | 13 | 58 | 0.17 | 0 |
| build_evidence_and_claim_ledger | 27 | 78 | 0.79 | 0 |
| research_gap_check | 2 | 0 | 0.02 | 0 |
| create_book_outline | 1 | 0 | 0.01 | 0 |
| allocate_chapter_budgets | 1 | 0 | 0.0 | 0 |
| write_chapter_batches | 20 | 20 | 0.6 | 0 |
| verify_chapters_and_citations | 10 | 10 | 0.09 | 0 |
| resolve_revisions | 1 | 1 | 0.03 | 0 |
| compile_book_and_references | 1 | 0 | 0.03 | 0 |
| final_quality_audit | 1 | 0 | 1.4 | 0 |
| generate_metrics_and_run_summary | 1 | 0 | 0.01 | 0 |

## LLM usage

132 dispatched requests for 128 work units: 128 succeeded, 4 failed, 4 were retries. Total backoff wait: 21.8 s (recorded, not slept, in mock mode).

Tokens: **461,149** input, **39,685** output, **1,320** thinking, **502,154** total. 3 ledger row(s) use *estimated* counts because the provider returned no usage metadata (always the case for failed requests).

### By model

| Name | Requests | OK | Failed | Input | Output | Thinking | Total | Estimated rows | Backoff s |
|---|---|---|---|---|---|---|---|---|---|
| gemma-4-26b-a4b-it | 98 | 94 | 4 | 217,128 | 18,654 | 1,128 | 236,910 | 3 | 21.8 |
| gemini-3.5-flash-lite | 18 | 18 | 0 | 185,239 | 16,300 | 0 | 201,539 | 0 | 0.0 |
| gemma-4-31b-it | 16 | 16 | 0 | 58,782 | 4,731 | 192 | 63,705 | 0 | 0.0 |

### By node

| Name | Requests | OK | Failed | Input | Output | Thinking | Total | Estimated rows | Backoff s |
|---|---|---|---|---|---|---|---|---|---|
| write_chapter_batches | 20 | 20 | 0 | 205,042 | 18,137 | 24 | 223,203 | 0 | 0.0 |
| build_evidence_and_claim_ledger | 79 | 78 | 1 | 183,862 | 13,657 | 936 | 198,455 | 0 | 1.0 |
| evaluate_source_quality | 15 | 12 | 3 | 29,766 | 2,912 | 144 | 32,822 | 3 | 20.8 |
| verify_chapters_and_citations | 10 | 10 | 0 | 28,442 | 260 | 120 | 28,822 | 0 | 0.0 |
| resolve_revisions | 1 | 1 | 0 | 5,505 | 926 | 12 | 6,443 | 0 | 0.0 |
| create_book_outline | 1 | 1 | 0 | 2,832 | 1,389 | 12 | 4,233 | 0 | 0.0 |
| generate_search_queries | 1 | 1 | 0 | 715 | 1,127 | 12 | 1,854 | 0 | 0.0 |
| research_gap_check | 1 | 1 | 0 | 1,526 | 86 | 12 | 1,624 | 0 | 0.0 |
| compile_book_and_references | 1 | 1 | 0 | 1,009 | 296 | 12 | 1,317 | 0 | 0.0 |
| build_research_plan | 1 | 1 | 0 | 631 | 672 | 12 | 1,315 | 0 | 0.0 |
| final_quality_audit | 1 | 1 | 0 | 1,191 | 23 | 12 | 1,226 | 0 | 0.0 |
| scope_topic | 1 | 1 | 0 | 628 | 200 | 12 | 840 | 0 | 0.0 |

### By API key (masked alias)

| Name | Requests | OK | Failed | Input | Output | Thinking | Total | Estimated rows | Backoff s |
|---|---|---|---|---|---|---|---|---|---|
| google_mock_01 | 132 | 128 | 4 | 461,149 | 39,685 | 1,320 | 502,154 | 3 | 21.8 |

### By route

| Name | Requests | OK | Failed | Input | Output | Thinking | Total | Estimated rows | Backoff s |
|---|---|---|---|---|---|---|---|---|---|
| small | 114 | 110 | 4 | 275,910 | 23,385 | 1,320 | 300,615 | 3 | 21.8 |
| long | 18 | 18 | 0 | 185,239 | 16,300 | 0 | 201,539 | 0 | 0.0 |

### Failed requests

| Error | HTTP | Model | Key | Count |
|---|---|---|---|---|
| rate_limit | 429 | gemma-4-26b-a4b-it | google_mock_01 | 2 |
| invalid_output |  | gemma-4-26b-a4b-it | google_mock_01 | 1 |
| server | 503 | gemma-4-26b-a4b-it | google_mock_01 | 1 |

## Search usage

| Provider | Kind | Calls | OK | Failed | Results | Credits |
|---|---|---|---|---|---|---|
| mock | search | 32 | 32 | 0 | 256 | 0.0 |

## Evidence funnel

| Stage | Count |
|---|---|
| Queries (by status) | done: 32 |
| Distinct sources found | 219 |
| Distinct domains | 32 |
| Selected for reading | 80 |
| Read in full | 58 |
| Duplicate / syndicated copies | 22 |
| Not retrievable (snippet only) | 0 |
| Usable as evidence (quality threshold) | 58 |
| Cited in the book | 58 |
| Claims - corroborated | 10 |
| Claims - single source | 134 |
| Claims - contested | 20 |
| Chapters | 10 |
| Sections (by status) | revised: 1, written: 19 |
| Work units (by status) | done: 130 |

## Cost estimate

Pricing snapshot dated **2026-11-15** (Paid tier, Standard (text); https://ai.google.dev/gemini-api/docs/pricing). This is a *paid-tier equivalent* estimate for comparison: free-tier usage is not billed, and actual invoices depend on your account. **Mock run: no real tokens were used, the real cost is $0.**

| Model | Input tokens | Output tokens | Thinking tokens | Estimate (USD) | Basis |
|---|---|---|---|---|---|
| gemma-4-26b-a4b-it | 217,128 | 18,654 | 1,128 | N/A - no published paid rate | N/A - no published paid rate |
| gemini-3.5-flash-lite | 185,239 | 16,300 | 0 | $0.0963 | $0.30 in / $2.50 out per 1M tokens |
| gemma-4-31b-it | 58,782 | 4,731 | 192 | N/A - no published paid rate | N/A - no published paid rate |

**Total for models with a published paid rate: $0.0963**

*Comparison scenario only: Gemma tokens priced at Gemini 3.1 Flash-Lite public rates: $0.1060. This is a what-if, not the price of Gemma.*


## Issues recorded

| Kind | Severity | Count |
|---|---|---|
| source_conflict | info | 20 |

Raw data: `metrics/metrics.json`, `metrics/llm_calls.csv`, `metrics/search_calls.csv`, `metrics/node_timings.csv`, `logs/events.jsonl`.
