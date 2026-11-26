> **MOCK / DEMO OUTPUT.** This document was generated with the built-in mock LLM and mock search provider. All text, sources, URLs and figures are synthetic placeholders - it is not real research.

# Methodology

Run `20261115-012701-the-future-of-solid-state-batter-25f1` - Deep Research Agent 1.0.0, prompt templates 2026-11-15.1.

## Scope

- Research question: [MOCK] What does the available evidence say about The future of solid-state batteries for electric vehicles?
- In scope: core concepts of The future of solid-state batteries for electric vehicles; history and current state; applications and limitations
- Out of scope: personalised advice; topics excluded by the user
- Date assumptions: Mock assumption: foundational sources of any age are acceptable.
- Depth profile: deep; target 60 pages (18,000 words, A5).

## Pipeline

- **Question.** [MOCK] What does the available evidence say about The future of solid-state batteries for electric vehicles?
- **Search.** 32 of 32 planned queries were run through: mock. Searching stopped because: diminishing_returns: last iteration added only 0 new source(s).
- **Sources.** 219 distinct sources were found after de-duplication by canonical URL and title; 80 were selected for reading (best ranked, at most 6 per domain); 58 were read in full, 22 were duplicate or syndicated copies and 0 could not be retrieved.
- **Quality.** Each source was assessed for authority, relevance and type of evidence; 58 met the quality threshold and were used as evidence.
- **Claims.** Verifiable claims were extracted per source into a claim ledger, merged when equivalent, and marked corroborated, single-source or contested.
- **Writing.** Each section was drafted from a bounded set of ledger claims and retrieved passages (lexical (FTS5/BM25)), then checked for unresolved or missing citations and reviewed per chapter.
- **Models.** gemma-4-26b-a4b-it, gemma-4-31b-it, gemini-3.5-flash-lite (mock transport - no real model was called).
- Full detail: `methodology.md`, `sources.md`, `claims.jsonl` and `research_metrics.md` in the run folder.

## Search configuration

- Providers in priority order: mock.
- Requested results per query: 20 (clamped to each provider's limit); depth: advanced.
- Domain filters: include none; exclude none.
- Keys rotate within a provider before falling back to the next provider.

## Model routing

- Requests estimated above 10,000 input tokens: gemini-3.5-flash-lite -> gemini-3.1-flash-lite.
- Requests at or below the threshold: gemma-4-26b-a4b-it -> gemma-4-31b-it.
- Per API key/project: first model, second model, then the next key. Up to 5 retries with exponential backoff (base 5s, cap 60s, jitter).

## Retrieval

- Mode used: lexical (FTS5/BM25).
- Local semantic retrieval: not used (disabled by user). No cloud embedding service is ever used.
- Chunking: about 1000 tokens with 100 tokens overlap.

## Source quality criteria

Authority (primary source, official documentation, peer-reviewed work, recognized institution, subject expert, reputable reporting, low confidence), relevance to the question, type of evidence, freshness where the topic is time-sensitive, independence (syndicated copies count once) and extraction status. Search-engine rank is never used as a truth signal.

## Limitations

**Disagreements between sources** (20)

- `C0001` - Sources disagree: Conflicts with C0005: Mock conflict: the two placeholder sources use different definitions.
- `C0005` - Sources disagree: Conflicts with C0001: Mock conflict: the two placeholder sources use different definitions.
- `C0020` - Sources disagree: Conflicts with C0024: Mock conflict: the two placeholder sources use different definitions.
- `C0024` - Sources disagree: Conflicts with C0020: Mock conflict: the two placeholder sources use different definitions.
- `C0039` - Sources disagree: Conflicts with C0043: Mock conflict: the two placeholder sources use different definitions.
- `C0043` - Sources disagree: Conflicts with C0039: Mock conflict: the two placeholder sources use different definitions.
- `C0058` - Sources disagree: Conflicts with C0062: Mock conflict: the two placeholder sources use different definitions.
- `C0062` - Sources disagree: Conflicts with C0058: Mock conflict: the two placeholder sources use different definitions.
- `C0077` - Sources disagree: Conflicts with C0081: Mock conflict: the two placeholder sources use different definitions.
- `C0081` - Sources disagree: Conflicts with C0077: Mock conflict: the two placeholder sources use different definitions.
- `C0096` - Sources disagree: Conflicts with C0100: Mock conflict: the two placeholder sources use different definitions.
- `C0100` - Sources disagree: Conflicts with C0096: Mock conflict: the two placeholder sources use different definitions.
- `C0115` - Sources disagree: Conflicts with C0119: Mock conflict: the two placeholder sources use different definitions.
- `C0119` - Sources disagree: Conflicts with C0115: Mock conflict: the two placeholder sources use different definitions.
- `C0134` - Sources disagree: Conflicts with C0138: Mock conflict: the two placeholder sources use different definitions.
- `C0138` - Sources disagree: Conflicts with C0134: Mock conflict: the two placeholder sources use different definitions.
- `C0153` - Sources disagree: Conflicts with C0157: Mock conflict: the two placeholder sources use different definitions.
- `C0157` - Sources disagree: Conflicts with C0153: Mock conflict: the two placeholder sources use different definitions.
- `C0172` - Sources disagree: Conflicts with C0176: Mock conflict: the two placeholder sources use different definitions.
- `C0176` - Sources disagree: Conflicts with C0172: Mock conflict: the two placeholder sources use different definitions.

