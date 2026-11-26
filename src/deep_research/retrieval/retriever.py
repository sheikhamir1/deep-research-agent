"""Explainable evidence retrieval: lexical by default, hybrid lexical+vector when enabled.

Every returned passage records which query retrieved it and by which method, so the run can
report exactly why each piece of evidence reached a chapter section.
"""

from __future__ import annotations

from typing import Any, Optional

from deep_research.llm.tokens import estimate_tokens
from deep_research.retrieval.lexical import ChunkIndex, Passage
from deep_research.utils.text import sha256_text

RRF_K = 60  # standard reciprocal-rank-fusion constant


class EvidenceRetriever:
    def __init__(self, index: ChunkIndex, semantic: Any = None) -> None:
        self.index = index
        self.semantic = semantic
        self.semantic_failures = 0

    @property
    def mode(self) -> str:
        return "hybrid lexical + vector" if self.semantic is not None else "lexical (FTS5/BM25)"

    def retrieve(self, queries: list[str], k: int = 8, source_ids: Optional[list[str]] = None,
                 token_budget: Optional[int] = None) -> list[Passage]:
        fused: dict[str, float] = {}
        best: dict[str, Passage] = {}
        methods: dict[str, set[str]] = {}
        for query in [q for q in queries if q and q.strip()]:
            for rank, p in enumerate(self.index.search(query, k=k, source_ids=source_ids)):
                fused[p.chunk_id] = fused.get(p.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
                best.setdefault(p.chunk_id, p)
                methods.setdefault(p.chunk_id, set()).add("lexical")
            if self.semantic is not None:
                try:
                    hits = self.semantic.search(query, k=k, source_ids=source_ids)
                except Exception:
                    self.semantic_failures += 1  # local Ollama hiccup: lexical results still stand
                    hits = []
                found = self.index.get([cid for cid, _ in hits if cid and cid not in best])
                for rank, (cid, _score) in enumerate(hits):
                    if cid in best or cid in found:
                        fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
                        if cid not in best:
                            passage = found[cid]
                            passage.retrieval_query = query
                            best[cid] = passage
                        methods.setdefault(cid, set()).add("vector")
        ordered = sorted(fused, key=lambda cid: fused[cid], reverse=True)
        out: list[Passage] = []
        seen_hashes: set[str] = set()
        used = 0
        for cid in ordered:
            p = best[cid]
            h = sha256_text(" ".join(p.text.split())[:2000])
            if h in seen_hashes:  # identical passage text from a syndicated copy
                continue
            tokens = estimate_tokens(p.text)
            if token_budget is not None and used + tokens > token_budget and out:
                continue
            seen_hashes.add(h)
            used += tokens
            p.score = fused[cid]
            p.method = "hybrid" if len(methods[cid]) > 1 else next(iter(methods[cid]))
            out.append(p)
            if len(out) >= k:
                break
        return out
