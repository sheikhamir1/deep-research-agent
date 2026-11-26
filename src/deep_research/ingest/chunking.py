"""Token-aware chunking via langchain-text-splitters. Offsets are persisted for deterministic resume."""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from deep_research.llm.tokens import _encoding, estimate_tokens


_SENTENCE_START = re.compile(r"[.!?]\s+|\n+")
_WORD_START = re.compile(r"\s+")


@dataclass(frozen=True)
class Chunk:
    index: int
    start_char: int
    end_char: int
    token_count: int
    text: str


def chunk_text(text: str, chunk_tokens: int = 1000, overlap_tokens: int = 100) -> list[Chunk]:
    if not text.strip():
        return []
    overlap_tokens = min(overlap_tokens, chunk_tokens // 4)
    if _encoding() is not None:
        splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base", chunk_size=chunk_tokens, chunk_overlap=overlap_tokens, add_start_index=True)
    else:  # offline fallback: ~4 characters per token
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_tokens * 4, chunk_overlap=overlap_tokens * 4,
                                                  add_start_index=True)
    chunks: list[Chunk] = []
    prev_start, prev_end = -1, 0
    for i, doc in enumerate(splitter.create_documents([text])):
        body = doc.page_content
        # Chunks arrive in document order and may overlap, so search forward from the previous start.
        start = text.find(body, prev_start + 1)
        if start < 0:
            start = text.find(body)
        if start < 0:  # should not happen (chunks are substrings); keep a monotonic best-effort offset
            start = prev_end
        end = start + len(body)
        if i and overlap_tokens and start >= prev_end:
            # The splitter broke on a paragraph larger than the overlap budget and carried nothing over.
            # Guarantee context continuity: pull the tail of the previous chunk in, from a sentence start.
            lo = max(prev_start + 1, start - overlap_tokens * 4)
            match = _SENTENCE_START.search(text, lo, start) or _WORD_START.search(text, lo, start)
            new_start = match.end() if match else lo
            if new_start < start:
                start, body = new_start, text[new_start:end]
        chunks.append(Chunk(i, start, end, estimate_tokens(body), body))
        prev_start, prev_end = start, end
    return chunks
