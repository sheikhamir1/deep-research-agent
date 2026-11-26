"""OPTIONAL local semantic retrieval: Ollama embeddings + a persistent Chroma store.

Only the local Ollama model ``qwen3-embedding:0.6b`` is permitted. There is deliberately no
cloud embedding code path anywhere in this project: when Ollama is unavailable the system
falls back to lexical retrieval and says so. Nothing here is imported unless the user turns
"Enable local semantic retrieval" on.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import httpx

from deep_research.retrieval.lexical import ChunkIndex
from deep_research.schemas.settings import EMBEDDING_MODEL_TAG, RetrievalSettings


def pull_command(model: str = EMBEDDING_MODEL_TAG) -> str:
    return f"ollama pull {model}"


def check_ollama(settings: RetrievalSettings, client: Optional[httpx.Client] = None) -> tuple[bool, str]:
    """Is the Ollama endpoint up and is the exact model tag present? (local call only)"""
    base = settings.ollama_base_url.rstrip("/")
    try:
        resp = (client or httpx).get(f"{base}/api/tags", timeout=5)
        resp.raise_for_status()
    except Exception as exc:
        return False, (f"Ollama is not reachable at {base} ({type(exc).__name__}). Start it with `ollama serve`, "
                       f"then run `{pull_command(settings.embedding_model)}`. Falling back to lexical retrieval.")
    tags = {m.get("name", "") for m in resp.json().get("models", [])}
    if settings.embedding_model not in tags:
        return False, (f"Model tag `{settings.embedding_model}` is not installed in Ollama. "
                       f"Run `{pull_command(settings.embedding_model)}`. Falling back to lexical retrieval.")
    return True, f"Ollama reachable at {base}; `{settings.embedding_model}` is installed."


class SemanticIndex:
    """Thin glue over langchain-ollama + langchain-chroma. No custom vector maths lives here."""

    def __init__(self, settings: RetrievalSettings, vector_dir: Path, run_id: str, embeddings: Any = None) -> None:
        self.settings = settings
        self.run_id = run_id
        self.model = settings.embedding_model
        if embeddings is None:
            from langchain_ollama import OllamaEmbeddings  # optional dependency ("semantic" extra)

            embeddings = OllamaEmbeddings(model=self.model, base_url=settings.ollama_base_url)
        from langchain_chroma import Chroma

        vector_dir.mkdir(parents=True, exist_ok=True)
        self.store = Chroma(collection_name=f"run_{run_id}".replace("-", "_")[:60], embedding_function=embeddings,
                            persist_directory=str(vector_dir))

    def embed_pending(self, index: ChunkIndex, meta: dict[str, dict[str, Any]], max_batches: int = 1_000_000) -> int:
        """Embed not-yet-embedded chunks in bounded batches; vectors are persisted per batch.

        Completed chunk IDs are tracked in the chunk index, so a restart never recomputes them.
        """
        done = 0
        for _ in range(max_batches):
            rows = index.pending_embedding(self.settings.embed_batch_size)
            if not rows:
                break
            ids = [r["chunk_id"] for r in rows]
            metadatas = []
            for r in rows:
                m = meta.get(r["source_id"], {})
                metadatas.append({"source_id": r["source_id"], "chunk_id": r["chunk_id"], "start_char": r["start_char"],
                                  "end_char": r["end_char"], "content_hash": r["content_hash"] or "",
                                  "url": m.get("url", ""), "title": m.get("title", ""), "date": m.get("date", "") or ""})
            self.store.add_texts([r["text"] for r in rows], metadatas=metadatas, ids=ids)
            index.mark_embedded(ids)
            done += len(ids)
        return done

    def search(self, query: str, k: int, source_ids: Optional[list[str]] = None) -> list[tuple[str, float]]:
        flt = {"source_id": {"$in": source_ids}} if source_ids else None
        hits = self.store.similarity_search_with_score(query, k=k, filter=flt)
        return [(doc.metadata.get("chunk_id", ""), float(score)) for doc, score in hits]

    def delete(self) -> None:
        try:
            self.store.delete_collection()
        except Exception:
            pass
