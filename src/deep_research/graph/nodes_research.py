"""Research-phase LangGraph nodes: intake -> scope -> plan -> queries -> search -> dedup -> extract
-> quality -> claim ledger -> gap check.

Conventions shared by all nodes:
* signature ``node(ctx, state) -> partial state update`` (small values only);
* heavy nodes process ONE bounded batch per invocation and report ``more[node]``; the graph loops
  them through a conditional edge, so LangGraph checkpoints after every batch;
* a batch's results are persisted (SQLite/files) before the node returns, and completed items
  are never selected again - resuming cannot duplicate work.
"""

from __future__ import annotations

import json
import math
import os
from datetime import date
from typing import Any

import httpx

from deep_research import PROMPT_VERSION, __version__
from deep_research.evidence import claims as ledger
from deep_research.evidence.quality import heuristic_assessment, heuristic_signals, quality_score
from deep_research.graph.context import RunContext
from deep_research.graph.state import ResearchState
from deep_research.ingest.chunking import chunk_text
from deep_research.ingest.extract import (NEAR_DUPLICATE_SIMILARITY, USER_AGENT, BoundedPipeline, RobotsCache,
                                          fetch_and_extract, fingerprint, similarity, text_overlap)
from deep_research.ingest.normalize import (canonical_url, domain_of, injection_suspected, is_public_http_url,
                                            wrap_untrusted)
from deep_research.llm.tokens import estimator_name, truncate_to_tokens
from deep_research import prompts as P
from deep_research.schemas.research import (ClaimsOut, ConsolidateOut, ExtractedDocument, GapOut, PlanOut,
                                            QualityOut, QueriesOut, ScopeOut)
from deep_research.search.base import SearchExhausted
from deep_research.utils.text import normalize_title, sha256_text, truncate, utcnow, word_count

MAX_SOURCE_CHARS = 400_000
RESULT_PAGE = 200


def _join(items: Any, empty: str = "(none)") -> str:
    items = [str(i) for i in (items or []) if str(i).strip()]
    return "; ".join(items) if items else empty


def load_scope(ctx: RunContext) -> dict[str, Any]:
    return json.loads(ctx.paths.scope.read_text(encoding="utf-8")) if ctx.paths.scope.exists() else {}


def subtopics(ctx: RunContext) -> list[Any]:
    return ctx.db.query("SELECT * FROM subtopics WHERE run_id=? ORDER BY subtopic_id", (ctx.run_id,))


def _cursor(state: ResearchState, node: str) -> int:
    return int((state.get("cursors") or {}).get(node, {}).get("batch", 0))


# =========================================================================== intake
def intake_and_validate(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    cfg = ctx.cfg
    problems: list[str] = []
    if not ctx.is_mock:
        if not ctx.llm.pool.usable():
            problems.append("no usable Google Gemini API key is configured")
        if not ctx.search.providers:
            problems.append("no search provider is enabled")
        elif all(h == "unavailable" for h in ctx.search.health().values()):
            problems.append("no enabled search provider has a usable API key")
    audit = {
        "app_version": __version__, "prompt_template_version": PROMPT_VERSION, "token_estimator": estimator_name(),
        "created_at": utcnow(), "mode": cfg.mode,
        "llm_models": {"long_context": cfg.settings.llm.long_models, "small_context": cfg.settings.llm.small_models,
                       "route_threshold_tokens": cfg.settings.llm.route_threshold_tokens},
        "search_providers": [p.name for p in ctx.search.providers],
        # masked aliases only - never a credential
        "key_aliases": {name: [{"alias": k.alias, "project_group": k.group, "enabled": k.enabled}
                               for k in pool.keys] for name, pool in ctx.search.pools.items()},
        "embeddings": ctx.semantic_status,
    }
    ctx.paths.run_config.write_text(json.dumps({"config": cfg.model_dump(), "audit": audit}, indent=2),
                                    encoding="utf-8")
    if cfg.depth == "fast":
        ctx.issue("reduced_coverage", "profile", "Fast profile: basic search depth and fewer queries/sources - "
                  "reduced coverage compared with the deep-research profile.", "info")
    if ctx.settings.retrieval.semantic_enabled and not ctx.semantic_status.get("available"):
        ctx.issue("semantic_fallback", "retrieval", "Local semantic retrieval was requested but is unavailable; "
                  f"lexical retrieval was used instead. {ctx.semantic_status.get('detail', '')}", "info")
    update: dict[str, Any] = {
        "counters": {"target_words": cfg.total_words, "target_pages": cfg.target_pages, "chapters_planned": cfg.chapters},
        "artifacts": {"run_config": ctx.paths.rel(ctx.paths.run_config)}, "iteration": state.get("iteration", 0),
    }
    if problems:
        update["blocked"] = "Configuration problem: " + "; ".join(problems) + "."
    return update


# =========================================================================== scope
def scope_topic(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    cfg = ctx.cfg
    prompt = P.SCOPE.format(
        pages=cfg.target_pages, topic=cfg.topic, objective=cfg.objective or "(not specified)", audience=cfg.audience,
        language=cfg.language, region=cfg.region or "global / not restricted",
        date_range=cfg.date_range or "not restricted", orientation=cfg.orientation, point_of_view=cfg.point_of_view,
        exclusions=cfg.exclusions or "(none)", scope_notes=cfg.scope_notes or "(none)", today=date.today().isoformat())
    out = ctx.llm_json("scope_topic", "scope", "scope", ScopeOut, prompt,
                       hints={"topic": cfg.topic, "audience": cfg.audience})
    if out is None:
        return {"blocked": "The topic could not be scoped because every configured LLM key/model failed."}
    assert isinstance(out, ScopeOut)
    ctx.paths.scope.write_text(out.model_dump_json(indent=2), encoding="utf-8")
    if out.high_stakes_domain != "none":
        ctx.issue("high_stakes_topic", "scope",
                  f"High-stakes domain detected ({out.high_stakes_domain}). This book is research synthesis, not "
                  "professional advice; official sources are prioritised and conclusions are not personalised.", "info")
    return {"artifacts": {"scope": ctx.paths.rel(ctx.paths.scope)}}


# =========================================================================== plan
def build_research_plan(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    scope = load_scope(ctx)
    r = ctx.settings.research
    prompt = P.PLAN.format(
        max_subtopics=r.max_subtopics, research_question=scope.get("research_question", ctx.cfg.topic),
        scope_in=_join(scope.get("scope_in")), scope_out=_join(scope.get("scope_out")),
        audience=scope.get("audience") or ctx.cfg.audience, key_terms=_join(scope.get("key_terms")))
    out = ctx.llm_json("build_research_plan", "plan", "plan", PlanOut, prompt,
                       hints={"topic": ctx.cfg.topic, "max_subtopics": r.max_subtopics})
    if out is None:
        return {"blocked": "The research plan could not be created because every configured LLM key/model failed."}
    assert isinstance(out, PlanOut)
    lines = [f"# Research plan", "", f"**Topic:** {ctx.cfg.topic}", "",
             f"**Research question:** {scope.get('research_question', '')}", "",
             f"**In scope:** {_join(scope.get('scope_in'))}", "", f"**Out of scope:** {_join(scope.get('scope_out'))}", "",
             f"**Date assumptions:** {scope.get('date_assumptions', '') or 'n/a'}", "",
             f"**Success criteria:** {_join(scope.get('success_criteria'))}", "", "## Subtopics", ""]
    for i, st in enumerate(out.subtopics[: r.max_subtopics], start=1):
        sid = f"ST{i:02d}"  # stable IDs regardless of what the model returned
        ctx.db.execute(
            "INSERT OR REPLACE INTO subtopics(run_id, subtopic_id, title, description, facet, questions_json) VALUES(?,?,?,?,?,?)",
            (ctx.run_id, sid, truncate(st.title, 160), truncate(st.description, 400), truncate(st.facet, 80),
             json.dumps(st.questions[:6])))
        lines += [f"### {sid} - {st.title}", "", st.description, "", f"*Facet:* {st.facet or 'n/a'}", ""]
        lines += [f"- {q}" for q in st.questions[:6]] + [""]
    ctx.paths.research_plan.write_text("\n".join(lines), encoding="utf-8")
    return {"counters": {"subtopics": min(len(out.subtopics), r.max_subtopics)},
            "artifacts": {"research_plan": ctx.paths.rel(ctx.paths.research_plan)}}


# =========================================================================== queries
def _add_queries(ctx: RunContext, items: list[tuple[str, str, str]], iteration: int) -> int:
    added = 0
    valid = {s["subtopic_id"] for s in subtopics(ctx)}
    first = next(iter(sorted(valid)), "")
    with open(ctx.paths.queries, "a", encoding="utf-8") as fh:
        for subtopic_id, text, purpose in items:
            text = " ".join(str(text).split())[:300]
            norm = normalize_title(text)
            if len(norm) < 4:
                continue
            seq = int(ctx.db.scalar("SELECT COUNT(*) FROM queries WHERE run_id=?", (ctx.run_id,), 0)) + 1
            qid = f"Q{seq:03d}"
            sub = subtopic_id if subtopic_id in valid else first
            cur = ctx.db.execute(
                "INSERT OR IGNORE INTO queries(run_id, query_id, subtopic_id, text, norm, purpose, iteration, created_at) "
                "VALUES(?,?,?,?,?,?,?,?)", (ctx.run_id, qid, sub, text, norm, purpose[:120], iteration, utcnow()))
            if cur.rowcount:
                fh.write(json.dumps({"query_id": qid, "subtopic_id": sub, "query": text, "purpose": purpose,
                                     "iteration": iteration, "created_at": utcnow()}, ensure_ascii=False) + "\n")
                added += 1
    return added


def generate_search_queries(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "generate_search_queries"
    iteration = int(state.get("iteration", 0))
    item_id = f"queries:iter{iteration}"
    done = ctx.items.get(node, item_id)
    if done is not None and done["status"] == "done" and done["result_json"] is None:
        return {"cursors": {node: {"batch": iteration + 1}}}  # this iteration's queries already exist
    r = ctx.settings.research
    subs = subtopics(ctx)
    items: list[tuple[str, str, str]] = []
    if iteration == 0:
        scope = load_scope(ctx)
        listing = "\n".join(f"- {s['subtopic_id']}: {s['title']} - {s['description']}" for s in subs)
        prompt = P.QUERIES.format(research_question=scope.get("research_question", ctx.cfg.topic),
                                  date_range=ctx.cfg.date_range or "not restricted",
                                  region=ctx.cfg.region or "not restricted", subtopics=listing,
                                  per_subtopic=r.queries_per_subtopic)
        out = ctx.llm_json(node, "queries:llm:iter0", "queries", QueriesOut, prompt, hints={
            "subtopics": [{"id": s["subtopic_id"], "title": s["title"]} for s in subs],
            "per_subtopic": r.queries_per_subtopic})
        if out is None:
            return {"blocked": "Search queries could not be generated because every configured LLM key/model failed."}
        assert isinstance(out, QueriesOut)
        per_sub: dict[str, int] = {}
        for q in out.queries:
            per_sub[q.subtopic_id] = per_sub.get(q.subtopic_id, 0) + 1
            if per_sub[q.subtopic_id] <= r.queries_per_subtopic + 1:
                items.append((q.subtopic_id, q.query, q.purpose))
    else:
        # Gap-driven iteration: use the targeted queries proposed by the gap evaluator.
        gap_row = ctx.items.get("research_gap_check", f"gap:iter{iteration - 1}")
        gaps = GapOut.model_validate_json(gap_row["result_json"]).gaps if gap_row and gap_row["result_json"] else []
        titles = {s["subtopic_id"]: s["title"] for s in subs}
        for gap in gaps:
            suggested = gap.suggested_queries[:3] or [f"{titles.get(gap.subtopic_id, ctx.cfg.topic)} {gap.description}"]
            items += [(gap.subtopic_id, q, f"gap: {truncate(gap.description, 80)}") for q in suggested]
    added = _add_queries(ctx, items, iteration)
    ctx.items.ensure(node, [item_id], f"iter{iteration}")
    ctx.items.done(node, item_id)
    total = int(ctx.db.scalar("SELECT COUNT(*) FROM queries WHERE run_id=?", (ctx.run_id,), 0))
    return {"cursors": {node: {"batch": iteration + 1, "added": added, "total": total}},
            "counters": {"queries": total}, "artifacts": {"queries": ctx.paths.rel(ctx.paths.queries)}}


# =========================================================================== search
def search_provider_batches(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "search_provider_batches"
    r = ctx.settings.research
    batch_no = _cursor(state, node) + 1
    rows = ctx.db.query("SELECT * FROM queries WHERE run_id=? AND status='pending' ORDER BY query_id LIMIT ?",
                        (ctx.run_id, ctx.memory.limit("search")))
    used = int(ctx.db.scalar("SELECT COUNT(*) FROM search_calls WHERE run_id=? AND kind='search' AND status='success'",
                             (ctx.run_id,), 0))
    done = failed = results = 0
    stop = ""
    for q in rows:
        if used >= r.max_search_calls:
            stop = "budget"
            break
        try:
            resp = ctx.search.search(q["query_id"], q["text"], node)
        except SearchExhausted as exc:
            ctx.db.execute("UPDATE queries SET status='failed', error=? WHERE run_id=? AND query_id=?",
                           (str(exc)[:200], ctx.run_id, q["query_id"]))
            failed += 1
            stop = "exhausted"
            break
        used += 1
        provider = resp.results[0].provider if resp.results else (ctx.search.providers[0].name if ctx.search.providers else "")
        # Persist this query's results and mark it done atomically: a resumed run cannot double-insert.
        with ctx.db.tx():
            for res in resp.results:
                canon = canonical_url(res.url)
                cur = ctx.db.execute(
                    "INSERT INTO search_results(run_id, provider, query_id, url, canonical_url, title, snippet, "
                    "published_at, retrieved_at, rank, score, metadata_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (ctx.run_id, res.provider, res.query_id, res.url, canon, truncate(res.title, 300),
                     truncate(res.snippet, 1000), res.published_at, res.retrieved_at or utcnow(), res.rank, res.score,
                     json.dumps(res.metadata, default=str)))
                if res.raw_content and len(res.raw_content) >= 200:
                    # Store a page body once per canonical URL, as a file - never repeated, never in the DB.
                    have = ctx.db.one("SELECT 1 FROM search_results WHERE run_id=? AND canonical_url=? AND "
                                      "raw_content_ref IS NOT NULL LIMIT 1", (ctx.run_id, canon))
                    if have is None:
                        path = ctx.paths.raw / f"R{cur.lastrowid:06d}.txt"
                        path.write_text(res.raw_content[:MAX_SOURCE_CHARS], encoding="utf-8")
                        ctx.db.execute("UPDATE search_results SET raw_content_ref=? WHERE id=?",
                                       (ctx.paths.rel(path), cur.lastrowid))
            ctx.db.execute("UPDATE queries SET status='done', provider=?, result_count=? WHERE run_id=? AND query_id=?",
                           (provider, len(resp.results), ctx.run_id, q["query_id"]))
        results += len(resp.results)
        done += 1
        del resp  # raw provider response is discarded as soon as it is persisted
    if stop:
        status, message = (("skipped_budget", f"Search budget of {r.max_search_calls} queries reached")
                           if stop == "budget" else
                           ("skipped_exhausted", "All search providers/keys were unavailable"))
        skipped = ctx.db.execute("UPDATE queries SET status=?, error=? WHERE run_id=? AND status='pending'",
                                 (status, message, ctx.run_id)).rowcount
        if skipped or failed:
            ctx.issue("search_gap", f"batch{batch_no}", f"{message}; {skipped + failed} planned queries were not run.")
    pending = int(ctx.db.scalar("SELECT COUNT(*) FROM queries WHERE run_id=? AND status='pending'", (ctx.run_id,), 0))
    total = int(ctx.db.scalar("SELECT COUNT(*) FROM queries WHERE run_id=?", (ctx.run_id,), 0))
    return {"more": {node: pending > 0},
            "cursors": {node: {"batch": batch_no, "done": total - pending, "total": total, "failed": failed,
                               "items": done, "results": results, "stop": stop}}}


# =========================================================================== normalise + dedup
def _domain_allowed(domain: str, include: list[str], exclude: list[str]) -> bool:
    def match(d: str, rule: str) -> bool:
        rule = rule.lower().strip().lstrip(".")
        return bool(rule) and (d == rule or d.endswith("." + rule))

    if any(match(domain, x) for x in exclude):
        return False
    return not include or any(match(domain, x) for x in include)


def normalize_deduplicate_results(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "normalize_deduplicate_results"
    batch_no = _cursor(state, node) + 1
    iteration = int(state.get("iteration", 0))
    s, r = ctx.settings.search, ctx.settings.research
    rows = ctx.db.query("SELECT * FROM search_results WHERE run_id=? AND processed=0 ORDER BY id LIMIT ?",
                        (ctx.run_id, RESULT_PAGE))
    query_sub = {q["query_id"]: q["subtopic_id"] for q in ctx.db.query(
        "SELECT query_id, subtopic_id FROM queries WHERE run_id=?", (ctx.run_id,))}
    new = merged = skipped = 0
    with ctx.db.tx():
        for row in rows:
            canon = row["canonical_url"] or canonical_url(row["url"])
            domain = domain_of(canon)
            if not is_public_http_url(row["url"]) or not _domain_allowed(domain, s.include_domains, s.exclude_domains):
                skipped += 1
                ctx.db.execute("UPDATE search_results SET processed=2 WHERE id=?", (row["id"],))
                continue
            norm_title = normalize_title(row["title"] or "")
            sub = query_sub.get(row["query_id"], "")
            obs = float(row["score"]) if row["score"] is not None else 1.0 / (1 + (row["rank"] or 1))
            src = ctx.db.one("SELECT * FROM sources WHERE run_id=? AND canonical_url=?", (ctx.run_id, canon))
            if src is None and len(norm_title) >= 12:  # same title on the same site = same document
                src = ctx.db.one("SELECT * FROM sources WHERE run_id=? AND norm_title=? AND domain=?",
                                 (ctx.run_id, norm_title, domain))
            meta = json.loads(row["metadata_json"] or "{}")
            if src is None:
                seq = int(ctx.db.scalar("SELECT COALESCE(MAX(seq),0) FROM sources WHERE run_id=?", (ctx.run_id,), 0)) + 1
                sid = f"S{seq:03d}"
                ctx.db.execute(
                    "INSERT INTO sources(run_id, source_id, seq, canonical_url, original_url, domain, title, norm_title, "
                    "publisher, published_at, accessed_at, provider, subtopic_ids_json, snippet, raw_content_ref, "
                    "rank_score, iteration) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (ctx.run_id, sid, seq, canon, row["url"], domain, row["title"] or "", norm_title,
                     str(meta.get("publisher") or ""), row["published_at"], row["retrieved_at"], row["provider"],
                     json.dumps([sub] if sub else []), row["snippet"] or "", row["raw_content_ref"], obs, iteration))
                new += 1
            else:
                sid = src["source_id"]
                subs = json.loads(src["subtopic_ids_json"] or "[]")
                if sub and sub not in subs:
                    subs.append(sub)
                ctx.db.execute(
                    "UPDATE sources SET rank_score=rank_score+?, subtopic_ids_json=?, "
                    "raw_content_ref=COALESCE(raw_content_ref, ?), published_at=COALESCE(published_at, ?) "
                    "WHERE run_id=? AND source_id=?",
                    (obs, json.dumps(subs), row["raw_content_ref"], row["published_at"], ctx.run_id, sid))
                merged += 1
            ctx.db.execute("INSERT INTO source_observations(run_id, source_id, provider, query_id, rank, score, retrieved_at) "
                           "VALUES(?,?,?,?,?,?,?)", (ctx.run_id, sid, row["provider"], row["query_id"], row["rank"],
                                                     row["score"], row["retrieved_at"]))
            ctx.db.execute("UPDATE search_results SET processed=1 WHERE id=?", (row["id"],))
    pending = int(ctx.db.scalar("SELECT COUNT(*) FROM search_results WHERE run_id=? AND processed=0", (ctx.run_id,), 0))
    selected_now = 0
    if pending == 0:
        selected_now = _select_sources(ctx, r.max_sources, r.max_sources_per_domain)
        export_sources_jsonl(ctx)
    total = int(ctx.db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=?", (ctx.run_id,), 0))
    return {"more": {node: pending > 0},
            "cursors": {node: {"batch": batch_no, "items": len(rows), "new": new, "merged": merged,
                               "skipped": skipped, "selected": selected_now, "total": total}},
            "counters": {"sources_found": total}, "artifacts": {"sources_jsonl": ctx.paths.rel(ctx.paths.sources_jsonl)}}


def _select_sources(ctx: RunContext, max_sources: int, per_domain: int) -> int:
    """Choose which sources to acquire: best-ranked first, with a per-domain cap for diversity."""
    budget = max_sources - int(ctx.db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? AND selected=1", (ctx.run_id,), 0))
    counts = {r["domain"]: r["n"] for r in ctx.db.query(
        "SELECT domain, COUNT(*) AS n FROM sources WHERE run_id=? AND selected=1 GROUP BY domain", (ctx.run_id,))}
    chosen = 0
    for row in ctx.db.query("SELECT source_id, domain FROM sources WHERE run_id=? AND selected=0 "
                            "ORDER BY rank_score DESC, seq", (ctx.run_id,)):
        if budget <= 0:
            break
        if counts.get(row["domain"], 0) >= per_domain:
            continue  # do not let one domain dominate the evidence base
        ctx.db.execute("UPDATE sources SET selected=1 WHERE run_id=? AND source_id=?", (ctx.run_id, row["source_id"]))
        counts[row["domain"]] = counts.get(row["domain"], 0) + 1
        budget -= 1
        chosen += 1
    return chosen


def source_record(row: Any) -> dict[str, Any]:
    return {"source_id": row["source_id"], "canonical_url": row["canonical_url"], "original_url": row["original_url"],
            "title": row["title"], "author": row["author"], "publisher": row["publisher"],
            "published_at": row["published_at"], "accessed_at": row["accessed_at"], "provider": row["provider"],
            "subtopics": json.loads(row["subtopic_ids_json"] or "[]"), "extraction_status": row["extraction_status"],
            "extraction_method": row["extraction_method"], "extraction_error": row["extraction_error"],
            "content_hash": row["content_hash"], "duplicate_of": row["duplicate_of"], "language": row["language"],
            "storage_path": row["storage_path"], "word_count": row["word_count"],
            "quality_signals": json.loads(row["quality_json"]) if row["quality_json"] else None,
            "quality_score": row["quality_score"], "authority": row["authority"], "selected": bool(row["selected"])}


def export_sources_jsonl(ctx: RunContext) -> int:
    n = 0
    tmp = ctx.paths.sources_jsonl.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in ctx.db.iterate("SELECT * FROM sources WHERE run_id=? ORDER BY seq", (ctx.run_id,)):
            fh.write(json.dumps(source_record(row), ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, ctx.paths.sources_jsonl)
    return n


# =========================================================================== extraction
def _persist_extraction(ctx: RunContext, row: Any, doc: ExtractedDocument) -> str:
    sid = row["source_id"]
    perf = ctx.settings.performance
    text = (doc.text or "").strip()[:MAX_SOURCE_CHARS]
    if doc.status == "extracted" and len(text) >= 200:
        chash = sha256_text(" ".join(text.split()))
        fp = fingerprint(text)
        original = ctx.db.one("SELECT source_id FROM sources WHERE run_id=? AND content_hash=? AND source_id<>? "
                              "AND duplicate_of IS NULL", (ctx.run_id, chash, sid))
        dup_of = original["source_id"] if original else None
        if dup_of is None:  # near-duplicates (syndicated / lightly edited copies): simhash candidate, then confirm
            words = word_count(text)
            for other in ctx.db.query("SELECT source_id, fingerprint, word_count, storage_path FROM sources WHERE run_id=? AND "
                                      "fingerprint IS NOT NULL AND duplicate_of IS NULL AND source_id<>? AND storage_path IS NOT NULL",
                                      (ctx.run_id, sid)):
                if not (0.8 <= words / max(1, other["word_count"]) <= 1.25):
                    continue
                if similarity(fp, other["fingerprint"]) < NEAR_DUPLICATE_SIMILARITY:
                    continue
                with open(ctx.paths.root / other["storage_path"], "r", encoding="utf-8", errors="replace") as fh:
                    if text_overlap(text, fh.read(30_000)) >= 0.8:  # one candidate file at a time, bounded
                        dup_of = other["source_id"]
                        break
        raw = ctx.paths.root / row["raw_content_ref"] if row["raw_content_ref"] else None
        if dup_of is not None:
            # Keep the observation and the URL, but do not store or index the same body twice.
            ctx.db.execute("UPDATE sources SET extraction_status='duplicate', duplicate_of=?, content_hash=?, fingerprint=?, "
                           "extraction_method=?, word_count=? WHERE run_id=? AND source_id=?",
                           (dup_of, chash, fp, doc.method, word_count(text), ctx.run_id, sid))
            if raw is not None and raw.exists():
                raw.unlink()
            return "duplicate"
        path = ctx.paths.source_text(sid)
        path.write_text(text, encoding="utf-8")  # exact retrieved text snapshot
        if raw is not None and raw.exists():
            raw.unlink()
        chunks = chunk_text(text, perf.chunk_tokens, perf.chunk_overlap_tokens)
        ctx.index.add_chunks(sid, chunks, chash)
        ctx.db.execute(
            "UPDATE sources SET extraction_status='extracted', extraction_method=?, extraction_error='', content_hash=?, "
            "fingerprint=?, storage_path=?, word_count=?, chunk_count=?, language=?, "
            "title=CASE WHEN title='' THEN ? ELSE title END, author=CASE WHEN author='' THEN ? ELSE author END, "
            "publisher=CASE WHEN publisher='' THEN ? ELSE publisher END, published_at=COALESCE(published_at, ?) "
            "WHERE run_id=? AND source_id=?",
            (doc.method, chash, fp, ctx.paths.rel(path), word_count(text), len(chunks), doc.language or "",
             doc.title or "", doc.author or "", doc.publisher or "", doc.published_at, ctx.run_id, sid))
        return "extracted"
    reason = doc.error or "no extractable content"
    ctx.db.execute("UPDATE sources SET extraction_status='snippet_only', extraction_method=?, extraction_error=? "
                   "WHERE run_id=? AND source_id=?", (doc.method, reason[:200], ctx.run_id, sid))
    ctx.issue("source_inaccessible", sid, f"Content could not be retrieved ({reason}); kept as a URL/snippet-only "
              f"source: {row['canonical_url']}", "info")
    return "snippet_only"


def extract_source_batches(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "extract_source_batches"
    perf = ctx.settings.performance
    batch_no = _cursor(state, node) + 1
    rows = ctx.db.query("SELECT * FROM sources WHERE run_id=? AND selected=1 AND extraction_status='pending' "
                        "ORDER BY seq LIMIT ?", (ctx.run_id, ctx.memory.limit("extract")))
    outcome = {"extracted": 0, "duplicate": 0, "snippet_only": 0}
    max_queue = 0
    if rows:
        def has_raw(r: Any) -> bool:
            return bool(r["raw_content_ref"]) and (ctx.paths.root / r["raw_content_ref"]).exists()

        need = [r for r in rows if not has_raw(r)]
        provider_docs: dict[str, ExtractedDocument] = {}
        if need:  # 1) provider-native extraction for the whole batch in one call, when available
            docs = ctx.search.extract([r["original_url"] for r in need], node)
            provider_docs = {canonical_url(d.url): d for d in docs or []}
        client = None if ctx.is_mock else httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=perf.fetch_timeout_s)
        robots = RobotsCache(client) if client is not None else None

        def acquire(r: Any) -> ExtractedDocument:
            if has_raw(r):  # 0) provider-native content captured at search time
                with open(ctx.paths.root / r["raw_content_ref"], "r", encoding="utf-8", errors="replace") as fh:
                    return ExtractedDocument(url=r["original_url"], text=fh.read(MAX_SOURCE_CHARS),
                                             method="provider_raw_content")
            doc = provider_docs.get(r["canonical_url"])
            if doc is not None and doc.status == "extracted" and len(doc.text) >= 200:
                return doc
            if client is None or robots is None:  # mock mode never touches the network
                return doc or ExtractedDocument(url=r["original_url"], status="blocked", error="not available in mock mode")
            # 2) direct fetch: robots-aware, size-capped, no access-control bypass
            return fetch_and_extract(r["original_url"], client, robots, perf.fetch_max_bytes, perf.fetch_timeout_s)

        # Bounded producer/consumer: fetch workers block when the consumer (disk/index writes) is behind.
        pipeline = BoundedPipeline(maxsize=ctx.memory.limit("extract_workers"), workers=ctx.memory.limit("extract_workers"))
        try:
            for row, doc in pipeline.run(rows, acquire):
                if isinstance(doc, Exception):
                    doc = ExtractedDocument(url=row["original_url"], status="failed", error=type(doc).__name__)
                outcome[_persist_extraction(ctx, row, doc)] += 1
                del doc
        finally:
            if client is not None:
                client.close()
        max_queue = pipeline.max_observed
        if ctx.semantic is not None:  # local embeddings, in bounded batches, persisted per batch
            try:
                meta = {r["source_id"]: {"url": r["canonical_url"], "title": r["title"], "date": r["published_at"]} for r in rows}
                embedded = ctx.semantic.embed_pending(ctx.index, meta)
                ctx.events.emit("embedding_batch", node=node, batch_id=f"b{batch_no}", item_count=embedded,
                                status="ok", model=ctx.semantic.model)
            except Exception as exc:
                ctx.semantic = ctx.retriever.semantic = None
                ctx.semantic_status.update(available=False, detail=f"embedding failed ({type(exc).__name__}); lexical fallback")
                ctx.issue("semantic_fallback", "retrieval", "Local embedding failed during the run; the system fell "
                          "back to lexical retrieval. No external embedding service was used.", "info")
    pending = int(ctx.db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? AND selected=1 AND extraction_status='pending'",
                                (ctx.run_id,), 0))
    total = int(ctx.db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? AND selected=1", (ctx.run_id,), 0))
    if pending == 0:
        export_sources_jsonl(ctx)
    return {"more": {node: pending > 0},
            "cursors": {node: {"batch": batch_no, "items": len(rows), "done": total - pending, "total": total,
                               "max_queue": max_queue, **outcome}},
            "counters": {"chunks": ctx.index.counts()["chunks"]}}


# =========================================================================== source quality
def evaluate_source_quality(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "evaluate_source_quality"
    batch_no = _cursor(state, node) + 1
    where = ("run_id=? AND selected=1 AND extraction_status IN ('extracted','snippet_only') AND quality_json IS NULL")
    rows = ctx.db.query(f"SELECT * FROM sources WHERE {where} ORDER BY seq LIMIT ?", (ctx.run_id, ctx.memory.limit("quality")))
    assessed = fallback = 0
    if rows:
        scope = load_scope(ctx)
        excerpts: dict[str, str] = {}
        blocks = []
        for r in rows:
            body = ctx.source_text(r["source_id"], 6_000) if r["extraction_status"] == "extracted" else (r["snippet"] or "")
            excerpts[r["source_id"]] = body
            header = (f"id: {r['source_id']} | title: {truncate(r['title'], 140)} | site: {r['domain']} | "
                      f"published: {r['published_at'] or 'unknown'} | content: {r['extraction_status']}")
            blocks.append(header + "\n" + wrap_untrusted(r["source_id"], truncate(body, 1_200)))
        item_id = f"quality:{rows[0]['source_id']}-{rows[-1]['source_id']}"
        out = ctx.llm_json(node, item_id, "quality", QualityOut,
                           P.QUALITY.format(research_question=scope.get("research_question", ctx.cfg.topic),
                                            sources="\n\n".join(blocks)),
                           batch_id=f"b{batch_no}",
                           hints={"sources": [{"source_id": r["source_id"], "domain": r["domain"]} for r in rows]})
        by_id = {a.source_id: a for a in out.assessments} if isinstance(out, QualityOut) else {}
        for r in rows:
            assessment = by_id.get(r["source_id"])
            assessed_by = "model"
            if assessment is None:
                # Deterministic, clearly flagged fallback so one failed call does not stall the evidence base.
                assessment, assessed_by = heuristic_assessment(r), "heuristic_fallback"
                fallback += 1
            signals = heuristic_signals(r, injection_suspected(excerpts[r["source_id"]]))
            score = quality_score(assessment, signals)
            quality = {**signals, "authority": assessment.authority, "relevance": assessment.relevance,
                       "evidence_type": assessment.evidence_type, "substantive": assessment.substantive,
                       "notes": truncate(assessment.notes, 240), "assessed_by": assessed_by}
            ctx.db.execute("UPDATE sources SET quality_json=?, quality_score=?, authority=? WHERE run_id=? AND source_id=?",
                           (json.dumps(quality), score, assessment.authority, ctx.run_id, r["source_id"]))
            if signals["injection_suspected"]:
                ctx.issue("prompt_injection_suspected", r["source_id"], "Source text contains instruction-like "
                          "phrases; it was treated strictly as untrusted data and scored down.", "info")
            assessed += 1
        if fallback:
            ctx.issue("quality_fallback", f"batch{batch_no}", f"{fallback} source(s) were scored with the heuristic "
                      "fallback because the model assessment was unavailable.")
    pending = int(ctx.db.scalar(f"SELECT COUNT(*) FROM sources WHERE {where}", (ctx.run_id,), 0))
    total = int(ctx.db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? AND selected=1 AND extraction_status IN "
                              "('extracted','snippet_only')", (ctx.run_id,), 0))
    return {"more": {node: pending > 0},
            "cursors": {node: {"batch": batch_no, "items": assessed, "done": total - pending, "total": total,
                               "failed": fallback}}}


# =========================================================================== claim ledger
def _usable_source_where() -> str:
    return "run_id=? AND selected=1 AND extraction_status='extracted' AND quality_score>=?"


def build_evidence_and_claim_ledger(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "build_evidence_and_claim_ledger"
    r = ctx.settings.research
    batch_no = _cursor(state, node) + 1
    limit = ctx.memory.limit("claims")
    subs = subtopics(ctx)
    valid = {s["subtopic_id"] for s in subs}
    titles = {s["subtopic_id"]: s["title"] for s in subs}
    scope = load_scope(ctx)
    question = scope.get("research_question", ctx.cfg.topic)

    # Phase A: extract claims, one source per tracked work item.
    rows = ctx.db.query(f"SELECT * FROM sources WHERE {_usable_source_where()} AND claims_done=0 ORDER BY seq LIMIT ?",
                        (ctx.run_id, r.min_quality_score, limit))
    extracted = deferred = 0
    for row in rows:
        sid = row["source_id"]
        own = [s for s in json.loads(row["subtopic_ids_json"] or "[]") if s in valid] or sorted(valid)[:1]
        n_chunks = max(1, math.ceil(r.source_excerpt_tokens / max(1, ctx.settings.performance.chunk_tokens)))
        body = "\n\n".join(p.text for p in ctx.index.source_chunks(sid, n_chunks))
        listing = "\n".join(f"- {s}: {titles.get(s, '')}" for s in own)

        def prompt(scale: float, body: str = body, sid: str = sid, title: str = row["title"], listing: str = listing) -> str:
            excerpt = truncate_to_tokens(body, int(r.source_excerpt_tokens * scale))
            return P.CLAIMS.format(research_question=question, subtopics=listing, max_claims=r.claims_per_source,
                                   source=wrap_untrusted(sid, excerpt, title))

        out = ctx.llm_json(node, f"claims:{sid}", "claims", ClaimsOut, prompt, batch_id=f"b{batch_no}",
                           hints={"source_id": sid, "subtopic_id": own[0] if own else "", "topic": ctx.cfg.topic,
                                  "max_claims": r.claims_per_source})
        if out is None:
            ctx.db.execute("UPDATE sources SET claims_done=2 WHERE run_id=? AND source_id=?", (ctx.run_id, sid))
            deferred += 1
            continue
        assert isinstance(out, ClaimsOut)
        ledger.add_claims(ctx.db, ctx.index, ctx.run_id, sid, out.claims, valid, own[0] if own else "", r.claims_per_source + 2)
        ctx.db.execute("UPDATE sources SET claims_done=1 WHERE run_id=? AND source_id=?", (ctx.run_id, sid))
        extracted += 1
    pending_sources = int(ctx.db.scalar(f"SELECT COUNT(*) FROM sources WHERE {_usable_source_where()} AND claims_done=0",
                                        (ctx.run_id, r.min_quality_score), 0))

    # Phase B (after all sources): consolidate per subtopic - merge duplicates, surface contradictions.
    consolidated = 0
    pending_consolidation = 0
    if pending_sources == 0:
        todo: list[tuple[str, str, list[Any]]] = []
        for st in subs:
            claims = ctx.db.query("SELECT claim_id, text, supporting_json FROM claims WHERE run_id=? AND subtopic_id=? "
                                  "AND merged_into IS NULL ORDER BY seq LIMIT 120", (ctx.run_id, st["subtopic_id"]))
            if len(claims) < 2:
                continue
            # One consolidation pass per subtopic per research iteration (bounded cost, never a merge loop).
            item_id = f"consolidate:{st['subtopic_id']}:iter{int(state.get('iteration', 0))}"
            done = ctx.items.get(node, item_id)
            if done is None or done["status"] in ("pending", "deferred", "failed"):
                todo.append((item_id, st["title"], claims))
        for item_id, title, claims in todo[:limit]:
            listing = "\n".join(f"- {c['claim_id']} (sources: {', '.join(json.loads(c['supporting_json']))}): {c['text']}"
                                for c in claims)
            out = ctx.llm_json(node, item_id, "consolidate", ConsolidateOut,
                               P.CONSOLIDATE.format(subtopic=title, claims=listing), batch_id=f"b{batch_no}",
                               hints={"claim_ids": [c["claim_id"] for c in claims],
                                      "claim_sources": {c["claim_id"]: json.loads(c["supporting_json"]) for c in claims}})
            if isinstance(out, ConsolidateOut):
                ledger.apply_consolidation(ctx.db, ctx.index, ctx.run_id, out)
                consolidated += 1
        pending_consolidation = max(0, len(todo) - limit)
    more = pending_sources > 0 or pending_consolidation > 0
    counters: dict[str, Any] = {}
    if not more:
        counters.update(ledger.refresh_status(ctx.db, ctx.run_id))
        ledger.export_claims_jsonl(ctx.db, ctx.run_id, ctx.paths.claims_jsonl)
        for c in ctx.db.query("SELECT claim_id, notes FROM claims WHERE run_id=? AND merged_into IS NULL AND "
                              "verification_status='contested'", (ctx.run_id,)):
            ctx.issue("source_conflict", c["claim_id"], f"Sources disagree: {truncate(c['notes'], 240)}", "info")
    total_claims = int(ctx.db.scalar("SELECT COUNT(*) FROM claims WHERE run_id=? AND merged_into IS NULL", (ctx.run_id,), 0))
    total_sources = int(ctx.db.scalar(f"SELECT COUNT(*) FROM sources WHERE {_usable_source_where()}",
                                      (ctx.run_id, r.min_quality_score), 0))
    return {"more": {node: more},
            "cursors": {node: {"batch": batch_no, "items": extracted + consolidated, "done": total_sources - pending_sources,
                               "total": total_sources, "failed": deferred, "consolidated": consolidated}},
            "counters": {"claims": total_claims, **counters},
            "artifacts": {"claims_jsonl": ctx.paths.rel(ctx.paths.claims_jsonl)}}


# =========================================================================== gap check
def coverage_table(ctx: RunContext) -> tuple[str, list[dict[str, Any]]]:
    r = ctx.settings.research
    lines, stats = [], []
    for st in subtopics(ctx):
        like = f'%"{st["subtopic_id"]}"%'
        n_src = int(ctx.db.scalar(f"SELECT COUNT(*) FROM sources WHERE {_usable_source_where()} AND subtopic_ids_json LIKE ?",
                                  (ctx.run_id, r.min_quality_score, like), 0))
        authorities = [a["authority"] for a in ctx.db.query(
            f"SELECT DISTINCT authority FROM sources WHERE {_usable_source_where()} AND subtopic_ids_json LIKE ?",
            (ctx.run_id, r.min_quality_score, like))]
        by_status = {row["verification_status"]: row["n"] for row in ctx.db.query(
            "SELECT verification_status, COUNT(*) AS n FROM claims WHERE run_id=? AND subtopic_id=? AND merged_into IS NULL "
            "GROUP BY verification_status", (ctx.run_id, st["subtopic_id"]))}
        n_claims = sum(by_status.values())
        samples = [truncate(c["text"], 140) for c in ctx.db.query(
            "SELECT text FROM claims WHERE run_id=? AND subtopic_id=? AND merged_into IS NULL ORDER BY seq LIMIT 2",
            (ctx.run_id, st["subtopic_id"]))]
        stats.append({"id": st["subtopic_id"], "title": st["title"], "sources": n_src, "claims": n_claims})
        lines.append(f"- {st['subtopic_id']} {st['title']}: {n_src} usable sources ({_join(authorities, 'none')}); "
                     f"{n_claims} claims ({by_status.get('corroborated', 0)} corroborated, "
                     f"{by_status.get('contested', 0)} contested). Examples: {_join(samples, 'none')}")
    return "\n".join(lines), stats


def research_gap_check(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "research_gap_check"
    r = ctx.settings.research
    iteration = int(state.get("iteration", 0))
    usable = int(ctx.db.scalar(f"SELECT COUNT(*) FROM sources WHERE {_usable_source_where()}",
                               (ctx.run_id, r.min_quality_score), 0))
    claims = int(ctx.db.scalar("SELECT COUNT(*) FROM claims WHERE run_id=? AND merged_into IS NULL", (ctx.run_id,), 0))
    searches = int(ctx.db.scalar("SELECT COUNT(*) FROM search_calls WHERE run_id=? AND kind='search' AND status='success'",
                                 (ctx.run_id,), 0))
    new_sources = int(ctx.db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? AND selected=1 AND iteration=?",
                                    (ctx.run_id, iteration), 0))
    exhausted = bool(ctx.db.scalar("SELECT COUNT(*) FROM queries WHERE run_id=? AND status IN ('failed','skipped_exhausted')",
                                   (ctx.run_id,), 0))
    table, stats = coverage_table(ctx)

    def stop(reason: str, detail: str) -> dict[str, Any]:
        ctx.db.execute("UPDATE runs SET search_stop_reason=? WHERE id=?", (f"{reason}: {detail}", ctx.run_id))
        ctx.events.emit("search_phase_stopped", node=node, status=reason, summary=detail)
        if usable < r.min_sources:
            ctx.issue("small_evidence_base", "sources", f"Only {usable} usable sources were collected (target minimum "
                      f"{r.min_sources}). Evidence coverage is limited.")
        for s in stats:
            if s["claims"] == 0:
                ctx.issue("coverage_gap", s["id"], f"No supported claims were found for subtopic '{s['title']}'.")
        return {"gaps_remaining": False, "stop_reason": reason,
                "cursors": {node: {"batch": iteration + 1, "usable_sources": usable, "claims": claims}},
                "counters": {"usable_sources": usable}}

    if usable == 0 or claims == 0:
        if exhausted or iteration >= r.max_gap_iterations or searches >= r.max_search_calls:
            update = stop("providers_exhausted" if exhausted else "budget_reached",
                          "no usable evidence could be collected")
            update["blocked"] = ("No usable sources or claims could be collected, so an evidence-led book cannot be "
                                 "written. Check search provider keys/quotas and retry.")
            return update
    if exhausted:
        return stop("providers_exhausted", "search providers or keys became unavailable before all queries ran")
    if iteration >= r.max_gap_iterations:
        return stop("budget_reached", f"maximum of {r.max_gap_iterations} gap-filling iteration(s) reached")
    if searches >= r.max_search_calls:
        return stop("budget_reached", f"search budget of {r.max_search_calls} queries used")
    if iteration >= 1 and new_sources < r.min_new_sources_per_iteration:
        return stop("diminishing_returns", f"last iteration added only {new_sources} new source(s)")

    scope = load_scope(ctx)
    out = ctx.llm_json(node, f"gap:iter{iteration}", "gap_check", GapOut,
                       P.GAP_CHECK.format(pages=ctx.cfg.target_pages, iteration=iteration,
                                          research_question=scope.get("research_question", ctx.cfg.topic),
                                          budget_left=r.max_search_calls - searches, coverage=table),
                       hints={"iteration": iteration, "subtopics": [{"id": s["id"], "title": s["title"]} for s in stats]})
    if out is None:
        return stop("providers_exhausted", "the gap evaluation could not run (LLM keys/models exhausted)")
    assert isinstance(out, GapOut)
    gaps = [g for g in out.gaps if g.description.strip()]
    if out.coverage_sufficient and usable >= r.min_sources:
        return stop("coverage_sufficient", truncate(out.rationale, 200) or "the gap evaluator found sufficient coverage")
    if not gaps:
        if out.coverage_sufficient:
            return stop("coverage_sufficient", f"evaluator satisfied; {usable} usable sources (below the "
                                               f"{r.min_sources} target but no specific gap identified)")
        return stop("diminishing_returns", "no actionable gaps were identified")
    for g in gaps:
        ctx.events.emit("research_gap", node=node, summary=truncate(f"{g.subtopic_id}: {g.description}", 200))
    return {"gaps_remaining": True, "iteration": iteration + 1,
            "cursors": {node: {"batch": iteration + 1, "gaps": len(gaps), "usable_sources": usable, "claims": claims}},
            "counters": {"usable_sources": usable}}
