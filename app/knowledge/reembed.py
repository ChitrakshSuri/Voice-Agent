"""Embedding maintenance: detect a model change and re-embed in place (chunk ids, text and metadata are kept, nothing is duplicated).
Vectors from different models are never compared (search filters on the model column of the vector column it reads), so a half-finished run
is safe: chunks not yet re-embedded simply fall back to full-text search until the run completes.

1024-dimensional vectors (hosted bge-m3) are written to their own column next to the original 384-dimensional one. The old vectors are not touched
until `embedding-drop-old`, which refuses to run unless the new index validates. Each batch is committed on its own, so an interrupted run
resumes where it stopped (the pending query only returns chunks that still lack a vector of the current model).
Rollback = set the previous EMBEDDING_PROVIDER / EMBEDDING_DIM back: the old vectors are still there (until dropped)."""
import time
from typing import Callable

from app.knowledge.embeddings import Embedder
from app.knowledge.repository import VEC_COLUMNS, Repository, vec_columns
from app.utils.logging import get_logger

log = get_logger("knowledge.reembed")
Progress = Callable[[dict], None]


async def embedding_status(repo: Repository, embedder: Embedder) -> dict:
    col = await repo.vector_dim()
    dedicated = embedder.dim in VEC_COLUMNS
    return {"model": embedder.model_id, "provider_dim": embedder.dim, "vector_column": vec_columns(embedder.dim)[0],
            "column_dim": embedder.dim if dedicated else col, "dimension_mismatch": False if dedicated else col != embedder.dim,
            "chunks": await repo.count_chunks(), "pending": await repo.count_pending(embedder.model_id, embedder.dim), "by_model": await repo.embedding_stats()}


async def reembed(repo: Repository, embedder: Embedder, *, batch: int = 64, allow_dim_change: bool = False, limit: int | None = None,
                  progress: Progress | None = None) -> dict:
    changed_dim = False
    if embedder.dim not in VEC_COLUMNS:  # original column: reshaping it clears its vectors, so it needs an explicit opt-in
        col = await repo.vector_dim()
        if col != embedder.dim:
            if not allow_dim_change:
                raise RuntimeError(f"the vector column is {col}-dimensional but the embedder produces {embedder.dim}; "
                                   f"re-run with --allow-dim-change to reshape the column (vectors are cleared and rebuilt)")
            await repo.change_vector_dim(embedder.dim)
            changed_dim = True
    batch = max(batch, getattr(embedder, "batch_size", 1) * getattr(embedder, "concurrency", 1))  # a hosted embedder parallelises inside one call
    total = await repo.count_pending(embedder.model_id, embedder.dim)
    if limit is not None:
        total = min(total, limit)
    if hasattr(embedder, "reset_stats"):
        embedder.reset_stats()
    done, t0 = 0, time.monotonic()
    while limit is None or done < limit:
        rows = await repo.pending_chunks(embedder.model_id, min(batch, (limit - done) if limit else batch), embedder.dim)
        if not rows:
            break
        vecs = await embedder.embed([f"{r['heading']}\n{r['content']}".strip() for r in rows])
        await repo.set_embeddings([(r["id"], v) for r, v in zip(rows, vecs, strict=True)], embedder.model_id)  # committed per batch: resumable
        done += len(rows)
        if progress:
            progress({"done": done, "total": total, "elapsed_s": round(time.monotonic() - t0, 1)})
    out = {"re_embedded": done, "dimension_changed": changed_dim, "remaining": await repo.count_pending(embedder.model_id, embedder.dim),
           "elapsed_s": round(time.monotonic() - t0, 2)}
    if hasattr(embedder, "stats"):
        out["service"] = embedder.stats()
    return out


async def validate(repo: Repository, embedder: Embedder, *, sample: int = 20) -> dict:
    """Is the index for the CURRENT embedder complete and sane? (1) no chunk pending, (2) the service really produces `dim`-wide vectors,
    (3) self-retrieval: a sample of chunks, embedded as queries, find themselves at rank 1 through the same search path the app uses."""
    report: dict = {"model": embedder.model_id, "dim": embedder.dim}
    report["chunks"] = await repo.count_chunks()
    report["pending"] = await repo.count_pending(embedder.model_id, embedder.dim)
    if hasattr(embedder, "probe"):
        report["service_dim"] = await embedder.probe()
    chunks = await repo._fetch(f"SELECT c.id, c.content, coalesce(c.heading, '') AS heading FROM knowledge_chunks c ORDER BY c.id")
    step = max(1, len(chunks) // max(1, sample))
    picks = chunks[::step][:sample]
    exact = aware = 0
    for c in picks:
        (q,) = await embedder.embed_queries([f"{c['heading']}\n{c['content']}".strip()])
        top = await repo.search_vector(q, 1, embedder.model_id, public_only=False)
        if not top:
            continue
        if top[0]["chunk_id"] == c["id"]:
            exact += 1
            aware += 1
        elif (top[0].get("content") or "") == c["content"]:  # the very same text indexed under another document: a tie, not a retrieval failure
            aware += 1
    n = len(picks)
    report["self_retrieval_exact"] = f"{exact}/{n}"  # the chunk itself ranked first (the strict metric; duplicated text lowers it)
    report["self_retrieval_duplicate_aware"] = f"{aware}/{n}"  # the chunk, or an identical-content twin, ranked first
    report["duplicate_content_ties"] = aware - exact
    report["ok"] = report["pending"] == 0 and report["chunks"] > 0 and n > 0 and aware == n and report.get("service_dim", embedder.dim) == embedder.dim
    return report


async def drop_old(repo: Repository, embedder: Embedder) -> dict:
    """Remove the ORIGINAL 384-dimensional vectors. Only after the 1024-dimensional index validates; chunks, text and metadata stay."""
    if embedder.dim not in VEC_COLUMNS:
        raise RuntimeError("the current embedder uses the original column; there is no older index to drop")
    report = await validate(repo, embedder)
    if not report["ok"]:
        raise RuntimeError(f"refusing to drop the old vectors: the new index does not validate yet ({report})")
    return {"cleared_chunks": await repo.clear_embeddings(384), "validated": report}
