"""Embedding maintenance: detect a model/dimension change and re-embed in place (chunk ids, text and metadata are kept).
Vectors from different models are never compared (search filters on embedding_model), so a half-finished run is safe:
chunks not yet re-embedded simply fall back to full-text search until the run completes. Rollback = run again with the
previous provider configured; the chunk text is retained, so nothing is lost."""
from app.knowledge.embeddings import Embedder
from app.knowledge.repository import Repository


async def embedding_status(repo: Repository, embedder: Embedder) -> dict:
    col = await repo.vector_dim()
    return {"model": embedder.model_id, "provider_dim": embedder.dim, "column_dim": col, "dimension_mismatch": col != embedder.dim,
            "pending": await repo.count_pending(embedder.model_id), "by_model": await repo.embedding_stats()}


async def reembed(repo: Repository, embedder: Embedder, *, batch: int = 64, allow_dim_change: bool = False, limit: int | None = None) -> dict:
    col = await repo.vector_dim()
    changed_dim = False
    if col != embedder.dim:
        if not allow_dim_change:
            raise RuntimeError(f"the vector column is {col}-dimensional but the embedder produces {embedder.dim}; "
                               f"re-run with --allow-dim-change to reshape the column (vectors are cleared and rebuilt)")
        await repo.change_vector_dim(embedder.dim)
        changed_dim = True
    done = 0
    while limit is None or done < limit:
        rows = await repo.pending_chunks(embedder.model_id, min(batch, (limit - done) if limit else batch))
        if not rows:
            break
        vecs = await embedder.embed([f"{r['heading']}\n{r['content']}".strip() for r in rows])
        await repo.set_embeddings([(r["id"], v) for r, v in zip(rows, vecs, strict=True)], embedder.model_id)
        done += len(rows)
    return {"re_embedded": done, "dimension_changed": changed_dim, "remaining": await repo.count_pending(embedder.model_id)}
