"""Benchmark HOSTED embeddings (Cloudflare Workers AI or Hugging Face) on the real knowledge base. Nothing is downloaded and no model runs locally.
  docker compose exec -e PYTHONPATH=/srv app python scripts/embedding_eval.py [--out docs/embedding_eval_hosted.json]
Run AFTER `cli reembed` has completed. Measures, against the real service:
  * query embedding latency (single query, the voice path): average, p95, retries, failures
  * retrieval quality through the same search paths the app uses: dense-only (pgvector) and hybrid (full-text + vector, RRF),
    scored as hit@k and MRR on the question set below (a hit = a top-k chunk from a document whose source_uri contains an expected substring)
  * the baseline: the earlier local bge-small run in docs/embedding_baseline_local.json (measured before the hosted migration; for comparison only)
Indexing time and throughput come from the `reembed` run itself (it prints the service statistics; use `reembed --stats-out`)."""
import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from app.config import get_settings
from app.knowledge.db import Database
from app.knowledge.embeddings import make_embedder
from app.knowledge.repository import Repository
from app.knowledge.service import KnowledgeService

QUESTIONS = [
    ("Which project lets people ask a database questions in natural language?", ["agentiq"]),
    ("What did he build that turns meeting conversations into Jira tickets?", ["meetmind"]),
    ("Where did he train a small language model from scratch?", ["gpt-anatomy", "My-GPT"]),
    ("How does the assistant stop talking when the visitor interrupts?", ["Voice-Agent/README.md", "README.md"]),
    ("Has he done research on detecting emotions in conversational agents?", ["research-emotion"]),
    ("Where does he work at the moment?", ["prismberry"]),
    ("Does he have experience adapting a model to a domain with fine tuning?", ["qwen-indian-automotive"]),
    ("Is there a repository about a customer support bot that is ready for production?", ["production-ai-support-agent"]),
    ("Which of his repositories deals with health and medicine?", ["ai-medical-chatbot"]),
    ("What did he make for following flight demand?", ["Airline-Demand-Tracker"]),
    ("Any project that writes blog posts with cooperating AI agents?", ["agentic-blog-writer"]),
    ("A talking avatar with live video and voice", ["AI-Avatar-Agent"]),
    ("Which work shows device locations live on a map?", ["Realtime-Device-Tracker"]),
    ("final year project about mental health", ["final-year-project-mental-health"]),
    ("How do I put the GPT visualizer online?", ["My-GPT/docs/deploying.md"]),
    ("What did the latency audit of the voice pipeline find?", ["phase10"]),
    ("Pgvector and Postgres knowledge base design", ["Voice-Agent", "README.md", "knowledge"]),
    ("keyword: LangGraph", ["agentiq", "meetmind"]),
]




def score(ranks: list, n: int) -> dict:
    return {"hit@1": f"{sum(r == 1 for r in ranks)}/{n}", "hit@3": f"{sum(r is not None and r <= 3 for r in ranks)}/{n}",
            "hit@5": f"{sum(r is not None and r <= 5 for r in ranks)}/{n}", "mrr": round(sum(1 / r for r in ranks if r) / n, 3)}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/embedding_eval_hosted.json")
    ap.add_argument("--latency-samples", type=int, default=20)
    a = ap.parse_args()
    st = get_settings()
    if st.embedding_provider not in ("huggingface", "cloudflare"):
        raise SystemExit("EMBEDDING_PROVIDER must be a hosted provider (cloudflare or huggingface): this benchmark measures the hosted service only")
    emb = make_embedder(st)  # raises EmbeddingConfigError naming what is missing; never falls back to a local model
    db = Database(st.database_url)
    repo = Repository(db)
    svc = KnowledgeService(repo, emb, top_k=5, embed_timeout_s=30)
    dim = await emb.probe()
    emb.reset_stats()
    lat = []
    for i in range(a.latency_samples):
        t = time.monotonic()
        await emb.embed_queries([f"Which projects use FastAPI and PostgreSQL? ({i})"])
        lat.append((time.monotonic() - t) * 1000)
    qstats = emb.stats()
    dense, hybrid = [], []
    for q, expect in QUESTIONS:
        (qv,) = await emb.embed_queries([q])
        d = await repo.search_vector(qv, 50, emb.model_id, public_only=False)
        dense.append(next((i + 1 for i, r in enumerate(d) if any(e in r["source_uri"] for e in expect)), None))
        h = await svc.search(q, top_k=5, public_only=False)
        hybrid.append(next((i + 1 for i, r in enumerate(h) if any(e in r["source_uri"] for e in expect)), None))
    await db.close()
    n = len(QUESTIONS)
    base = {}
    bp = Path("docs/embedding_baseline_local.json")
    if bp.exists():
        r = json.loads(bp.read_text())["results"].get("bge-small-en-v1.5", {})
        base = {k: r.get(k) for k in ("hit@1", "hit@3", "hit@5", "mrr", "query_ms_median", "query_ms_p95")}
    out = {"kind": f"REAL hosted embeddings ({emb.model_id.split(':')[0]}), real knowledge base", "model": emb.model, "route": "Cloudflare Workers AI" if emb.model_id.startswith("cf:") else ("dedicated endpoint" if emb.endpoint else "inference provider"),
           "dimension": dim, "query_latency_ms": {"avg": round(statistics.mean(lat), 1), "median": round(statistics.median(lat), 1),
           "p95": round(sorted(lat)[max(0, int(len(lat) * 0.95) - 1)], 1), "max": round(max(lat), 1)},
           "service": qstats, "dense": score(dense, n), "hybrid": score(hybrid, n), "baseline_local_bge_small_dense": base, "ranks": {"dense": dense, "hybrid": hybrid}}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


asyncio.run(main())
