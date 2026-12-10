"""Command line: add or refresh knowledge without touching application code.
  python -m app.knowledge.cli seed [DIR]            load every *.toml in DIR (default KNOWLEDGE_DATA_DIR) + its documents
  python -m app.knowledge.cli ingest FILE... [--public] [--kind readme] [--project slug] [--verified]
  python -m app.knowledge.cli stats
  python -m app.knowledge.cli github-sync [--force] [--repo NAME]   index the user's PUBLIC repositories (private + unverified)
  python -m app.knowledge.cli github-sync --wait             keep going across rate-limit resets until every repository is synced
  python -m app.knowledge.cli github-audit [--out DIR]       completeness report (markdown + json), repository -> project mapping
  python -m app.knowledge.cli github-projects [--apply]      propose (or create, PRIVATE + unverified) project records for major repositories
  python -m app.knowledge.cli github-reclassify              recompute categories from stored data (offline; manual ones kept)
  python -m app.knowledge.cli github-classify REPO CATEGORY [--reason TEXT]   override a classification (kept across syncs)
  python -m app.knowledge.cli github-list | github-exclude NAME... [--include]
  python -m app.knowledge.cli review [--table T]    what is still private/unverified; approve T ID... [--public] [--verify]
  python -m app.knowledge.cli embedding-status | reembed [--allow-dim-change]   reembed is resumable: run it again after an interruption
  python -m app.knowledge.cli embedding-validate                  is the index of the CURRENT embedder complete and sane? (needs the service)
  python -m app.knowledge.cli embedding-drop-old --yes            remove the old 384-dim vectors, only if the new index validates
Documents are PRIVATE unless --public (or `visibility: public` in their front matter / the seed entry)."""
import argparse
import asyncio
from pathlib import Path

from app.config import get_settings
from app.knowledge.db import Database
from app.knowledge.embeddings import EmbeddingConfigError, EmbeddingServiceError, make_embedder
from app.knowledge.github import GitHubClient, sync_github
from app.knowledge.ingest import IngestError, ingest_document, load_seed_file
from app.knowledge.reembed import drop_old, embedding_status, reembed, validate
from app.knowledge.repository import Repository


async def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="knowledge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed"); s.add_argument("dir", nargs="?")
    i = sub.add_parser("ingest"); i.add_argument("files", nargs="+")
    i.add_argument("--public", action="store_true"); i.add_argument("--verified", action="store_true")
    i.add_argument("--kind"); i.add_argument("--project"); i.add_argument("--title")
    sub.add_parser("stats")
    g = sub.add_parser("github-sync"); g.add_argument("--force", action="store_true"); g.add_argument("--repo"); g.add_argument("--wait", action="store_true")
    au = sub.add_parser("github-audit"); au.add_argument("--out", default="docs")
    gp = sub.add_parser("github-projects"); gp.add_argument("--apply", action="store_true")
    sub.add_parser("github-reclassify")
    gc = sub.add_parser("github-classify"); gc.add_argument("repo"); gc.add_argument("category"); gc.add_argument("--reason", default="set by the owner")
    dd = sub.add_parser("dedup-report"); dd.add_argument("--out", default="docs")  # read-only dry run: proposes, never changes anything
    da = sub.add_parser("dedup-apply")  # APPLIES the approved plan: refuses unless --yes and the expected counts match the current plan
    da.add_argument("--yes", action="store_true"); da.add_argument("--documents", required=True, help="comma-separated approved document ids")
    da.add_argument("--expect-chunks-removed", type=int, required=True); da.add_argument("--expect-remaining", type=int, required=True)
    da.add_argument("--out", default="docs")
    sub.add_parser("github-list")
    x = sub.add_parser("github-exclude"); x.add_argument("names", nargs="+"); x.add_argument("--include", action="store_true", help="un-exclude")
    r = sub.add_parser("review"); r.add_argument("--table")
    ap_ = sub.add_parser("approve"); ap_.add_argument("table"); ap_.add_argument("ids", nargs="*", type=int)
    ap_.add_argument("--all", action="store_true"); ap_.add_argument("--public", action="store_true"); ap_.add_argument("--verify", action="store_true")
    sub.add_parser("embedding-status")
    e = sub.add_parser("reembed"); e.add_argument("--allow-dim-change", action="store_true"); e.add_argument("--stats-out")
    sub.add_parser("embedding-validate")
    dd = sub.add_parser("embedding-drop-old"); dd.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)
    st = get_settings()
    if not st.database_url:
        print("DATABASE_URL is not set")
        return 2
    db = Database(st.database_url)
    repo = Repository(db)
    try:
        emb = make_embedder(st)
    except EmbeddingConfigError as e:  # never fall back to another provider: say what is missing and stop
        print(f"EMBEDDING NOT CONFIGURED: {e}")
        await db.close()
        return 2
    try:
        if a.cmd == "seed":
            base = Path(a.dir or st.knowledge_data_dir)
            files = sorted(base.glob("*.toml")) + sorted(Path(st.knowledge_private_dir).glob("*.toml"))
            if not files:
                print(f"no *.toml files in {base}")
                return 1
            for f in files:
                print(f.name, await load_seed_file(repo, emb, f, Path.cwd()))
        elif a.cmd == "ingest":
            for f in map(Path, a.files):
                try:
                    res = await ingest_document(repo, emb, data=f.read_bytes(), filename=f.name, source_uri=str(f), title=a.title,
                                                kind=a.kind, visibility="public" if a.public else None,
                                                verification="verified" if a.verified else None, project_slug=a.project)
                    print(f, res)
                except IngestError as e:
                    print(f, "REFUSED:", e)
                    return 1
        elif a.cmd == "github-sync":
            import time
            exclude = {x.strip() for x in st.github_exclude_repos.split(",") if x.strip()}
            while True:
                client = GitHubClient(st.github_token.get_secret_value(), st.github_api_url, raw_url=st.github_raw_url)
                try:
                    rep = await sync_github(repo, emb, client, st.github_username, exclude=exclude, include_forks=st.github_include_forks,
                                            fetch_docs=st.github_fetch_docs, force=a.force, only=a.repo)
                finally:
                    await client.aclose()
                print(f"discovered {rep.discovered} public repositories ({'authenticated' if client.authenticated else 'unauthenticated'}), "
                      f"{rep.requests} API + {client.raw_requests} raw requests; synced {len(rep.synced)}, unchanged {len(rep.unchanged)}, excluded {len(rep.excluded)}, "
                      f"forks skipped {len(rep.skipped_forks)}, duplicates skipped {len(rep.skipped_duplicates)}, templates skipped {len(rep.skipped_templates)}, unavailable {len(rep.unavailable)}, documents ingested {rep.documents}")
                if rep.errors:
                    print("errors:", rep.errors)
                limited = rep.rate_limited_until is not None or rep.pending_after_rate_limit
                if not limited:
                    break
                wait = max(0, int((rep.rate_limited_until or 0) - time.time()))
                print(f"RATE LIMITED: {len(rep.pending_after_rate_limit)} repositories still pending; resets in ~{wait // 60} min")
                if not a.wait:
                    print("run again later (already-synced repositories stay synced), or pass --wait, or set GITHUB_TOKEN")
                    break
                await asyncio.sleep(wait + 5)  # respect the reset, then resume: synced repositories cost no content requests
        elif a.cmd == "github-list":
            for x in await repo.github_repos(public_only=False, include_excluded=True):
                print(f"{x['full_name']:45} {x['sync_status']:11} {x['visibility']:7} {x['verification_status']:10} "
                      f"{x['category'] or '-':22} {'EXCLUDED ' if x['excluded'] else ''}{x['language'] or '-':12} pushed {x['pushed_at'].date() if x['pushed_at'] else '-'}"
                      f"{'  -> project ' + x['project_slug'] if x['project_slug'] else ''}")
        elif a.cmd == "dedup-report":
            import json as _json
            from app.knowledge.dedup import build_report, render_markdown as render_dedup
            rep = await build_report(repo)
            out = Path(a.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "dedup_report.json").write_text(_json.dumps(rep, indent=2, default=str))
            (out / "dedup_report.md").write_text(render_dedup(rep))
            print(_json.dumps(rep["proposal"], indent=2), f"\nDRY RUN: nothing changed. Written to {out}/dedup_report.md and .json")
            return 0
        elif a.cmd == "dedup-apply":
            import json as _json
            from app.knowledge.dedup import DedupAborted, apply_plan
            if not a.yes:
                print("this DELETES duplicate documents and their chunks and vectors. Review docs/dedup_report.md, then re-run with --yes.")
                return 2
            try:
                res = await apply_plan(repo, [int(x) for x in a.documents.split(",")], expect_chunks_removed=a.expect_chunks_removed, expect_remaining=a.expect_remaining)
            except DedupAborted as e:
                print(f"ABORTED (nothing changed): {e}")
                return 1
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / "dedup_applied.json").write_text(_json.dumps(res, indent=2, default=str))
            print(_json.dumps({k: res[k] for k in ("before", "after", "canonical_documents", "kept_vectors_checksum_unchanged", "kept_chunks")}, indent=2, default=str),
                  f"\ndeleted {len(res['deleted_documents'])} documents; audit record: {a.out}/dedup_applied.json")
            return 0
        elif a.cmd == "github-audit":
            import json as _json
            from app.knowledge.inventory import build_audit, render_markdown
            audit = await build_audit(repo)
            out = Path(a.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "github_inventory.json").write_text(_json.dumps(audit, indent=2, default=str))
            (out / "github_inventory.md").write_text(render_markdown(audit))
            print(_json.dumps(audit["totals"], indent=2), f"\nwritten to {out}/github_inventory.md and .json")
            return 0
        elif a.cmd == "github-projects":
            from app.knowledge.inventory import create_project_records
            for act in await create_project_records(repo, apply=a.apply):
                print(f"{act['action']:32} {act['project']:30} <- {', '.join(act['repos'])}")
            print("applied (records are private + unverified: review them with `review` / `approve`)" if a.apply else "dry run: pass --apply to write")
        elif a.cmd == "github-reclassify":
            from app.knowledge.inventory import reclassify
            ch = await reclassify(repo)
            for name, (cat, why) in sorted(ch.items()):
                print(f"{name:55} -> {cat:22} {why[:90]}")
            print(f"{len(ch)} repositories reclassified (offline; manual classifications untouched)")
            return 0
        elif a.cmd == "github-classify":
            from app.knowledge.inventory import CATEGORIES
            full = a.repo if "/" in a.repo else f"{st.github_username}/{a.repo}"
            if a.category not in CATEGORIES:
                print("category must be one of:", ", ".join(CATEGORIES))
                return 2
            if not await repo.github_repo(full):
                print(full, "is not known yet; run github-sync first")
                return 1
            await repo.github_update(full, category=a.category, category_source="manual", category_reason=a.reason)
            print(full, "->", a.category, "(manual: later syncs keep it)")
        elif a.cmd == "github-exclude":
            for n in a.names:
                full = n if "/" in n else f"{st.github_username}/{n}"
                if not await repo.github_repo(full):
                    print(full, "not known yet (run github-sync first, or add it to GITHUB_EXCLUDE_REPOS)")
                    continue
                await repo.github_update(full, excluded=not a.include, sync_status="pending" if a.include else "excluded")
                if not a.include:
                    await repo.delete_documents_like(f"github:{full}/")
                print(full, "included again (next github-sync re-indexes it)" if a.include else "excluded; its documents were removed")
        elif a.cmd == "review":
            for t in ([a.table] if a.table else Repository.REVIEW_TABLES):
                rows = await repo.review_rows(t)
                print(f"== {t}: {len(rows)} awaiting review")
                for x in rows[:200]:
                    print(f"  {x['id']:>4}  {x['visibility']:7} {x['verification_status']:10} {x['label']}")
            return 0
        elif a.cmd == "approve":
            if not (a.ids or a.all):
                print("give IDs, or --all")
                return 2
            n = await repo.set_review(a.table, None if a.all else a.ids, visibility="public" if a.public else None,
                                      verification="verified" if a.verify else None)
            print(f"updated {n} {a.table} row(s)")
        elif a.cmd == "embedding-status":
            print(await embedding_status(repo, emb))
            return 0
        elif a.cmd == "reembed":
            def show(p: dict) -> None:
                rate = p["done"] / p["elapsed_s"] if p["elapsed_s"] else 0
                print(f"  re-embedded {p['done']}/{p['total']} chunks ({rate:.1f}/s, {p['elapsed_s']}s)", flush=True)
            try:
                res = await reembed(repo, emb, allow_dim_change=a.allow_dim_change, progress=show)
                print(res)
                if a.stats_out:  # indexing time, throughput, request latency, retries and failures of this run
                    import json as _json
                    Path(a.stats_out).write_text(_json.dumps(res, indent=1))
            except (EmbeddingConfigError, EmbeddingServiceError) as e:
                print(f"INTERRUPTED: {e}\nbatches already written are kept; run `reembed` again to resume ({await repo.count_pending(emb.model_id, emb.dim)} chunks remaining)")
                return 1
        elif a.cmd == "embedding-validate":
            try:
                rep = await validate(repo, emb)
            except (EmbeddingConfigError, EmbeddingServiceError) as e:
                print(f"cannot validate: {e}")
                return 1
            print(rep)
            return 0 if rep["ok"] else 1
        elif a.cmd == "embedding-drop-old":
            if not a.yes:
                print("this removes the old 384-dimensional vectors (the rollback path). Re-run with --yes once `embedding-validate` passes.")
                return 2
            try:
                print(await drop_old(repo, emb))
            except (RuntimeError, EmbeddingConfigError, EmbeddingServiceError) as e:
                print(f"REFUSED: {e}")
                return 1
        print(await repo.counts())
        return 0
    finally:
        await db.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
