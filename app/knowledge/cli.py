"""Command line: add or refresh knowledge without touching application code.
  python -m app.knowledge.cli seed [DIR]            load every *.toml in DIR (default KNOWLEDGE_DATA_DIR) + its documents
  python -m app.knowledge.cli ingest FILE... [--public] [--kind readme] [--project slug] [--verified]
  python -m app.knowledge.cli stats
  python -m app.knowledge.cli github-sync [--force] [--repo NAME]   index the user's PUBLIC repositories (private + unverified)
  python -m app.knowledge.cli github-list | github-exclude NAME... [--include]
  python -m app.knowledge.cli review [--table T]    what is still private/unverified; approve T ID... [--public] [--verify]
  python -m app.knowledge.cli embedding-status | reembed [--allow-dim-change]
Documents are PRIVATE unless --public (or `visibility: public` in their front matter / the seed entry)."""
import argparse
import asyncio
from pathlib import Path

from app.config import get_settings
from app.knowledge.db import Database
from app.knowledge.embeddings import make_embedder
from app.knowledge.github import GitHubClient, sync_github
from app.knowledge.ingest import IngestError, ingest_document, load_seed_file
from app.knowledge.reembed import embedding_status, reembed
from app.knowledge.repository import Repository


async def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="knowledge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed"); s.add_argument("dir", nargs="?")
    i = sub.add_parser("ingest"); i.add_argument("files", nargs="+")
    i.add_argument("--public", action="store_true"); i.add_argument("--verified", action="store_true")
    i.add_argument("--kind"); i.add_argument("--project"); i.add_argument("--title")
    sub.add_parser("stats")
    g = sub.add_parser("github-sync"); g.add_argument("--force", action="store_true"); g.add_argument("--repo")
    sub.add_parser("github-list")
    x = sub.add_parser("github-exclude"); x.add_argument("names", nargs="+"); x.add_argument("--include", action="store_true", help="un-exclude")
    r = sub.add_parser("review"); r.add_argument("--table")
    ap_ = sub.add_parser("approve"); ap_.add_argument("table"); ap_.add_argument("ids", nargs="*", type=int)
    ap_.add_argument("--all", action="store_true"); ap_.add_argument("--public", action="store_true"); ap_.add_argument("--verify", action="store_true")
    sub.add_parser("embedding-status")
    e = sub.add_parser("reembed"); e.add_argument("--allow-dim-change", action="store_true")
    a = ap.parse_args(argv)
    st = get_settings()
    if not st.database_url:
        print("DATABASE_URL is not set")
        return 2
    db = Database(st.database_url)
    repo, emb = Repository(db), make_embedder(st)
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
            client = GitHubClient(st.github_token.get_secret_value(), st.github_api_url)
            exclude = {x.strip() for x in st.github_exclude_repos.split(",") if x.strip()}
            try:
                rep = await sync_github(repo, emb, client, st.github_username, exclude=exclude, include_forks=st.github_include_forks,
                                        fetch_docs=st.github_fetch_docs, force=a.force, only=a.repo)
            finally:
                await client.aclose()
            print(f"discovered {rep.discovered} public repositories ({'authenticated' if client.authenticated else 'unauthenticated'}), "
                  f"{rep.requests} API requests; synced {len(rep.synced)}, unchanged {len(rep.unchanged)}, excluded {len(rep.excluded)}, "
                  f"forks skipped {len(rep.skipped_forks)}, unavailable {len(rep.unavailable)}, documents ingested {rep.documents}")
            if rep.errors:
                print("errors:", rep.errors)
            if rep.rate_limited_until is not None or rep.pending_after_rate_limit:
                import time
                wait = max(0, int((rep.rate_limited_until or 0) - time.time()) // 60)
                print(f"RATE LIMITED: {len(rep.pending_after_rate_limit)} repositories still pending; run again in ~{wait} min (or set GITHUB_TOKEN)")
        elif a.cmd == "github-list":
            for x in await repo.github_repos(public_only=False, include_excluded=True):
                print(f"{x['full_name']:45} {x['sync_status']:11} {x['visibility']:7} {x['verification_status']:10} "
                      f"{'EXCLUDED ' if x['excluded'] else ''}{x['language'] or '-':12} pushed {x['pushed_at'].date() if x['pushed_at'] else '-'}"
                      f"{'  -> project ' + x['project_slug'] if x['project_slug'] else ''}")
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
            print(await reembed(repo, emb, allow_dim_change=a.allow_dim_change))
        print(await repo.counts())
        return 0
    finally:
        await db.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
