"""GitHub integration: discover a user's PUBLIC repositories, fetch README + documentation, sync incrementally.
Everything imported is PRIVATE and UNVERIFIED until the owner approves it. The token (optional) only raises the rate limit."""
import base64
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime

import httpx2 as httpx

from app.knowledge.embeddings import Embedder
from app.knowledge.extract import decode_text
from app.knowledge.ingest import IngestError, ingest_document
from app.knowledge.inventory import classify, is_template_only, structure_from_tree
from app.knowledge.repository import Repository
from app.utils.logging import get_logger

log = get_logger("knowledge.github")
DOC_PATHS = re.compile(r"^(ARCHITECTURE|DESIGN)\.md$|^docs/[^/]+\.md$", re.I)
MAX_DOCS = 5
README_NAMES = ("README.md", "readme.md", "Readme.md", "README.MD", "README.rst", "README.txt", "README")


class RateLimited(Exception):
    def __init__(self, reset_at: float | None, message: str = "GitHub API rate limit reached") -> None:
        super().__init__(message)
        self.reset_at = reset_at


class RepoUnavailable(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


class GitHubClient:
    def __init__(self, token: str = "", base_url: str = "https://api.github.com", timeout_s: float = 15.0,
                 transport: httpx.AsyncBaseTransport | None = None, reserve: int = 2, retries: int = 2,
                 raw_url: str = "", raw_transport: httpx.AsyncBaseTransport | None = None) -> None:
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "knowledge-sync"}
        if token:
            headers["Authorization"] = f"Bearer {token}"  # never logged, never returned by any API
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout_s, transport=transport)
        # raw.githubusercontent.com serves file contents of PUBLIC repositories and does not spend the REST API quota (60/h
        # unauthenticated). With raw_url set, README and docs are read from there and the API is only used to list
        # repositories and trees: about one API request per repository instead of five. The token is never sent to it.
        self._raw = (httpx.AsyncClient(base_url=raw_url.rstrip("/"), headers={"User-Agent": "knowledge-sync"}, timeout=timeout_s,
                                       transport=raw_transport) if raw_url else None)
        self.authenticated = bool(token)
        self.remaining: int | None = None
        self.reset_at: float | None = None
        self.requests = 0
        self.raw_requests = 0
        self.reserve, self.retries = reserve, retries

    @property
    def uses_raw(self) -> bool:
        return self._raw is not None

    async def aclose(self) -> None:
        await self._client.aclose()
        if self._raw is not None:
            await self._raw.aclose()

    async def _raw_get(self, full_name: str, ref: str, path: str) -> str | None:
        for attempt in range(self.retries + 1):
            try:
                r = await self._raw.get(f"/{full_name}/{ref}/{path}")
            except (httpx.TransportError, httpx.TimeoutException):
                if attempt == self.retries:
                    raise
                await _sleep(0.5 * 2 ** attempt)
                continue
            self.raw_requests += 1
            if r.status_code == 404:
                return None
            if r.status_code == 429:
                raise RateLimited(time.time() + float(r.headers.get("retry-after", 60)), "raw.githubusercontent.com rate limit")
            if r.status_code >= 500 and attempt < self.retries:
                await _sleep(0.5 * 2 ** attempt)
                continue
            r.raise_for_status()
            return decode_text(r.content)
        return None

    async def _get(self, path: str, params: dict | None = None, accept: str | None = None) -> httpx.Response:
        if self.remaining is not None and self.remaining <= self.reserve:
            raise RateLimited(self.reset_at, "stopping before the GitHub rate limit is exhausted")
        for attempt in range(self.retries + 1):
            try:
                r = await self._client.get(path, params=params, headers={"Accept": accept} if accept else None)
            except (httpx.TransportError, httpx.TimeoutException):
                if attempt == self.retries:
                    raise
                await _sleep(0.5 * 2 ** attempt)
                continue
            self.requests += 1
            if "x-ratelimit-remaining" in r.headers:
                self.remaining = int(r.headers["x-ratelimit-remaining"])
                self.reset_at = float(r.headers.get("x-ratelimit-reset", 0)) or None
            if r.status_code in (403, 429) and (self.remaining == 0 or "retry-after" in r.headers or "rate limit" in r.text.lower()):
                retry_after = r.headers.get("retry-after")
                raise RateLimited(time.time() + float(retry_after) if retry_after else self.reset_at)
            if r.status_code >= 500 and attempt < self.retries:
                await _sleep(0.5 * 2 ** attempt)
                continue
            return r
        raise RuntimeError("unreachable")

    async def list_public_repos(self, user: str) -> list[dict]:
        """Every public repository the user owns (paginated). Anything not public is dropped even if the API returned it."""
        out, page = [], 1
        while True:
            r = await self._get(f"/users/{user}/repos", {"type": "owner", "per_page": 100, "page": page, "sort": "pushed"})
            if r.status_code == 404:
                raise RepoUnavailable(404)
            r.raise_for_status()
            rows = r.json()
            out += [x for x in rows if not x.get("private") and x.get("visibility", "public") == "public"]
            if len(rows) < 100:
                return out
            page += 1

    async def head_sha(self, full_name: str, branch: str) -> str | None:
        r = await self._get(f"/repos/{full_name}/commits/{branch}", accept="application/vnd.github.sha")
        if r.status_code in (404, 409, 451):
            return None  # empty repository or branch gone
        r.raise_for_status()
        return r.text.strip()

    async def readme(self, full_name: str, ref: str | None = None) -> tuple[str, str, str] | None:
        """(sha, filename, text) or None when the repository has no README."""
        if self._raw is not None and ref:
            for name in README_NAMES:
                text = await self._raw_get(full_name, ref, name)
                if text is not None:
                    return "", name, text
            return None
        r = await self._get(f"/repos/{full_name}/readme")
        if r.status_code == 404:
            return None
        if r.status_code in (403, 451):
            raise RepoUnavailable(r.status_code)
        r.raise_for_status()
        j = r.json()
        return j["sha"], j["name"], decode_text(base64.b64decode(j["content"]))

    async def tree(self, full_name: str, branch: str) -> tuple[list[dict], bool]:
        """(entries, truncated): the whole repository tree in ONE request. Paths and sizes only, never file contents."""
        r = await self._get(f"/repos/{full_name}/git/trees/{branch}", {"recursive": "1"})
        if r.status_code in (404, 409):
            return [], False
        r.raise_for_status()
        j = r.json()
        return j.get("tree", []), bool(j.get("truncated"))

    @staticmethod
    def doc_paths_in(tree: list[dict]) -> list[str]:
        paths = [t["path"] for t in tree if t.get("type") == "blob" and DOC_PATHS.match(t["path"]) and t.get("size", 0) <= 200_000]
        return sorted(paths)[:MAX_DOCS]

    async def doc_paths(self, full_name: str, branch: str) -> list[str]:
        return self.doc_paths_in((await self.tree(full_name, branch))[0])

    async def file_text(self, full_name: str, path: str, ref: str) -> str | None:
        if self._raw is not None:
            return await self._raw_get(full_name, ref, path)
        r = await self._get(f"/repos/{full_name}/contents/{path}", {"ref": ref}, accept="application/vnd.github.raw+json")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.text


async def _sleep(s: float) -> None:
    import asyncio
    await asyncio.sleep(s)


def _ts(v: str | None) -> datetime | None:
    return datetime.fromisoformat(v.replace("Z", "+00:00")) if v else None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def repo_row(r: dict) -> dict:
    return {
        "full_name": r["full_name"], "name": r["name"], "description": r.get("description"), "url": r["html_url"],
        "homepage": r.get("homepage") or None, "language": r.get("language"), "topics": list(r.get("topics") or []),
        "stars": r.get("stargazers_count", 0), "forks": r.get("forks_count", 0), "is_fork": bool(r.get("fork")),
        "archived": bool(r.get("archived")), "default_branch": r.get("default_branch"), "created_at_gh": _ts(r.get("created_at")),
        "pushed_at": _ts(r.get("pushed_at")), "updated_at_gh": _ts(r.get("updated_at")), "source": "github api",
    }


@dataclass
class SyncReport:
    discovered: int = 0
    excluded: list[str] = field(default_factory=list)
    skipped_forks: list[str] = field(default_factory=list)
    skipped_duplicates: list[str] = field(default_factory=list)  # paths registered as aliases of an already-indexed canonical document
    skipped_templates: list[str] = field(default_factory=list)  # template-only READMEs, not indexed
    synced: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    documents: int = 0
    pending_after_rate_limit: list[str] = field(default_factory=list)
    rate_limited_until: float | None = None
    requests: int = 0


async def link_project(repo: Repository, r: dict) -> str | None:
    """A structured project whose repo_url matches, or whose slug/name equals the repository name."""
    key = _norm(r["name"])
    for p in await repo.projects(public_only=False):
        if (p["repo_url"] or "").lower().rstrip("/") == r["html_url"].lower().rstrip("/") or key in (_norm(p["slug"]), _norm(p["name"])):
            return p["slug"]
    return None


async def sync_github(repo: Repository, embedder: Embedder, client: GitHubClient, user: str, *, exclude: set[str] = frozenset(),
                      include_forks: bool = False, fetch_docs: bool = True, force: bool = False, only: str | None = None) -> SyncReport:
    """Incremental: a repository whose pushed_at is unchanged since its last successful sync costs no content requests.
    Stops cleanly at the rate limit (the rest stay 'pending' and the next run resumes)."""
    rep = SyncReport()
    excluded = {e.lower() for e in exclude}
    try:
        repos = await client.list_public_repos(user)
    except RateLimited as e:
        rep.rate_limited_until = e.reset_at
        rep.requests = client.requests
        return rep
    rep.discovered = len(repos)
    employers = [e["company"] for e in await repo.experience(public_only=False)]  # evidence only: a mention flags a repo for review, never proves ownership
    todo: list[dict] = []
    for r in repos:
        row = repo_row(r)
        existing = await repo.github_repo(row["full_name"])
        flagged = r["name"].lower() in excluded or row["full_name"].lower() in excluded or bool(existing and existing["excluded"])
        await repo.github_upsert({**row, **({"excluded": True, "sync_status": "excluded"} if flagged else {})})
        if flagged:
            await repo.delete_documents_like(f"github:{row['full_name']}/")  # nothing of an excluded repository stays searchable
            rep.excluded.append(r["name"])
        elif row["is_fork"] and not include_forks:
            rep.skipped_forks.append(r["name"])
            if not (existing and existing.get("category_source") == "manual"):
                await repo.github_update(row["full_name"], category="fork", category_source="auto",
                                         category_reason="forked from another repository; not described as his own work")
        elif only is None or only.lower() in (r["name"].lower(), row["full_name"].lower()):
            todo.append((r, row, existing))
    for i, (r, row, existing) in enumerate(todo):
        full = row["full_name"]
        try:
            if (not force and existing and existing["sync_status"] == "synced" and existing["pushed_at"] == row["pushed_at"]):
                rep.unchanged.append(r["name"])
                continue
            branch = row["default_branch"] or "main"
            via_raw = client.uses_raw
            sha = None if via_raw else await client.head_sha(full, branch)  # raw reads need no commit id; pushed_at is the change marker
            readme = await client.readme(full, sha or branch)
            docs: dict[str, str] = {}
            tree, truncated = ([], False)
            if via_raw or sha:
                tree, truncated = await client.tree(full, branch)  # one request: documentation paths AND the structure summary
                if fetch_docs:
                    for path in client.doc_paths_in(tree):
                        text = await client.file_text(full, path, sha or branch)
                        if text:
                            docs[path] = text
            structure = structure_from_tree(tree, truncated)
            current = await repo.github_repo(full)  # review state to inherit: an approved repo's new documents are approved too
            project = await link_project(repo, r)
            sources = {}
            if readme:
                sources[f"github:{full}/README.md"] = (f"{r['name']} README", readme[2])
            for path, text in docs.items():
                sources[f"github:{full}/{path}"] = (f"{r['name']}: {path}", text)
            aliases = await repo.alias_uris()
            for uri in list(sources):
                if uri.lower() in aliases:  # already indexed from another source (canonical record carries this URI in metadata.also_at)
                    rep.skipped_duplicates.append(uri)
                    del sources[uri]
                elif is_template_only(sources[uri][1]):  # framework boilerplate says nothing about the project
                    rep.skipped_templates.append(uri)
                    del sources[uri]
            for uri, (title, text) in sources.items():
                try:
                    res = await ingest_document(repo, embedder, data=text.encode(), filename=uri.rsplit("/", 1)[-1], source_uri=uri,
                                                title=title, kind="github", visibility=current["visibility"],
                                                verification=current["verification_status"], project_slug=project,
                                                source=f"github:{full}")
                    rep.documents += res["status"] == "ingested"
                except IngestError as e:
                    if "no chunks" not in str(e):  # an empty / image-only README is not a failure
                        rep.errors[uri] = str(e)
            stale = await repo._fetch("SELECT source_uri FROM knowledge_documents WHERE source_uri LIKE $1", f"github:{full}/%")
            for d in stale:  # a README that was deleted upstream must not linger
                if d["source_uri"] not in sources:
                    await repo.delete_documents_like(d["source_uri"])
            inventory = {"structure": json.dumps(structure), "readme_chars": len(readme[2]) if readme else 0, "doc_count": len(docs)}
            if not (current and current.get("category_source") == "manual"):  # the owner's own classification is never overwritten
                cat, why = classify({**row, "readme": readme[2] if readme else ""}, inventory["readme_chars"], structure, len(docs), employers, linked_project=project)
                inventory.update(category=cat, category_reason=why, category_source="auto")
            await repo.github_update(full, head_sha=sha or (current or {}).get("head_sha"), project_slug=project, sync_status="synced", sync_error=None,
                                     last_synced_at=datetime.now().astimezone(), **inventory)
            rep.synced.append(r["name"])
        except RateLimited as e:
            rep.rate_limited_until = e.reset_at
            for r2, row2, ex2 in todo[i:]:  # only repositories that actually need work become pending; unchanged ones stay synced
                if not force and ex2 and ex2["sync_status"] == "synced" and ex2["pushed_at"] == row2["pushed_at"]:
                    rep.unchanged.append(r2["name"])
                    continue
                rep.pending_after_rate_limit.append(r2["name"])
                await repo.github_update(row2["full_name"], sync_status="pending")
            break
        except RepoUnavailable as e:
            await repo.github_update(full, sync_status="unavailable", sync_error=f"HTTP {e.status}")
            rep.unavailable.append(r["name"])
        except Exception as e:  # noqa: BLE001  one broken repository must not stop the rest
            await repo.github_update(full, sync_status="error", sync_error=type(e).__name__)
            rep.errors[r["name"]] = type(e).__name__
            log.warning("github_repo_sync_failed", extra={"repo": full, "error": type(e).__name__})
    rep.requests = client.requests
    return rep
