"""GitHub inventory: classify repositories, group the ones that belong together, propose project records, audit completeness.

Everything here is deterministic and rule-based (no LLM, no network), so the same data always gives the same answer and every
decision carries its evidence. The rules are deliberately conservative:
* A repository is NOT assumed to be a project. `major_personal_project` needs real evidence (substantial README, enough files,
  and a demo, stars, manifests, tests or docs).
* A fork is always `fork` and is never described as his own work.
* `professional_project` is never assigned automatically: repository authorship does not prove professional ownership. A repository
  that mentions one of his employers is only flagged for manual review.
* Anything created from a repository stays PRIVATE and UNVERIFIED until the owner approves it."""
import json
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

from app.knowledge.safety import sanitize

CATEGORIES = ("major_personal_project", "professional_project", "experiment", "learning", "fork", "archived_or_inactive", "incomplete", "unknown")
LABELS = {"major_personal_project": "Major personal project", "professional_project": "Professional project", "experiment": "Experiment / prototype",
          "learning": "Learning / tutorial", "fork": "Fork", "archived_or_inactive": "Archived or inactive", "incomplete": "Incomplete", "unknown": "Unclassified"}

MANIFESTS = {"package.json", "requirements.txt", "pyproject.toml", "setup.py", "pipfile", "go.mod", "cargo.toml", "pom.xml", "build.gradle",
             "gemfile", "composer.json", "dockerfile", "docker-compose.yml", "docker-compose.yaml", "makefile", "vercel.json", "render.yaml",
             "netlify.toml", "tsconfig.json", "vite.config.js", "vite.config.ts", "next.config.js", "manage.py", "app.py", "main.py", "index.html"}
LEARNING = re.compile(r"\b(tutorials?|course|courses|learning|learn|practice|exercises?|assignments?|bootcamp|leetcode|dsa|algorithms?|notes|study|"
                      r"workshop|hackerrank|codeforces|cheat-?sheet|hello[- ]world|udemy|coursera|homework|lab \d+|week[- ]?\d+)\b", re.I)
EXPERIMENT = re.compile(r"\b(test|tests|testing|poc|prototype|experiment|experiments|playground|sandbox|trial|scratch|temp|tmp|sample|boilerplate|starter|template)\b", re.I)
# Framework template READMEs say nothing about the project itself, so they are not evidence that it is documented.
BOILERPLATE = re.compile(r"bootstrapped with\s+\[?`?(create react app|create-next-app|vite)|getting started with create react app|this template provides a minimal setup to get react working in vite"
                         r"|this project was generated with \[?angular cli|this is a \[?next\.js\]?.{0,60}bootstrapped with|^#?\s*expo (app|template)", re.I | re.S)
EXPERIMENT_DESC = re.compile(r"\b(prototype|proof of concept|poc|experiment|experimental|playground|sandbox|scratch|demo)\b", re.I)  # words in a DESCRIPTION: "unit testing" is not an experiment
INACTIVE_AFTER = timedelta(days=730)
RECENT = timedelta(days=183)
SUFFIX = {"frontend", "backend", "front", "back", "api", "ui", "client", "server", "web", "app", "v1", "v2", "v3", "old", "new", "final", "copy",
          "clone", "docs", "service", "core", "sdk", "cli"}


TEMPLATE_MAX_CHARS = 4000  # a framework-template README is a few KB; a longer file that merely starts with the template line has real content after it


def is_template_only(text: str) -> bool:
    """A README that is only framework boilerplate (Create React App / Vite / Next): it describes the framework, not the project, and repeats verbatim
    across repositories. The classifier already counts it as zero documentation; ingestion and the dedup report use this same rule."""
    t = text or ""
    return bool(t.strip()) and len(t) <= TEMPLATE_MAX_CHARS and bool(BOILERPLATE.search(t[:1500]))


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _words(s: str) -> str:
    return re.sub(r"[-_.]+", " ", s)


def structure_from_tree(tree: list[dict], truncated: bool = False) -> dict:
    """A compact, content-free summary of a repository tree: enough to tell a real project from an empty or one-file repository."""
    blobs = [t for t in tree if t.get("type") == "blob"]
    exts: dict[str, int] = {}
    manifests: set[str] = set()
    for t in blobs:
        path = t["path"]
        base = path.rsplit("/", 1)[-1]
        if base.lower() in MANIFESTS and path.count("/") <= 2:
            manifests.add(path)
        if "." in base:
            e = base.rsplit(".", 1)[-1].lower()
            if e not in ("md", "txt", "json", "lock", "png", "jpg", "jpeg", "gif", "svg", "ico", "gitignore"):
                exts[e] = exts.get(e, 0) + 1
    lower = [t["path"].lower() for t in blobs]
    return {"files": len(blobs), "top_level": sorted({t["path"].split("/")[0] for t in tree})[:40], "manifests": sorted(manifests)[:20],
            "extensions": dict(sorted(exts.items(), key=lambda kv: -kv[1])[:8]),
            "tests": any(p.startswith(("test", "tests/", "__tests__/")) or "/tests/" in p or "/test/" in p or "_test." in p or ".test." in p or ".spec." in p for p in lower),
            "ci": any(p.startswith(".github/workflows/") for p in lower), "truncated": truncated}


def _age(ts: datetime | None, now: datetime) -> timedelta | None:
    return None if ts is None else now - ts


def classify(repo: dict, readme_chars: int, structure: dict | None, doc_count: int, employers: list[str] | None = None,
             now: datetime | None = None, linked_project: str | None = None) -> tuple[str, str]:
    """(category, reason). `repo` is a repo_row() dict (optionally with a 'readme' text). The reason lists the evidence used."""
    now = now or datetime.now(timezone.utc)
    st = structure or {}
    boilerplate = bool(BOILERPLATE.search((repo.get("readme") or "")[:600]))
    if boilerplate:  # a template README is not documentation of this project
        readme_chars = 0
    files = st.get("files")
    name, desc = _words(repo.get("name") or ""), repo.get("description") or ""
    label = " ".join([name, desc, " ".join(repo.get("topics") or [])])
    evidence = []
    if repo.get("homepage"):
        evidence.append("has a homepage/demo link")
    if (repo.get("stars") or 0) > 0:
        evidence.append(f"{repo['stars']} star(s)")
    if st.get("manifests"):
        evidence.append("build/runtime manifest present")
    if readme_chars >= 1500:
        evidence.append("substantial README")
    if st.get("tests"):
        evidence.append("has tests")
    if st.get("ci"):
        evidence.append("has CI")
    if doc_count:
        evidence.append(f"{doc_count} documentation file(s)")
    flags = ["README is framework boilerplate, not documentation of the project"] if boilerplate else []
    hay = f"{desc}\n{repo.get('readme') or ''}".lower()
    for e in employers or []:
        key = e.lower().replace("technologies", "").strip()
        if len(key) >= 4 and key in hay:
            flags.append(f"mentions '{e}': ownership is not inferred from authorship, review before describing it as professional work")
            break
    pushed = repo.get("pushed_at")
    idle = _age(pushed, now)

    def done(cat: str, why: str) -> tuple[str, str]:
        return cat, "; ".join([why, *flags])

    if repo.get("is_fork"):
        return done("fork", "forked from another repository; not described as his own work")
    if (repo.get("name") or "").lower() == (repo.get("full_name") or "/").split("/")[0].lower():
        return done("unknown", "GitHub profile README repository (not a project)")
    if linked_project:  # the owner's own records already treat this repository as a project: that outweighs name keywords
        return done("major_personal_project", f"matches the existing project record '{linked_project}'")
    if repo.get("archived"):
        return done("archived_or_inactive", "archived on GitHub")
    if files == 0:
        return done("incomplete", "the repository is empty")
    if LEARNING.search(label):
        return done("learning", "name, description or topics indicate a tutorial, course or practice repository")
    if EXPERIMENT.search(_words(repo.get("name") or "")) or (EXPERIMENT_DESC.search(desc) and readme_chars < 600):
        return done("experiment", "name or description indicates a demo, test or prototype")
    if files is not None and files >= 8 and readme_chars >= 600 and evidence:
        return done("major_personal_project", f"{files} files, a {readme_chars}-character README, " + ", ".join(evidence))
    if files is not None and files >= 20 and repo.get("homepage"):  # deployed, with a real codebase: a project even if its README is a template
        return done("major_personal_project", f"{files} files and a live demo link ({repo['homepage']})" + (", README is only a template" if boilerplate else ""))
    if files is not None and files >= 4 and readme_chars >= 2500 and (st.get("manifests") or repo.get("homepage") or (repo.get("stars") or 0) > 0):
        return done("major_personal_project", f"compact repository ({files} files) with a detailed {readme_chars}-character README and " + ", ".join(evidence))
    if files is not None and files >= 8 and readme_chars < 200 and not desc:
        why = f"{files} files but almost no documentation"
        return done("archived_or_inactive" if idle and idle > INACTIVE_AFTER else "incomplete", why)
    if idle and idle > INACTIVE_AFTER:
        return done("archived_or_inactive", f"no push since {pushed:%Y-%m}")
    if files is not None and files <= 3 and readme_chars < 300:
        return done("incomplete", f"only {files} file(s) and a short README")
    if files is None:
        return done("unknown", "the repository has not been inspected yet")
    return done("unknown", f"{files} files, {readme_chars}-character README: not enough evidence to call it a project" + (f" ({', '.join(evidence)})" if evidence else ""))


# ---------------------------------------------------------------- grouping
def _stem(name: str) -> str:
    toks = [t for t in re.split(r"[-_.\s]+", name.lower()) if t]
    kept = [t for t in toks if t not in SUFFIX]
    return _norm("".join(kept or toks))


def group_repos(rows: list[dict]) -> list[list[dict]]:
    """Repositories that belong to the same larger project (frontend/backend pairs, copies, v2s, the same demo URL)."""
    groups: list[list[dict]] = []
    for r in rows:
        stem, home = _stem(r["name"]), (r.get("homepage") or "").rstrip("/").lower()
        for g in groups:
            if any(len(stem) >= 4 and (stem == _stem(o["name"]) or (len(_stem(o["name"])) >= 4 and (stem.startswith(_stem(o["name"])) or _stem(o["name"]).startswith(stem))))
                   or (home and home == (o.get("homepage") or "").rstrip("/").lower()) for o in g):
                g.append(r)
                break
        else:
            groups.append([r])
    return groups


def _first_paragraph(text: str, limit: int = 240) -> str:
    text = re.sub(r"<[^>]+>|!\[[^\]]*\]\([^)]*\)|\[([^\]]*)\]\([^)]*\)", lambda m: m.group(1) or "", text)
    for block in re.split(r"\n\s*\n", text):
        line = " ".join(l.strip() for l in block.splitlines() if l.strip() and not l.lstrip().startswith(("#", "```", "|", "---", "===", "-", "*", ">")))
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) >= 40 and not BOILERPLATE.search(line):  # template text describes the framework, not the project
            clean, removed = sanitize(line[:limit])
            if not removed:  # a paragraph that reads like an instruction is not a description
                return clean.strip()
    return ""


def _title(name: str) -> str:
    return " ".join(w if w.isupper() else w.capitalize() for w in re.split(r"[-_.]+", name) if w)


def propose_project(repo: dict, readme: str | None, now: datetime | None = None) -> dict:
    """A PRIVATE, UNVERIFIED structured project record built only from what the repository itself says."""
    now = now or datetime.now(timezone.utc)
    pushed = repo.get("pushed_at")
    summary = (repo.get("description") or "").strip() or _first_paragraph(readme or "")
    tech = list(dict.fromkeys([t for t in [repo.get("language"), *(repo.get("topics") or [])] if t]))
    started: date | None = repo["created_at_gh"].date() if repo.get("created_at_gh") else None
    return {"slug": re.sub(r"[^a-z0-9]+", "-", repo["name"].lower()).strip("-"), "name": _title(repo["name"]),
            "summary": sanitize(summary)[0][:400] or None, "repo_url": repo["url"], "demo_url": repo.get("homepage") or None,
            "status": "active" if pushed and now - pushed <= RECENT else "inactive", "started_on": started,
            "technologies": tech, "tags": list(repo.get("topics") or []),
            "source": f"github: {repo['full_name']} (inferred from the repository, unverified)",
            "visibility": "private", "verification_status": "unverified"}


# ---------------------------------------------------------------- audit
async def build_audit(repo: Any) -> dict:
    """The completeness report. Reads only the database (run github-sync first)."""
    rows = await repo.github_repos(public_only=False, include_excluded=True)
    projects = await repo.projects(public_only=False)
    by_slug = {p["slug"]: p for p in projects}
    linked = {r["full_name"]: r["project_slug"] for r in rows if r["project_slug"]}
    docs = await repo._fetch("SELECT split_part(source_uri, '/', 1) || '/' || split_part(source_uri, '/', 2) AS rid, count(*) AS n FROM knowledge_documents "
                             "WHERE source_uri LIKE 'github:%' GROUP BY 1")
    indexed = {d["rid"].removeprefix("github:") for d in docs}
    cats: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for r in rows:
        cats.setdefault(r["category"] or "unknown", []).append(r)
    review, missing_docs = [], []
    for r in rows:
        why = []
        if r["sync_status"] != "synced" and not r["excluded"] and not (r["is_fork"] and r["category"] == "fork"):
            why.append(f"sync status is {r['sync_status']}")
        if (r["category"] or "unknown") == "unknown" and not (r["category_reason"] or "").startswith("GitHub profile"):
            why.append("could not be classified from the evidence")
        if r["category_reason"] and "mentions '" in r["category_reason"]:
            why.append("mentions an employer; ownership must be confirmed by you")
        if r["category"] == "major_personal_project" and not r["project_slug"]:
            why.append("looks like a project but has no project record yet")
        if why:
            review.append({"repo": r["full_name"], "why": why})
        if not r["is_fork"] and r["sync_status"] == "synced" and not (r["readme_chars"] or 0):
            missing_docs.append(r["full_name"])
    groups = [[x["full_name"] for x in g] for g in group_repos([r for r in rows if not r["is_fork"]]) if len(g) > 1]
    gh_urls = {r["url"].lower().rstrip("/") for r in rows}
    not_on_github = [{"slug": p["slug"], "name": p["name"], "source": p["source"], "repo_url": p["repo_url"]} for p in projects
                     if not any(g["project_slug"] == p["slug"] for g in rows) and (p["repo_url"] or "").lower().rstrip("/") not in gh_urls]
    mapping = [{"repo": r["full_name"], "category": r["category"], "project": r["project_slug"],
                "project_visibility": by_slug[r["project_slug"]]["visibility"] if r["project_slug"] in by_slug else None,
                "documents_indexed": r["full_name"] in indexed, "review": f"{r['visibility']}/{r['verification_status']}"} for r in rows]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "totals": {"public_repositories": len(rows), "synced": sum(r["sync_status"] == "synced" for r in rows),
                   "pending": sum(r["sync_status"] == "pending" for r in rows), "unavailable_or_error": sum(r["sync_status"] in ("unavailable", "error") for r in rows),
                   "excluded": sum(bool(r["excluded"]) for r in rows), "repositories_with_indexed_documents": len(indexed),
                   "forks": len(cats["fork"]), "by_category": {c: len(v) for c, v in cats.items() if v}},
        "portfolio_projects_identified": [r["full_name"] for r in cats["major_personal_project"]],
        "experiments": [r["full_name"] for r in cats["experiment"]], "learning": [r["full_name"] for r in cats["learning"]],
        "forks": [r["full_name"] for r in cats["fork"]],
        "existing_project_records": [{"slug": p["slug"], "name": p["name"], "visibility": p["visibility"], "verification": p["verification_status"],
                                      "repos": [f for f, s in linked.items() if s == p["slug"]]} for p in projects],
        "related_repositories": groups, "missing_documentation": missing_docs, "needs_manual_review": review,
        "projects_not_found_on_github": not_on_github, "mapping": mapping,
    }


def render_markdown(a: dict) -> str:
    t = a["totals"]
    out = ["# GitHub knowledge completeness audit", "", f"Generated {a['generated_at']}. Public repositories only. Everything derived from a repository is private and unverified until approved.", "",
           "## Totals", ""]
    out += [f"- Public repositories discovered: **{t['public_repositories']}**", f"- Synced (README/docs indexed): {t['synced']}; pending: {t['pending']}; unavailable/error: {t['unavailable_or_error']}; excluded: {t['excluded']}",
            f"- Repositories with indexed documents: {t['repositories_with_indexed_documents']}", f"- Forks (identified, not described as his work): {t['forks']}",
            "- By category: " + ", ".join(f"{LABELS.get(k, k)} {v}" for k, v in t["by_category"].items()), ""]

    def lst(title: str, items: list, fmt=lambda x: f"- {x}") -> None:
        out.extend([f"## {title} ({len(items)})", ""] + ([fmt(i) for i in items] or ["- none"]) + [""])
    lst("Portfolio projects identified from GitHub", a["portfolio_projects_identified"])
    lst("Existing project records", a["existing_project_records"], lambda p: f"- {p['name']} (`{p['slug']}`, {p['visibility']}/{p['verification']}) repos: {', '.join(p['repos']) or 'none linked'}")
    lst("Related repositories (probably one project)", a["related_repositories"], lambda g: "- " + ", ".join(g))
    lst("Experiments and prototypes", a["experiments"])
    lst("Learning repositories", a["learning"])
    lst("Forks", a["forks"])
    lst("Missing documentation (no README)", a["missing_documentation"])
    lst("Needs manual review", a["needs_manual_review"], lambda x: f"- {x['repo']}: {'; '.join(x['why'])}")
    lst("Projects in the knowledge base with no repository on GitHub", a["projects_not_found_on_github"], lambda p: f"- {p['name']} (`{p['slug']}`) from {p['source']}")
    out += ["## Repository to project mapping", "", "| Repository | Category | Project record | Docs indexed | Review state |", "|---|---|---|---|---|"]
    out += [f"| {m['repo']} | {LABELS.get(m['category'] or 'unknown')} | {m['project'] or '-'} | {'yes' if m['documents_indexed'] else 'no'} | {m['review']} |" for m in a["mapping"]]
    return "\n".join(out) + "\n"


async def create_project_records(repo: Any, *, apply: bool) -> list[dict]:
    """For every major personal project not yet linked to a project record: create a PRIVATE, UNVERIFIED record and link the repository.
    A repository that matches an existing record (by repo_url or name) is only linked, never overwriting that record. Related repositories
    (frontend/backend, copies) attach to the one project. With apply=False nothing is written."""
    rows = [r for r in await repo.github_repos(public_only=False) if not r["is_fork"]]
    existing = await repo.projects(public_only=False)
    out = []
    for g in group_repos(rows):
        main = next((r for r in g if r["category"] == "major_personal_project"), None)
        if main is None:
            continue
        match = next((p for p in existing if (p["repo_url"] or "").lower().rstrip("/") in {x["url"].lower().rstrip("/") for x in g}
                      or _norm(p["slug"]) in {_norm(x["name"]) for x in g} or _norm(p["name"]) in {_norm(x["name"]) for x in g}), None)
        action = {"repos": [x["full_name"] for x in g]}
        if match:
            action.update(project=match["slug"], action="link existing" if not all(x["project_slug"] == match["slug"] for x in g) else "already linked")
        else:
            readme_doc = await repo._fetch("SELECT c.content FROM knowledge_chunks c JOIN knowledge_documents d ON d.id = c.document_id "
                                           "WHERE d.source_uri = $1 ORDER BY c.ordinal LIMIT 2", f"github:{main['full_name']}/README.md")
            prop = propose_project(main, "\n\n".join(c["content"] for c in readme_doc))
            action.update(project=prop["slug"], action="create private unverified record", record={k: v for k, v in prop.items() if k != "source"})
            if apply:
                await repo.upsert("projects", ["slug"], prop, keep_review_state=True)
        if apply:
            for x in g:
                if x["project_slug"] != action["project"]:
                    await repo.github_update(x["full_name"], project_slug=action["project"])
            # documents of these repositories belong to the project (searchable per project once approved)
            for x in g:
                await repo.set_documents_project(f"github:{x['full_name']}/", action["project"])
        out.append(action)
    return out


async def reclassify(repo: Any) -> dict[str, tuple[str, str]]:
    """Recompute categories from stored data only (no network): structure, README size and text, employers, linked project.
    A category the owner set by hand (category_source = 'manual') is never touched."""
    employers = [e["company"] for e in await repo.experience(public_only=False)]
    changed: dict[str, tuple[str, str]] = {}
    for r in await repo.github_repos(public_only=False, include_excluded=True):
        if r["category_source"] == "manual" or r["excluded"]:
            continue
        st = json.loads(r["structure"]) if isinstance(r["structure"], str) else r["structure"]
        chunks = await repo._fetch("SELECT c.content FROM knowledge_chunks c JOIN knowledge_documents d ON d.id = c.document_id "
                                   "WHERE d.source_uri = $1 ORDER BY c.ordinal LIMIT 3", f"github:{r['full_name']}/README.md")
        row = {**r, "readme": "\n".join(c["content"] for c in chunks), "pushed_at": r["pushed_at"]}
        cat, why = classify(row, r["readme_chars"] or 0, st, r["doc_count"] or 0, employers, linked_project=r["project_slug"])
        if (cat, why) != (r["category"], r["category_reason"]):
            await repo.github_update(r["full_name"], category=cat, category_reason=why, category_source="auto")
            changed[r["full_name"]] = (cat, why)
    return changed
