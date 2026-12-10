# Adding your information

Nothing here needs a code change. Two ways:

1. **Seed files** (`knowledge/data/*.toml`): projects, experience, skills, education, certifications, profile, and the list
   of documents to ingest. Copy `knowledge/examples/template.toml`, fill in real information, run
   `docker compose exec app python -m app.knowledge.cli seed`. Re-running updates entries, never duplicates them.
2. **Documents**: `docker compose exec app python -m app.knowledge.cli ingest FILE.md FILE.pdf --public --verified --project my-project`
   or `POST /api/knowledge/ingest` (needs `KNOWLEDGE_ADMIN_TOKEN`).

## Rules

* **Private by default.** Nothing is visible to visitors unless it says `visibility = "public"` (seed entries),
  `visibility: public` (document front matter) or `--public` (CLI). Public ingestion is refused if the text looks like it contains
  a credential or private key.
* **verification**: `verified` (you confirmed it), `unverified` (default; the assistant says "according to his notes"),
  `outdated` (never shown to anyone, so an old fact cannot contradict the new one).
* Exact questions (how many projects, years of experience, which projects use X) are answered from the tables, so keep
  `technologies` lists accurate. Descriptive questions use the documents.

## Document front matter (optional)

```
---
title: AgentIQ architecture
kind: architecture        # readme | architecture | achievement | learning | resume | github | document
project: agentiq          # the project slug this document belongs to
visibility: public
verification: verified
---
```

Documents are identified by their path (`source_uri`): re-ingesting the same path replaces the old text; unchanged files are skipped.
