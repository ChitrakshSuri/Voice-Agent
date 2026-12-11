# Why "Tell me about Chitraksh" answers badly: findings (investigation only; nothing was changed)

## What the database holds (PostgreSQL, live)
| Table | Records | Visibility / review state |
|---|---|---|
| profile | 1 (`main`) | private, unverified. Has name and links; **headline, summary and location are empty** |
| experience | 3 (Prismberry, The Ladder, Dreamable) | all private, unverified |
| education | 1 (ABES, B.Tech) | private, unverified |
| skills | 28 | **11 public, unverified** (inferred from the Voice Agent repo by the original seed), 17 private, unverified (resume) |
| projects | 17 | **1 public, unverified** (`voice-agent`), 16 private, unverified |
| knowledge_documents | 33 | 3 public, unverified (README + 2 docs of this repo), 30 private, unverified |
| github_repos | 52 | all private, unverified |
**No record anywhere is verified.**

## Traced behaviour (real requests, anonymous visitor, Balanced mode)
For all three questions the model called `get_user_profile`, `get_experience_timeline` and `list_projects` (and `get_skills` in two of three; the choice varies between runs).
- `get_user_profile` -> `found: false` (the profile is private). `get_experience_timeline` -> 0 rows. `list_projects` -> 1 row (`voice-agent`). `get_skills` -> 11 rows.
- The answer lists the Voice Agent project and the skills, each labelled "from his project notes / not confirmed".

## Root causes
1. **The "public AND verified" rule is not implemented.** Every public read goes through one function, `_vis()` in `app/knowledge/repository.py`:
   `visibility = 'public' AND verification_status <> 'outdated'`. Nothing requires `verified`. This is consistent everywhere (all 7 tools, the HTTP routes,
   the MCP server, passage search, voice pre-retrieval), so the leak is one policy gap, not a missed filter. It was the original design: unverified public records
   are served and labelled "unverified" (`GROUNDING` in `app/knowledge/prompt.py`: present them as "from his project notes"). The 11 skills and the project are
   public because the first seed marked them so.
2. **The profile is missing content AND not approved.** Even approved, it would only give the name and links.
3. **No introduction path.** The model improvises which tools to call, so results vary (skills sometimes skipped), and it has nothing to say about the person
   because the identity, experience and education records are all private.
4. **Filler text.** For the text channel nothing forbids narrating before a lookup ("I'll pull up his profile"); only voice has a lead-in rule, and the
   pre-tool text is concatenated to the answer without a separator ("...profile.Let me check...").

## Proposed fixes (not applied)
A. One policy switch in `_vis`: for visitor reads require `visibility='public' AND verification_status='verified'` (admin/owner reads unchanged). Effect today: visitors would see
   *nothing* until you approve records, so the assistant would say it has no information yet. That is the intended consequence of your policy; the review queue is the way out.
B. A read-only `get_introduction` tool returning profile + experience + education + skills + featured projects in one call, each section marked available / not available,
   so the model never has to guess which tools to call and can state limits naturally. Featured = projects tagged `featured` (you choose which); no tag, no featured section.
C. Prompt rules for the text channel: no narration before lookups; a third-person introduction of about 3-5 sentences built only from returned fields; say plainly which parts are not available;
   never mention verification status to visitors (all visible records will be verified).
D. Strip text produced in a tool-calling model turn from the streamed answer (it is narration), or add a separator, so answers start cleanly.
E. Tests: a visitor never receives an unverified record from any tool, route or search; introduction with a full, partial and empty record set; no invented fields.

See `docs/content_review_queue.md` for exactly what to approve first.
