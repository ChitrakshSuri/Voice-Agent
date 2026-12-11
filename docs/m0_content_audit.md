# Phase 15 – M0 content audit (read-only)

Nothing was changed in the database. Every statement below comes from a read-only query on 2026-12-11.

## Coverage by section

| Section | Records | Visibility / verification | Gaps |
|---|---|---|---|
| Profile | 1 | public / verified | `summary` empty, `location` empty. Contact is private (`contact_public=false`), correct. Links: GitHub, LinkedIn, portfolio. |
| Biography | none | – | There is no biography record or document. The introduction is assembled from headline + roles + projects. |
| Experience | 3 (Prismberry, The Ladder, Dreamable) | public / verified | Overlap Jun–Aug 2025 (Dreamable internship vs The Ladder) is handled by the merged-months calculation. Prismberry is current (no end date). |
| Education | 1 (ABES, B.Tech CS, 2022–2026) | public / verified | No description, no grade (do not invent). |
| Certifications | 0 rows | – | Table exists and the service has a `certifications` intent, but there is **no agent tool**, so the assistant can never answer certification questions. |
| Research | 1 document (IEEE SCEECS 2026) | public / verified | Two sentences. No abstract, authors or DOI-style citation beyond the IEEE link. |
| Projects | 18 | all public / verified | 2 have no summary (`my-portfolio-2025`, `pathfinding-visualizer-ts`). 14 are summarised from GitHub text and flagged "inferred from the repository, unverified" in `source`, but are verified by owner decision. |
| Skills | 169 | public / verified | 21 category labels, with near-duplicates: `tool`/`tools`, `language`/`programming languages`, `database`/`databases`/`vector database`, `framework`/`llm frameworks`, `ai`/`genai`, plus `concept`. |
| GitHub records | 52 | 51 public / verified, 1 fork private | 31 repos have no project record (learning, practice, coursework). |
| Professional interests | no storage | – | The schema has no place for interests, so they need a new field or section. |

## Findings that need your decision

1. **AutoPresence (public project and README).** It automates clock-in and clock-out on Keka, the HR attendance system, at random times "to avoid hitting the exact same second every day". A recruiter or employer reading this can see it as attendance falsification. It is currently public and verified, so the assistant can describe it.
2. **Your personal email is inside public README chunks** (documents 18, 25, 33; a placeholder in 61). The profile contact is private on purpose, but a visitor question can retrieve those chunks. The backend should redact emails and phone numbers in visitor output unless `contact_public` is true.
3. **Repos that look employer- or institution-related and are public and verified**: `YES-Internship-Work`, `abes-backend`, `ecowiser-project`, `ecowiser-notes-project`. They have no project record, but the assistant can state their names and descriptions. I can't tell whether they contain employer material.
4. **Employer text**: The Ladder says "enterprise clients" (no client names). Prismberry describes AgentIQ's architecture in detail ("production databases", Keycloak, Helm, AWS EKS). You approved this earlier. No client names, internal URLs or credentials were found in public chunks.
5. **Public engineering docs**: documents 3 and 4 (voice-agent audit and latency investigation) are public. They describe your own project's internals, with no secrets found.
6. **Secret scan**: no API keys or tokens in public chunks (checked patterns for `sk-`, `ghp_`, AWS keys and JWTs).

## Missing content (will not be invented)

Profile summary, location, a biography paragraph, certifications, interests, a photo, and a résumé link. The résumé file is named `Chitraksh Suri Resume.pdf` in sources, but it is not hosted anywhere the assistant can link to.

## Design notes for the later admin interface (decision 9)

The write path already goes through one repository layer and one filter (`_vis`). To let an admin UI manage content later without editing the database directly:
- Add a small service layer, `ContentAdmin`, to `app/knowledge`, with create, update, publish, unpublish and verify operations.
- Make every change append to an audit table (who, what, before and after).
- Protect the routes with the admin token under `/api/knowledge/admin/*`.
- Keep the visitor read paths untouched.

This is a design note only, and M1 builds none of it.
