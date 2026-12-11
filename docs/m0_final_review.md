# Phase 15 · M0 final review report (for your approval)

**Status: PROPOSAL ONLY.** Nothing in this report has been applied. The database, source files, knowledge records and git are untouched. Every change below needs your explicit approval first.

How to read it: each change shows the **current value → proposed value**. "New column" means a schema change that would ship with M1's migration. Nothing is verified automatically. Each row says what status it gets **if you approve it**.

Evidence limits, stated plainly:
- I could not see the certificate screenshot you mention. Only text came through, so the certificate is recorded as **owner-attested**.
- I did not fetch your avatar URL or the Udemy link (you asked me not to download anything), so I haven't confirmed that either one resolves.
- Corrections to my earlier audit: there are **18** project records (not 19), and the three-way near-duplicate skill categories are listed in section 9.

**Where your 14 required items are:** 1 profile and biography → §1 · 2 contact → §2 · 3 image → §3 · 4 experience → §5 · 5 featured and 6 archived projects → §6 · 7 AgentIQ → §7 · 8 AutoPresence → §8 · 9 skills → §9 · 10 education and certifications → §5 · 11 research and interests → §10 · 12 change list → §11 · 13 private records → §12 · 14 unresolved questions → §14.

---

## 1. Public profile and biography

**Profile row (id 1), currently public / verified.**

| Field | Current | Proposed |
|---|---|---|
| headline | AI Engineer \| Generative AI \| Agentic AI \| Backend Engineering \| LLMs \| RAG \| Python \| FastAPI \| LangGraph \| MCP | Software Engineer · Generative AI, Agentic AI & Backend Engineering |
| summary | *(empty)* | see below |
| location | *(empty)* | Noida, India |
| availability (new column) | – | Open to opportunities worldwide, including remote. |
| roles_sought (new column) | – | Generative AI Engineer · AI Engineer · Agentic AI Engineer · LLM Engineer · Applied AI Engineer · Python Backend Engineer (AI-focused) |
| source | resume: Chitraksh Suri Resume.pdf | resume: Chitraksh Suri Resume.pdf; owner-provided About Me (2026-12) |

The headline you chose earlier was keyword-heavy; the new one follows your latest wording. Say if you want the old one back.

**Proposed summary** (your own wording, lightly condensed; depth preserved in the biography document below):

> Chitraksh Suri is a Software Engineer specialising in Generative AI, Backend Engineering and Agentic AI systems, based in Noida, India. He graduated with a B.Tech in Computer Science from ABES Engineering College, Ghaziabad, in May 2026, and currently works at Prismberry Technologies. He builds intelligent software that combines large language models, machine learning, backend engineering and autonomous agents, and focuses on understanding how these systems work internally: designing their architecture, integrating tools, improving reliability and deploying them as usable applications. He is open to opportunities worldwide, including remote roles.

**Biography document (new knowledge document, kind `biography`, one document).** It would use your About Me text in your own words with these sections only: the introduction, *Professional Experience and Engineering Focus*, *What Interests Me*, *Beyond Engineering*, and *What I'm Looking For* (including your philosophy). I would **leave out** *Selected Projects*, *Technical Skills* and the contact lines, because those live in the project, skill and contact records. This avoids duplicate answers and stale copies. It needs an ingest after approval, which I have not run. The text would be stored in first person as you wrote it, and the assistant already rephrases into third person.

Not claimed anywhere: years of experience beyond what the dates compute (currently 1 year 5 months full-time), team sizes, metrics or employer-internal detail.

## 2. Public contact section

`contact_public`: **false → true.** The record already holds the email and phone, so no value changes, only the flag. (The flag is all-or-nothing, so email and phone are published together, as you approved.)

| Item | Proposed rendering |
|---|---|
| Email | [chitrakshsuri2005@gmail.com](mailto:chitrakshsuri2005@gmail.com) |
| Phone | [+91 6230020604](tel:+916230020604) |
| Portfolio | [https://www.chitrakshsuri.in/](https://www.chitrakshsuri.in/) |
| GitHub | [https://github.com/ChitrakshSuri](https://github.com/ChitrakshSuri) |
| LinkedIn | [https://www.linkedin.com/in/chitraksh-suri/](https://www.linkedin.com/in/chitraksh-suri/) |

**Stale and conflicting contact data found**

- The profile record's LinkedIn is `https://linkedin.com/in/chitrakshsuri` (no hyphen), which is different from the one you approved. **Proposed fix:** `links.linkedin` → `https://www.linkedin.com/in/chitraksh-suri/`, and `links.portfolio` → `https://www.chitrakshsuri.in/` (adds the trailing slash).
- Public README chunks use **four spellings** of LinkedIn, so the assistant could quote a wrong link:
  - `…/in/chitrakshsuri` in documents 18 (portfolio), 23 (My-GPT), 25 (profile README), 33 (medical chatbot) and 61 (multi-source RAG)
  - `…/in/chitraksh-suri` in 62 (matches the approved one)
- Email: documents 18, 25 and 33 contain `chitrakshsuri2005@gmail.com`, which matches the approved address, so nothing to fix there once contact is public. Document 61 contains the placeholder `chitraksh.suri@example.com`, which is stale and misleading.
- **No phone number, address, date of birth or ID number appears in any public chunk.** I scanned for them.

**Proposed handling:** those README documents are synced from GitHub, so editing them would be undone on the next sync. In M1 I would add a small output normaliser that applies to every visitor response: it rewrites known stale LinkedIn variants to the approved URL, drops placeholder emails such as `example.com`, and never returns an email or phone other than the approved ones. It would run in tests against these exact chunks.

## 3. Profile image

New column `photo_url`: *(none)* → `https://avatars.githubusercontent.com/u/136448119?v=4`. It would only be linked and never downloaded or copied. Status on approval: public / verified. Note: it's a third-party host, so the site's content-security policy must allow `avatars.githubusercontent.com` for images, and I haven't checked that the URL loads.

## 4. Résumé

Nothing proposed. A `resume_url` column will exist and stay empty until you give me the URL or file. I'll show it to you before publishing. The existing source label "resume: Chitraksh Suri Resume.pdf" is only a provenance note and isn't a link.

## 5. Work experience, education, certifications

**Experience (3 records, all public / verified).** I propose **no change** to the descriptions, which already match your About Me. One decision is needed on employer detail (see AgentIQ, section 7). For reference:
- **Prismberry Technologies**, Software Engineer (Gen AI / Backend), Noida, full-time, Feb 2026 to present
- **The Ladder**, AI Automation Engineer, Gurugram (hybrid), full-time, Jul 2025 to Jan 2026
- **Dreamable Inc.**, AI Agent Intern, remote, internship, Jun to Aug 2025

**Education (1 record, public / verified).**

| Field | Current | Proposed |
|---|---|---|
| description | *(empty)* | Bachelor of Technology in Computer Science. Graduated May 2026. |

Dates stay 2022 to 2026. No grade or other detail is added.

**Certifications.** The table currently holds **0 records**, and I found no other certification mentioned anywhere in the database, the seed files or the docs (only an empty template). So there are **no existing records to confirm**. If you have others, send them and I'll add them to this review, never as verified by default.

Proposed new record (the table has no columns for credential ID, instructors or duration, so M1's migration adds `credential_id text` and `details jsonb`):

| Field | Proposed |
|---|---|
| name | FastAPI - The Complete Course 2026 (Beginner + Advanced) |
| issuer | Udemy |
| issued_on | 2026-04-15 |
| credential_id | UC-ea0f9b73-04f3-4db4-9cf4-090d2aadf05b |
| credential_url | https://ude.my/UC-ea0f9b73-04f3-4db4-9cf4-090d2aadf05b |
| details | instructors: Eric Roby, Chad Darby; duration: 21.5 hours |
| source | owner-provided certificate (screenshot not visible to the assistant) |
| visibility / verification | public / **verified by owner attestation** (I cannot check Udemy) |

Also needed: the agent currently has **no certifications tool**, so it could not answer questions about this record. M1 adds one.

## 6. Featured and archived projects

### Rules I applied

I judged each project on technical value and relevance, not age alone. Examples: a 2025 LangGraph project is not "old", while a 2024 course exercise is educational even if it ran. Where I could not see the contents (no description, no README) I say "unknown" instead of guessing.

### Project records (18): proposed category, origin and text

M1 would add two columns to `projects`: `category` (featured, other, archive) and `origin` (personal, employer, academic), so employer work is clearly distinguished. The existing `featured` tag stays for backward compatibility.

| Project | Current tags | Proposed category | Proposed origin |
|---|---|---|---|
| AgentIQ | …, featured | **featured** | **employer** (Prismberry Technologies) |
| GPT Anatomy | …, featured | **featured** | personal |
| MeetMind | …, featured | **featured** | personal |
| Voice Agent | …, featured | **featured** | personal |
| Qwen Indian Automotive Fine-Tuning | …, featured | **featured** | personal |
| Portfolio · AI Avatar Agent (LiveKit/Tavus) · Agentic Blog Writer · Final-Year Mental-Health Project · AI Medical Chatbot · Production AI Support Agent · n8n Creator Voice Model · AutoPresence | – | other | personal (final-year project: academic) |
| RAG Multi-Source (LangChain) · Airline Demand Tracker · Realtime Device Tracker · Pathfinding Visualizer · My Portfolio 2025 | – | archive | personal |

The Pathfinding Visualizer and My Portfolio 2025 have no summary today. I would not write one (nothing in the repo is described), so they stay summary-less.

### Proposed featured-project text (taken from your About Me; connected facts already on file are kept)

| Project | Current summary | Proposed summary (description column gets your full About Me text for that project) | repo_url / demo_url |
|---|---|---|---|
| **GPT Anatomy** | A 10.8M-parameter GPT-style language model built from scratch in PyTorch, with a 3D visualizer of attention and feed-forward values. | *unchanged (already matches)* | unchanged: My-GPT · gpt-anatomy.onrender.com |
| **MeetMind** | AI meeting assistant with agentic Jira integration: a LangGraph agent joins Meet or Zoom, transcribes, and drafts Jira tickets for human review. | *unchanged* | unchanged |
| **Voice Agent** | A production-style real-time voice assistant built from scratch in Python without Vapi, Pipecat or LiveKit. | *unchanged* | repo_url: *(empty)* → `https://github.com/ChitrakshSuri/Voice-Agent` |
| **Qwen Fine-Tuning** | Fine-tuning Qwen3.5-0.8B on Indian automotive data using LoRA and Unsloth. | *unchanged* | unchanged |
| **AgentIQ** | Enterprise Gen AI agent platform for natural-language querying of production databases, built at Prismberry Technologies. | see section 7 | none (employer code is private; stays empty) |

One claim needs your confirmation. Your text says the Qwen project used **Hugging Face Transformers and TRL**. The public README mentions Transformers, LoRA and Unsloth but **never TRL**. TRL is already in your approved skills list, so I am not removing anything. The project text would say "Hugging Face Transformers, LoRA, Unsloth" plus TRL only if you confirm it.

### Complete inventory (52 repositories, including 1 private fork)

Sorted featured, then other, then archive, newest first inside each. "Status" means *active*, *completed*, *outdated* (superseded or course-level), *incomplete* or *unknown* (not enough information). Visibility: nothing is deleted. "PRIVATE" only withholds a record from visitors.

| Repository | Lang | Existing GitHub description | Last push | Status | Proposed category | Reason | Now → recommended visibility |
|---|---|---|---|---|---|---|---|
| Voice-Agent | Python | - | 2026-12-10 | active | **featured** | Flagship personal project; real-time voice pipeline built from scratch; pushed daily. | public/verified → public |
| qwen-indian-automotive-finetuning | Jupyter Notebook | Fine-tuning Qwen3.5-0.8B on Indian automotive data using LoRA and Unsl | 2026-12-05 | completed | **featured** | LoRA fine-tune with published adapter; shows the fine-tuning interest. | public/verified → public |
| meetmind | Python | Turn meetings into Jira tickets automatically — with AI validation and | 2026-10-20 | completed | **featured** | Agentic LangGraph app with human-in-the-loop Jira drafting and live demo. | public/verified → public |
| My-GPT | JavaScript | A small GPT (10.8M parameters) built from scratch in PyTorch, with a p | 2026-10-20 | completed | **featured** | GPT built from scratch with 3D visualizer and live demo; strong signal of fundamentals. | public/verified → public |
| portfolio | TypeScript | - | 2026-12-07 | active | **other** | Current personal portfolio (the site that hosts the widget). | public/verified → public |
| AI-Avatar-Agent-with-LiveKit-Tavus-Working | Jupyter Notebook | Conversational AI agent with a Tavus virtual avatar, powered by LiveKi | 2026-12-05 | completed | **other** | Voice and avatar agent; matches voice/multimodal interests; 2 stars. | public/verified → public |
| AutoPresence | TypeScript | - | 2026-11-06 | active | **other** | Personal automation; description reworded (section 8); README withheld. | public/verified → public (description only) |
| agentic-blog-writer | Jupyter Notebook | Agentic Blog Writer is a LangGraph-powered blog generation system that | 2026-05-31 | completed | **other** | LangGraph multi-step writer with parallel sections and image generation. | public/verified → public |
| final-year-project-mental-health | TypeScript | - | 2026-05-05 | completed | **other** | Voice-based mental-health platform; the project behind the published paper. Candidate for featured if you prefer. | public/verified → public |
| production-ai-support-agent | Python | - | 2026-01-13 | completed | **other** | RAG demo with Qdrant, Inngest and Streamlit; has a live demo. | public/verified → public |
| ai-medical-chatbot-with-vision-voice | Python | AI Medical Assistant with Vision & Voice / Multimodal chatbot using LL | 2025-12-19 | completed | **other** | Multimodal (vision, speech) chatbot; matches multimodal interest. | public/verified → public |
| n8n-creator-voice-model | Python | - | 2025-07-11 | completed | **other** | Voice assistant over n8n workflows. | public/verified → public |
| n8n-workflows | - | A growing collection of custom n8n workflows for automating tasks usin | 2025-07-01 | unknown | **other** | Collection of n8n workflows. Your Ladder role used n8n, so it may contain employer material. Hold back until you confirm. | public/verified → PRIVATE until you confirm |
| i-can-code | JavaScript | prashant is a cunt | 2026-05-26 | unknown | **archive** | Its GitHub description is an abusive insult about a named person. Must not be shown. | public/verified → PRIVATE (strongly recommended) |
| langgraph-chatbot | Jupyter Notebook | - | 2026-05-23 | incomplete | **archive** | Learning notebook for LangGraph; no description. | public/verified → public |
| expense-tracker-mcp | - | - | 2026-04-27 | unknown | **archive** | MCP server; relevant topic, but no description or README. Promote if you describe it. | public/verified → public |
| todo-fastapi | Python | - | 2026-04-14 | completed | **archive** | Tutorial-style CRUD app. | public/verified → public |
| book-store | Python | - | 2026-04-04 | completed | **archive** | Tutorial-style CRUD app. | public/verified → public |
| langchain-fcc | Python | - | 2025-12-22 | outdated | **archive** | freeCodeCamp course follow-along. | public/verified → public |
| ai-medical-chatbot | Python | AI-powered medical chatbot using RAG (Retrieval-Augmented Generation)  | 2025-12-17 | outdated | **archive** | Earlier version of ai-medical-chatbot-with-vision-voice (same project record). | public/verified → public |
| ml-work | - | - | 2025-11-30 | unknown | **archive** | No description; contents unknown. | public/verified → public |
| learning-django | Python | - | 2025-11-24 | outdated | **archive** | Learning exercises. | public/verified → public |
| langchain-projects | Python | - | 2025-11-23 | outdated | **archive** | Learning exercises. | public/verified → public |
| master-scraper | - | - | 2025-11-10 | unknown | **archive** | No description; contents unknown (a scraper). Confirm it is yours to show. | public/verified → public |
| chitraksh-is-learning-langchain | Jupyter Notebook | - | 2025-09-10 | outdated | **archive** | Learning notes (name says so). | public/verified → public |
| my-portfolio-2025 | JavaScript | - | 2025-07-26 | outdated | **archive** | Superseded by the current portfolio repo. | public/verified → public |
| RAG-With-Multiple-Data-Source-Using-Langchain | Jupyter Notebook | A LangChain-powered multi-tool RAG agent that combines Wikipedia, Arxi | 2025-07-15 | completed | **archive** | Wikipedia/Arxiv/documents multi-tool RAG: a standard LangChain course pattern, educational. | public/verified → public |
| chitraksh-is-learning-langgraph-and-mcp | - | - | 2025-07-08 | outdated | **archive** | Learning notes (name says so). | public/verified → public |
| Airline-Demand-Tracker | Python | Airline Demand Tracker / Dash + Plotly + AviationStack       Monitor r | 2025-07-03 | completed | **archive** | Dash/Plotly dashboard over a public flight API; a one-off demo. | public/verified → public |
| AI-Avatar-Agent-with-Pipecat-Tavus | Python | - | 2025-06-25 | incomplete | **archive** | Pipecat variant of the LiveKit avatar agent; no description. | public/verified → public |
| pathfinding-visualizer-ts | TypeScript | - | 2025-05-09 | completed | **archive** | Classic algorithm visualizer; no description recorded. | public/verified → public |
| Gesture-Recognition-Using-Sign-Language. | - | - | 2025-04-29 | n/a | **archive** | A fork, not your own work. Already private. | private/unverified → stays PRIVATE |
| abes-backend | - | - | 2025-04-23 | unknown | **archive** | College backend; no description (you chose to hide). | public/verified → PRIVATE (your decision) |
| twitter-ai-agent | JavaScript | - | 2025-04-12 | unknown | **archive** | No description or README. | public/verified → public |
| projects-fcc | - | - | 2025-04-02 | outdated | **archive** | freeCodeCamp course follow-along. | public/verified → public |
| chat-app | JavaScript | - | 2025-02-08 | completed | **archive** | Basic JavaScript chat app. | public/verified → public |
| lorem-yes | CSS | - | 2024-12-18 | unknown | **archive** | No description. | public/verified → public |
| demo-repo-FSD | JavaScript | - | 2024-12-17 | outdated | **archive** | Coursework scaffold. | public/verified → public |
| ecowiser-notes-project | CSS | A simple note-taking application built with React.js and powered by Fi | 2024-11-28 | completed | **archive** | Notes app, possibly for Ecowiser (you chose to hide). | public/verified → PRIVATE (your decision) |
| ecowiser-project | CSS | Ecowiser Prok=ject | 2024-11-24 | unknown | **archive** | Possibly employer/client work (you chose to hide). | public/verified → PRIVATE (your decision) |
| YES-Internship-Work | HTML | This repository contains all the projects assigned to me during my YES | 2024-10-05 | unknown | **archive** | Internship assignments; may be employer or institution material (you chose to hide). | public/verified → PRIVATE (your decision) |
| FSD | - | - | 2024-09-24 | outdated | **archive** | Coursework (full-stack development). | public/verified → public |
| Realtime-Device-Tracker | JavaScript | The Real-Time Location Sharing App is a web-based application that ena | 2024-09-10 | completed | **archive** | Node/Socket.io location sharing; older and not AI-related. | public/verified → public |
| Customer-Management-System-Using-React.js | JavaScript | Developed a customer management system in React.js, utilizing local st | 2024-04-27 | completed | **archive** | College-era React CRUD app. | public/verified → public |
| DSA | C++ | - | 2024-04-07 | outdated | **archive** | Data-structures practice in C++. | public/verified → public |
| SnakeGameUsingCpp | C++ | This repository contains a classic snake game implemented in C++. Feat | 2024-03-30 | completed | **archive** | College-era C++ game. | public/verified → public |
| EchoLoom | - | - | 2024-02-05 | unknown | **archive** | No description. | public/verified → public |
| AtVenue | HTML | - | 2023-12-20 | unknown | **archive** | No description. | public/verified → public |
| Passenger-Counter | CSS | - | 2023-12-01 | unknown | **archive** | No description. | public/verified → public |
| PROJECTS | JavaScript | - | 2023-11-30 | outdated | **archive** | Early project collection. | public/verified → public |
| SIHprog | CSS | - | 2023-09-23 | unknown | **archive** | No description; name suggests a hackathon entry. | public/verified → public |
| ChitrakshSuri | - | - | 2026-07-18 | n/a | **not a project** | Your GitHub profile README; kept as a source, not listed as a project. | public/verified → public |

Notes on the table:
- **Archive projects stay public** by default, listed only under "Archive". In M1 the retrieval layer would rank featured and other projects first and leave archive items out of general search unless the visitor asks about older or archived work or names the project. This keeps tutorial repos from crowding the answers.
- About 26 repos have **no description at all**, so I can't tell you what they contain. They are public / verified today because of the earlier blanket approval. If you'd rather not show repos you haven't described, tell me which ones to hide.
- A few repos (`ecowiser-notes-project`, `YES-Internship-Work`, `abes-backend`, `ecowiser-project`) are on the hide list you chose. `i-can-code` I recommend adding (see section 12), and `n8n-workflows` is held pending your answer.

## 7. AgentIQ: proposed sanitised public case study

AgentIQ is employer work. The text below uses only what you wrote in About Me and what your résumé record already says publicly. **I have not invented architecture, challenges or results.** Where I lack your detail I say so.

> **AgentIQ: Enterprise AI Agent Platform**
> *Employer project at Prismberry Technologies. It is not a personal or open-source project.*
>
> **The problem.** Getting answers out of a relational database normally means knowing its schema and writing SQL by hand. AgentIQ lets people ask questions in natural language and lets an AI agent work out which parts of the database matter, use controlled tools to look things up, and answer conversationally.
>
> **High-level architecture.** A Python and FastAPI service hosts a LangGraph agent runtime. For each question the agent first retrieves the relevant schema context using hybrid retrieval: keyword (BM25) and vector search, combined with retrieval that follows the relationships between tables. It then reasons over that context and calls tools through MCP integrations. Answers stream back to the user over Server-Sent Events. The platform is multi-tenant with authentication, and it keeps working, long-term and episodic memory. PostgreSQL, Redis and Milvus provide storage, caching and vector search, and the services run in containers on Kubernetes on AWS.
>
> **Technologies.** Python, FastAPI, LangGraph, PostgreSQL, Redis, Milvus, MCP, LiteLLM, Server-Sent Events, Docker, Kubernetes, AWS.
>
> **My engineering contributions** (as stated on my résumé). Built the hybrid schema-retrieval approach; architected the LangGraph agent runtime with three query modes (Quick, Context and Deep); implemented MCP tool calling and reranked retrieval; built the layered memory system including an LLM-based memory classifier; and shipped platform features across authentication, integrations and delivery channels.
>
> **Technical challenges.** Understanding a database's schema well enough to retrieve the right parts of it; keeping conversational context across turns; and generating SQL reliably.
>
> **Concepts it exercises.** Retrieval-Augmented Generation, hybrid and graph-aware retrieval, agent orchestration, tool calling and MCP, agent memory, multi-tenancy, and streaming APIs.
>
> *Customer names, data, internal URLs, repositories, credentials, metrics and implementation details are intentionally not shared.*

**What I changed relative to what is public today, and why you must decide.** Your résumé record and AgentIQ document (id 5) currently name **Pluggy MCP connectors with OAuth, Keycloak multi-tenant RBAC, token governance, an embeddable chat SDK, a WhatsApp channel, LiteLLM and AWS EKS with Helm**. You approved that text earlier. The case study above *generalises* those to "authentication, integrations and delivery channels". You can pick:

1. **Generalise everywhere (recommended).** Replace the product names with generic wording in the experience record, the AgentIQ document and the project record, so all three agree. It's the safest, and the cost is less specific detail for recruiters.
2. **Keep the specifics** as already public, and make the case study name them too.
3. **Keep the experience record as-is** and use the generic wording only in the case study (the three would then disagree).

Challenges: if you want to say *how* you solved them (what worked, what failed), please write it. I won't invent it.

Changes this implies (all pending approval):

| Record | Current | Proposed |
|---|---|---|
| `projects.agentiq.description` | "Work project at Prismberry Technologies (FastAPI, PostgreSQL, Redis, Milvus). Uses hybrid BM25, vector and FK-graph schema retrieval, and a LangGraph agent runtime with Quick, Context and Deep query modes, MCP tool calling, reranked RAG, LiteLLM, SSE streaming and working, long-term and episodic memory." | the case study text above (after your answer on option 1, 2 or 3) |
| `knowledge_documents` id 5 (5 chunks) | the five-section AgentIQ document, including the platform-features chunk | the case study, ingested as the replacement for that document |
| `experience` id 1 description | currently lists Pluggy, Keycloak, token governance, chat SDK, WhatsApp, EKS/Helm | unchanged under option 2 or 3, generalised under option 1 |

## 8. AutoPresence: proposed description and README visibility

Your draft: *"A personal automation project that integrates with an HR portal to handle scheduled attendance workflows. It uses browser automation and OCR-based interaction, with a headless execution environment."*

**What the repo supports:** the README confirms a headless run on an always-on server, a login captcha read locally with Tesseract OCR, a reused saved browser session, and a weekday schedule. It does **not** name a browser-automation library (Playwright, Selenium and Puppeteer are never mentioned), so I would keep "browser automation" generic. The wording is accurate to what's documented.

**Proposed final description** (your draft, tightened to what the repo supports):

> A personal automation project that integrates with an HR web portal to handle scheduled attendance workflows. It drives the portal through a headless browser session, uses local OCR for the sign-in captcha, and runs unattended on a small always-on server.

| Record | Current | Proposed |
|---|---|---|
| `projects.autopresence.summary` | Automates Keka web clock-in / clock-out, Monday to Friday, IST. Runs headless on a small always-on server, with no manual attention day to day. | the paragraph above (the product name "Keka" is removed) |
| `knowledge_documents` id 21 (AutoPresence README, 7 chunks) | public / verified | **private** (the 7 chunks stay stored but are never returned to visitors; nothing is deleted) |
| `projects.autopresence.repo_url` | `https://github.com/ChitrakshSuri/AutoPresence` | **empty** (decision needed below) |

**Decision needed.** Withholding the README from the assistant doesn't hide it from the world: it is on a **public GitHub repo**, so a visitor who clicks the repo link reads the randomised-timing text anyway. Options:

1. **Remove the link from the public project record (recommended)**, as drafted above. The assistant describes the project but doesn't link to it. The repo is still public on GitHub for anyone who finds it.
2. **Keep the link** and accept that visitors can read the README there.
3. **Make the GitHub repo private** yourself, which fully closes this. I can't do that from here.

Also: the repo row in `github_repos` (public / verified, no description) stays as is.

## 9. Skills taxonomy

Current state: 169 skills in **21 categories** with several near-duplicates. Nothing is merged or deleted until you approve.

| Current category (count) | Problem | Proposed category |
|---|---|---|
| genai (28), ai (3) | near-duplicates; `ai` holds three long-form seed skills | **Generative AI & Agentic Systems** |
| automation (2) | n8n, Relevance AI | **Automation & Integrations** |
| nlp and retrieval (12), vector database (4) | split across two | **Retrieval, Search & Vector Databases** |
| machine learning (11), deep learning (15) | fine to merge for display | **Machine Learning & Deep Learning** |
| fine-tuning (14), llm frameworks (9) | related | **LLM Fine-Tuning & Frameworks** |
| voice ai (13) | fine | **Voice AI** |
| backend (18), framework (1: FastAPI), concept (4: asyncio, WebSockets, pytest, observability) | FastAPI, asyncio and WebSockets are stranded outside backend | **Backend Engineering** |
| databases (7), database (1: PostgreSQL) | duplicate singular/plural | **Databases** |
| cloud and devops (12), tools (2: Git, Linux), tool (1: Docker) | split three ways | **Cloud, DevOps & Tools** |
| programming languages (2), language (2: C/C++, Python) | near-duplicates; JavaScript sits in frontend and SQL in backend | **Programming Languages** (JavaScript and SQL also move here, as in your list) |
| frontend (8) | fine | **Frontend** |

That gives **11 categories** instead of 21. `concept` (asyncio, WebSockets, "Automated testing (pytest)", "Observability…") would be redistributed: asyncio and WebSockets to Backend, pytest and observability to Backend as well.

**Near-duplicate skill names** (not merged; these only make lists longer, and your pasted list contained them):
RAG / Retrieval-Augmented Generation (RAG) · Agentic AI / AI Agents / Autonomous AI Agents · Voice Agents / Voice AI Agents · Neural Networks / Artificial Neural Networks (ANN) · Self-Attention / Attention Mechanisms · LoRA / LoRA Adapters · Transformers / Hugging Face Transformers · SQL / SQL Querying · Docker / Docker Compose / Containerization · Semantic Search / Similarity Search · C / C++ / C/C++.

**Gaps against your About Me list:** one skill is missing, **Small Language Models**. Everything else you listed already exists. I propose adding it as public / verified in *Generative AI & Agentic Systems*.

## 10. Professional interests (new) and research

**Interests (new column `interests`, a list tagged professional or personal).** Your About Me lists nine professional interests, proposed as public / verified:

1. Agentic AI and autonomous workflows
2. Multi-agent architectures
3. Context engineering and memory systems
4. RAG and advanced information retrieval
5. Small language models and efficient inference
6. LLM training and fine-tuning
7. Voice AI and real-time conversational systems
8. Model evaluation, observability and guardrails
9. AI infrastructure and production deployment

Your brief's shorter list (AI agents, LLM fine-tuning, voice AI, multimodal AI, open-source models) overlaps; I'd show it as "primary interests" on top of the nine. **Personal interests** are *photography, travelling and cycling*. This is personal information you have not confirmed as public, so it is held out of the proposal below until you say yes.

M1 would also expose interests, roles sought and availability to the assistant, and add the certifications tool.

**Research (document id 11, public / verified).**

| Field | Current | Proposed |
|---|---|---|
| document title | Research paper on emotion-aware AI agents | Advances in Emotion-Aware AI Agents for Mental & Emotional Health |
| content (1 chunk) | "Published at IEEE SCEECS, 2026 (https://ieeexplore.ieee.org/document/11429907). Chitraksh built a multimodal AI agent that combines text, speech and facial emotion recognition for mental health support." | unchanged |

The real title already sits in the chunk's heading, so this only aligns the two. **Missing, and not invented:** co-authors, your role in the paper, abstract and publication date. The final-year mental-health project is the likely implementation behind the paper, but no record says so, so I would not link them without your confirmation.

## 11. Complete list of proposed changes

Each line is one change. **A** = needs only your yes; **Q** = needs your answer first. Statuses show *after approval*.

| # | Table · record | Field | Current → Proposed | Status |
|---|---|---|---|---|
| 1 | profile · 1 | headline | AI Engineer \| Generative AI \| … → Software Engineer · Generative AI, Agentic AI & Backend Engineering | public / verified · A |
| 2 | profile · 1 | summary | empty → paragraph in section 1 | A |
| 3 | profile · 1 | location | empty → Noida, India | A |
| 4 | profile · 1 | links.linkedin | linkedin.com/in/chitrakshsuri → https://www.linkedin.com/in/chitraksh-suri/ | A |
| 5 | profile · 1 | links.portfolio | https://www.chitrakshsuri.in → https://www.chitrakshsuri.in/ | A |
| 6 | profile · 1 | contact_public | false → true (email and phone) | A |
| 7 | profile · 1 | source | résumé only → résumé + owner-provided About Me | A |
| 8 | profile · 1 | new columns | photo_url, availability, roles_sought, interests, resume_url | schema, M1 · A |
| 9 | profile · 1 | photo_url | none → the GitHub avatar URL | A |
| 10 | profile · 1 | availability / roles_sought | none → section 1 text | A |
| 11 | profile · 1 | interests | none → nine professional interests | A |
| 12 | profile · 1 | interests (personal) | none → photography, travelling, cycling | **Q** (held out) |
| 13 | knowledge_documents | new `biography` document | none → sections in section 1 (ingest after approval) | public / verified · A |
| 14 | education · 1 | description | empty → Bachelor of Technology in Computer Science. Graduated May 2026. | A |
| 15 | certifications | new row + 2 columns | none → FastAPI course (section 5) | public / verified (owner-attested) · A |
| 16 | knowledge_documents · 11 | title | Research paper on emotion-aware AI agents → Advances in Emotion-Aware AI Agents for Mental & Emotional Health | A |
| 17 | projects | new columns `category`, `origin` | none → values in section 6 for all 18 | schema, M1 · A |
| 18 | projects · voice-agent | repo_url | empty → https://github.com/ChitrakshSuri/Voice-Agent | A |
| 19 | projects · gpt-anatomy, meetmind, voice-agent, qwen | description | current → your About Me wording (summaries unchanged) | A |
| 20 | projects · qwen | description | add "Hugging Face Transformers and TRL" | **Q** (TRL not in README) |
| 21 | projects · agentiq | description | current → case study | **Q** (generalise?) |
| 22 | knowledge_documents · 5 | content | current AgentIQ document → case study | **Q** (generalise?) |
| 23 | experience · 1 | description | current → generalised wording | **Q** (only under option 1) |
| 24 | projects · autopresence | summary | current (names "Keka") → section 8 paragraph | A |
| 25 | knowledge_documents · 21 | visibility | public → private | A |
| 26 | projects · autopresence | repo_url | github link → empty | **Q** (section 8) |
| 27 | github_repos · YES-Internship-Work, abes-backend, ecowiser-project, ecowiser-notes-project | visibility | public → private | A (you chose this) |
| 28 | github_repos · i-can-code | visibility | public → private | A (recommended; abusive description) |
| 29 | github_repos · n8n-workflows | visibility | public → private until you confirm no employer material | **Q** |
| 30 | skills | category | 21 labels → 11 (section 9) | **Q** (mapping approval) |
| 31 | skills | new skill | none → Small Language Models | A |
| 32 | M1 code (no data) | contact normaliser, category-aware retrieval, certifications and interests tools | see section 13 | A |

## 12. Records that should remain private

- **Fork** `Gesture-Recognition-Using-Sign-Language.` (not your work; already private).
- **Withheld on your instruction or my recommendation:** the four institution/employer-looking repos, `i-can-code`, the AutoPresence README (document 21), and `n8n-workflows` until you answer.
- **Never public:** database credentials, API keys, the admin token, internal URLs, customer data and anything from AgentIQ beyond the case study. I found no secrets in any public chunk.
- **Not yet public:** your résumé (no URL), and the three personal interests (photography, travelling, cycling) until confirmed.

## 13. What M1 would need because of this review (not started)

Schema migration for the new columns; certifications and interests exposed to the agent; the contact normaliser from section 2; archive-aware retrieval ordering; and the earlier backend items (origin allowlist, quotas, mode over WebSocket, history, visitor-safe sources, debug-route blocking). The admin interface remains a later design: all of the new fields go through the same repository layer, so an admin API can manage them later with an audit trail.

## 14. Questions I need answered before applying anything

1. **AgentIQ:** generalise the platform feature names everywhere (option 1, recommended), keep them (2), or only generalise in the case study (3)? Do you want to add how you solved the challenges?
2. **AutoPresence:** remove the repo link (recommended), keep it, or make the repo private yourself?
3. **TRL:** did the Qwen project actually use TRL? The README doesn't say.
4. **`n8n-workflows`:** does it contain any employer (The Ladder) material? Until you say, I keep it private.
5. **`i-can-code`:** confirm I can hide it (the GitHub description is an insult about a named person; you may want to edit it on GitHub).
6. **Personal interests** (photography, travelling, cycling): public or not?
7. **Skills:** approve the 11-category mapping, or tell me what to change.
8. **Archive repos with no description (about 25):** keep them all public in the archive, or name any to hide?
9. **Headline:** use the new one, or keep the earlier keyword-heavy one?
10. **Missing, not required:** résumé URL; co-authors and your role in the paper; any certifications besides the FastAPI course.

Once you answer, I'll apply exactly what you've approved in one transaction. I'll save the previous state for each row to a rollback file first, then show you the result. I will not start M1 until you approve this report.

---

## Answers received (still nothing applied)

| Question | Answer | Effect on the change list |
|---|---|---|
| 3. TRL in Qwen project | **Yes.** The notebook `notebooks/fine_tune_qwen_3_5_0_8B.ipynb` runs `from trl import SFTTrainer, SFTConfig` and trains with `SFTTrainer`. The README never says so. | Change #20 can proceed: "Hugging Face Transformers, TRL, LoRA, Unsloth". Becomes **A**. |
| 4. `n8n-workflows` employer material | **None found.** I read all 7 workflow files and the README through the GitHub API (no clone) and searched for The Ladder, Prismberry, Dreamable, Apollo, Clay, HubSpot, "client" and "customer": zero hits. The workflows are personal: LinkedIn post automation, Reddit scraper, YouTube summariser, RAG chatbot, voice agent (Retell), n8n backup to GitHub. | Change #29 is not needed; the repo stays public / verified. |
| 5. `i-can-code` | **Hide** (approved by you). | Change #28 becomes **A**. |

Side findings from the `n8n-workflows` check (affect GitHub, not the assistant, which only has the README chunk):
- Two secondary email addresses (`chitraksh2.n8n@gmail.com`, `chitraksh.n8n@gmail.com`) appear in workflow JSON.
- Links to private-looking Google Sheets, a Google Drive folder and Airtable bases appear in workflow JSON.
- No API keys or tokens were found (credential names only).
