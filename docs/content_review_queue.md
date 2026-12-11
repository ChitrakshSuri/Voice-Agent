# Content review queue: what to approve for a complete introduction

Generated 2026-12-10 (READ-ONLY: nothing was approved, published or changed). Visitors currently see **no verified record at all**; see `docs/introduction_findings.md`.

Approving = `visibility: public` + `verification_status: verified`. Commands are listed at the end; run them only for records you have checked.

Employer-related text is flagged ⚠ so you can check it against your employment terms before it becomes visible. I cannot judge what is confidential.

## 1. Profile (REQUIRED: it has links but no headline, summary or location)

Record `profile` id 1: name **Chitraksh Suri**, visibility `private`, `unverified`.
- headline: `(empty)`
- summary: `(empty)`
- location: `(empty)`
- links: `{"github": "https://github.com/ChitrakshSuri", "linkedin": "https://linkedin.com/in/chitrakshsuri", "portfolio": "https://www.chitrakshsuri.in"}` | contact public: `False`

**Approving this record alone is not enough: it has no headline, summary or location.** I will not invent a headline or summary. Either write them (suggested fields: headline, 2-3 sentence summary, location, links) or tell me to draft them from your approved experience for you to edit.

## 2. Experience (REQUIRED: 3 records)

| id | company | title | dates | ⚠ | description (as stored) |
|---|---|---|---|---|---|
| 1 | Prismberry Technologies | Software Engineer (Gen AI / Backend) | 2026-02-01 - present | ⚠ | Built AgentIQ, an enterprise Gen AI agent platform (FastAPI, PostgreSQL, Redis, Milvus) for natural-language querying of production databases, using hybrid BM25, vector and FK-graph schema retrieval. Architected a LangGraph agent runtime with three query modes (Quick, Context, Deep), MCP tool calling, reranked RAG, LiteLLM, SSE streaming, and working, long-term and episodic memory with an LLM memory classifier (Redis, PostgreSQL, Milvus). Shipped platform features: Pluggy MCP connectors (OAuth), Keycloak multi-tenant RBAC, token governance, an embeddable chat SDK and a WhatsApp channel; deployed on AWS EKS via Helm. |
| 2 | The Ladder | AI Automation Engineer | 2025-07-01 - 2026-01-31 | ⚠ | Built end-to-end automation and RAG pipelines using n8n (40+ node workflows), Apollo, Clay and Apify for lead generation, CRM enrichment (HubSpot) and AI-driven personalization for enterprise clients. Developed AI-powered voice and creative agent systems: inbound and outbound voice agents for sales and support, and automated ad-creative pipelines (Midjourney, DALL-E, GPT) to reduce manual effort and operational costs. |
| 3 | Dreamable Inc. | AI Agent Intern | 2025-06-01 - 2025-08-31 | ⚠ | Built AI agents (n8n, LangChain, OpenAI) and multi-agent voice AI (Whisper, ElevenLabs, Tavus). Designed RAG-based document Q&A systems using LangChain, embeddings and vector databases. |

## 3. Education (recommended)

| id | institution | degree | field | years |
|---|---|---|---|---|
| 1 | ABES Engineering College, Ghaziabad | B.Tech | Computer Science | 2022-2026 |

## 4. Skills

Currently **public but unverified (11)**: inferred from this repository by an earlier seed, not from your resume. They are hidden from visitors once the verified-only rule is on, until you verify them.

| id | skill | category | now | source |
|---|---|---|---|---|
| 5 | LLM application development (Anthropic Claude API) | ai | public/unverified | inferred from the Voice Agent repository |
| 6 | Retrieval-augmented generation (PostgreSQL, pgvector) | ai | public/unverified | inferred from the Voice Agent repository |
| 7 | Speech pipelines (voice activity detection, streaming STT and TTS) | ai | public/unverified | inferred from the Voice Agent repository |
| 2 | asyncio | concept | public/unverified | inferred from the Voice Agent repository |
| 11 | Automated testing (pytest) | concept | public/unverified | inferred from the Voice Agent repository |
| 10 | Observability (Prometheus metrics, structured logging) | concept | public/unverified | inferred from the Voice Agent repository |
| 4 | WebSockets | concept | public/unverified | inferred from the Voice Agent repository |
| 9 | PostgreSQL | database | public/unverified | inferred from the Voice Agent repository |
| 3 | FastAPI | framework | public/unverified | inferred from the Voice Agent repository |
| 1 | Python | language | public/unverified | inferred from the Voice Agent repository |
| 8 | Docker | tool | public/unverified | inferred from the Voice Agent repository |
| 29 | n8n | automation | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 30 | Relevance AI | automation | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 27 | Supabase | backend | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 20 | AI Avatars | genai | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 14 | LangChain | genai | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 15 | LangGraph | genai | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 17 | LangSmith | genai | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 18 | Multi-Agent Systems | genai | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 16 | RAG | genai | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 19 | Voice Agents | genai | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 13 | C/C++ | language | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 31 | Git | tools | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 32 | Linux | tools | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 21 | FAISS | vector database | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 22 | Milvus | vector database | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 24 | Pinecone | vector database | private/unverified | resume: Chitraksh Suri Resume.pdf |
| 23 | Qdrant | vector database | private/unverified | resume: Chitraksh Suri Resume.pdf |

## 5. Projects (featured candidates first)

The introduction should feature 3-4. There is no 'featured' marker yet; I propose tagging chosen projects `featured` (see the proposal). Nothing has been tagged.

| id | slug | now | origin | ⚠ | summary (as stored) | repo |
|---|---|---|---|---|---|---|
| 3 | agentiq | private/unverified | resume | ⚠ | Enterprise Gen AI agent platform for natural-language querying of production databases, built at Prismberry Technologies. |  |
| 4 | gpt-anatomy | private/unverified | resume |  | A 10.8M-parameter GPT-style language model built from scratch in PyTorch, with a 3D visualizer of attention and feed-forward values. | https://github.com/ChitrakshSuri/My-GPT |
| 5 | meetmind | private/unverified | resume |  | AI meeting assistant with agentic Jira integration: a LangGraph agent joins Meet or Zoom, transcribes, and drafts Jira tickets for human review. | https://github.com/ChitrakshSuri/meetmind |
| 1 | voice-agent | public/unverified | repo docs |  | A production-style real-time voice assistant built from scratch in Python without Vapi, Pipecat or LiveKit. |  |
| 10 | agentic-blog-writer | private/unverified | GitHub-inferred |  | Agentic Blog Writer is a LangGraph-powered blog generation system that researches topics, plans article structure, writes sections in parallel, and generates supporting images using LLMs. | https://github.com/ChitrakshSuri/agentic-blog-writer |
| 8 | ai-avatar-agent-with-livekit-tavus-working | private/unverified | GitHub-inferred |  | Conversational AI agent with a Tavus virtual avatar, powered by LiveKit Agents. Real-time speech, video, and OpenAI integration for interactive, human-like experiences. | https://github.com/ChitrakshSuri/AI-Avatar-Agent-with-LiveKit-Tavus-Working |
| 13 | ai-medical-chatbot-with-vision-voice | private/unverified | GitHub-inferred |  | AI Medical Assistant with Vision & Voice / Multimodal chatbot using LLaMA-4 Scout, Whisper STT, and ElevenLabs TTS | https://github.com/ChitrakshSuri/ai-medical-chatbot-with-vision-voice |
| 17 | airline-demand-tracker | private/unverified | GitHub-inferred |  | Airline Demand Tracker / Dash + Plotly + AviationStack       Monitor real-time flight schedules, pricing trends, and route popularity using live airline data from the AviationStack API. This interactive web app provides AI-powered insights via Gemini and stunning visualizations using Dash & Plotly. | https://github.com/ChitrakshSuri/Airline-Demand-Tracker |
| 9 | autopresence | private/unverified | GitHub-inferred |  | Automates Keka web clock-in / clock-out, Monday to Friday, IST. Runs headless on a small always-on server, with no manual attention day to day. | https://github.com/ChitrakshSuri/AutoPresence |
| 11 | final-year-project-mental-health | private/unverified | GitHub-inferred |  | An AI-powered mental health platform using voice conversations for supportive therapy sessions. | https://github.com/ChitrakshSuri/final-year-project-mental-health |
| 14 | my-portfolio-2025 | private/unverified | GitHub-inferred |  | (no summary: needs one) | https://github.com/ChitrakshSuri/my-portfolio-2025 |
| 16 | n8n-creator-voice-model | private/unverified | GitHub-inferred |  | An intelligent voice assistant to **ask questions about your n8n workflows** — using your **voice**! | https://github.com/ChitrakshSuri/n8n-creator-voice-model |
| 18 | pathfinding-visualizer-ts | private/unverified | GitHub-inferred |  | (no summary: needs one) | https://github.com/ChitrakshSuri/pathfinding-visualizer-ts |
| 7 | portfolio | private/unverified | GitHub-inferred |  | Personal portfolio of Chitraksh Suri, an AI engineer who builds agents, RAG systems and voice AI. A playful, pastel one-pager: giant type, a pixel-art avatar, outlined stickers and a cursor-reactive hero. | https://github.com/ChitrakshSuri/portfolio |
| 12 | production-ai-support-agent | private/unverified | GitHub-inferred |  | A minimal Retrieval-Augmented Generation (RAG) demo that ingests PDFs, stores text chunks in Qdrant, and answers questions using an LLM with Inngest orchestration and a Streamlit UI. ✅ | https://github.com/ChitrakshSuri/production-ai-support-agent |
| 15 | rag-with-multiple-data-source-using-langchain | private/unverified | GitHub-inferred |  | A LangChain-powered multi-tool RAG agent that combines Wikipedia, Arxiv, and custom document search using FAISS & OpenAI GPT. Built for intelligent, source-aware answers. | https://github.com/ChitrakshSuri/RAG-With-Multiple-Data-Source-Using-Langchain |
| 19 | realtime-device-tracker | private/unverified | GitHub-inferred |  | The Real-Time Location Sharing App is a web-based application that enables users to share and view their real-time locations with others on an interactive map. Built with Node.js, Socket.io, and Leaflet.js, this application provides a seamless experience for tracking and visualizing locations dynamically. | https://github.com/ChitrakshSuri/Realtime-Device-Tracker |

## 6. Suggested minimum for a complete introduction

1. Profile: write headline/summary/location, then approve.
2. Experience 1, 2, 3 (after your ⚠ check).
3. Education 1.
4. Skills: verify the ones you stand behind (the 11 inferred ones, and/or resume skills below).
5. 3-4 featured projects (suggest: agentiq, meetmind, gpt-anatomy from your resume, plus voice-agent), after your ⚠ check.

## 7. Commands (NOT run)

```bash
docker compose exec app python -m app.knowledge.cli review                      # what is pending
docker compose exec app python -m app.knowledge.cli approve experience 1 2 3 --public --verify
docker compose exec app python -m app.knowledge.cli approve education 1 --public --verify
docker compose exec app python -m app.knowledge.cli approve projects <ids> --public --verify
docker compose exec app python -m app.knowledge.cli approve skills <ids> --public --verify
# profile: fill the fields first, then:
docker compose exec app python -m app.knowledge.cli approve profile 1 --public --verify
```
