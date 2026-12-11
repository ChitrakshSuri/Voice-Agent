# BGE-M3 retrieval misses: diagnostic (read-only; no retrieval configuration was changed)

Setting: Cloudflare `@cf/baai/bge-m3`, 400 chunks (after dedup), 18 benchmark questions, dense search, owner view (private records included).
"Miss" = the expected source was not ranked first (9 of 18). The benchmark counts a hit when a chunk's `source_uri` contains an expected
substring. Classification below is by manual reading of the top-3 chunks; it is a judgement, not an independent grader.

| # | Question | Expected rank | What ranked first | Cause |
|---|---|---|---|---|
| Q1 | Which project lets people ask a database questions in natural language? | 2 | The GitHub profile README, whose AgentIQ blurb answers the question | **A. Valid alternative; expectation too narrow** |
| Q12 | A talking avatar with live video and voice | 2 | The profile README's AI Avatar Agent blurb (the same project) | **A. Valid alternative** |
| Q18 | keyword: LangGraph | 3 | `agentic-blog-writer` ("Built with LangGraph") and the LangGraph learning repo | **A. Valid alternative** (both really use LangGraph) |
| Q6 | Where does he work at the moment? | 2 | Profile README intro ("Hi, I'm Chitraksh") | **B. Near tie**: 0.525 vs 0.516. Hybrid search ranks the right document first |
| Q16 | What did the latency audit of the voice pipeline find? | 2 | README chunk on a Phase 8 state machine | **B. Near tie**: 0.564 vs 0.557. Hybrid ranks `phase10_1_findings` first |
| Q8 | Is there a repository about a customer support bot that is ready for production? | **41** | "Clone the repository" chunks of the medical-chatbot repos | **C. Boilerplate noise** (the word "repository"); a real miss, and hybrid misses too |
| Q11 | Any project that writes blog posts with cooperating AI agents? | 3 | Two "Author" footer chunks that mention "AI agents" | **C. Boilerplate noise** (author bios) |
| Q14 | final year project about mental health | 2 | "Final Year B.Tech Student" about-me chunk of another repo | **C. Boilerplate noise** (lexical coincidence on "final year") |
| Q15 | How do I put the GPT visualizer online? | 5 | The resume entry and README of the same project; `docs/deploying.md` is 5th | **D. Missing context**: a deploy chunk carries no project name, so general project chunks outrank it |

Counts: A = 3 (not real failures), B = 2 (ties that hybrid search already resolves), C = 3 and D = 1 (real weaknesses).
So about 5 of the 9 are benchmark artefacts or ties; 4 are genuine, and 3 of those come from low-information chunks.

## Observations
- The expected document is always indexed (`production-ai-support-agent` is present; its README chunk simply scores 0.492 against a "repository" query).
- Low-information sections (Author, License, Clone the repository, About me) are embedded like content and attract generic queries.
- Chunks carry only their section heading, not the document or project title, which hurts questions like Q15.
- The agent answers through knowledge tools (project lists and details, timeline) as well as passage search, so these misses matter
  less for the assistant than the raw numbers suggest. That has not been measured here.

## Options (NOT applied; each changes retrieval and needs your decision)
1. Widen the benchmark expectations for A-type questions (a measurement fix, no behaviour change).
2. Skip or down-weight boilerplate sections at ingest (Author, License, Clone, About me).
3. Prefix each chunk with its document and project title before embedding (needs a re-embed).
4. Add a reranking step over the top 20.

Reproduce: `docker compose exec -T -e PYTHONPATH=/srv app python /tmp/miss.py` (script kept outside the repo).
