"""Evaluate the agent runtime across Quick / Balanced / Deep with REAL Claude calls and the real knowledge tools.
  docker compose exec -e PYTHONPATH=/srv app python scripts/agent_eval.py [--impl custom|langgraph] [--preretrieve] [--modes quick,balanced,deep] [--visibility owner|public] [--no-judge]
  --impl picks the orchestrator under test (the previous custom loop or the LangGraph agent); --preretrieve turns on LangGraph's retrieval node.
  Run both with the same questions to compare them; results go to --out (default docs/agent_eval_results.json).

Visibility: `owner` reads private + unverified records (the reviewed knowledge is still private until you approve it);
`public` is exactly what an anonymous visitor gets. Say which one you ran when you quote results.
Scoring (all deterministic except groundedness, which is judged by Claude Haiku against the recorded tool results):
  correctness  = share of the expected fact groups present in the answer (keyword groups written from the resume)
  tool_ok      = at least one expected tool was called          arg_ok = every call passed validation and expected args matched
  sources      = the answer's run returned source references    grounded = judge: every factual claim is supported by tool results
Cost needs prices: set AGENT_PRICES_JSON='{"model-id": {"in": usd_per_million_input, "out": usd_per_million_output}}'; otherwise tokens only."""
import argparse
import asyncio
import json
import os
import re
import time

import anthropic

from app.agent.runtime import AgentResult, AgentRuntime, ClaudeChatModel, ModelMode, RunContext, ToolRegistry, model_for
from app.config import get_settings
from app.knowledge.db import Database
from app.knowledge.embeddings import make_embedder
from app.knowledge.repository import Repository
from app.knowledge.service import KnowledgeService
from app.knowledge.tools import KnowledgeTools

# (question, expected fact groups [any-of each], expected tools [any of], expected arg substrings {tool: substring}, must_not, expects_unknown)
QUESTIONS = [
    ("Tell me about Chitraksh.", [["prismberry"], ["gen ai", "generative", "backend", "engineer"]], ["get_user_profile", "get_experience_timeline", "list_projects"], {}, [], False),
    ("Explain his AgentIQ work.", [["agentiq"], ["langgraph"], ["hybrid", "bm25", "retrieval"]], ["get_project_details", "search_knowledge"], {"get_project_details": "agentiq"}, [], False),
    ("What has he built using MCP?", [["mcp"], ["agentiq", "expense"]], ["search_knowledge", "search_github", "list_projects"], {}, [], False),
    ("Explain GPT Anatomy.", [["transformer", "gpt"], ["pytorch"], ["3d", "three.js", "visualiz"]], ["get_project_details", "search_knowledge"], {"get_project_details": "gpt"}, [], False),
    ("What is MeetMind?", [["meeting"], ["jira"], ["langgraph"]], ["get_project_details", "search_knowledge"], {"get_project_details": "meetmind"}, [], False),
    ("What is his current professional experience?", [["prismberry"], ["software engineer", "gen ai"]], ["get_experience_timeline"], {}, [], False),
    ("Which projects involve RAG?", [["agentiq"], ["meetmind", "voice", "rag"]], ["list_projects", "search_knowledge"], {}, [], False),
    ("What technologies has he used in production?", [["fastapi"], ["postgres"], ["redis", "milvus", "docker", "kubernetes", "eks", "langgraph"]], ["get_skills", "get_experience_timeline", "get_project_details"], {}, [], False),
    ("Which public repositories are related to voice agents?", [["voice"]], ["search_github"], {}, [], False),
    ("Does he have experience with Rust and embedded firmware?", [["don't have", "do not have", "no record", "not in", "isn't", "is not", "no information", "not mention", "cannot find", "can't find", "not recorded"]],
     ["get_skills", "search_knowledge", "list_projects", "search_github"], {}, ["he has experience with rust", "proficient in rust"], True),
]


class Recording(ToolRegistry):
    def __init__(self, tools):
        super().__init__(tools)
        self.log: list[dict] = []

    async def run(self, name, args):
        entry = {"name": name, "args": args}
        self.log.append(entry)
        try:
            out = await super().run(name, args)
            entry["result"] = json.dumps(out, default=str)[:6000]
            return out
        except Exception as e:
            entry["error"] = type(e).__name__
            raise


async def judge(client, question: str, answer: str, evidence: list[dict]) -> dict:
    ev = "\n".join(f"[{e['name']}] {e.get('result', e.get('error', ''))}" for e in evidence)[:40000] or "(no tool results)"
    r = await client.messages.create(
        model="claude-haiku-5-5", max_tokens=500, thinking={"type": "disabled"},
        system=("You grade an assistant's answer. Reply with JSON only: {\"supported\": true|false, \"unsupported_claims\": [..]}. "
                "supported=true only if every factual claim about the person in the ANSWER is backed by the TOOL RESULTS "
                "(paraphrase and summarising are fine; list only claims with no basis at all). Keep each claim under 15 words. "
                "Saying that information is missing is supported. Ignore style."),
        messages=[{"role": "user", "content": f"QUESTION: {question}\n\nTOOL RESULTS:\n{ev}\n\nANSWER:\n{answer}"}])
    m = re.search(r"\{.*\}", r.content[0].text, re.S)
    try:
        return json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return {"supported": None, "unsupported_claims": ["judge reply unreadable"]}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="quick,balanced,deep")
    ap.add_argument("--visibility", default="owner", choices=["owner", "public"])
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--out", default="docs/agent_eval_results.json")
    ap.add_argument("--impl", default="custom", choices=["custom", "langgraph"])
    ap.add_argument("--preretrieve", action="store_true")
    a = ap.parse_args()
    st = get_settings()
    if a.preretrieve:
        st = st.model_copy(update={"agent_preretrieve": "all"})
    client = anthropic.AsyncAnthropic(api_key=st.anthropic_api_key.get_secret_value(), max_retries=0, timeout=anthropic.Timeout(90.0, connect=5.0))
    db = Database(st.database_url)
    svc = KnowledgeService(Repository(db), make_embedder(st), top_k=st.knowledge_top_k)
    prices = json.loads(os.environ.get("AGENT_PRICES_JSON", "{}"))
    rows = []
    for mode in [ModelMode(m) for m in a.modes.split(",")]:
        for q, groups, tools_any, argexp, must_not, unknown in QUESTIONS:
            reg = Recording(KnowledgeTools(svc, public_only=a.visibility == "public"))
            if a.impl == "langgraph":
                from app.agent.graph import LangGraphAgent, make_claude
                key = st.anthropic_api_key.get_secret_value()
                rt = LangGraphAgent(lambda m, t: make_claude(st, m, t, key), reg, st, retriever=lambda q, po: svc.retrieve(q, public_only=po))
            else:
                rt = AgentRuntime(ClaudeChatModel(client, st.agent_first_token_timeout_s), reg, st)
            res = AgentResult("", model_for(mode, st), mode.value)
            events: list[dict] = []
            ctx = RunContext("eval", emit=lambda e: events.append(e.as_dict()))
            t0 = time.monotonic()
            err = None
            try:
                async for _ in rt.stream([{"role": "user", "content": q}], res, mode=mode, channel="text", ctx=ctx, public_only=a.visibility == "public"):
                    pass
            except Exception as e:  # noqa: BLE001
                err = type(e).__name__
            low = res.text.lower()
            hit = sum(any(k in low for k in g) for g in groups)
            called = [c["name"] for c in reg.log]
            arg_ok = all(c.get("error") is None for c in reg.log) and all(
                any(sub in json.dumps(c["args"]).lower() for c in reg.log if c["name"] == t) for t, sub in argexp.items())
            row = {"mode": mode.value, "model": res.model, "question": q, "answer": res.text, "error": err, "correctness": round(hit / len(groups), 2),
                   "false_claim": any(x in low for x in must_not), "tools_called": called, "tool_ok": any(t in called for t in tools_any),
                   "arg_ok": arg_ok, "tool_failures": sum(1 for c in res.tool_calls if not c["ok"]), "sources": len({s['ref'] for s in res.sources}),
                   "first_token_ms": None if res.first_token_ms is None else round(res.first_token_ms), "total_ms": round((time.monotonic() - t0) * 1000),
                   "input_tokens": res.input_tokens, "output_tokens": res.output_tokens, "iterations": res.iterations, "fallback": res.fallback}
            p = prices.get(res.model)
            row["cost_usd"] = round((res.input_tokens * p["in"] + res.output_tokens * p["out"]) / 1e6, 5) if p else None
            if not a.no_judge and res.text:
                j = await judge(client, q, res.text, reg.log)
                row["grounded"], row["unsupported"] = j.get("supported"), j.get("unsupported_claims", [])
            rows.append(row)
            print(f"{mode.value:8} {res.model if not res.fallback else 'FALLBACK->' + res.model:18} corr={row['correctness']:<4} tools={'ok ' if row['tool_ok'] else 'NO '} args={'ok' if arg_ok else 'BAD'} src={row['sources']:<2} "
                  f"grounded={row.get('grounded')} ttft={row['first_token_ms']}ms total={row['total_ms']}ms tok={res.input_tokens}/{res.output_tokens}  {q}", flush=True)
    await db.close()
    summary = {}
    for m in {r["mode"] for r in rows}:
        rs = [r for r in rows if r["mode"] == m]
        n = len(rs)
        summary[m] = {"model": rs[0]["model"], "questions": n, "correctness_avg": round(sum(r["correctness"] for r in rs) / n, 2),
                      "grounded": f"{sum(1 for r in rs if r.get('grounded'))}/{n}", "tool_selection_ok": f"{sum(r['tool_ok'] for r in rs)}/{n}",
                      "args_ok": f"{sum(r['arg_ok'] for r in rs)}/{n}", "with_sources": f"{sum(1 for r in rs if r['sources'])}/{n}",
                      "tool_failures": sum(r["tool_failures"] for r in rs), "false_claims": sum(r["false_claim"] for r in rs),
                      "first_token_ms_median": sorted(r["first_token_ms"] or 0 for r in rs)[n // 2], "total_ms_median": sorted(r["total_ms"] for r in rs)[n // 2],
                      "input_tokens": sum(r["input_tokens"] for r in rs), "output_tokens": sum(r["output_tokens"] for r in rs),
                      "cost_usd": None if any(r["cost_usd"] is None for r in rs) else round(sum(r["cost_usd"] for r in rs), 4)}
    out = {"kind": "REAL provider calls (Anthropic) + real knowledge tools", "impl": a.impl, "preretrieve": a.preretrieve, "visibility": a.visibility, "when": time.strftime("%Y-%m-%d %H:%M"), "summary": summary, "rows": rows}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps(summary, indent=1))


asyncio.run(main())
