"""LIVE: real Claude models + the real knowledge tools on a throwaway Postgres schema. Runs ONLY with RUN_LIVE_TESTS=1,
ANTHROPIC_API_KEY and a reachable database. A handful of short requests (Haiku, Sonnet, Opus once each, plus one voice turn)."""
import asyncio
import os

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.fake_tts import FakeTTS
from tests.test_agent_integration import ST
from tests.test_knowledge import DB_URL, KB, needs_db
from tests.test_session_llm import speak
from tests.test_session_stt import FakeModel, FakeSTT
from tests.test_session_tts import Browser

KEY = os.environ.get("ANTHROPIC_API_KEY", "")  # captured at import: conftest clears provider env vars per test
pytestmark = [needs_db, pytest.mark.skipif(os.environ.get("RUN_LIVE_TESTS") != "1" or not KEY,
                                           reason="live test skipped: set RUN_LIVE_TESTS=1 and ANTHROPIC_API_KEY")]


@pytest.fixture(params=["custom", "langgraph"])
def impl(request):
    return request.param


def test_live_ask_in_all_three_modes_uses_tools_and_the_configured_model(tmp_path, impl):
    kb = KB()
    asyncio.run(kb.seed(tmp_path))
    s = Settings(_env_file=None, database_url=DB_URL, knowledge_db_schema=kb.schema, stt_enabled=False, vad_enabled=False, tts_enabled=False,
                 anthropic_api_key=KEY, agent_impl=impl)
    try:
        with TestClient(create_app(s)) as c:
            assert type(c.app.state.agent).__name__ == ("LangGraphAgent" if impl == "langgraph" else "AgentRuntime")
            for mode, model in (("quick", ST.llm_model), ("balanced", ST.agent_model_balanced), ("deep", ST.agent_model_deep)):
                r = c.post("/api/knowledge/ask", json={"question": "How many years of experience does he have, and which projects use MCP?", "thinking_mode": mode})
                assert r.status_code == 200, r.text
                j = r.json()
                assert j["model"] == model and j["execution"]["fallback"] is None, j["execution"]  # a silent fallback would fail here
                assert j["execution"]["tool_calls"] and all(t["ok"] for t in j["execution"]["tool_calls"]) and j["sources"] and j["answer"]
                assert "ZEBRA" not in j["answer"].upper()
    finally:
        asyncio.run(kb.drop())


def test_live_voice_turn_streams_a_grounded_spoken_answer_through_the_real_agent(tmp_path, impl):
    kb = KB()
    asyncio.run(kb.seed(tmp_path))
    FakeSTT.instances.clear()
    orig = FakeSTT.finalize

    async def finalize(self):
        from app.providers.stt_base import STTEvent
        self.finalized += 1
        self._q.put_nowait(STTEvent("final", "Which of his projects use MCP?", speech_final=True, from_finalize=True))
    FakeSTT.finalize = finalize
    tts = []
    s = Settings(_env_file=None, database_url=DB_URL, knowledge_db_schema=kb.schema, ws_idle_timeout_s=20, anthropic_api_key=KEY, agent_impl=impl)
    try:
        with TestClient(create_app(s, vad_model=FakeModel(), stt_factory=lambda: FakeSTT(), tts_factory=lambda: tts.append(FakeTTS(chunk_ms=100)) or tts[-1])) as c:
            with c.websocket_connect("/ws") as ws:
                b = Browser(ws)
                speak(ws)
                b.pump(lambda: b.states()[-2:] == ["speaking", "listening"], timeout=40)
        assert "AgentIQ" in " ".join(tts[0].spoken) and "{" not in " ".join(tts[0].spoken)
        assert any(m.get("type") == "agent_event" and m["event"] == "tool.completed" or m.get("event") == "knowledge.search_completed" for m in b.msgs)
    finally:
        FakeSTT.finalize = orig
        asyncio.run(kb.drop())
