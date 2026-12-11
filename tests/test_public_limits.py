"""Phase 15 / M1: what must hold before the assistant is public. Origin allowlist, per-client session cap, per-client daily quotas (Deep is
stricter), the global daily cost budget, shared text/voice context (history, seed_context), per-session mode, and the contact normaliser.
Fake providers only: no network, no paid API."""
import asyncio
import json

from fastapi.testclient import TestClient

from app.budget import ConcurrencyCap, UsageBudget
from app.config import Settings
from app.knowledge.api import AskBody, conversation
from app.knowledge.safety import sanitize, set_canonical_linkedin
from app.main import create_app, origin_allowed
from tests.fake_tts import FakeTTS
from tests.test_agent_integration import Scripted, runtime, voice
from tests.test_session_llm import FakeLLM, is_final_assistant, speak
from tests.test_session_tts import Browser, make

OFF = dict(stt_enabled=False, vad_enabled=False, llm_enabled=False, tts_enabled=False)


# ---------------------------------------------------------------- origin
def test_origin_rules():
    assert origin_allowed(None, "ai.example.com", "")  # no Origin: not a browser (curl, tests, server-to-server)
    assert origin_allowed("https://ai.example.com", "ai.example.com", "")  # the page was served by this very host
    assert origin_allowed("http://localhost:3000", "localhost:8001", "")  # same hostname, another port (dev behind a proxy)
    assert not origin_allowed("https://evil.example", "ai.example.com", "")
    assert not origin_allowed("https://www.example.org", "ai.example.com", "https://other.example.org")
    assert origin_allowed("https://www.example.org", "ai.example.com", "https://x.test, https://www.example.org/")  # listed, case and slash tolerant
    assert not origin_allowed("http://www.example.org", "ai.example.com", "https://www.example.org")  # the scheme must match
    assert not origin_allowed("null", "ai.example.com", "")  # sandboxed iframes and file:// pages send "null"


def _refused(client, headers=None):
    with client.websocket_connect("/ws", headers=headers or {}) as ws:
        first = json.loads(ws.receive()["text"])
        closed = ws.receive()
    return first, closed


def test_a_foreign_browser_origin_is_refused_with_a_reason_and_a_non_retry_close_code():
    client, _ = make(FakeLLM(["x"]), FakeTTS())
    first, closed = _refused(client, {"origin": "https://evil.example"})
    assert first["type"] == "error" and first["code"] == "origin_not_allowed"
    assert closed["type"] == "websocket.close" and closed["code"] == 4403


def test_the_listed_origin_and_the_servers_own_host_connect_and_other_origins_do_not():
    client, _ = make(FakeLLM(["x"]), FakeTTS(), {"allowed_origins": "https://www.chitrakshsuri.in"})
    for origin in ("https://www.chitrakshsuri.in", "http://testserver"):
        with client.websocket_connect("/ws", headers={"origin": origin}) as ws:
            msgs = []
            while not any(m.get("type") == "audio_format" for m in msgs):
                msgs.append(json.loads(ws.receive()["text"]))
        assert not any(m.get("type") == "error" for m in msgs), origin
    assert _refused(client, {"origin": "https://www.chitrakshsuri.in.evil.example"})[0]["code"] == "origin_not_allowed"


# ---------------------------------------------------------------- session cap, quotas, budget (voice)
def test_a_second_simultaneous_call_from_the_same_client_is_refused_and_a_closed_call_frees_the_slot():
    client, _ = make(FakeLLM(["x"]), FakeTTS(), {"ws_max_sessions_per_ip": 1})
    with client.websocket_connect("/ws") as first:
        Browser(first).pump(lambda: True)
        err, closed = _refused(client)
        assert err["code"] == "too_many_sessions" and closed["code"] == 4429
    with client.websocket_connect("/ws") as again:  # the first call ended: the slot is free
        assert json.loads(again.receive()["text"])["type"] != "error"


def test_voice_calls_per_client_per_day_are_limited_and_the_server_says_when_it_resets():
    client, _ = make(FakeLLM(["x"]), FakeTTS(), {"budget_enabled": True, "quota_voice_sessions_per_day": 1})
    with client.websocket_connect("/ws"):
        pass
    err, closed = _refused(client)
    assert err["code"] == "client_quota" and "00:00 UTC" in err["message"] and closed["code"] == 4429


def test_the_global_budget_stops_new_calls_for_everybody():
    client, _ = make(FakeLLM(["x"]), FakeTTS(), {"budget_enabled": True, "budget_global_daily_usd": 0.05, "budget_cost_voice_session_usd": 0.10})
    err, closed = _refused(client)
    assert err["code"] == "global_budget" and "usage limit for today" in err["message"] and closed["code"] == 4429


# ---------------------------------------------------------------- the budget itself
class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_deep_is_stricter_than_quick_and_quotas_are_per_client_per_day():
    clock = Clock()
    b = UsageBudget(Settings(_env_file=None, budget_enabled=True, quota_ask_quick_per_day=3, quota_ask_deep_per_day=1, budget_global_daily_usd=0), clock)
    assert all(b.charge("1.1.1.1", "quick").allowed for _ in range(3)) and not b.charge("1.1.1.1", "quick").allowed
    assert b.charge("2.2.2.2", "quick").allowed  # another client has its own allowance
    assert b.charge("1.1.1.1", "deep").allowed
    d = b.charge("1.1.1.1", "deep")
    assert not d.allowed and d.reason == "client_quota" and 0 < d.retry_after_s <= 86401 and "Deep-mode" in d.message
    clock.t += 86400  # next UTC day: everything resets
    assert b.charge("1.1.1.1", "deep").allowed and b.spent_usd < 1


def test_the_global_budget_is_shared_and_refuses_before_it_is_exceeded():
    b = UsageBudget(Settings(_env_file=None, budget_enabled=True, budget_global_daily_usd=0.10, budget_cost_deep_usd=0.06,
                             quota_ask_deep_per_day=100), Clock())
    assert b.charge("a", "deep").allowed
    d = b.charge("b", "deep")  # 0.06 + 0.06 > 0.10
    assert not d.allowed and d.reason == "global_budget"
    assert abs(b.snapshot()["spent_usd_estimate"] - 0.06) < 1e-9  # a refused request is not charged
    assert UsageBudget(Settings(_env_file=None, budget_enabled=False), Clock()).charge("a", "deep").allowed


def test_concurrency_cap_counts_and_releases():
    c = ConcurrencyCap()
    assert c.acquire("a", 2) and c.acquire("a", 2) and not c.acquire("a", 2) and c.acquire("b", 2)
    c.release("a")
    assert c.acquire("a", 2) and c.acquire("anyone", 0) and c.acquire("anyone", 0)  # 0 = unlimited


# ---------------------------------------------------------------- HTTP quotas and shared context
def _ask_client(chat, **kw):
    rt = runtime(chat)
    return TestClient(create_app(Settings(_env_file=None, **OFF, **kw), agent_runtime=rt)), rt


def test_ask_enforces_the_client_quota_by_mode_with_retry_after_and_exempts_the_admin():
    c, _ = _ask_client(Scripted(("fine", [])), budget_enabled=True, quota_ask_deep_per_day=1, knowledge_admin_token="adm-token")
    with c:
        ok = c.post("/api/knowledge/ask", json={"question": "hi", "thinking_mode": "deep"})
        assert ok.status_code == 200
        no = c.post("/api/knowledge/ask", json={"question": "hi", "thinking_mode": "deep"})
        assert no.status_code == 429 and no.headers["x-limit-reason"] == "client_quota" and int(no.headers["retry-after"]) > 0
        assert "limit" in no.json()["detail"].lower()
        assert c.post("/api/knowledge/ask", json={"question": "hi", "thinking_mode": "quick"}).status_code == 200  # another mode, own allowance
        assert c.post("/api/knowledge/ask", json={"question": "hi", "thinking_mode": "deep"}, headers={"Authorization": "Bearer adm-token"}).status_code == 200


def test_ask_stops_when_the_global_budget_is_spent_before_any_model_call():
    chat = Scripted(("fine", []))
    c, _ = _ask_client(chat, budget_enabled=True, budget_global_daily_usd=0.01, budget_cost_balanced_usd=0.03)
    with c:
        r = c.post("/api/knowledge/ask", json={"question": "hi"})
    assert r.status_code == 429 and r.headers["x-limit-reason"] == "global_budget" and chat.calls == []  # nothing reached the model


def test_conversation_history_is_cleaned_so_it_starts_with_a_user_turn_and_alternates():
    body = AskBody(question="and Qwen?", history=[
        {"role": "assistant", "content": "orphan assistant turn"}, {"role": "user", "content": "tell me about projects"},
        {"role": "assistant", "content": "AgentIQ."}, {"role": "assistant", "content": "And MeetMind."}, {"role": "user", "content": "dangling question"}])
    assert conversation(body) == [{"role": "user", "content": "tell me about projects"}, {"role": "assistant", "content": "AgentIQ.\nAnd MeetMind."},
                                  {"role": "user", "content": "and Qwen?"}]
    assert conversation(AskBody(question="hi")) == [{"role": "user", "content": "hi"}]


def test_ask_passes_the_earlier_turns_to_the_model_and_rejects_oversized_history():
    chat = Scripted(("fine", []))
    c, _ = _ask_client(chat)
    with c:
        r = c.post("/api/knowledge/ask", json={"question": "and Qwen?", "history": [{"role": "user", "content": "projects?"}, {"role": "assistant", "content": "AgentIQ."}]})
        assert r.status_code == 200
        assert [m["role"] for m in chat.calls[0]["messages"]] == ["user", "assistant", "user"]
        assert c.post("/api/knowledge/ask", json={"question": "x", "history": [{"role": "user", "content": "y"}] * 13}).status_code == 422
        assert c.post("/api/knowledge/ask", json={"question": "x", "history": [{"role": "system", "content": "y"}]}).status_code == 422


# ---------------------------------------------------------------- voice: shared context and mode
def test_a_call_continues_the_text_conversation_via_seed_context_and_only_once():
    llm = FakeLLM(["Sure."])
    client, _ = make(llm, FakeTTS())
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        ws.send_json({"type": "seed_context", "history": [{"role": "assistant", "content": "stray"}, {"role": "user", "content": "tell me about projects"},
                                                          {"role": "assistant", "content": "AgentIQ and MeetMind."}]})
        ws.send_json({"type": "seed_context", "history": [{"role": "user", "content": "second seed is ignored"}, {"role": "assistant", "content": "x"}]})
        speak(ws)
        b.pump(lambda: any(is_final_assistant(m) for m in b.msgs))
    roles = [m["role"] for m in llm.calls[0]["messages"]]
    assert roles == ["user", "assistant", "user"] and llm.calls[0]["messages"][0]["content"] == "tell me about projects"
    assert "second seed" not in json.dumps(llm.calls[0]["messages"])


def test_set_mode_switches_the_model_for_the_next_answers_and_is_acknowledged():
    chat = Scripted(("Quick answer.", []), ("Deep answer.", []))
    c, rec, tts, rt = voice(chat)
    try:
        with c.websocket_connect("/ws") as ws:
            b = Browser(ws)
            speak(ws)
            b.pump(lambda: any(is_final_assistant(m) for m in b.msgs), timeout=15)
            ws.send_json({"type": "set_mode", "mode": "deep"})
            b.pump(lambda: any(m.get("type") == "mode_set" for m in b.msgs), timeout=15)
            b.pump(lambda: b.states()[-1:] == ["listening"], timeout=15)
            n = len([m for m in b.msgs if is_final_assistant(m)])
            speak(ws)
            b.pump(lambda: len([m for m in b.msgs if is_final_assistant(m)]) > n, timeout=15)
    finally:
        c.__exit__(None, None, None)
    ack = [m for m in b.msgs if m.get("type") == "mode_set"][0]
    assert ack == {"type": "mode_set", "mode": "deep", "accepted": True}
    assert chat.calls[0]["model"] == Settings(_env_file=None).llm_model and chat.calls[1]["model"] == Settings(_env_file=None).agent_model_deep
    feat = [m for m in b.msgs if m.get("type") == "features"][0]
    assert feat["mode"] == "quick" and feat["max_session_s"] == Settings(_env_file=None).max_session_s


def test_set_mode_is_refused_politely_when_no_agent_answers_and_voice_turns_respect_the_quota():
    client, _ = make(FakeLLM(["x"]), FakeTTS())
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        ws.send_json({"type": "set_mode", "mode": "deep"})
        b.pump(lambda: any(m.get("type") == "mode_set" for m in b.msgs))
    assert [m for m in b.msgs if m.get("type") == "mode_set"][0]["accepted"] is False

    chat = Scripted(("must never be asked", []))
    c, rec, tts, rt = voice(chat, budget_enabled=True, quota_ask_quick_per_day=0 + 1, budget_global_daily_usd=0.0)
    try:
        with c.websocket_connect("/ws") as ws:
            b = Browser(ws)
            speak(ws)
            b.pump(lambda: any(is_final_assistant(m) for m in b.msgs), timeout=15)  # turn 1 uses the single quick answer allowed today
            b.pump(lambda: b.states()[-1:] == ["listening"], timeout=15)
            n = len([m for m in b.msgs if is_final_assistant(m)])
            speak(ws)
            b.pump(lambda: len([m for m in b.msgs if is_final_assistant(m)]) > n, timeout=15)
        last = [m for m in b.msgs if is_final_assistant(m)][-1]["text"]
    finally:
        c.__exit__(None, None, None)
    assert "limit" in last.lower() and len(chat.calls) == 1  # the second answer was spoken as a limit notice and never reached the model


# ---------------------------------------------------------------- contact normaliser
def test_stale_linkedin_spellings_and_placeholder_emails_are_normalised_in_visitor_text():
    set_canonical_linkedin("https://www.linkedin.com/in/chitrakshsuri")
    try:
        text = ("LinkedIn: https://linkedin.com/in/chitraksh-suri and http://www.linkedin.com/in/chitrakshsuri/ and https://linkedin.com/in/chitrakshsuri\n"
                "Mail chitraksh.suri@example.com or chitrakshsuri2005@gmail.com. Someone else: https://linkedin.com/in/jane-doe")
        out, _ = sanitize(text)
        assert out.count("https://www.linkedin.com/in/chitrakshsuri") == 3 and "chitraksh-suri" not in out
        assert "example.com" not in out and "[email removed]" in out and "chitrakshsuri2005@gmail.com" in out  # the real address stays
        assert "https://linkedin.com/in/jane-doe" in out  # other people's profiles are untouched
    finally:
        set_canonical_linkedin("")
