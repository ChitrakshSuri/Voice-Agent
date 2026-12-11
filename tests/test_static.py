"""The backend serves no web page; the client files are checked on disk (nginx serves them in the `web` container)."""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

CLIENT = Path(__file__).resolve().parent.parent / "client"


@pytest.fixture
def client():
    return TestClient(create_app(Settings(_env_file=None)))


def test_backend_serves_no_frontend(client):
    r = client.get("/")
    assert r.json()["service"] == "voice-agent-backend"
    assert client.get("/call.html").status_code == 404
    assert client.get("/app.js").status_code == 404
    assert client.get("/health").json() == {"status": "ok"}


def test_home_page_offers_voice_and_text_as_separate_pages():
    home = (CLIENT / "index.html").read_text()
    assert 'href="voice"' in home and 'href="chat"' in home and "Talk to AUDÉ" in home and "Chat with AUDÉ" in home
    assert "Explore my work" not in home and "projects-grid" not in home  # AUDÉ is not a second portfolio
    assert 'href="https://www.chitrakshsuri.in/"' in home  # one simple link to the real portfolio
    assert 'href="brand.css"' in home and 'src="home.js"' in home
    for page, script in (("chat.html", "chat-page.js"), ("voice.html", "voice.js")):
        assert f'src="{script}"' in (CLIENT / page).read_text()
    assert (CLIENT / "call.html").exists()  # the old minimal call page stays as a debug client


def test_pages_link_the_stylesheet_and_script():
    call = (CLIENT / "call.html").read_text()
    assert 'href="style.css"' in call and 'src="app.js"' in call
    for name in ("style.css", "app.js", "app.css", "voice.css", "brand.css", "home.css", "home.js", "viz.js", "ui.js", "chat-page.js", "voice.js",
                 "chat.js", "call.js", "store.js", "widget.js", "player.js", "resampler.js", "audio-worklet.js"):
        assert (CLIENT / name).exists(), name


def _ids(js_name, html_name):
    html = (CLIENT / html_name).read_text()
    wanted = set(re.findall(r"\$\('([A-Za-z0-9]+)'\)", (CLIENT / js_name).read_text())) | set(re.findall(r"\$\('([A-Za-z0-9]+)'\)", (CLIENT / "ui.js").read_text()))
    return {i for i in wanted if f'id="{i}"' not in html}


def test_every_element_id_each_page_script_uses_exists_in_its_page():
    assert not _ids("chat-page.js", "chat.html")
    assert not _ids("voice.js", "voice.html")


def test_text_chat_has_no_voice_and_voice_does_not_start_by_itself():
    chat_js = (CLIENT / "chat-page.js").read_text()
    chat_html = (CLIENT / "chat.html").read_text()
    # starting a text chat must never touch the microphone or the voice socket
    assert "call.js" not in chat_js and "getUserMedia" not in chat_js and "VoiceCall" not in chat_js and "/ws" not in chat_js
    assert 'id="wave"' not in chat_html and 'id="startBtn"' not in chat_html
    voice_js = (CLIENT / "voice.js").read_text()
    # the voice page asks for the microphone only inside start(), which only the buttons call; the old shared-context hooks are gone
    assert voice_js.count("call.start(") == 1 and "$('startBtn').onclick = start" in voice_js
    assert "store.js" not in voice_js and "conv." not in voice_js and "seed_context" not in voice_js and "history:" not in voice_js
    assert "location.href" not in voice_js and "location.assign" not in voice_js  # ending a call never navigates away


def test_assistant_pages_are_csp_friendly_and_never_inject_html():
    for page in ("chat.html", "voice.html", "index.html"):
        html = (CLIENT / page).read_text()
        assert "<script>" not in html and " onclick=" not in html and 'style="' not in html, page  # CSP: script-src/style-src 'self'
    for name in ("chat-page.js", "chat.js", "call.js", "store.js", "viz.js", "home.js", "ui.js", "voice.js"):
        src = (CLIENT / name).read_text()
        assert "innerHTML" not in src and "insertAdjacentHTML" not in src and "eval(" not in src, name  # model output is untrusted


def test_every_element_id_app_js_uses_exists_in_the_call_page():
    html = (CLIENT / "call.html").read_text()
    js = (CLIENT / "app.js").read_text()
    wanted = set(re.findall(r"\$\('([A-Za-z]+)'\)", js))
    missing = {i for i in wanted if f'id="{i}"' not in html}
    assert not missing, f"app.js looks up ids that call.html does not have: {missing}"


def test_nginx_proxies_ws_and_health_to_the_backend():
    conf = (CLIENT.parent / "frontend" / "nginx.conf").read_text()
    assert "location /ws" in conf and "proxy_pass http://app:8000" in conf and "location = /health" in conf
