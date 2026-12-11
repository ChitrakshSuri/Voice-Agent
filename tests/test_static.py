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


def test_home_page_is_the_landing_and_links_to_the_assistant():
    home = (CLIENT / "index.html").read_text()
    assert 'href="assistant.html?call=1"' in home and 'href="assistant.html"' in home  # call and chat buttons
    page = (CLIENT / "assistant.html").read_text()
    assert 'src="main.js"' in page and 'href="app.css"' in page
    assert (CLIENT / "call.html").exists()  # the old minimal call page stays as a debug client


def test_pages_link_the_stylesheet_and_script():
    call = (CLIENT / "call.html").read_text()
    assert 'href="style.css"' in call and 'src="app.js"' in call
    for name in ("style.css", "app.js", "app.css", "main.js", "chat.js", "call.js", "store.js", "widget.js",
                 "player.js", "resampler.js", "audio-worklet.js"):
        assert (CLIENT / name).exists()


def test_every_element_id_main_js_uses_exists_in_the_assistant_page():
    html = (CLIENT / "assistant.html").read_text()
    js = (CLIENT / "main.js").read_text()
    wanted = set(re.findall(r"\$\('([A-Za-z]+)'\)", js)) | set(re.findall(r"\[\s*'(\w+)'\s*,\s*'(\w+)'\s*\]", js) and [])
    missing = {i for i in wanted if f'id="{i}"' not in html}
    assert not missing, missing


def test_assistant_page_is_csp_friendly_and_never_injects_html():
    html = (CLIENT / "assistant.html").read_text()
    assert "<script>" not in html and " onclick=" not in html and 'style="' not in html  # CSP: script-src/style-src 'self'
    for name in ("main.js", "chat.js", "call.js", "store.js"):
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
