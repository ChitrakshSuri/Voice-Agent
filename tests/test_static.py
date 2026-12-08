import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def client():
    return TestClient(create_app(Settings(_env_file=None)))


def test_index_served_at_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Voice Agent" in r.text
    assert r.headers["cache-control"] == "no-cache"


@pytest.mark.parametrize("name", ["app.js", "audio-worklet.js", "player.js", "resampler.js"])
def test_client_scripts_served_as_javascript(client, name):
    r = client.get(f"/{name}")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"]


def test_home_page_links_to_the_call_page(client):
    r = client.get("/")
    assert 'href="call.html"' in r.text
    assert client.get("/call.html").status_code == 200


def test_api_routes_not_shadowed_by_static(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/nope.txt").status_code == 404


def test_stylesheet_is_served_and_linked(client):
    css = client.get("/style.css")
    assert css.status_code == 200 and "text/css" in css.headers["content-type"]
    assert 'href="style.css"' in client.get("/").text


def test_every_element_id_app_js_uses_exists_in_the_page(client):
    import re
    from pathlib import Path

    html = client.get("/call.html").text
    js = (Path(__file__).resolve().parent.parent / "client" / "app.js").read_text()
    wanted = set(re.findall(r"\$\('([A-Za-z]+)'\)", js))
    missing = {i for i in wanted if f'id="{i}"' not in html}
    assert not missing, f"app.js looks up ids that index.html does not have: {missing}"
