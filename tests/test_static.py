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


def test_api_routes_not_shadowed_by_static(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/nope.txt").status_code == 404
