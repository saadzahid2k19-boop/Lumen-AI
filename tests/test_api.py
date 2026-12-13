import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["stories"] > 0


def test_feed(client):
    r = client.post("/feed", json={"clicks": [0, 5, 9], "explore": 0.2, "size": 8, "seed": 0})
    assert r.status_code == 200 and len(r.json()["stories"]) == 8
    assert "X-Seconds" in r.headers


def test_feed_rejects_bad_input(client):
    assert client.post("/feed", json={"clicks": [10 ** 6]}).status_code == 404
    assert client.post("/feed", json={"explore": 0.9}).status_code == 422


def test_article_and_search(client):
    assert client.get("/articles/3").json()["i"] == 3
    assert client.get("/articles/999999").status_code == 404
    assert client.get("/search", params={"q": "Trump"}).json()["stories"]


def test_clickbait_without_model_is_503(client):
    assert client.post("/clickbait", json={"headline": "You won't believe this"}).status_code == 503


def test_rewrite(client, fake_gemini):
    r = client.post("/rewrite", json={"headline": "This town did something amazing", "article_text": "Bus lanes."})
    assert r.status_code == 200 and r.json()["rewrite"].startswith("Council")


def test_daily_limit(client, fake_gemini, monkeypatch):
    monkeypatch.setenv("LUMEN_DAILY_LIMIT", "1")
    api.STATE["usage"]["rewrites"] = 1
    assert client.post("/rewrite", json={"headline": "Another teaser headline"}).status_code == 429


def test_monitoring_counts_requests(client):
    client.get("/articles/1")
    m = client.get("/monitoring").json()
    assert m["requests"] >= 1 and "/articles/{i}" in m["endpoints"]
