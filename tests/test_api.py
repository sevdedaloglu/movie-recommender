from fastapi.testclient import TestClient

from app.main import build_app


def test_health_and_user_recommendation(tiny_engine):
    application = build_app(load_on_startup=False)
    application.state.engine = tiny_engine
    with TestClient(application) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["movies"] == 6
        assert health.json()["two_tower"] is True

        page = client.get("/")
        assert page.status_code == 200
        assert "Movie shelf" in page.text

        recommended = client.get("/recommend/user/user/1?k=3")
        assert recommended.status_code == 200
        body = recommended.json()
        assert body["strategy"] == "user"
        assert len(body["items"]) == 3
        assert all("title" in item and "why" in item for item in body["items"])


def test_missing_movie_and_bad_strategy(tiny_engine):
    application = build_app(load_on_startup=False)
    application.state.engine = tiny_engine
    with TestClient(application) as client:
        missing = client.get("/recommend/movie/content/999")
        assert missing.status_code == 404
        bad = client.get("/recommend/user/not-a-model/1")
        assert bad.status_code == 400
        invalid_k = client.get("/recommend/popular?k=0")
        assert invalid_k.status_code == 422


def test_onboarding_and_cold_start(tiny_engine):
    application = build_app(load_on_startup=False)
    application.state.engine = tiny_engine
    with TestClient(application) as client:
        cold = client.get("/recommend/user/content/42?k=2")
        assert cold.status_code == 200
        assert cold.json()["fallback"] == "popularity"
        onboard = client.post("/recommend/onboarding", json={"genres": ["Comedy"], "k": 2})
        assert onboard.status_code == 200
        assert all("Comedy" in item["genres"] for item in onboard.json()["items"])
        empty = client.post("/recommend/onboarding", json={"genres": [], "k": 2})
        assert empty.status_code == 422


def test_metrics_endpoint_when_file_is_absent(tiny_engine, monkeypatch, tmp_path):
    import app.main as main_module

    monkeypatch.setattr(main_module, "METRICS_PATH", tmp_path / "missing.json")
    application = build_app(load_on_startup=False)
    application.state.engine = tiny_engine
    with TestClient(application) as client:
        response = client.get("/metrics")
        assert response.status_code == 404
