from fastapi.testclient import TestClient

from training.studio import create_app


def test_studio_contract_and_errors():
    calls = []

    def recommend(body):
        calls.append(body.method)
        if body.query == "broken":
            raise RuntimeError("secret filesystem details")
        return {"query": body.query, "results": {}}

    with TestClient(create_app(recommend), base_url="http://localhost") as client:
        home = client.get("/")
        assert home.status_code == 200 and "/twilight.webp" in home.text
        assert "img-src 'self'" in home.headers["Content-Security-Policy"]
        artwork = client.get("/twilight.webp")
        assert artwork.headers["content-type"] == "image/webp"
        assert artwork.content[8:12] == b"WEBP"
        assert (
            client.post("/v1/recommend", json={"query": "  hello  "}).json()["query"]
            == "hello"
        )
        assert calls == ["jina-mlp"]
        for bad in [
            {"query": " "},
            {"query": "x" * 501},
            {"method": "wrong"},
            {"k": 21},
            {"k": True},
            {"extra": True},
        ]:
            assert (
                client.post("/v1/recommend", json={"query": "anime", **bad}).status_code
                == 422
            )
        assert (
            client.post(
                "/v1/recommend",
                json={"query": "x"},
                headers={"Origin": "https://example.org"},
            ).status_code
            == 403
        )
        assert client.get("/", headers={"Host": "example.org"}).status_code == 400
        assert calls == ["jina-mlp"]
        response = client.post("/v1/recommend", json={"query": "broken"})
        assert response.status_code == 503 and "secret" not in response.text


def test_studio_busy_recovery_and_body_contract():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    entered = Event()
    release = Event()

    def recommend(body):
        if body.query == "wait":
            entered.set()
            assert release.wait(10)
        if body.query == "missing":
            raise ValueError("Unknown title 'missing'")
        return {"query": body.query}

    with (
        TestClient(create_app(recommend), base_url="http://127.0.0.1") as client,
        ThreadPoolExecutor(1) as pool,
    ):
        path = "/v1/recommend"
        first = pool.submit(client.post, path, json={"query": "wait"})
        try:
            assert entered.wait(5)
            assert client.post(path, json={"query": "second"}).status_code == 503
        finally:
            release.set()
        assert first.result().status_code == 200
        assert client.post(path, json={"query": "missing"}).status_code == 422
        response = client.post(path, json={"query": "ok", "method": "compare", "k": 20})
        assert response.json() == {"query": "ok"}
        assert response.headers["Cache-Control"] == "no-store"
