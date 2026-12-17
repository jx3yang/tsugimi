"""Loopback-only UI and JSON API for the private, pinned research checkout."""

from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .experiment import DEFAULT, run


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    query: str = Field(min_length=1, max_length=500)
    method: Literal["jina-mlp", "hybrid", "compare", "tuned"] = DEFAULT
    k: int = Field(default=10, ge=1, le=20)


def recommend(engine, body):
    import torch

    with torch.inference_mode():
        (entry,) = run(
            engine,
            [body.query],
            body.k,
            body.method == "compare",
            method=DEFAULT if body.method == "compare" else body.method,
        )
    results = {}
    for name, ids in entry.pop("ranked_ids").items():
        entry.pop(name)
        results[name] = [
            {
                **{
                    key: engine.works[i].get(key)
                    for key in ("title", "year", "genres", "description")
                },
                "id": i,
                "upcoming": i in engine.upcoming,
            }
            for i in ids
        ]
    return {**entry, "results": results}


def create_app(predict):
    app = FastAPI(openapi_url=None)
    busy = Lock()
    html = Path(__file__).with_name("studio.html").read_text()
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def local(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != "http://" + request.headers.get("host", ""):
            return JSONResponse({"detail": "Use the local page."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, error):
        return JSONResponse(
            {
                "detail": "Use a query of 1–500 characters, a supported method and 1–20 results."
            },
            status_code=422,
        )

    @app.get("/", response_class=HTMLResponse)
    def home():
        return html

    @app.get("/twilight.webp")
    def artwork():
        return FileResponse(
            Path(__file__).with_name("twilight.webp"), media_type="image/webp"
        )

    @app.post("/v1/recommend")
    def query(body: Recommendation):
        if not busy.acquire(blocking=False):
            raise HTTPException(503, "A search is already running. Retry in a moment.")
        try:
            return predict(body)
        except ValueError as exc:
            message = str(exc)
            if message.startswith(
                (
                    "Unknown title",
                    "Title ",
                    "Unknown exclusion",
                    "Ambiguous",
                    "Expected at least one known",
                    "No matches",
                    "No synopsis",
                )
            ):
                raise HTTPException(422, message) from exc
            raise HTTPException(
                503, "Could not verify this ranking. Check local research assets."
            ) from exc
        except (RuntimeError, OSError, AssertionError) as exc:
            raise HTTPException(
                503, "Ranking unavailable. Check the local runtime or try Hybrid."
            ) from exc
        finally:
            busy.release()

    return app


def serve(engine, port):
    import uvicorn

    uvicorn.run(
        create_app(lambda body: recommend(engine, body)),
        host="127.0.0.1",
        port=port,
        proxy_headers=False,
    )
