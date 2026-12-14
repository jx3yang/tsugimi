import json
import sqlite3
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from jinja2 import Environment, PackageLoader
from pydantic import BaseModel, Field

from .search import LexicalRetriever, SemanticIndex, search, snapshot


class RequestBody(BaseModel):
    query: str
    kind: Literal["all", "anime", "manga"] = "all"
    k: int = Field(default=10, ge=1, le=100, strict=True)


def create_app(root: Path, *, index: SemanticIndex | None = None) -> FastAPI:
    app = FastAPI(title="Tsugimi")
    template = Environment(
        loader=PackageLoader("tsugimi"), autoescape=True
    ).get_template("index.html")

    def unavailable(request, exc):
        return JSONResponse({"detail": "catalog_unavailable"}, status_code=503)

    for error in (OSError, sqlite3.Error):
        app.add_exception_handler(error, unavailable)

    @app.get("/ready")
    def ready():
        with snapshot(root) as (version, db):
            db.execute("SELECT 1 FROM terms LIMIT 1").fetchone()
            if index is not None:
                index.get(version, LexicalRetriever(db))
            return {"release": version}

    @app.post("/v1/search")
    def query(body: RequestBody):
        try:
            return search(root, body.query, body.kind, body.k, index=index)
        except ValueError:
            raise HTTPException(422, "invalid_query")

    @app.get("/", response_class=HTMLResponse)
    def home():
        return template.render()

    @app.post("/", response_class=HTMLResponse)
    def results(query: str = Form(""), kind: str = Form("all")):
        context = {"query": query, "kind": kind}
        try:
            return template.render(
                **context, result=search(root, query, kind, index=index)
            )
        except ValueError:
            return HTMLResponse(
                template.render(
                    **context, error="Enter 1 to 500 characters and select a medium."
                ),
                422,
            )
        except (OSError, sqlite3.Error):
            return HTMLResponse(
                template.render(
                    **context,
                    error="Catalog unavailable. Run tsugimi demo and try again.",
                ),
                503,
            )

    @app.get("/v1/works/{work_id}")
    def detail(work_id: int, release: str | None = None):
        with snapshot(root) as (version, db):
            if release is not None and release != version:
                raise HTTPException(410, "refresh_search")
            if not 0 < work_id < 2**63:
                raise HTTPException(404, "unknown_work")
            row = db.execute("SELECT body FROM works WHERE id=?", (work_id,)).fetchone()
            if not row:
                raise HTTPException(404, "unknown_work")
            return json.loads(row[0])

    @app.get("/works/{work_id}", response_class=HTMLResponse)
    def work(work_id: int, release: str):
        try:
            return template.render(work=detail(work_id, release))
        except HTTPException as exc:
            return HTMLResponse(
                template.render(error="Work unavailable. Search again."),
                exc.status_code,
            )

    return app
