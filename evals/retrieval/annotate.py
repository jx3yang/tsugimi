"""Review a private shuffled candidate pool on loopback."""

import argparse
import fcntl
import json
import os
import secrets
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from jinja2 import Environment, FileSystemLoader
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .experiment import _unique_fields


class Card(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    qid: str
    query: str
    kind: Literal["anime", "manga", "all"]
    work_id: int = Field(gt=0)
    work_kind: Literal["anime", "manga"]
    title: str
    text: str
    credit: str | None = None

    @property
    def key(self) -> tuple[str, int]:
        return self.qid, self.work_id


class Review:
    def __init__(self, pool: Path, output: Path):
        self.path = output
        self.stamp = output.with_suffix(".tsv.pool-sha256")
        if (
            output.suffix != ".tsv"
            or output.is_symlink()
            or self.stamp.is_symlink()
            or pool.resolve() in {output.resolve(), self.stamp.resolve()}
        ):
            raise ValueError("Choose a separate local .tsv path")
        raw = pool.read_bytes()
        self.cards = []
        self.keys: set[tuple[str, int]] = set()
        for n, line in enumerate(raw.splitlines(), 1):
            try:
                row = Card.model_validate(
                    json.loads(line, object_pairs_hook=_unique_fields)
                )
            except ValueError:
                raise ValueError(f"Invalid blind pool row {n}") from None
            if (
                not row.qid.isprintable()
                or not all(x.strip() for x in (row.qid, row.title, row.query))
                or row.key in self.keys
                or row.kind not in ("all", row.work_kind)
            ):
                raise ValueError(f"Invalid or duplicate blind pool row {n}")
            self.cards.append(row)
            self.keys.add(row.key)
        if not self.cards:
            raise ValueError("Empty pool")
        # Bind the output to the exact private input, including evidence and order.
        self.digest = sha256(raw).hexdigest()
        if not self.stamp.exists():
            if output.exists() and output.stat().st_size:
                raise ValueError("Existing judgments have no pool fingerprint")
            with self.stamp.open("x") as f:
                f.write(self.digest)
        self.read()

    def read(self) -> dict[tuple[str, int], int]:
        if (
            self.path.is_symlink()
            or self.stamp.is_symlink()
            or self.stamp.read_text() != self.digest
        ):
            raise ValueError("Judgments belong to another pool or path")
        grades: dict[tuple[str, int], int] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf8").splitlines():
                qid, wid, grade = line.split("\t")
                key = qid, int(wid)
                if (
                    key not in self.keys
                    or key in grades
                    or grade not in ("0", "1", "2")
                ):
                    raise ValueError("Invalid saved judgments")
                grades[key] = int(grade)
        return grades

    def write(self, grades: dict[tuple[str, int], int]) -> None:
        with NamedTemporaryFile(
            "w", encoding="utf8", dir=self.path.parent, delete=False
        ) as f:
            try:
                for card in self.cards:
                    if card.key in grades:
                        f.write(f"{card.qid}\t{card.work_id}\t{grades[card.key]}\n")
                f.flush()
                os.fsync(f.fileno())
                os.replace(f.name, self.path)
            finally:
                Path(f.name).unlink(missing_ok=True)


def create_app(pool: Path, output: Path) -> FastAPI:
    review = Review(pool, output)
    template = Environment(
        loader=FileSystemLoader(Path(__file__).parent), autoescape=True
    ).get_template("annotate.html")
    app = FastAPI(openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    token = secrets.token_hex(32)
    total = len(review.cards)

    def version(grades):
        return sha256(str(sorted(grades.items())).encode()).hexdigest()

    def next_item(grades, after=0):
        for offset in range(total):
            i = (after + offset) % total
            if review.cards[i].key not in grades:
                return i + 1
        return None

    @app.get("/", response_class=HTMLResponse)
    def show(item: int | None = None):
        try:
            grades = review.read()
        except (OSError, ValueError):
            raise HTTPException(
                503, "Cannot read judgments. Check the local files."
            ) from None
        position = next_item(grades) if item is None else item
        if position is not None and not 1 <= position <= total:
            raise HTTPException(404, "Unknown item")
        card = review.cards[position - 1] if position else None
        page = template.render(
            card=card,
            item=position,
            total=total,
            done=len(grades),
            current=grades.get(card.key) if card else None,
            token=token,
            revision=version(grades),
        )
        return HTMLResponse(
            page,
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
                "Referrer-Policy": "no-referrer",
            },
        )

    @app.post("/")
    def save(
        item: Annotated[int, Form()],
        grade: Annotated[str, Form()],
        form_token: Annotated[str, Form(alias="token")],
        revision: Annotated[str, Form()] = "",
    ):
        if not secrets.compare_digest(form_token.encode(), token.encode()):
            raise HTTPException(403, "Reload the review page")
        if not 1 <= item <= total or grade not in {"0", "1", "2", "skip"}:
            raise HTTPException(422, "Invalid item or grade")
        try:
            with review.stamp.open("r") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                grades = review.read()
                if version(grades) != revision:
                    raise HTTPException(
                        409, "Your review changed. Reload before saving."
                    )
                key = review.cards[item - 1].key
                if grade == "skip":
                    grades.pop(key, None)
                else:
                    grades[key] = int(grade)
                review.write(grades)
        except (OSError, ValueError):
            raise HTTPException(
                503, "Could not save judgments. Check local files and retry."
            ) from None
        following = next_item(grades, item)
        return RedirectResponse(f"/?item={following}" if following else "/", 303)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("judgments", type=Path)
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    try:
        app = create_app(args.pool, args.judgments)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
