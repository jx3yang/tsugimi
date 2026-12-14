"""Offline source adapter. No live or bulk access."""

import unicodedata

from pydantic import BaseModel, ConfigDict, Field


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


class Record(BaseModel):
    model_config = ConfigDict(strict=True)
    id: int = Field(gt=0, le=2**62 - 1)
    title: dict[str, str | None]
    type: str = Field(pattern="^(ANIME|MANGA)$")
    isAdult: bool | None = None
    description: str | None = None
    seasonYear: int | None = None
    startDate: dict[str, int | None] | None = None
    genres: list[str] | None = None
    synonyms: list[str] | None = None

    @property
    def key(self) -> int:
        return self.id * 2 + int(self.type == "MANGA")

    def display(self, extra: list[str]) -> dict | None:
        if self.isAdult is not False or any(
            normalize(g) == "hentai" for g in self.genres or []
        ):
            return None
        titles = [
            t.strip()
            for t in (
                self.title.get("english"),
                self.title.get("romaji"),
                self.title.get("native"),
            )
            if t and t.strip()
        ]
        if not titles:
            return None
        year = (
            self.seasonYear
            if self.type == "ANIME"
            else (self.startDate or {}).get("year")
        )
        aliases = sorted(
            {
                normalize(t)
                for t in titles + (self.synonyms or []) + extra
                if normalize(t)
            }
        )
        return {
            "id": self.key,
            "kind": self.type.lower(),
            "title": titles[0],
            "year": year,
            "aliases": aliases,
            "description": self.description or "",
            "genres": self.genres or [],
            "source": "Synthetic demo",
        }


class Info(BaseModel):
    model_config = ConfigDict(strict=True)
    currentPage: int = Field(ge=1)
    hasNextPage: bool


class Page(BaseModel):
    pageInfo: Info
    media: list[Record]


def demo() -> list[dict]:
    def page(n, more, *rows):
        return {
            "data": {
                "Page": {
                    "pageInfo": {"currentPage": n, "hasNextPage": more},
                    "media": list(rows),
                }
            }
        }

    def item(i, kind, title, **fields):
        return dict(id=i, type=kind, title={"english": title}, isAdult=False, **fields)

    return [
        page(
            1,
            True,
            item(
                1,
                "ANIME",
                "Glass Harbor",
                seasonYear=2023,
                description="A lighthouse keeper receives letters from tomorrow.",
            ),
            item(
                1,
                "MANGA",
                "Glass Harbor",
                startDate={"year": 2019},
                description="A cartographer traces a vanishing coastline.",
            ),
        ),
        page(
            2,
            True,
            item(2, "MANGA", "Paper Moon"),
            item(
                3,
                "ANIME",
                "Night Train",
                description="Two sisters follow an abandoned railway through the clouds.",
            ),
        ),
        page(
            3,
            False,
            item(4, "ANIME", "Hidden") | {"isAdult": None},
            item(
                5,
                "MANGA",
                "Signal Garden",
                description="A botanist decodes radio messages from a lost city.",
            ),
        ),
    ]


# Verified synthetic crosswalk, keyed by source identity and medium.
EXTRA = {("ANIME", 1): ["Harbor of Glass"]}
