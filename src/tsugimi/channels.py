"""Pinned local plot vectors and optional soft reference expansion."""

import re
from importlib import import_module
from pathlib import Path
from typing import Any

from .intent import Intent, canonical
from .minilm import MiniLM
from .retrieval import Encoder


class SemanticChannel:
    def __init__(
        self,
        ids: Any,
        matrix: Any,
        encoder: Encoder,
        themes: dict[int, tuple[str, ...]],
    ):
        self.np = import_module("numpy")
        self.ids = ids.tolist()
        self.positions = {wid: i for i, wid in enumerate(self.ids)}
        self.matrix = matrix
        self.encoder = encoder
        self.themes = themes

    @classmethod
    def open(
        cls, database: Path, vectors: Path, model: Path, enrichment: Path | None = None
    ):
        from .vectors import load

        ids, matrix = load(vectors, database)
        themes = {}
        if enrichment:
            from .enrich import load as load_themes

            themes = load_themes(enrichment, database)
        return cls(ids, matrix, MiniLM(model), themes)

    def expand(self, plan: Intent) -> list[str]:
        return list(
            dict.fromkeys(
                canonical(tag)
                for wid in plan.references
                for tag in self.themes.get(wid, ())
                if canonical(tag) not in plan.exclude
            )
        )[:12]

    def _encode(self, text: str):
        v = self.np.asarray(
            self.encoder.encode_queries([text])[0], dtype=self.np.float32
        )
        norm = self.np.linalg.norm(v)
        if not self.np.isfinite(norm) or not norm:
            raise ValueError("Invalid query vector")
        return v / norm

    def score(self, query: str, plan: Intent) -> dict[int, float]:
        # Every reference has equal weight. Generated terms have no authority
        # to add or remove filters, seeds or candidate IDs.
        if plan.references:
            v = self.matrix[[self.positions[i] for i in plan.references]].mean(axis=0)
            if tags := self.expand(plan):
                v = 0.8 * v + 0.2 * self._encode(", ".join(tags))
        elif plan.mode == "discover":
            if not plan.include:
                return {}
            v = self._encode(", ".join(plan.include))
        else:
            text = re.sub(
                r"^(?:i want (?:an? |some )?|recommend (?:me )?)?(?:anime|shows?) (?:about|where|in which) ",
                "",
                query.strip(),
                flags=re.IGNORECASE,
            )
            v = self._encode(text or query)
        sims = self.np.einsum("ij,j->i", self.matrix, v)
        return dict(zip(self.ids, sims.tolist(), strict=True))
