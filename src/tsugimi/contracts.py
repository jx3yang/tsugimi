"""Stable seam between catalog, candidate generation and evaluation."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Document:
    id: int
    title: str
    kind: str
    text: str


class Retriever(Protocol):
    def retrieve(self, query: str, kind: str, k: int) -> list[int]:
        """Return distinct work IDs, best first. Filter kind before truncation."""
        ...
