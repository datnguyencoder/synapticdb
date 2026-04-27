"""Layer L4 — PatternDecoder.

In the SynapticDB Proof-of-Concept the decoder is a simple lookup table
mapping pattern indices (rows of the Hopfield weight matrix) back to
their original text strings, satisfying the design constraint that
queries return the *original text verbatim*, not a generated summary.

A future, "fully neural" decoder is left as a placeholder for the
eventual learned-decoder follow-up paper.
"""

from __future__ import annotations

from collections.abc import Iterable


class PatternDecoder:
    """Index-to-text lookup for the SynapticDB PoC."""

    def __init__(self) -> None:
        self._index_to_text: list[str] = []

    # ----- mutation -----
    def append(self, text: str) -> int:
        """Register a text string; returns its assigned pattern index."""
        idx = len(self._index_to_text)
        self._index_to_text.append(text)
        return idx

    def extend(self, texts: Iterable[str]) -> list[int]:
        out: list[int] = []
        for t in texts:
            out.append(self.append(t))
        return out

    # ----- read -----
    def __getitem__(self, idx: int) -> str:
        return self._index_to_text[idx]

    def __len__(self) -> int:
        return len(self._index_to_text)

    def get(self, idx: int, default: str | None = None) -> str | None:
        if 0 <= idx < len(self._index_to_text):
            return self._index_to_text[idx]
        return default

    def all_texts(self) -> list[str]:
        return list(self._index_to_text)

    # ----- (de)serialize -----
    def to_dict(self) -> dict:
        return {"index_to_text": list(self._index_to_text)}

    @classmethod
    def from_dict(cls, data: dict) -> PatternDecoder:
        d = cls()
        d._index_to_text = list(data.get("index_to_text", []))
        return d
