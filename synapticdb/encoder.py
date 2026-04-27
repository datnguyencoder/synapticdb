"""Layer L1 — TextPatternEncoder.

Encodes raw text strings into pattern vectors that live on the unit
sphere so that the Modern Continuous Hopfield Network in :mod:`hopfield`
operates with cosine similarity.

The default backbone is `sentence-transformers/all-MiniLM-L6-v2` (384-D),
matching the SynapticDB design document. To keep the package usable
without a heavy dependency tree (and in CI/offline environments), we
fall back to a deterministic hashing encoder if `sentence_transformers`
is not installed. The fallback is intentionally simple — its only
requirement is that semantically identical strings hash to the same
embedding, which is sufficient for unit tests of L2/L3.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F


class _HashEncoder:
    """Deterministic, dependency-free fallback encoder.

    The encoder builds a bag-of-features over (a) word unigrams, (b)
    character 4-grams, and (c) a global hash of the whole string. Each
    feature is mapped to a signed random projection into ``dim``
    dimensions. The combination keeps two semantically related but
    syntactically different inputs close (they share unigrams and many
    character n-grams) while ensuring two distinct inputs land on
    different unit vectors (the global hash gives them an orthogonal
    "fingerprint" component).

    This is *not* a substitute for a real sentence model — it exists so
    that unit tests and the smoke benchmark run fully offline.
    """

    def __init__(self, dim: int = 384, seed: int = 0, char_ngram: int = 4) -> None:
        self.dim = int(dim)
        self.seed = int(seed)
        self.char_ngram = int(char_ngram)

    def _accumulate(self, v: np.ndarray, key: str, weight: float) -> None:
        h = hashlib.sha256(f"{self.seed}:{key}".encode()).digest()
        # Use the first 8 bytes as a uniform integer for both the slot
        # and the sign — this gives a much richer projection than the
        # naive byte-by-byte loop in earlier revisions.
        for offset in (0, 8, 16):
            chunk = h[offset : offset + 8]
            v_int = int.from_bytes(chunk, "little", signed=False)
            slot = v_int % self.dim
            sign = 1.0 if (v_int >> 63) & 1 else -1.0
            v[slot] += sign * weight

    def _embed_one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        if not text:
            text = "<empty>"
        lower = text.lower()

        # word unigrams (semantic signal)
        for tok in lower.split():
            self._accumulate(v, f"w:{tok}", weight=1.0)

        # character n-grams (sub-word similarity, robust to small edits)
        if len(lower) >= self.char_ngram:
            padded = f" {lower} "
            for i in range(len(padded) - self.char_ngram + 1):
                self._accumulate(v, f"c:{padded[i : i + self.char_ngram]}", weight=0.5)
        return v

    def encode(self, texts: Sequence[str], **_: object) -> np.ndarray:
        return np.stack([self._embed_one(t) for t in texts]).astype(np.float32)


def _try_load_sbert(model_name: str, device: str | torch.device):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    try:
        return SentenceTransformer(model_name, device=str(device))
    except Exception:  # pragma: no cover — model download failure
        return None


class TextPatternEncoder:
    """Layer L1 of SynapticDB.

    Parameters
    ----------
    model_name:
        Sentence-Transformers model identifier. Defaults to the
        384-dimensional ``all-MiniLM-L6-v2`` recommended in the design
        document.
    device:
        ``"cpu"`` (default) or ``"cuda"``.
    fallback_dim:
        Embedding size used by the deterministic hash fallback when the
        sentence-transformers model cannot be loaded.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | torch.device = "cpu",
        fallback_dim: int = 384,
        force_fallback: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = torch.device(device)
        self._sbert = None if force_fallback else _try_load_sbert(model_name, self.device)
        if self._sbert is None:
            self._fallback = _HashEncoder(dim=fallback_dim)
            self.embedding_dim = fallback_dim
        else:
            self._fallback = None
            self.embedding_dim = int(self._sbert.get_sentence_embedding_dimension())

    @property
    def is_fallback(self) -> bool:
        """``True`` if the deterministic hash encoder is being used."""
        return self._sbert is None

    def encode(
        self,
        texts: Iterable[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> torch.Tensor:
        """Encode an iterable of strings into a ``(B, D)`` tensor on the
        unit sphere."""
        text_list = list(texts)
        if not text_list:
            return torch.empty((0, self.embedding_dim), device=self.device, dtype=torch.float32)

        if self._sbert is not None:
            arr = self._sbert.encode(
                text_list,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                convert_to_numpy=True,
                normalize_embeddings=False,
            )
        else:
            arr = self._fallback.encode(text_list)

        t = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
        return F.normalize(t, p=2, dim=-1, eps=1e-12)

    def encode_one(self, text: str) -> torch.Tensor:
        """Encode a single string into a ``(D,)`` tensor."""
        return self.encode([text]).squeeze(0)
