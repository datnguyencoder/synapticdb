"""High-level SynapticDB API stitching together L1–L4 and EWC.

A :class:`SynapticDB` instance behaves like a tiny, in-process,
text-in/text-out database whose entire state lives in the weight matrix
of a Modern Continuous Hopfield Network::

    db = SynapticDB()
    ids = db.insert(["Paris is the capital of France.",
                     "Tokyo is the capital of Japan."])
    answer = db.query("What is the capital of France?")  # -> stored text

Persistence is provided through :meth:`save` / :meth:`load`.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .decoder import PatternDecoder
from .encoder import TextPatternEncoder
from .ewc import EWCHopfieldLayer, EWCSnapshot
from .hopfield import RetrievalResult


@dataclass
class QueryResult:
    """Result of a single text query."""

    text: str | None
    index: int
    score: float
    converged: bool
    iterations: int
    latency_s: float


@dataclass
class BatchQueryStats:
    """Aggregate statistics over a batch query (used by the benchmark)."""

    indices: list[int]
    texts: list[str | None]
    scores: list[float]
    converged: list[bool]
    iterations: list[int]
    total_latency_s: float


class SynapticDB:
    """A SynapticDB instance.

    Parameters
    ----------
    embedding_dim:
        Override the encoder dimension. By default it is taken from the
        encoder once it has been initialised.
    encoder:
        Pre-built :class:`TextPatternEncoder`. Useful for tests where
        you want to force the deterministic hash backend
        (``force_fallback=True``).
    beta, max_iter, tol:
        Hopfield retrieval hyper-parameters. The defaults
        (``beta=8.0``, ``max_iter=15``, ``tol=1e-4``) follow the
        SynapticDB design document.
    ewc_lambda:
        Strength of the EWC anchor used by
        :meth:`insert_batch_with_ewc`.
    """

    def __init__(
        self,
        embedding_dim: int | None = None,
        encoder: TextPatternEncoder | None = None,
        beta: float = 8.0,
        max_iter: int = 15,
        tol: float = 1e-4,
        ewc_lambda: float = 5000.0,
        device: str | torch.device = "cpu",
        encoder_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.encoder = encoder or TextPatternEncoder(model_name=encoder_model, device=device)
        if embedding_dim is None:
            embedding_dim = self.encoder.embedding_dim
        elif embedding_dim != self.encoder.embedding_dim:
            raise ValueError(
                f"embedding_dim={embedding_dim} disagrees with the encoder ({self.encoder.embedding_dim})."
            )
        self.embedding_dim = embedding_dim
        self.device = torch.device(device)
        self.layer = EWCHopfieldLayer(
            embedding_dim=embedding_dim,
            beta=beta,
            max_iter=max_iter,
            tol=tol,
            device=self.device,
            ewc_lambda=ewc_lambda,
        )
        self.decoder = PatternDecoder()

    # ------------------------------------------------------------ inspection
    def __len__(self) -> int:
        return self.layer.num_patterns

    @property
    def num_patterns(self) -> int:
        return self.layer.num_patterns

    def memory_footprint_mb(self) -> float:
        return self.layer.memory_footprint_mb()

    def info(self) -> dict:
        return {
            "num_patterns": self.num_patterns,
            "embedding_dim": self.embedding_dim,
            "beta": self.layer.beta,
            "max_iter": self.layer.max_iter,
            "tol": self.layer.tol,
            "ewc_lambda": self.layer.ewc_lambda,
            "memory_mb": self.memory_footprint_mb(),
            "encoder_is_fallback": self.encoder.is_fallback,
        }

    # ---------------------------------------------------------------- INSERT
    def insert(self, texts: str | Sequence[str]) -> list[int]:
        """Imprint one or more texts. Returns the assigned pattern indices."""
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return []
        patterns = self.encoder.encode(list(texts))
        idxs = self.layer.imprint(patterns).tolist()
        # keep the decoder index_to_text aligned with W rows
        for t, i in zip(texts, idxs):
            assigned = self.decoder.append(t)
            assert assigned == i, (
                "decoder/Hopfield index mismatch — did you mutate the layer manually?"
            )
        return idxs

    def insert_batch_with_ewc(
        self,
        texts: Sequence[str],
        consolidate_before: bool = True,
        finetune_steps: int = 50,
        finetune_lr: float = 1e-2,
        verbose: bool = False,
    ) -> dict:
        """Imprint a *new batch* while protecting previously stored
        patterns via EWC.

        The flow follows Kirkpatrick et al.'s recipe applied to a Hopfield
        store:

        1. Optionally take an EWC snapshot of the current weights so that
           the *previous* patterns become anchored.
        2. Imprint the new patterns.
        3. Run a short fine-tuning loop that minimises ``ewc_loss`` —
           because an empty fine-tune on a freshly imprinted layer
           returns the identity, this step only matters once you start
           composing multiple consolidations or once a future user
           subclass adds a task-specific data term.

        The intent of step 3 is to be a hook for users who want to
        finetune their patterns with additional objectives while still
        respecting the EWC penalty.
        """
        if not texts:
            return {"inserted": 0}

        if consolidate_before and self.num_patterns > 0:
            self.layer.consolidate()

        before = self.num_patterns
        ids = self.insert(texts)

        if finetune_steps > 0 and self.layer.snapshots:
            opt = torch.optim.SGD([self.layer.weight], lr=finetune_lr)
            for step in range(finetune_steps):
                opt.zero_grad(set_to_none=True)
                loss = self.layer.loss()
                if not loss.requires_grad:
                    break
                loss.backward()
                opt.step()
                if verbose and step % 10 == 0:
                    print(f"[ewc-finetune] step={step} loss={loss.item():.6f}")
            # Re-normalize all rows back onto the unit sphere — the EWC
            # update may push them slightly off.
            with torch.no_grad():
                normed = F.normalize(self.layer.stored(), p=2, dim=-1, eps=1e-12)
                self.layer.weight.data[: self.layer.num_patterns] = normed

        return {
            "inserted": len(ids),
            "ids": ids,
            "patterns_before": before,
            "patterns_after": self.num_patterns,
            "snapshots": len(self.layer.snapshots),
        }

    def consolidate(self) -> EWCSnapshot:
        """Force an EWC snapshot of the current state."""
        return self.layer.consolidate()

    # ----------------------------------------------------------------- QUERY
    def query(self, text: str, return_state: bool = False) -> QueryResult:
        """Single-text query → energy descent → original text."""
        t0 = time.perf_counter()
        emb = self.encoder.encode_one(text).unsqueeze(0)
        result = self.layer.retrieve(emb)
        latency = time.perf_counter() - t0

        idx = int(result.indices[0].item())
        score = float(F.normalize(result.final_state[0], p=2, dim=-1).dot(emb[0]).item())
        return QueryResult(
            text=self.decoder.get(idx),
            index=idx,
            score=score,
            converged=bool(result.converged[0].item()),
            iterations=int(result.iterations[0].item()),
            latency_s=latency,
        )

    def query_batch(self, texts: Sequence[str]) -> BatchQueryStats:
        if not texts:
            return BatchQueryStats([], [], [], [], [], 0.0)
        t0 = time.perf_counter()
        embs = self.encoder.encode(list(texts))
        result = self.layer.retrieve(embs)
        latency = time.perf_counter() - t0
        idxs = result.indices.tolist()
        scores = (
            F.normalize(result.final_state, p=2, dim=-1)
            .mul(embs)
            .sum(dim=-1)
            .tolist()
        )
        return BatchQueryStats(
            indices=idxs,
            texts=[self.decoder.get(i) for i in idxs],
            scores=scores,
            converged=result.converged.tolist(),
            iterations=result.iterations.tolist(),
            total_latency_s=latency,
        )

    # ---------------------------------------------------------------- DELETE
    def delete(self, indices: Iterable[int]) -> None:
        """Soft-delete (Anti-Hebbian placeholder) — see design doc § 5.2."""
        idx_list = list(indices)
        if not idx_list:
            return
        idx_tensor = torch.as_tensor(idx_list, dtype=torch.long, device=self.layer.weight.device)
        self.layer.remove(idx_tensor)

    # ------------------------------------------------------- (de)serialize
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        payload = {
            "layer": self.layer.state_dict_extra(),
            "decoder": self.decoder.to_dict(),
            "ewc_lambda": self.layer.ewc_lambda,
            "snapshots": [
                {"weight": s.weight.cpu(), "fisher": s.fisher.cpu()}
                for s in self.layer.snapshots
            ],
        }
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path: str,
        encoder: TextPatternEncoder | None = None,
        device: str | torch.device = "cpu",
    ) -> SynapticDB:
        payload = torch.load(path, map_location=str(device), weights_only=False)
        emb_dim = int(payload["layer"]["embedding_dim"])
        db = cls(
            embedding_dim=emb_dim,
            encoder=encoder
            or TextPatternEncoder(force_fallback=True, fallback_dim=emb_dim, device=device),
            beta=float(payload["layer"]["beta"]),
            max_iter=int(payload["layer"]["max_iter"]),
            tol=float(payload["layer"]["tol"]),
            ewc_lambda=float(payload.get("ewc_lambda", 5000.0)),
            device=device,
        )
        db.layer.load_state_dict_extra(payload["layer"])
        db.decoder = PatternDecoder.from_dict(payload["decoder"])
        db.layer.snapshots = [
            EWCSnapshot(weight=s["weight"].to(device), fisher=s["fisher"].to(device))
            for s in payload.get("snapshots", [])
        ]
        return db


def _retrieval_to_query_results(
    db: SynapticDB,
    embs: torch.Tensor,
    result: RetrievalResult,
) -> list[QueryResult]:
    """Internal helper used by the benchmark."""
    out: list[QueryResult] = []
    final = F.normalize(result.final_state, p=2, dim=-1)
    for i in range(embs.shape[0]):
        idx = int(result.indices[i].item())
        out.append(
            QueryResult(
                text=db.decoder.get(idx),
                index=idx,
                score=float(final[i].dot(embs[i]).item()),
                converged=bool(result.converged[i].item()),
                iterations=int(result.iterations[i].item()),
                latency_s=0.0,
            )
        )
    return out
