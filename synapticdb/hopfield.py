"""Modern Continuous Hopfield Network primitives used by SynapticDB.

This module contains layers L2 (Weight Imprinter) and L3 (Energy Descent
Retriever) of the SynapticDB pipeline:

    L2  Weight Imprinter — single-shot imprinting of a pattern into the
        weight matrix W (each new pattern becomes a row of W).
    L3  Energy Descent Retriever — iterative softmax update rule of
        Ramsauer et al. (2020) ``"Hopfield Networks is All You Need"``,

            xi_{t+1} = W^T softmax(beta * W xi_t)

        which performs energy descent on the modern Hopfield energy

            E(xi) = -lse(beta, W xi) + 0.5 * xi^T xi + const.

A pattern is considered retrieved once the update has converged
(``||xi_{t+1} - xi_t|| < epsilon``), at which point the closest stored
pattern's index is returned.

References
----------
Ramsauer et al., 2020. "Hopfield Networks is All You Need."
Krotov & Hopfield, 2016. "Dense Associative Memory for Pattern Recognition."
Millidge et al., 2022. "Universal Hopfield Networks."
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RetrievalResult:
    """Result of a single energy-descent retrieval pass."""

    indices: torch.Tensor          # (B,) long, top-1 attractor index per query
    converged: torch.Tensor        # (B,) bool
    iterations: torch.Tensor       # (B,) long, steps used per query
    final_state: torch.Tensor      # (B, D) float, attractor states
    final_energy: torch.Tensor     # (B,) float, modern Hopfield energy
    last_delta: torch.Tensor       # (B,) float, ||xi_{T} - xi_{T-1}||


class HopfieldLayer(nn.Module):
    """A Modern Continuous Hopfield Network used as an associative store.

    Stored patterns are kept on the unit sphere (so dot products are
    cosine similarities). The weight matrix ``W`` has shape ``(N, D)``
    where ``N`` is the number of patterns currently imprinted and ``D``
    is the embedding dimension.

    Parameters
    ----------
    embedding_dim:
        Dimensionality ``D`` of patterns.
    beta:
        Inverse-temperature ``beta`` of the softmax (a.k.a. ``1/sqrt(d)`` in
        Transformer self-attention). High values produce sharp attractors;
        recommended ``8.0`` for retrieval tasks per the SynapticDB design.
    max_iter:
        Maximum number of fixed-point iterations performed during
        retrieval (the design doc requires <15 to be considered
        convergent).
    tol:
        Convergence threshold ``epsilon``: iteration stops when the
        L2 update size drops below this.
    initial_capacity:
        Pre-allocate space for this many patterns to avoid repeated
        re-allocation when imprinting in a streaming fashion.
    device, dtype:
        Standard PyTorch placement parameters.
    """

    def __init__(
        self,
        embedding_dim: int,
        beta: float = 8.0,
        max_iter: int = 15,
        tol: float = 1e-4,
        initial_capacity: int = 0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        self.embedding_dim = embedding_dim
        self.beta = float(beta)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

        weight = torch.empty((max(initial_capacity, 0), embedding_dim), dtype=dtype, device=device)
        # store as a parameter so EWC can compute Fisher information w.r.t. it
        self.weight = nn.Parameter(weight, requires_grad=True)
        self._size = 0  # number of valid rows in self.weight

    # ------------------------------------------------------------------ utils
    @property
    def num_patterns(self) -> int:
        """Number of currently stored (imprinted) patterns."""
        return self._size

    def __len__(self) -> int:  # convenience: ``len(layer)``
        return self._size

    def memory_footprint_mb(self) -> float:
        """Approximate VRAM/RAM footprint of the weight matrix in MB."""
        used = self._size * self.embedding_dim * self.weight.element_size()
        return used / (1024.0 * 1024.0)

    def _ensure_capacity(self, new_size: int) -> None:
        """Grow ``self.weight`` to hold at least ``new_size`` rows."""
        capacity = self.weight.shape[0]
        if new_size <= capacity:
            return
        # double-and-grow strategy, like std::vector
        new_capacity = max(new_size, max(8, capacity * 2))
        grown = torch.empty(
            (new_capacity, self.embedding_dim),
            dtype=self.weight.dtype,
            device=self.weight.device,
        )
        if capacity > 0:
            grown[:capacity] = self.weight.data
        self.weight = nn.Parameter(grown, requires_grad=self.weight.requires_grad)

    @staticmethod
    def _normalize(x: torch.Tensor) -> torch.Tensor:
        """Project onto the unit sphere along the last dimension."""
        return F.normalize(x, p=2, dim=-1, eps=1e-12)

    # --------------------------------------------------------------- L2 ops
    @torch.no_grad()
    def imprint(self, patterns: torch.Tensor) -> torch.Tensor:
        """Single-shot imprint of one or more patterns.

        Each row of ``patterns`` becomes a new row of ``W`` (after unit
        normalization). This is the SynapticDB analogue of
        ``INSERT INTO ... VALUES`` in a classical DBMS.

        Returns
        -------
        indices:
            ``LongTensor`` of shape ``(B,)`` with the row indices of the
            newly imprinted patterns. These indices stay stable for the
            lifetime of the database (they are the keys used by the
            pattern decoder L4).
        """
        if patterns.dim() == 1:
            patterns = patterns.unsqueeze(0)
        if patterns.dim() != 2 or patterns.shape[1] != self.embedding_dim:
            raise ValueError(
                f"patterns must have shape (B, {self.embedding_dim}); got {tuple(patterns.shape)}"
            )

        patterns = patterns.to(device=self.weight.device, dtype=self.weight.dtype)
        patterns = self._normalize(patterns)

        b = patterns.shape[0]
        start = self._size
        self._ensure_capacity(start + b)
        self.weight.data[start : start + b] = patterns
        self._size += b
        return torch.arange(start, start + b, device=self.weight.device, dtype=torch.long)

    @torch.no_grad()
    def remove(self, indices: torch.Tensor | list[int]) -> None:
        """Anti-Hebbian style soft delete: zero out rows so they no
        longer act as attractors. The indices remain in place to keep
        decoder lookups stable; callers are expected to also drop the
        corresponding entries from the L4 decoder.

        This is a placeholder for the full Anti-Hebbian "dreaming" delete
        described in the design doc (Section 5.2).
        """
        if isinstance(indices, list):
            indices = torch.as_tensor(indices, dtype=torch.long, device=self.weight.device)
        if indices.numel() == 0:
            return
        if int(indices.max().item()) >= self._size or int(indices.min().item()) < 0:
            raise IndexError("remove: index out of range")
        self.weight.data[indices] = 0.0

    # ---------------------------------------------------- L3 energy descent
    def stored(self) -> torch.Tensor:
        """The currently active sub-matrix of W (shape ``(N, D)``)."""
        return self.weight[: self._size]

    def energy(self, xi: torch.Tensor) -> torch.Tensor:
        """Modern Hopfield energy ``E(xi)`` from Ramsauer et al. (2020)::

            E(xi) = -lse(beta, W xi) + 0.5 * ||xi||^2 + const

        Returns a ``(B,)`` tensor.
        """
        if self._size == 0:
            return torch.zeros(xi.shape[:-1], device=xi.device, dtype=xi.dtype)
        w = self.stored()
        scores = self.beta * xi @ w.T                                   # (B, N)
        lse = torch.logsumexp(scores, dim=-1) / self.beta              # (B,)
        return -lse + 0.5 * (xi * xi).sum(dim=-1)

    def step(self, xi: torch.Tensor) -> torch.Tensor:
        """One Hopfield update: ``xi <- W^T softmax(beta * W xi)``."""
        if self._size == 0:
            raise RuntimeError("Hopfield layer is empty: no patterns to retrieve from")
        w = self.stored()
        scores = self.beta * xi @ w.T            # (B, N)
        attn = torch.softmax(scores, dim=-1)     # (B, N)
        return attn @ w                          # (B, D)

    @torch.no_grad()
    def retrieve(
        self,
        query: torch.Tensor,
        max_iter: int | None = None,
        tol: float | None = None,
        return_top_k: int = 1,
    ) -> RetrievalResult:
        """Run energy descent until convergence, then snap to the closest
        stored pattern.

        Parameters
        ----------
        query:
            ``(D,)`` or ``(B, D)`` query embedding(s). Will be unit-normalized.
        max_iter, tol:
            Override the layer defaults if provided.
        return_top_k:
            Reserved for future use; currently always returns top-1.
        """
        if return_top_k != 1:
            raise NotImplementedError("Only top-1 retrieval is implemented in the PoC.")
        if self._size == 0:
            raise RuntimeError("Hopfield layer is empty: nothing to retrieve")

        max_iter = self.max_iter if max_iter is None else int(max_iter)
        tol = self.tol if tol is None else float(tol)

        if query.dim() == 1:
            query = query.unsqueeze(0)
        query = query.to(device=self.weight.device, dtype=self.weight.dtype)
        xi = self._normalize(query)
        b = xi.shape[0]

        converged = torch.zeros(b, dtype=torch.bool, device=xi.device)
        iterations = torch.full((b,), max_iter, dtype=torch.long, device=xi.device)
        last_delta = torch.full((b,), float("inf"), dtype=xi.dtype, device=xi.device)

        for t in range(1, max_iter + 1):
            xi_next = self.step(xi)
            delta = (xi_next - xi).norm(dim=-1)
            xi = xi_next

            newly_done = (~converged) & (delta < tol)
            if newly_done.any():
                iterations[newly_done] = t
                last_delta[newly_done] = delta[newly_done]
                converged |= newly_done
            if bool(converged.all().item()):
                break
            last_delta = torch.where(converged, last_delta, delta)

        # Snap each attractor state to the nearest stored pattern (cosine).
        w = self.stored()
        sim = self._normalize(xi) @ w.T  # (B, N)
        indices = sim.argmax(dim=-1)
        final_state = w[indices]
        final_energy = self.energy(final_state)

        return RetrievalResult(
            indices=indices,
            converged=converged,
            iterations=iterations,
            final_state=final_state,
            final_energy=final_energy,
            last_delta=last_delta,
        )

    # --------------------------------------------------------- (de)serialize
    def state_dict_extra(self) -> dict:
        """Return a dict that fully captures the imprinted state (for
        snapshotting/resume). Use together with ``load_state_dict_extra``.
        """
        return {
            "weight": self.stored().detach().clone(),
            "beta": self.beta,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "embedding_dim": self.embedding_dim,
        }

    def load_state_dict_extra(self, state: dict) -> None:
        weight: torch.Tensor = state["weight"]
        if weight.shape[1] != self.embedding_dim:
            raise ValueError(
                f"embedding_dim mismatch: layer={self.embedding_dim}, snapshot={weight.shape[1]}"
            )
        self.weight = nn.Parameter(weight.clone(), requires_grad=True)
        self._size = weight.shape[0]
        self.beta = float(state.get("beta", self.beta))
        self.max_iter = int(state.get("max_iter", self.max_iter))
        self.tol = float(state.get("tol", self.tol))
