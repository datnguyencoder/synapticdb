"""Elastic Weight Consolidation for SynapticDB.

In a traditional DBMS, ``INSERT`` is independent of previously stored
records. A naive Hopfield store, however, can forget older patterns when
new ones are imprinted at scale (catastrophic forgetting). This module
implements the EWC mechanism of `Kirkpatrick et al. (2017)
<https://www.pnas.org/doi/10.1073/pnas.1611835114>`_:

1.  After a batch of patterns has been imprinted, take a snapshot of the
    current weights ``W*`` and estimate a diagonal Fisher information
    matrix ``F`` reflecting per-weight importance.
2.  When the next batch arrives, fine-tune the weights with a quadratic
    penalty ``(lambda/2) * sum(F_i * (W_i - W*_i)^2)`` that anchors the
    important weights to their previous values, while leaving less
    important weights free to absorb the new patterns.

The quadratic penalty is what allows :class:`SynapticDB` to behave like
a *continual* DBMS: each ``insert_batch_with_ewc`` call can integrate
new records without forgetting the old ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .hopfield import HopfieldLayer


@dataclass
class EWCSnapshot:
    """A frozen view of the Hopfield weights together with their Fisher
    importances. Multiple snapshots can be combined to anchor against
    several past tasks (Kirkpatrick et al. 2017, eq. 3)."""

    weight: torch.Tensor   # (N_at_snapshot, D), W* at the time of the snapshot
    fisher: torch.Tensor   # (N_at_snapshot, D), per-element Fisher importances


def compute_fisher(
    layer: HopfieldLayer,
    samples: torch.Tensor,
    n_samples: int | None = None,
    fisher_beta: float | None = None,
    floor: float = 1e-3,
) -> torch.Tensor:
    """Estimate the diagonal of the Fisher information matrix of
    ``layer.weight`` w.r.t. the retrieval log-likelihood evaluated on
    ``samples``.

    The "log-likelihood" used here is the log-softmax score that the
    Hopfield update assigns to each query's nearest stored pattern. A
    weight is important to the extent that perturbing it would change
    which attractor a query lands on.

    Parameters
    ----------
    layer:
        The :class:`HopfieldLayer` whose weights to score. Patterns must
        already be imprinted.
    samples:
        ``(B, D)`` tensor of probe queries, typically the patterns that
        were just imprinted (so we estimate "how important is each
        weight for retrieving things we already know").
    n_samples:
        If provided, randomly sub-sample this many rows of ``samples``.
    fisher_beta:
        Inverse temperature used *only* when computing Fisher. At the
        retrieval ``beta`` (which is intentionally high to produce sharp
        attractors) the softmax saturates and the resulting gradient is
        numerically near-zero. We therefore default to ``beta=1.0`` for
        Fisher estimation, which gives a well-conditioned objective
        whose gradients faithfully reflect "which weights matter most
        for retrieval".
    floor:
        Small constant added to every Fisher entry. Without this floor,
        rows that the sampled queries do not land on receive zero
        importance and would be free to drift unboundedly under EWC.

    Returns
    -------
    fisher:
        Tensor with the same shape as ``layer.stored()`` (``(N, D)``),
        non-negative, suitable for use in :func:`ewc_loss`.
    """
    if layer.num_patterns == 0:
        raise RuntimeError("compute_fisher: the Hopfield layer has no imprinted patterns.")

    samples = samples.to(device=layer.weight.device, dtype=layer.weight.dtype)
    if samples.dim() == 1:
        samples = samples.unsqueeze(0)
    if n_samples is not None and n_samples < samples.shape[0]:
        idx = torch.randperm(samples.shape[0], device=samples.device)[:n_samples]
        samples = samples[idx]

    fb = float(fisher_beta) if fisher_beta is not None else 1.0

    layer.weight.requires_grad_(True)
    fisher_acc = torch.zeros_like(layer.stored())

    for i in range(samples.shape[0]):
        layer.zero_grad(set_to_none=True)
        xi = samples[i : i + 1]  # (1, D)

        w = layer.stored()                              # (N, D)
        scores = fb * xi @ w.T                          # (1, N)
        log_probs = torch.log_softmax(scores, dim=-1)   # (1, N)

        # The "true label" is the nearest stored pattern under the
        # current weights — i.e. the attractor we want the query to
        # collapse onto.
        with torch.no_grad():
            target = scores.argmax(dim=-1)              # (1,)

        nll = -log_probs[0, target[0]]
        nll.backward()

        if layer.weight.grad is not None:
            grad_active = layer.weight.grad[: layer.num_patterns]
            fisher_acc += grad_active.detach() ** 2

    fisher_acc /= max(samples.shape[0], 1)
    fisher_acc = fisher_acc + float(floor)
    layer.zero_grad(set_to_none=True)
    return fisher_acc


def snapshot_layer(
    layer: HopfieldLayer,
    samples: torch.Tensor,
    n_samples: int | None = None,
    fisher_beta: float | None = None,
) -> EWCSnapshot:
    """Convenience wrapper: take both the weight snapshot and the Fisher
    estimate that EWC needs to anchor against."""
    fisher = compute_fisher(layer, samples=samples, n_samples=n_samples, fisher_beta=fisher_beta)
    return EWCSnapshot(weight=layer.stored().detach().clone(), fisher=fisher.detach().clone())


def ewc_loss(
    layer: HopfieldLayer,
    snapshots: list[EWCSnapshot] | EWCSnapshot,
    ewc_lambda: float = 5000.0,
) -> torch.Tensor:
    """Return the EWC quadratic penalty for the current state of
    ``layer.weight`` against one or more snapshots.

    L_EWC = (lambda / 2) * sum_i F_i * (W_i - W*_i)^2
    """
    if isinstance(snapshots, EWCSnapshot):
        snapshots = [snapshots]

    if not snapshots:
        return torch.zeros((), device=layer.weight.device, dtype=layer.weight.dtype)

    total = torch.zeros((), device=layer.weight.device, dtype=layer.weight.dtype)
    w_full = layer.weight  # full parameter (gradients flow here)
    for snap in snapshots:
        n = snap.weight.shape[0]
        if n > w_full.shape[0]:
            raise ValueError("snapshot is larger than current weight matrix")
        diff = w_full[:n] - snap.weight.to(device=w_full.device, dtype=w_full.dtype)
        f = snap.fisher.to(device=w_full.device, dtype=w_full.dtype)
        total = total + (f * diff.pow(2)).sum()
    return 0.5 * float(ewc_lambda) * total


class EWCHopfieldLayer(HopfieldLayer):
    """A :class:`HopfieldLayer` that knows how to consolidate snapshots
    and report its EWC loss directly. ``snapshots`` is a list because, in
    the spirit of Kirkpatrick et al., you accumulate one snapshot per
    consolidation event so that *all* past tasks are anchored.
    """

    def __init__(self, *args: object, ewc_lambda: float = 5000.0, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.ewc_lambda = float(ewc_lambda)
        self.snapshots: list[EWCSnapshot] = []

    def consolidate(
        self,
        probe_samples: torch.Tensor | None = None,
        n_samples: int | None = None,
    ) -> EWCSnapshot:
        """Take a snapshot of the current weights for future EWC anchoring.

        If ``probe_samples`` is omitted, the currently stored patterns
        themselves are used as probes — i.e. we ask "how important is
        each weight to retrieve what is already in the database?".
        """
        if self.num_patterns == 0:
            raise RuntimeError("Cannot consolidate: layer is empty.")
        if probe_samples is None:
            probe_samples = self.stored().detach()
        snap = snapshot_layer(self, probe_samples, n_samples=n_samples)
        self.snapshots.append(snap)
        return snap

    def loss(self) -> torch.Tensor:
        """Total accumulated EWC penalty, ready to be ``.backward()``ed."""
        return ewc_loss(self, self.snapshots, ewc_lambda=self.ewc_lambda)
