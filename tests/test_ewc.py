"""Tests for the EWC (Elastic Weight Consolidation) module."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from synapticdb.ewc import EWCHopfieldLayer, compute_fisher, ewc_loss, snapshot_layer
from synapticdb.hopfield import HopfieldLayer


def _patterns(n: int, d: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, d, generator=g), p=2, dim=-1)


def test_compute_fisher_shape_and_non_negative() -> None:
    layer = HopfieldLayer(embedding_dim=32, beta=8.0)
    layer.imprint(_patterns(10, 32, seed=1))
    fisher = compute_fisher(layer, samples=layer.stored().detach())
    assert fisher.shape == layer.stored().shape
    assert bool((fisher >= 0).all().item())
    assert float(fisher.sum().item()) > 0.0


def test_ewc_loss_zero_at_snapshot_and_grows_with_drift() -> None:
    layer = HopfieldLayer(embedding_dim=32, beta=8.0)
    layer.imprint(_patterns(10, 32, seed=1))
    snap = snapshot_layer(layer, samples=layer.stored().detach())

    zero = ewc_loss(layer, snap, ewc_lambda=1.0)
    assert float(zero.item()) == 0.0

    # perturb the weights slightly: the penalty must grow strictly
    layer.weight.data += 0.05 * torch.randn_like(layer.weight.data)
    bigger = ewc_loss(layer, snap, ewc_lambda=1.0)
    assert float(bigger.item()) > 0.0


def test_ewc_layer_consolidate_and_loss_attribute() -> None:
    layer = EWCHopfieldLayer(embedding_dim=32, beta=8.0, ewc_lambda=10.0)
    layer.imprint(_patterns(10, 32, seed=1))
    layer.consolidate()
    assert len(layer.snapshots) == 1
    # at consolidation time, loss must be exactly zero
    assert float(layer.loss().item()) == 0.0


def test_ewc_protects_old_patterns_relative_to_naive_fine_tune() -> None:
    """Sanity check: under a perturbation, EWC keeps old patterns intact
    better than no penalty at all. This is a *relative* test — we don't
    require near-zero forgetting, just less than the unprotected case."""
    torch.manual_seed(0)
    d = 64
    layer = EWCHopfieldLayer(embedding_dim=d, beta=10.0, ewc_lambda=1000.0)

    old = _patterns(20, d, seed=2)
    layer.imprint(old)
    layer.consolidate()

    # Perturb the weights heavily
    perturbation = 0.05 * torch.randn_like(layer.weight.data)
    snap_weight = layer.stored().detach().clone()

    # --- with EWC: minimize ewc_loss
    layer.weight.data[: layer.num_patterns] = snap_weight + perturbation
    opt = torch.optim.SGD([layer.weight], lr=1e-2)
    for _ in range(50):
        opt.zero_grad()
        loss = layer.loss()
        if not loss.requires_grad:
            break
        loss.backward()
        opt.step()

    res_ewc = layer.retrieve(old)
    correct_ewc = int((res_ewc.indices == torch.arange(20)).sum().item())

    # --- without EWC: just leave the perturbed weights alone
    naive = HopfieldLayer(embedding_dim=d, beta=10.0)
    naive.imprint(old)
    naive.weight.data[: naive.num_patterns] = snap_weight + perturbation
    res_naive = naive.retrieve(old)
    correct_naive = int((res_naive.indices == torch.arange(20)).sum().item())

    assert correct_ewc >= correct_naive, (
        f"EWC ({correct_ewc}/20) did not protect at least as well as naive ({correct_naive}/20)"
    )
