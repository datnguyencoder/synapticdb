"""Unit tests for the L2 + L3 core of SynapticDB.

These mirror the Milestone-1 acceptance criteria from the design
document:

  * Recover 10/10 patterns when queries are perturbed by ~10% Gaussian noise.
  * On 100 patterns, Recall@1 must exceed 95%.
  * Convergence must complete in < 15 iterations.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from synapticdb.hopfield import HopfieldLayer


def _random_unit_patterns(n: int, d: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    return F.normalize(x, p=2, dim=-1)


def test_imprint_grows_storage() -> None:
    layer = HopfieldLayer(embedding_dim=32, beta=8.0, max_iter=15, tol=1e-4)
    assert len(layer) == 0

    p1 = _random_unit_patterns(3, 32, seed=1)
    idx1 = layer.imprint(p1)
    assert idx1.tolist() == [0, 1, 2]
    assert len(layer) == 3

    p2 = _random_unit_patterns(2, 32, seed=2)
    idx2 = layer.imprint(p2)
    assert idx2.tolist() == [3, 4]
    assert len(layer) == 5


def test_recover_clean_patterns_perfectly() -> None:
    n, d = 10, 64
    layer = HopfieldLayer(embedding_dim=d, beta=8.0, max_iter=15, tol=1e-4)
    patterns = _random_unit_patterns(n, d, seed=42)
    layer.imprint(patterns)

    res = layer.retrieve(patterns)
    assert res.indices.tolist() == list(range(n))
    assert bool(res.converged.all().item())
    assert int(res.iterations.max().item()) < 15


def test_recover_10_of_10_under_10_percent_noise() -> None:
    """M1 acceptance: 10/10 patterns recovered with 10% noise."""
    torch.manual_seed(0)
    n, d = 10, 128
    layer = HopfieldLayer(embedding_dim=d, beta=8.0, max_iter=15, tol=1e-4)
    patterns = _random_unit_patterns(n, d, seed=7)
    layer.imprint(patterns)

    noise = torch.randn(n, d) * 0.10
    queries = F.normalize(patterns + noise, p=2, dim=-1)

    res = layer.retrieve(queries)
    assert res.indices.tolist() == list(range(n))
    assert int(res.iterations.max().item()) < 15


def test_recall_at_1_exceeds_95_percent_on_100_patterns() -> None:
    """M1 acceptance: >=95% accuracy on 100 patterns."""
    torch.manual_seed(0)
    n, d = 100, 256
    layer = HopfieldLayer(embedding_dim=d, beta=12.0, max_iter=15, tol=1e-4)
    patterns = _random_unit_patterns(n, d, seed=11)
    layer.imprint(patterns)

    noise = torch.randn(n, d) * 0.10
    queries = F.normalize(patterns + noise, p=2, dim=-1)

    res = layer.retrieve(queries)
    correct = int((res.indices == torch.arange(n)).sum().item())
    accuracy = correct / n
    assert accuracy >= 0.95, f"recall@1={accuracy:.3f}, expected >= 0.95"
    assert int(res.iterations.max().item()) < 15


def test_energy_decreases_during_descent() -> None:
    """The Hopfield energy must be monotonically non-increasing along
    the fixed-point iteration."""
    torch.manual_seed(0)
    n, d = 16, 64
    layer = HopfieldLayer(embedding_dim=d, beta=8.0, max_iter=15, tol=1e-9)
    patterns = _random_unit_patterns(n, d, seed=3)
    layer.imprint(patterns)

    xi = F.normalize(patterns + 0.2 * torch.randn(n, d), p=2, dim=-1)
    energies = []
    for _ in range(10):
        energies.append(layer.energy(xi).clone())
        xi = layer.step(xi)

    stacked = torch.stack(energies)  # (T, B)
    diffs = stacked[1:] - stacked[:-1]
    # allow tiny numerical wiggle (fp32) of 1e-4
    assert bool((diffs <= 1e-4).all().item()), f"energy increased: max diff={diffs.max().item()}"


def test_remove_zeros_attractor() -> None:
    n, d = 5, 32
    layer = HopfieldLayer(embedding_dim=d, beta=8.0, max_iter=15, tol=1e-4)
    patterns = _random_unit_patterns(n, d, seed=9)
    layer.imprint(patterns)

    layer.remove([2])
    assert torch.allclose(layer.weight[2], torch.zeros(d))
    # the other rows still retrieve their own indices
    res = layer.retrieve(patterns[[0, 1, 3, 4]])
    assert res.indices.tolist() == [0, 1, 3, 4]


def test_save_and_load_state() -> None:
    n, d = 8, 32
    layer = HopfieldLayer(embedding_dim=d, beta=8.0, max_iter=15, tol=1e-4)
    patterns = _random_unit_patterns(n, d, seed=12)
    layer.imprint(patterns)
    snap = layer.state_dict_extra()

    layer2 = HopfieldLayer(embedding_dim=d)
    layer2.load_state_dict_extra(snap)
    assert len(layer2) == n
    res = layer2.retrieve(patterns)
    assert res.indices.tolist() == list(range(n))
