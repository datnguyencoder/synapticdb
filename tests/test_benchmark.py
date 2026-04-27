"""Smoke test for the benchmark harness — runs at a tiny size so it
finishes in a few seconds in CI."""

from __future__ import annotations

from synapticdb.benchmark import format_report, run


def test_run_smoke() -> None:
    result = run(
        sizes=[64],
        seeds=[0, 1],
        n_queries=20,
        use_real_encoder=False,
        forgetting_n=64,
        forgetting_batches=2,
    )
    assert len(result.accuracy_synaptic) == 1
    assert len(result.accuracy_faiss) == 1
    assert len(result.latency_synaptic) == 1
    assert len(result.latency_faiss) == 1
    assert len(result.forgetting) == 4  # 2 seeds * 2 ewc settings

    report = format_report(result)
    assert "Recall@1" in report
    assert "Latency" in report
