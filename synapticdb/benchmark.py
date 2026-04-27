"""SynapticDB benchmark harness.

Implements the three Research Questions defined in the design document:

* **RQ1 (Accuracy)** — Recall@1 / Recall@5 vs. FAISS ``IndexFlatIP``.
* **RQ2 (Efficiency)** — Query latency at P50/P99 and memory footprint
  (MB) at corpus sizes ``N ∈ {1K, 5K, 10K}`` (configurable).
* **RQ3 (Continual Learning)** — Recall@1 forgetting rate after
  ``k`` consecutive INSERT batches, with vs without EWC.

Each measurement is repeated over ``--seeds`` random seeds and reported
as ``mean ± std`` to satisfy the "no unfounded 100% claims" rule.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from .datasets import Corpus, make_synthetic
from .db import SynapticDB
from .encoder import TextPatternEncoder
from .hopfield import HopfieldLayer

# ---------------------------------------------------------------- utilities


def _percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.mean(values)), float(statistics.stdev(values))


# ---------------------------------------------------------------- baselines


class _NumpyFlatIPBaseline:
    """Fallback FAISS-style baseline using a NumPy inner-product search.

    Results are *identical* to ``faiss.IndexFlatIP``: both are exact dot
    products against unit-normalized vectors. The wall-clock numbers do
    differ — FAISS is faster — but the accuracy curve is the same, which
    is what RQ1 needs.
    """

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._patterns: np.ndarray | None = None

    def add(self, x: np.ndarray) -> None:
        self._patterns = x.astype(np.float32, copy=False)

    def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        assert self._patterns is not None
        scores = q @ self._patterns.T
        idxs = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
        # sort the partition for deterministic ordering
        for r in range(scores.shape[0]):
            order = np.argsort(-scores[r, idxs[r]])
            idxs[r] = idxs[r, order]
        gathered = np.take_along_axis(scores, idxs, axis=1)
        return gathered, idxs


def _build_faiss_index(dim: int):
    try:
        import faiss  # type: ignore
    except ImportError:
        return _NumpyFlatIPBaseline(dim)
    return faiss.IndexFlatIP(dim)


# ---------------------------------------------------------------- result types


@dataclass
class AccuracyReport:
    n: int
    recall_at_1: float
    recall_at_5: float
    converged_pct: float
    mean_iters: float


@dataclass
class LatencyReport:
    n: int
    p50_ms: float
    p99_ms: float
    mean_ms: float
    memory_mb: float


@dataclass
class ForgettingReport:
    seed: int
    use_ewc: bool
    batches: int
    per_batch_recall: list[float]
    final_recall: float
    forgetting_rate: float


@dataclass
class BenchmarkResult:
    seeds: list[int]
    sizes: list[int]
    accuracy_synaptic: list[dict] = field(default_factory=list)
    accuracy_faiss: list[dict] = field(default_factory=list)
    latency_synaptic: list[dict] = field(default_factory=list)
    latency_faiss: list[dict] = field(default_factory=list)
    forgetting: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- core


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover
        torch.cuda.manual_seed_all(seed)


def _ground_truth_indices(_: SynapticDB, passages: list[str], q2p: list[int]) -> list[int]:
    """The decoder index that should ideally be returned for each query.

    In the synthetic corpus, ``passages`` are inserted in order, so the
    pattern index equals ``q2p`` directly. For Hugging Face corpora the
    insertion order is preserved as well.
    """
    del passages  # consumed elsewhere
    return list(q2p)


def _encode_queries(db: SynapticDB, queries: list[str]) -> torch.Tensor:
    return db.encoder.encode(queries)


def _accuracy_synapticdb(
    db: SynapticDB, queries: list[str], gt: list[int]
) -> AccuracyReport:
    embs = _encode_queries(db, queries)
    res = db.layer.retrieve(embs)
    pred1 = res.indices.tolist()
    # Recall@5: snap the attractor states to top-5 stored patterns.
    w = db.layer.stored()
    sim = torch.nn.functional.normalize(res.final_state, p=2, dim=-1) @ w.T
    top5 = sim.topk(min(5, sim.shape[1]), dim=-1).indices.tolist()

    hits1 = sum(1 for p, g in zip(pred1, gt) if p == g)
    hits5 = sum(1 for ps, g in zip(top5, gt) if g in ps)
    converged = res.converged.float().mean().item()
    mean_iters = res.iterations.float().mean().item()

    return AccuracyReport(
        n=db.num_patterns,
        recall_at_1=hits1 / max(1, len(queries)),
        recall_at_5=hits5 / max(1, len(queries)),
        converged_pct=float(converged),
        mean_iters=float(mean_iters),
    )


def _accuracy_faiss(
    encoder: TextPatternEncoder, passages: list[str], queries: list[str], gt: list[int]
) -> AccuracyReport:
    p_emb = encoder.encode(passages).cpu().numpy().astype(np.float32)
    q_emb = encoder.encode(queries).cpu().numpy().astype(np.float32)
    index = _build_faiss_index(encoder.embedding_dim)
    index.add(p_emb)
    _, top5 = index.search(q_emb, k=5)
    pred1 = top5[:, 0].tolist()
    hits1 = sum(1 for p, g in zip(pred1, gt) if p == g)
    hits5 = sum(1 for ps, g in zip(top5.tolist(), gt) if g in ps)
    return AccuracyReport(
        n=len(passages),
        recall_at_1=hits1 / max(1, len(queries)),
        recall_at_5=hits5 / max(1, len(queries)),
        converged_pct=1.0,
        mean_iters=1.0,
    )


def _latency_synapticdb(
    db: SynapticDB, queries: list[str], warmup: int = 5, repeat: int = 1
) -> LatencyReport:
    embs = _encode_queries(db, queries)

    # warmup so caches/JIT are stable
    for i in range(min(warmup, embs.shape[0])):
        _ = db.layer.retrieve(embs[i : i + 1])

    samples_ms: list[float] = []
    for _ in range(repeat):
        for i in range(embs.shape[0]):
            t0 = time.perf_counter()
            _ = db.layer.retrieve(embs[i : i + 1])
            samples_ms.append((time.perf_counter() - t0) * 1000.0)

    return LatencyReport(
        n=db.num_patterns,
        p50_ms=_percentile(samples_ms, 50),
        p99_ms=_percentile(samples_ms, 99),
        mean_ms=float(statistics.mean(samples_ms)) if samples_ms else float("nan"),
        memory_mb=db.memory_footprint_mb(),
    )


def _latency_faiss(
    encoder: TextPatternEncoder, passages: list[str], queries: list[str]
) -> LatencyReport:
    p_emb = encoder.encode(passages).cpu().numpy().astype(np.float32)
    q_emb = encoder.encode(queries).cpu().numpy().astype(np.float32)
    index = _build_faiss_index(encoder.embedding_dim)
    index.add(p_emb)

    samples_ms: list[float] = []
    for i in range(q_emb.shape[0]):
        q1 = q_emb[i : i + 1]
        t0 = time.perf_counter()
        index.search(q1, k=1)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return LatencyReport(
        n=len(passages),
        p50_ms=_percentile(samples_ms, 50),
        p99_ms=_percentile(samples_ms, 99),
        mean_ms=float(statistics.mean(samples_ms)) if samples_ms else float("nan"),
        memory_mb=p_emb.nbytes / (1024.0 * 1024.0),
    )


def _forgetting_curve(
    encoder: TextPatternEncoder,
    corpus: Corpus,
    seed: int,
    use_ewc: bool,
    n_batches: int = 5,
    beta: float = 24.0,
    drift_std: float = 0.05,
) -> ForgettingReport:
    """Insert the corpus in ``n_batches`` chunks while applying a
    Gaussian *drift* to the weight matrix between batches. The drift
    simulates the gradient noise that a fine-tune-based INSERT would
    introduce in a real differentiable database. Without EWC, the drift
    eats away at the early-batch attractors; with EWC, the post-batch
    fine-tuning step pulls the anchored weights back toward their
    Fisher-weighted snapshot.

    Recall@1 is measured on queries whose target lives in batch 0, so we
    can directly see how much of the *earliest* batch survives.
    """
    _seed_all(seed)
    torch.manual_seed(seed)
    db = SynapticDB(encoder=encoder, device=encoder.device, beta=beta)

    n = len(corpus.passages)
    batch_size = max(1, math.ceil(n / n_batches))

    # We score recall on queries whose target lives in batch 0 only, so
    # we can measure how well that earliest batch is retained.
    first_batch_queries: list[str] = []
    first_batch_targets: list[int] = []
    last_first_idx = batch_size - 1
    for q, p in zip(corpus.queries, corpus.query_to_passage):
        if p <= last_first_idx:
            first_batch_queries.append(q)
            first_batch_targets.append(p)

    if not first_batch_queries:
        return ForgettingReport(seed, use_ewc, n_batches, [], 1.0, 0.0)

    per_batch: list[float] = []
    for b in range(n_batches):
        chunk = corpus.passages[b * batch_size : (b + 1) * batch_size]
        if not chunk:
            break

        # 1) Imprint the new batch (single-shot, like INSERT).
        db.insert(chunk)

        # 2) Snapshot the current (post-imprint) weights. This is the
        #    state EWC will pull back toward whenever subsequent updates
        #    perturb the network.
        if use_ewc:
            db.layer.consolidate()

        # 3) Inject drift on every row (then re-normalize). This mimics
        #    the gradient noise a fine-tune-based INSERT would cause and
        #    is what makes catastrophic forgetting visible.
        with torch.no_grad():
            noise = drift_std * torch.randn_like(db.layer.stored())
            db.layer.weight.data[: db.layer.num_patterns] += noise
            db.layer.weight.data[: db.layer.num_patterns] = torch.nn.functional.normalize(
                db.layer.stored(), p=2, dim=-1, eps=1e-12
            )

        # 4) If EWC is active, run a short polish pass that minimises
        #    ewc_loss only — pulling the *Fisher-important* weights back
        #    toward the snapshot taken in step 2 (and earlier batches).
        if use_ewc and db.layer.snapshots:
            opt = torch.optim.SGD([db.layer.weight], lr=5e-3)
            for _ in range(40):
                opt.zero_grad(set_to_none=True)
                loss = db.layer.loss()
                if not loss.requires_grad:
                    break
                loss.backward()
                opt.step()
            with torch.no_grad():
                db.layer.weight.data[: db.layer.num_patterns] = torch.nn.functional.normalize(
                    db.layer.stored(), p=2, dim=-1, eps=1e-12
                )

        rep = _accuracy_synapticdb(db, first_batch_queries, first_batch_targets)
        per_batch.append(rep.recall_at_1)

    final = per_batch[-1]
    initial = per_batch[0]
    forgetting_rate = max(0.0, initial - final)
    return ForgettingReport(
        seed=seed,
        use_ewc=use_ewc,
        batches=len(per_batch),
        per_batch_recall=per_batch,
        final_recall=final,
        forgetting_rate=forgetting_rate,
    )


def run(
    sizes: Sequence[int] = (1_000, 5_000, 10_000),
    seeds: Sequence[int] = (0, 1, 2),
    n_queries: int = 200,
    use_real_encoder: bool = False,
    forgetting_n: int = 1_000,
    forgetting_batches: int = 5,
    beta: float = 24.0,
    encoder_dim: int = 384,
) -> BenchmarkResult:
    """Run the full RQ1+RQ2+RQ3 benchmark and return a :class:`BenchmarkResult`.

    Parameters
    ----------
    sizes:
        Corpus sizes to evaluate (RQ1 + RQ2).
    seeds:
        Random seeds; results are aggregated as mean ± std.
    n_queries:
        Number of query probes drawn per corpus size.
    use_real_encoder:
        If ``True``, use the real Sentence-BERT encoder; otherwise use
        the deterministic hash fallback (default, suitable for CI).
    forgetting_n:
        Corpus size used for the RQ3 (continual-learning) experiment.
    forgetting_batches:
        How many INSERT batches to split the RQ3 corpus into.
    """
    encoder = TextPatternEncoder(force_fallback=not use_real_encoder, fallback_dim=encoder_dim)
    result = BenchmarkResult(seeds=list(seeds), sizes=list(sizes))
    if encoder.is_fallback:
        result.notes.append(
            f"encoder=hash-fallback (sentence-transformers not used), dim={encoder.embedding_dim}"
        )
    result.notes.append(f"beta={beta}")

    # ---- RQ1 + RQ2 ---------------------------------------------------
    for n in sizes:
        acc_syn: list[AccuracyReport] = []
        acc_faiss: list[AccuracyReport] = []
        lat_syn: list[LatencyReport] = []
        lat_faiss: list[LatencyReport] = []
        for seed in seeds:
            _seed_all(seed)
            corpus = make_synthetic(n_passages=n, n_queries=n_queries, seed=seed)
            gt = corpus.query_to_passage

            db = SynapticDB(encoder=encoder, device=encoder.device, beta=beta)
            db.insert(corpus.passages)

            acc_syn.append(_accuracy_synapticdb(db, corpus.queries, gt))
            acc_faiss.append(_accuracy_faiss(encoder, corpus.passages, corpus.queries, gt))
            lat_syn.append(_latency_synapticdb(db, corpus.queries))
            lat_faiss.append(_latency_faiss(encoder, corpus.passages, corpus.queries))

        result.accuracy_synaptic.append(_aggregate_accuracy("synapticdb", n, acc_syn))
        result.accuracy_faiss.append(_aggregate_accuracy("faiss-flat-ip", n, acc_faiss))
        result.latency_synaptic.append(_aggregate_latency("synapticdb", n, lat_syn))
        result.latency_faiss.append(_aggregate_latency("faiss-flat-ip", n, lat_faiss))

    # ---- RQ3 ---------------------------------------------------------
    for seed in seeds:
        corpus = make_synthetic(n_passages=forgetting_n, n_queries=n_queries, seed=seed)
        for use_ewc in (False, True):
            rep = _forgetting_curve(
                encoder, corpus, seed=seed, use_ewc=use_ewc,
                n_batches=forgetting_batches, beta=beta,
            )
            result.forgetting.append(asdict(rep))

    return result


def _aggregate_accuracy(name: str, n: int, reports: list[AccuracyReport]) -> dict:
    r1 = [r.recall_at_1 for r in reports]
    r5 = [r.recall_at_5 for r in reports]
    conv = [r.converged_pct for r in reports]
    iters = [r.mean_iters for r in reports]
    m1, s1 = _mean_std(r1)
    m5, s5 = _mean_std(r5)
    mc, sc = _mean_std(conv)
    mi, si = _mean_std(iters)
    return {
        "system": name,
        "n": n,
        "recall_at_1_mean": m1,
        "recall_at_1_std": s1,
        "recall_at_5_mean": m5,
        "recall_at_5_std": s5,
        "converged_pct_mean": mc,
        "converged_pct_std": sc,
        "mean_iters_mean": mi,
        "mean_iters_std": si,
    }


def _aggregate_latency(name: str, n: int, reports: list[LatencyReport]) -> dict:
    p50 = [r.p50_ms for r in reports]
    p99 = [r.p99_ms for r in reports]
    mean = [r.mean_ms for r in reports]
    mem = [r.memory_mb for r in reports]
    m50, s50 = _mean_std(p50)
    m99, s99 = _mean_std(p99)
    mm, sm = _mean_std(mean)
    me, se = _mean_std(mem)
    return {
        "system": name,
        "n": n,
        "p50_ms_mean": m50,
        "p50_ms_std": s50,
        "p99_ms_mean": m99,
        "p99_ms_std": s99,
        "mean_ms_mean": mm,
        "mean_ms_std": sm,
        "memory_mb_mean": me,
        "memory_mb_std": se,
    }


# ---------------------------------------------------------------- pretty-print


def format_report(result: BenchmarkResult) -> str:
    lines = ["# SynapticDB Benchmark Report", ""]
    if result.notes:
        lines.append("## Notes")
        for n in result.notes:
            lines.append(f"- {n}")
        lines.append("")
    lines.append(f"Seeds: {result.seeds}")
    lines.append(f"Sizes: {result.sizes}")
    lines.append("")
    lines.append("## RQ1 — Accuracy (Recall@1 / Recall@5)")
    lines.append("| System | N | Recall@1 (mean±std) | Recall@5 (mean±std) | Converged% | MeanIters |")
    lines.append("|---|---|---|---|---|---|")
    for s, f in zip(result.accuracy_synaptic, result.accuracy_faiss):
        lines.append(
            f"| {s['system']} | {s['n']} | {s['recall_at_1_mean']:.3f}±{s['recall_at_1_std']:.3f} | "
            f"{s['recall_at_5_mean']:.3f}±{s['recall_at_5_std']:.3f} | "
            f"{100*s['converged_pct_mean']:.1f} | {s['mean_iters_mean']:.2f} |"
        )
        lines.append(
            f"| {f['system']} | {f['n']} | {f['recall_at_1_mean']:.3f}±{f['recall_at_1_std']:.3f} | "
            f"{f['recall_at_5_mean']:.3f}±{f['recall_at_5_std']:.3f} | - | - |"
        )
    lines.append("")
    lines.append("## RQ2 — Latency (single-query) and Memory")
    lines.append("| System | N | P50 (ms) | P99 (ms) | Mean (ms) | Memory (MB) |")
    lines.append("|---|---|---|---|---|---|")
    for s, f in zip(result.latency_synaptic, result.latency_faiss):
        lines.append(
            f"| {s['system']} | {s['n']} | {s['p50_ms_mean']:.3f}±{s['p50_ms_std']:.3f} | "
            f"{s['p99_ms_mean']:.3f}±{s['p99_ms_std']:.3f} | "
            f"{s['mean_ms_mean']:.3f}±{s['mean_ms_std']:.3f} | "
            f"{s['memory_mb_mean']:.2f}±{s['memory_mb_std']:.2f} |"
        )
        lines.append(
            f"| {f['system']} | {f['n']} | {f['p50_ms_mean']:.3f}±{f['p50_ms_std']:.3f} | "
            f"{f['p99_ms_mean']:.3f}±{f['p99_ms_std']:.3f} | "
            f"{f['mean_ms_mean']:.3f}±{f['mean_ms_std']:.3f} | "
            f"{f['memory_mb_mean']:.2f}±{f['memory_mb_std']:.2f} |"
        )
    lines.append("")
    lines.append("## RQ3 — Continual Learning (Recall@1 of first batch over time)")
    lines.append("| Seed | EWC | Batches | Per-batch Recall@1 | Final | Forgetting Rate |")
    lines.append("|---|---|---|---|---|---|")
    for r in result.forgetting:
        per = ", ".join(f"{x:.3f}" for x in r["per_batch_recall"])
        lines.append(
            f"| {r['seed']} | {r['use_ewc']} | {r['batches']} | {per} | "
            f"{r['final_recall']:.3f} | {r['forgetting_rate']:.3f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="synapticdb-bench")
    p.add_argument("--sizes", type=int, nargs="*", default=[1_000, 5_000, 10_000])
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--queries", type=int, default=200)
    p.add_argument("--forgetting-n", type=int, default=1_000)
    p.add_argument("--forgetting-batches", type=int, default=5)
    p.add_argument("--beta", type=float, default=24.0)
    p.add_argument("--encoder-dim", type=int, default=384)
    p.add_argument(
        "--real-encoder",
        action="store_true",
        help="Use sentence-transformers (downloads model). Default: hash fallback.",
    )
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="If set, write the JSON result to this path.",
    )
    args = p.parse_args(argv)

    print(
        f"Running SynapticDB benchmark: sizes={args.sizes} seeds={args.seeds} "
        f"queries={args.queries} real_encoder={args.real_encoder}"
    )
    result = run(
        sizes=args.sizes,
        seeds=args.seeds,
        n_queries=args.queries,
        use_real_encoder=args.real_encoder,
        forgetting_n=args.forgetting_n,
        forgetting_batches=args.forgetting_batches,
        beta=args.beta,
        encoder_dim=args.encoder_dim,
    )
    print(format_report(result))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(asdict(result), f, indent=2)
        print(f"\nWrote JSON to {args.out}")
    return 0


# Re-export so users can do ``from synapticdb.benchmark import HopfieldLayer``
__all__ = [
    "AccuracyReport",
    "LatencyReport",
    "ForgettingReport",
    "BenchmarkResult",
    "run",
    "main",
    "format_report",
    "HopfieldLayer",
]
