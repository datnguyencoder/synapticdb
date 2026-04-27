# SynapticDB

> A **differentiable database** that stores text inside the *weights*
> of a Modern Continuous Hopfield Network. No external vector store, no
> record table — retrieval *is* energy descent.

[![python](https://img.shields.io/badge/python-3.9+-blue.svg)]()
[![license](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

This repository is the proof-of-concept implementation of the
**SynapticDB** research plan (TRL 2–3, target venues: VLDB 2026 / SIGMOD
2026 workshops). The codebase is organised exactly around the four
layers of the design document:

| Layer | Component                | Module                  | Role                                                                    |
|------:|--------------------------|-------------------------|-------------------------------------------------------------------------|
| L1    | `TextPatternEncoder`     | `synapticdb/encoder.py` | Sentence-BERT (`all-MiniLM-L6-v2`) → unit-sphere pattern vectors.       |
| L2    | `HopfieldLayer.imprint`  | `synapticdb/hopfield.py`| Single-shot Hopfield imprint — the SynapticDB analogue of `INSERT`.     |
| L3    | `HopfieldLayer.retrieve` | `synapticdb/hopfield.py`| Energy-descent fixed-point iteration `ξ ← Wᵀ softmax(β · W ξ)`.         |
| L4    | `PatternDecoder`         | `synapticdb/decoder.py` | Lookup table from attractor index back to the original raw text.       |
| EWC   | `EWCHopfieldLayer`       | `synapticdb/ewc.py`     | Continual-learning anchor that defeats catastrophic forgetting.        |

```
              text
               │
               ▼  L1
       TextPatternEncoder        (Sentence-BERT, 384-D, unit-sphere)
               │  pattern ξ_q
               ▼  L3
   ┌───────────────────────────┐
   │  Energy-descent retriever │ ξ_{t+1} = Wᵀ softmax(β · W ξ_t)
   └───────────────────────────┘
               │  attractor index i*
               ▼  L4
        PatternDecoder           (i* → original text verbatim)
               │
               ▼
            answer
```

---

## Installation

```bash
pip install -e .                  # core (PyTorch + NumPy)
pip install -e '.[encoder]'       # + sentence-transformers (Sentence-BERT)
pip install -e '.[bench]'         # + faiss-cpu, psutil  for benchmarking
pip install -e '.[datasets]'      # + huggingface datasets for MS MARCO / NQ
pip install -e '.[dev]'           # + pytest, ruff
```

> The package falls back to a deterministic hashing encoder if
> `sentence-transformers` is unavailable, so unit tests and the smoke
> benchmark run fully offline.

## Quickstart

```python
from synapticdb import SynapticDB

db = SynapticDB()                            # uses Sentence-BERT if installed
db.insert([
    "Paris is the capital of France.",
    "Tokyo is the capital of Japan.",
    "The mitochondrion is the powerhouse of the cell.",
])

print(db.query("capital of France").text)
# -> "Paris is the capital of France."
```

Continual INSERT with EWC anchoring:

```python
db.insert(["First batch of records ..."])
# Subsequent batches consolidate the previous ones automatically:
db.insert_batch_with_ewc(["second batch", "third batch", ...], finetune_steps=20)
```

## Running the tests

The Milestone-1 acceptance criteria from the design document (recover
10/10 noisy patterns, ≥95% on 100 patterns, convergence under 15
iterations) are encoded as pytest cases:

```bash
pytest -q
```

## Reproducing RQ1 / RQ2 / RQ3 — the benchmark

```bash
synapticdb-bench \
    --sizes 1000 5000 10000 \
    --seeds 0 1 2 \
    --queries 200 \
    --forgetting-n 1000 \
    --forgetting-batches 5 \
    --out results/bench.json
```

The harness prints a Markdown table covering all three research
questions (`Recall@1` / `Recall@5` / `P50` / `P99` / Memory MB /
forgetting curves with vs. without EWC) and dumps the raw numbers as
JSON for plotting. Add `--real-encoder` to use Sentence-BERT instead of
the deterministic hash fallback.

| RQ  | Question                                                            | Where                                       |
|-----|---------------------------------------------------------------------|---------------------------------------------|
| RQ1 | Recall@1 / Recall@5 vs. FAISS `IndexFlatIP`                         | `synapticdb.benchmark.run` → `accuracy_*`   |
| RQ2 | P50 / P99 latency and memory footprint at N ∈ {1K, 5K, 10K}         | `synapticdb.benchmark.run` → `latency_*`    |
| RQ3 | Recall@1 forgetting rate after k INSERT batches with vs. without EWC | `synapticdb.benchmark.run` → `forgetting`   |

## Design note: catastrophic forgetting

A naive single-shot Hopfield store can forget earlier patterns when new
batches are imprinted at scale. SynapticDB integrates **Elastic Weight
Consolidation** (Kirkpatrick et al., 2017): after each batch, we estimate
the diagonal of the Fisher Information Matrix of the retrieval
log-likelihood and add a quadratic penalty

> L_EWC = (λ / 2) · Σᵢ Fᵢ · (Wᵢ − W*ᵢ)²

to subsequent fine-tuning passes. This anchors the most important
weights to their previous values while leaving redundant weights free
to absorb new patterns. See `synapticdb/ewc.py` and `tests/test_ewc.py`.

A more aggressive *Anti-Hebbian "dreaming"* delete (Hopfield, Feinstein
& Palmer 1983; revisited 2024) is left as a stub — see
`HopfieldLayer.remove`.

## Limitations (TRL 2–3)

This is intentionally a research prototype, not a production database.
Honest trade-offs from the design document:

* **VRAM bound.** The whole corpus lives as a dense `(N, D)` matrix.
  At 384-D float32 that's ~1.5 KB / pattern. Past ~10⁶ patterns you
  need a Mixture-of-Experts partitioning that we leave as future work.
* **Single-process, no ACID.** No transactions, no replication.
* **PoC encoder.** The fallback hash encoder is for tests only — for
  any meaningful accuracy claim, install `sentence-transformers` and
  pass `--real-encoder` to the benchmark.

## Citation / inspiration

Implementation guided by:

* Ramsauer *et al.*, **"Hopfield Networks is All You Need"** (2020).
* Krotov & Hopfield, **"Dense Associative Memory"** (2016).
* Millidge *et al.*, **"Universal Hopfield Networks"** (2022).
* Tay *et al.*, **"Differentiable Search Index"** (2022).
* Kirkpatrick *et al.*, **"Overcoming catastrophic forgetting in
  neural networks"** (PNAS, 2017).
* Internal design doc *"Báo Cáo Phân Tích Chuyên Sâu: Chiến Lược
  Nghiên Cứu, Thiết Kế Hệ Thống Và Kế Hoạch Xuất Bản Kiến Trúc Cơ Sở
  Dữ Liệu Thần Kinh SynapticDB."*

## License

Apache 2.0 — see [LICENSE](LICENSE).
