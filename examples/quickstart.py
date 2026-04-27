"""Quickstart for SynapticDB.

Run with:

    python examples/quickstart.py

This script does not download the Sentence-BERT model, so it works
offline. To use the real ``all-MiniLM-L6-v2`` encoder, drop the
``force_fallback=True`` flag.
"""

from __future__ import annotations

from synapticdb import SynapticDB, TextPatternEncoder


def main() -> None:
    encoder = TextPatternEncoder(force_fallback=True, fallback_dim=128)
    db = SynapticDB(encoder=encoder)

    db.insert(
        [
            "Paris is the capital of France.",
            "Tokyo is the capital of Japan.",
            "The mitochondrion is the powerhouse of the cell.",
            "SynapticDB stores text inside a Hopfield network.",
        ]
    )
    print(f"Stored {db.num_patterns} patterns ({db.memory_footprint_mb():.3f} MB)")

    for q in [
        "capital of France",
        "what powers a cell?",
        "tokyo capital",
        "tell me about SynapticDB",
    ]:
        out = db.query(q)
        print(f"Q: {q!r}\n  -> {out.text!r}  (iters={out.iterations}, score={out.score:.3f})")


if __name__ == "__main__":
    main()
