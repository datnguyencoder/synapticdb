"""End-to-end tests for the public :class:`SynapticDB` API.

These use the deterministic hash-encoder fallback so they run without
internet access or large model downloads.
"""

from __future__ import annotations

import os
import tempfile

from synapticdb import SynapticDB, TextPatternEncoder


def _make_db() -> SynapticDB:
    enc = TextPatternEncoder(force_fallback=True, fallback_dim=128)
    return SynapticDB(encoder=enc)


def test_insert_and_query_roundtrip() -> None:
    db = _make_db()
    texts = [
        "Paris is the capital of France.",
        "Tokyo is the capital of Japan.",
        "The mitochondrion is the powerhouse of the cell.",
        "SynapticDB stores text inside a Hopfield network.",
    ]
    db.insert(texts)
    assert db.num_patterns == len(texts)

    for t in texts:
        out = db.query(t)
        assert out.text == t
        assert out.converged
        assert out.iterations < 15


def test_query_recovers_under_minor_perturbation() -> None:
    db = _make_db()
    texts = [
        "the cat sits on the mat",
        "lions roam the savannah at dusk",
        "an iron bell rang in the courtyard",
        "the harbour master watches the tide",
    ]
    db.insert(texts)
    out = db.query("the cat sits on the the mat")  # repeated word noise
    assert out.text == texts[0]


def test_save_and_load_roundtrip() -> None:
    db = _make_db()
    texts = ["alpha", "beta", "gamma", "delta"]
    db.insert(texts)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "db.pt")
        db.save(path)
        loaded = SynapticDB.load(path)
    assert loaded.num_patterns == 4
    out = loaded.query("gamma")
    assert out.text == "gamma"


def test_delete_then_other_queries_still_work() -> None:
    db = _make_db()
    texts = ["alpha", "beta", "gamma", "delta"]
    db.insert(texts)
    db.delete([1])  # remove "beta"

    out = db.query("alpha")
    assert out.text == "alpha"
    out = db.query("delta")
    assert out.text == "delta"


def test_batch_query_matches_single_query() -> None:
    db = _make_db()
    texts = ["alpha", "beta", "gamma", "delta", "epsilon"]
    db.insert(texts)
    batch = db.query_batch(texts)
    assert batch.indices == list(range(len(texts)))
    for i, t in enumerate(texts):
        assert batch.texts[i] == t
