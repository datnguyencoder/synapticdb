"""Dataset loaders used by the benchmark.

The design document mandates evaluation on three families of datasets:

*   **Custom Synthetic** (1K–10K) — controlled experiments. Provided
    here as :func:`make_synthetic`.
*   **MS MARCO Passages** — a 8.8M-passage IR benchmark. Loaded lazily
    through Hugging Face ``datasets`` if available.
*   **NaturalQuestions (NQ)** — 79K open-domain queries. Loaded lazily
    through Hugging Face ``datasets`` if available.

The Hugging Face loaders are *optional*: this package functions
end-to-end on synthetic data alone, which is enough to produce the
RQ1/RQ2/RQ3 plots required for the workshop submission. The full IR
benchmarks are run when the operator explicitly opts in (see
``synapticdb-bench --dataset msmarco``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class Corpus:
    """A retrieval corpus along with a set of probe queries.

    ``queries[i]`` should retrieve ``passages[query_to_passage[i]]``.
    """

    name: str
    passages: list[str]
    queries: list[str]
    query_to_passage: list[int]


def make_synthetic(
    n_passages: int = 1_000,
    n_queries: int | None = None,
    seed: int = 0,
    noise_words: int = 2,
) -> Corpus:
    """Build a deterministic synthetic IR corpus.

    Each passage is a templated sentence; each query is the same sentence
    with a few random noise words injected, so that semantically the
    nearest passage is the source. This exercises the noisy-recovery
    property that the design document tests in unit form.
    """
    rng = random.Random(seed)
    if n_queries is None:
        n_queries = n_passages

    subjects = [
        "the swift fox", "an old library", "the village blacksmith",
        "a wandering scholar", "the moon", "an autumn breeze",
        "the harbour master", "a curious child", "the riverbank",
        "an unmarked map", "the lighthouse keeper", "an iron bell",
    ]
    verbs = [
        "watches", "remembers", "guards", "questions", "renames",
        "approaches", "mirrors", "preserves", "circles", "challenges",
    ]
    objects = [
        "the silent observatory", "a forgotten garden", "the western road",
        "a copper kettle", "the sleeping mountain", "an empty courtyard",
        "the painted gate", "a brittle scroll", "the inner chamber",
    ]
    fillers = [
        "now", "again", "softly", "without warning", "at dawn",
        "by the bridge", "in winter", "near the fountain",
    ]

    passages: list[str] = []
    for i in range(n_passages):
        s = rng.choice(subjects)
        v = rng.choice(verbs)
        o = rng.choice(objects)
        f = rng.choice(fillers)
        passages.append(f"Passage {i}: {s} {v} {o} {f}.")

    # build queries by perturbing a sampled passage
    queries: list[str] = []
    q2p: list[int] = []
    for _ in range(n_queries):
        j = rng.randrange(n_passages)
        base = passages[j]
        words = base.split()
        for _ in range(noise_words):
            pos = rng.randrange(1, len(words))
            words.insert(pos, rng.choice(["truly", "perhaps", "again", "softly"]))
        queries.append(" ".join(words))
        q2p.append(j)

    return Corpus(
        name=f"synthetic-{n_passages}",
        passages=passages,
        queries=queries,
        query_to_passage=q2p,
    )


def add_noise(text: str, level: float = 0.10, seed: int | None = None) -> str:
    """Drop or substitute a fraction ``level`` of the words in ``text``."""
    rng = random.Random(seed)
    words = text.split()
    n_to_perturb = max(1, int(len(words) * level))
    for _ in range(n_to_perturb):
        idx = rng.randrange(len(words))
        op = rng.choice(["drop", "swap"])
        if op == "drop" and len(words) > 2:
            words.pop(idx)
        else:
            words[idx] = rng.choice(["really", "actually", "perhaps", "truly", "barely"])
    return " ".join(words)


# --------- Optional Hugging Face loaders -------------------------------------

def load_msmarco_passages(n_passages: int = 1_000, n_queries: int = 200, split: str = "train") -> Corpus:
    """Load a slice of MS MARCO Passages via Hugging Face ``datasets``.

    The full corpus has 8.8M passages — way too large for the PoC's
    VRAM budget. Pass smaller ``n_passages`` for a sanity check.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "MS MARCO loading requires the optional `datasets` package. "
            "Install with: pip install 'synapticdb[datasets]'."
        ) from e

    ds = load_dataset("ms_marco", "v2.1", split=split, streaming=True)  # pragma: no cover
    passages: list[str] = []
    queries: list[str] = []
    q2p: list[int] = []
    for row in ds:  # pragma: no cover
        if len(passages) >= n_passages and len(queries) >= n_queries:
            break
        ps = row.get("passages", {}).get("passage_text", []) or []
        for p in ps:
            if len(passages) < n_passages:
                passages.append(p)
        if len(queries) < n_queries and passages:
            queries.append(row["query"])
            q2p.append(len(passages) - 1)
    return Corpus(name="msmarco", passages=passages, queries=queries, query_to_passage=q2p)


def load_natural_questions(n_passages: int = 1_000, n_queries: int = 200) -> Corpus:
    """Load a slice of NaturalQuestions through Hugging Face ``datasets``."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "NaturalQuestions loading requires the optional `datasets` package. "
            "Install with: pip install 'synapticdb[datasets]'."
        ) from e

    ds = load_dataset("natural_questions", split="validation", streaming=True)  # pragma: no cover
    passages: list[str] = []
    queries: list[str] = []
    q2p: list[int] = []
    for row in ds:  # pragma: no cover
        if len(queries) >= n_queries and len(passages) >= n_passages:
            break
        q = row["question"]["text"]
        anns = row.get("annotations", {})
        short = anns.get("short_answers", [])
        passage_text = ""
        if short and short[0].get("text"):
            passage_text = short[0]["text"][0]
        if not passage_text:
            tokens = row["document"]["tokens"]["token"]
            passage_text = " ".join(tokens[:80])
        passages.append(passage_text)
        queries.append(q)
        q2p.append(len(passages) - 1)
    return Corpus(
        name="natural_questions",
        passages=passages,
        queries=queries,
        query_to_passage=q2p,
    )
