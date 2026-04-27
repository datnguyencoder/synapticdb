"""SynapticDB — a differentiable database whose entire state is the
weight matrix of a Modern Continuous Hopfield Network.

The public API mirrors the four-layer architecture of the design
document:

    L1 — :class:`TextPatternEncoder`  (encoder.py)
    L2 — :class:`HopfieldLayer.imprint`  (hopfield.py)
    L3 — :class:`HopfieldLayer.retrieve`  (hopfield.py)
    L4 — :class:`PatternDecoder`  (decoder.py)

For day-to-day use, instantiate :class:`SynapticDB` and call
``insert`` / ``query`` / ``insert_batch_with_ewc``.
"""

from .db import BatchQueryStats, QueryResult, SynapticDB
from .decoder import PatternDecoder
from .encoder import TextPatternEncoder
from .ewc import EWCHopfieldLayer, EWCSnapshot, compute_fisher, ewc_loss, snapshot_layer
from .hopfield import HopfieldLayer, RetrievalResult

__all__ = [
    "BatchQueryStats",
    "EWCHopfieldLayer",
    "EWCSnapshot",
    "HopfieldLayer",
    "PatternDecoder",
    "QueryResult",
    "RetrievalResult",
    "SynapticDB",
    "TextPatternEncoder",
    "compute_fisher",
    "ewc_loss",
    "snapshot_layer",
]

__version__ = "0.1.0"
