"""Mirror Dimension — complex rotation memory with exact, tag-addressed recall.

Three layers, one convention:

* ``MirrorDimension`` / ``EternalKV`` — the rotation itself. Full-width,
  per-channel phase (one frequency per ``head_dim`` channel), so a write is an
  isometry, a read is its exact Hermitian inverse, and the angle lives in the
  entry's own tag rather than its storage address.
* ``TagNativePhaseRoPE`` — the same rotation with a learned resonance axis on
  top. ``alpha``/``beta`` start at zero, so it *is* plain Eternal-RoPE at
  initialisation and keys already in the diary stay consumable.
* ``EternalMemory`` / ``LayeredMemory`` / ``SnapshotMemory`` — the diary an
  agent loop needs: hot window, resonance side-channel, checkpoint embedding,
  monotone tag clock that survives a resumed run.

The one invariant everything rests on: values are stored under the tag rotation
only, so de-rotating by ``exp(-i t omega_c)`` returns the exact payload no
matter which query is looking.
"""

from .core import MirrorDimension, EternalKV, l2_norm
from .tag_rope import (TagNativePhaseRoPE, tag_frequencies, rotate_by_phase,
                       resonance_phase)
from .memory import EternalMemory, LayeredMemory, SnapshotMemory

__version__ = "0.3.3"
__author__ = "Heylel Yaka (Eric Heylel Danjuma Yaka)"
__description__ = "Complex rotation memory with exact, tag-addressed recall"

__all__ = [
    "MirrorDimension", "EternalKV", "l2_norm",
    "TagNativePhaseRoPE", "tag_frequencies", "rotate_by_phase",
    "resonance_phase",
    "EternalMemory", "LayeredMemory", "SnapshotMemory",
    "__version__",
]
