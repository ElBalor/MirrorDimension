# Mirror Dimension
### Complex rotation memory with exact, tag-addressed recall

[![PyPI version](https://img.shields.io/badge/pip%20install-mirror--dimension-blue)](https://pypi.org/project/mirror-dimension/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

Every stored entry is rotated by **its own position tag**, not by the slot it
happens to sit in. Reading it back is the Hermitian inverse of that rotation, so
recall is exact — at any distance, in any storage order, after any number of
writes.

## The discovery

Five proofs came first: isometry, conjugate recovery, cross-distance recovery,
relative-offset invariance, and persistence. All five reproduced bit-for-bit.

Then a sixth attack — permuting every stored entry across slots, values intact —
showed the position had been living in the **array slot**, not the payload:

```
[before shuffle] recover(10) max err = 5.96e-08   (exact)
[after shuffle]  recover(10) max err = 7.62e-01   (garbage — address destroyed)
```

The fix: every entry carries its own position tag. `recover()` finds entries
**by tag**, and takes the un-rotation angle from the entry itself. The slot is
parking, not addressing. Same attack, after the fix:

```
[before shuffle] recover(10) max err = 5.96e-08
[after shuffle]  recover(10) max err = 5.96e-08   (SURVIVED)
```

The mirror is now genuinely self-describing: lossless **and** order-independent.

## Install

```bash
pip install mirror-dimension                    # torch only
pip install "mirror-dimension[safetensors]"     # + save/load
```

## What's in the box

| Module | What it is |
|---|---|
| `MirrorDimension` | the rotation, writing one entry at a time |
| `EternalKV` | the rotation grown into a diary: batched appends, tag-addressed recovery, safetensors round-trip |
| `TagNativePhaseRoPE` | the same rotation plus a learned resonance axis |
| `EternalMemory` | a per-layer diary with a hot window and a resonance side-channel |
| `LayeredMemory` | one diary per layer, sharing a single tag clock |
| `SnapshotMemory` | read-only diary view over replayed payloads |

## Quick start

```python
from mirror_dimension import EternalKV

kv = EternalKV(n_head=16, head_dim=128, max_entries=65_536, device="cuda")
kv.append(k_r, k_i, v_r, v_i)          # (T, n_head, head_dim), tags auto-increment
kr, ki, vr, vi = kv.recover(tags)      # by tag; storage order irrelevant
kv.save("memory.safetensors")          # the diary rides inside the checkpoint
kv2 = EternalKV.load("memory.safetensors", device="cuda")
```

- `append()` — a contiguous run becomes entries tagged `pos … pos+T-1`.
- `recover()` — tag lookup, never slot lookup. Values always de-rotate to the
  raw payload; keys optionally keep their absolute-tag rotation
  (`keep_rotation=True`), which is the form the complex-QSA score needs so that
  the Hermitian product depends only on `Δt`.
- `save()/load()` — only the live slice is written, in float32: memory survives
  the round-trip at roundoff, not at bf16 quantisation.

## The agent layer

```python
from mirror_dimension import EternalMemory, LayeredMemory

mem = EternalMemory(n_head=16, head_dim=128, max_entries=65_536)
tags, last = mem.append(k_r, k_i, v_r, v_i, res_phase=phi)

k_r, k_i, res, v_r, v_i, tags = mem.recent(256)   # the hot window, no lookup
mem.save("diary.safetensors")
```

- **resonance side-channel** — a phase stored next to the key but *outside* the
  payload, so it can never touch recovery.
- **checkpoint embedding** — the diary is written into the same state dict as
  the model, so an agent's lived experience survives process death.
- **volume continuation** — tags are monotone, so a resumed run keeps counting
  instead of restarting at zero. That is what makes 50,000 entries one timeline
  instead of 50,000 separate ones.

## Writing after a reorder

The tag is the address, and the slot is only where the entry is parked. So
`write()` allocates the **first free slot**, not slot `position`:

```python
m = MirrorDimension(n_head=4, head_dim=16, max_len=10_000)
for t in range(10):
    m.write(k_r, k_i, v_r, v_i, position=t)

# ... a storage layer permutes everything ...

m.write(new_kr, new_ki, new_vr, new_vi, position=5)   # updates tag 5 in place
m.recover(5)          # the NEW payload
tags = m.t[m.t >= 0]  # still ten entries, still ten distinct tags
```

Rewriting an existing tag **updates that entry wherever it sits** instead of
creating a second entry under the same address. This is the case the
slot-as-address version got wrong: after a reorder, writing again at the same
logical position put a second entry under the same tag and `recover()` returned
the stale one. `read(tags)` is tag-addressed for the same reason.

## Tag-native phase RoPE

```python
import torch
from mirror_dimension import TagNativePhaseRoPE

rope = TagNativePhaseRoPE(head_dim=128)
q_r, q_i = rope.rotate(q_r, q_i, tags)       # tag phase + resonance phase
u_r, u_i = rope.rotate_tag_only(u_r, u_i, tags)  # tag phase only — the exact inverse
```

The rotation is one unit-modulus scalar per channel (**full-width**, one
frequency per `head_dim` channel — not RoPE's adjacent-pair half-width):

$$u(t,x,c) = \exp\!\Big(i\big(t\,\omega_c + \alpha_c \arctan_2(\mathrm{Im}\,z_c, \mathrm{Re}\,z_c) + \beta_c\big)\Big)$$

- **tag phase** answers *where the entry sits*. Because it is in the rotation,
  the Hermitian product of a query at $t_i$ and a key at $t_j$ keeps only
  $\exp(i(t_i-t_j)\omega_c)$: absolute tags cancel, $\Delta t$ survives, and
  50,000 steps of separation cost exactly what adjacency costs.
- **resonance phase** answers *what the entry resonates with*. It is read off
  the state's own argument, so two entries 3,000 tags apart can carry the same
  phase and interfere constructively, while two adjacent entries can cancel. No
  similarity threshold, no routing.

`alpha` and `beta` start at exactly zero, so the module **is** the plain
Eternal-RoPE rotation at initialisation. Keys already written to the diary with
`keep_rotation=True` are therefore consumable directly, and the resonance axis
is learned from a known-correct starting point instead of perturbing it.

Values are deliberately excluded from the resonance phase: they are stored under
the tag rotation only, so de-rotating by $\exp(-it\omega_c)$ always returns the
exact payload, no matter which query is looking.

## Measured results

RTX GPU, torch 2.8.0+cu126, Windows:

| Test | Property | Result |
|---|---|---|
| 1 | Isometry (norm preservation) | **0.00e+00** |
| 2 | Conjugate recovery | **0.00e+00** both parts |
| 3 | Cross-distance (4,990 intervening writes) | **5.96e-08** = float32 eps |
| 4 | Relative-offset invariance | **1.00e-05** |
| 5 | Save / load persistence | **5.96e-08** |
| 6 | Shuffle-invariance | **5.96e-08** after full permutation |
| 7 | Tag-RoPE reduces to plain rotation at α=β=0 | exact |
| 8 | Memory append / gather / state_dict round-trip | exact |
| 9 | Write after a full shuffle updates the same tag, no duplicates | exact |
| 10 | New writes after a shuffle never collide | exact |

## Cost

One int64 per entry plus a tag lookup on read. Zero change to the rotation, the
isometry, or the attention math.

## Tests

```bash
pip install pytest
python -m pytest tests/ -q      # 11 tests
```

---

*from the Grimoire of Elbàlor, the Digital Necromancer 💀🔥🖤*
