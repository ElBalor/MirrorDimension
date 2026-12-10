"""Eternal KV memory: tag-addressed, order-free, recoverable.

``EternalKV`` (in ``core``) is the storage primitive. This module adds the
things an agent loop needs on top of it:

* a **resonance side-channel** per entry (``Phi_res``), stored next to the key
  but *outside* the payload, so it can never touch recovery;
* a **hot window** (``recent``) that reads the last ``n`` tags without a lookup;
* **checkpoint embedding** — the diary is written into the same state dict as
  the model, so an agent's lived experience survives process death;
* **volume continuation** — tags are monotone, so a resumed run keeps counting
  instead of restarting at zero, which is what makes 50,000 entries one
  timeline instead of 50,000 separate ones.

Shapes follow ``EternalKV``: ``(T, n_head, head_dim)``. Writes are per sequence
(batch of one), which is what a game/episode loop produces.
"""

from __future__ import annotations

import torch

from .core import EternalKV

__all__ = ["EternalMemory", "LayeredMemory", "SnapshotMemory"]


class EternalMemory:
    """One layer's diary."""

    def __init__(self, n_head, head_dim, max_entries=65536, device="cpu",
                 dtype=torch.float32):
        self.n_head = n_head
        self.head_dim = head_dim
        self.max_entries = max_entries
        self.device = device
        self.kv = EternalKV(n_head, head_dim, max_entries, device=device, dtype=dtype)
        # Resonance phase per entry. Kept separate from the payload on purpose:
        # recovery reads only the tag, so this can be learned/evolved freely.
        self.res_phase = torch.zeros(max_entries, n_head, head_dim,
                                     device=device, dtype=dtype)

    # -- write ----------------------------------------------------------
    def append(self, k_r, k_i, v_r, v_i, res_phase=None):
        """Append a contiguous run. ``k_*, v_*: (T, n_head, head_dim)``.

        Keys and values arrive **raw** — the tag rotation is applied here by
        ``EternalKV.append`` and nowhere else, so there is exactly one place
        where the phase convention can drift.
        """
        start = self.kv.pos
        last = self.kv.append(k_r, k_i, v_r, v_i)
        T = k_r.shape[0]
        if res_phase is not None:
            self.res_phase[start:start + T] = res_phase.detach().to(
                self.device, self.res_phase.dtype)
        return torch.arange(start, start + T, device=self.device), last

    # -- read -----------------------------------------------------------
    def recent(self, n):
        """The hot window: last ``n`` entries, still tag-rotated.

        Returns ``(k_r, k_i, res_phase, v_r, v_i, tags)`` with shapes
        ``(n, n_head, head_dim)``.
        """
        if self.kv.pos == 0:
            z = torch.zeros(0, self.n_head, self.head_dim, device=self.device)
            return (z, z.clone(), z.clone(), z.clone(), z.clone(),
                    torch.zeros(0, dtype=torch.long, device=self.device))
        start = max(0, self.kv.pos - n)
        sl = slice(start, self.kv.pos)
        v_r, v_i = self._de_rotate_values(sl)
        return (self.kv.k_r[sl], self.kv.k_i[sl], self.res_phase[sl],
                v_r, v_i, self.kv.tags[sl])

    def gather(self, tags):
        """Tag lookup. Storage order is irrelevant; the angle comes from the
        entry's own tag. Keys come back tag-rotated, values raw."""
        tags = tags.to(self.device)
        k_r, k_i, v_r, v_i = self.kv.recover(tags, keep_rotation=True)
        live = self.kv.tags[:self.kv.pos]
        idx = (live.unsqueeze(0) == tags.unsqueeze(1)).nonzero(as_tuple=True)[1]
        idx = idx[torch.argsort(live[idx])]
        return k_r, k_i, self.res_phase[idx], v_r, v_i, live[idx]

    def truncate(self, keep):
        """Keep only the last ``keep`` entries and re-stamp their tags.

        A training loop appends every step, so a bounded diary has to retire
        old entries instead of raising.

        Each survivor keeps its payload and is re-stamped ``0..keep-1``, because
        ``append`` derives the next tag from the occupancy cursor and that
        invariant --- tags are exactly ``arange(pos)`` --- must hold. Renumbering
        alone would corrupt every entry: a payload is stored rotated by its tag,
        so the tag change is compensated by rotating each survivor by
        ``R_{new - old}`` on the way down. The result is the same payload under
        the new address, exactly.

        Use this for training-time rehearsal. A live agent that must recall an
        old episode should raise ``max_entries`` or start a new volume instead.
        """
        n = self.kv.pos
        keep = max(0, min(int(keep), n))
        if keep == n:
            return self
        start = n - keep
        old = self.kv.tags[start:n].clone()
        new = torch.arange(keep, dtype=self.kv.tags.dtype,
                           device=self.kv.tags.device)
        c, s = self.kv._rotation((new - old).to(self.kv.dtype))

        def _shift(r_buf, i_buf):
            kr = r_buf[start:n].clone()
            ki = i_buf[start:n].clone()
            r_buf[:keep] = kr * c - ki * s
            i_buf[:keep] = kr * s + ki * c

        _shift(self.kv.k_r, self.kv.k_i)
        _shift(self.kv.v_r, self.kv.v_i)
        self.res_phase[:keep] = self.res_phase[start:n].clone()
        self.kv.tags[:keep] = new
        self.kv.pos = keep
        return self

    def _de_rotate_values(self, sl):
        tags = self.kv.tags[sl]
        c, s = self.kv._rotation(tags)
        return (self.kv.v_r[sl] * c + self.kv.v_i[sl] * s,
                -self.kv.v_r[sl] * s + self.kv.v_i[sl] * c)

    def recover_exact(self, tag):
        """Lossless payload check: raw keys and values for one tag."""
        return self.kv.recover(torch.tensor([tag], device=self.device),
                               keep_rotation=False)

    # -- bookkeeping ----------------------------------------------------
    @property
    def size(self):
        return self.kv.pos

    @property
    def next_tag(self):
        return self.kv.pos

    def save(self, path):
        from safetensors.torch import save_file
        sd = self.kv.state_dict()
        sd["mirror_res_phase"] = self.res_phase[:self.kv.pos].cpu()
        save_file({k: v.contiguous() for k, v in sd.items()}, path)
        return path

    @classmethod
    def load(cls, path, device="cpu", dtype=torch.float32, max_entries=None):
        from safetensors.torch import load_file
        sd = load_file(path)
        obj = cls(int(sd["mirror_n_head"]), int(sd["mirror_head_dim"]),
                  max_entries or int(sd["mirror_next_tag"]),
                  device=device, dtype=dtype)
        obj.kv = EternalKV.from_state(sd, device=device, dtype=dtype,
                                      max_entries=obj.max_entries)
        if "mirror_res_phase" in sd:
            n = obj.kv.pos
            obj.res_phase[:n] = sd["mirror_res_phase"].to(device, dtype)
        return obj

    def state_dict(self):
        return {
            "k_r": self.kv.k_r[:self.kv.pos].detach().cpu(),
            "k_i": self.kv.k_i[:self.kv.pos].detach().cpu(),
            "v_r": self.kv.v_r[:self.kv.pos].detach().cpu(),
            "v_i": self.kv.v_i[:self.kv.pos].detach().cpu(),
            "tags": self.kv.tags[:self.kv.pos].detach().cpu(),
            "res_phase": self.res_phase[:self.kv.pos].detach().cpu(),
        }

    def load_state_dict(self, sd):
        n = min(self.max_entries, sd["tags"].numel())
        for name, dst in (("k_r", self.kv.k_r), ("k_i", self.kv.k_i),
                          ("v_r", self.kv.v_r), ("v_i", self.kv.v_i),
                          ("res_phase", self.res_phase)):
            dst[:n] = sd[name].to(dst.device, dst.dtype)
        self.kv.tags[:n] = sd["tags"].to(self.kv.tags.device)
        self.kv.pos = n


class SnapshotMemory:
    """Read-only diary view over replayed payloads.

    Training-time counterpart to ``EternalMemory``: same ``size`` / ``recent``
    interface, fed from a rehearsal buffer instead of a live volume. The
    attention path cannot tell the difference, which is the point — a replayed
    memory is presented in exactly the layout the diary produces.
    """

    def __init__(self, k_r, k_i, v_r, v_i, res_phase):
        self.k_r, self.k_i = k_r, k_i
        self.v_r, self.v_i = v_r, v_i
        self.res_phase = res_phase

    @property
    def size(self):
        return self.k_r.shape[0]

    @property
    def next_tag(self):
        return self.size

    def recent(self, n):
        start = max(0, self.size - n)
        sl = slice(start, self.size)
        tags = torch.arange(start, self.size, device=self.k_r.device)
        return (self.k_r[sl], self.k_i[sl], self.res_phase[sl],
                self.v_r[sl], self.v_i[sl], tags)


class LayeredMemory:
    """One diary per layer, all sharing the same tag clock."""

    def __init__(self, n_layers, n_head, head_dim, max_entries=65536,
                 device="cpu", dtype=torch.float32):
        self.layers = [
            EternalMemory(n_head, head_dim, max_entries, device=device, dtype=dtype)
            for _ in range(n_layers)
        ]

    def __len__(self):
        return len(self.layers)

    def __getitem__(self, i):
        return self.layers[i]

    def __iter__(self):
        return iter(self.layers)

    @property
    def size(self):
        return self.layers[0].size if self.layers else 0

    def append_step(self, per_layer):
        """Commit one step: ``per_layer[i] = (k_r, k_i, v_r, v_i, res_phase)``.

        Every layer is stamped at the same tag — the diary's clock belongs to
        the agent's timeline, not to a layer.
        """
        tags, last = None, None
        for mem, payload in zip(self.layers, per_layer):
            tags, last = mem.append(*payload)
        return tags, last

    def gather(self, tags):
        return [m.gather(tags) for m in self.layers]

    def recent_all(self, n):
        return [m.recent(n) for m in self.layers]

    def recent(self, n):
        return [m.recent(n) for m in self.layers]

    def to(self, device):
        """Move every diary buffer (e.g. when a Colab runtime changes GPU)."""
        for m in self.layers:
            m.kv.k_r = m.kv.k_r.to(device)
            m.kv.k_i = m.kv.k_i.to(device)
            m.kv.v_r = m.kv.v_r.to(device)
            m.kv.v_i = m.kv.v_i.to(device)
            m.kv.tags = m.kv.tags.to(device)
            m.res_phase = m.res_phase.to(device)
            m.device = device
            m.kv.device = device
        return self

    def save(self, directory, prefix="layer"):
        import pathlib
        d = pathlib.Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        for i, m in enumerate(self.layers):
            m.save(str(d / f"{prefix}{i:02d}.safetensors"))
        return str(d)

    @classmethod
    def load(cls, directory, n_layers, n_head, head_dim, device="cpu",
             dtype=torch.float32, prefix="layer"):
        import pathlib
        d = pathlib.Path(directory)
        obj = cls(n_layers, n_head, head_dim, 1, device=device, dtype=dtype)
        obj.layers = [
            EternalMemory.load(str(d / f"{prefix}{i:02d}.safetensors"),
                               device=device, dtype=dtype)
            for i in range(n_layers)
        ]
        return obj

    def state_dict(self):
        return {f"memory.{i}.{k}": v for i, m in enumerate(self.layers)
                for k, v in m.state_dict().items()}

    def load_state_dict(self, sd):
        for i, m in enumerate(self.layers):
            prefix = f"memory.{i}."
            m.load_state_dict({k[len(prefix):]: v for k, v in sd.items()
                               if k.startswith(prefix)})
