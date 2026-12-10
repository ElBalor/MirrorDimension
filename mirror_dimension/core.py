"""
Mirror Dimension — persistent KV cache with isometric rotation.
"""

import math
import torch


class MirrorDimension:
    def __init__(self, n_head, head_dim, max_len, device="cpu", dtype=torch.float32):
        self.n_head = n_head
        self.head_dim = head_dim
        self.max_len = max_len
        self.device = device
        self.dtype = dtype

        self.k_r = torch.zeros(max_len, n_head, head_dim, device=device, dtype=dtype)
        self.k_i = torch.zeros(max_len, n_head, head_dim, device=device, dtype=dtype)
        self.v_r = torch.zeros(max_len, n_head, head_dim, device=device, dtype=dtype)
        self.v_i = torch.zeros(max_len, n_head, head_dim, device=device, dtype=dtype)
        # Position tag: the entry's own address, stored WITH the payload.
        # -1 = slot empty. This is what makes the cache self-describing:
        # entries remain addressable no matter what order they sit in.
        self.t = torch.full((max_len,), -1, dtype=torch.long, device=device)
        self.pos = 0

        freqs = 1.0 / (10000.0 ** (torch.arange(head_dim, dtype=dtype, device=device) / head_dim))
        self.freqs = freqs

    def _rotation(self, position):
        phi = position * self.freqs
        return torch.cos(phi), torch.sin(phi)

    # -- addressing -----------------------------------------------------
    def _slot_of(self, tag):
        """The slot holding ``tag``, or ``None``. The tag is the address."""
        matches = (self.t == tag).nonzero(as_tuple=True)[0]
        return int(matches[0]) if matches.numel() else None

    def _free_slot(self):
        """Lowest empty slot. Parking, not addressing."""
        free = (self.t == -1).nonzero(as_tuple=True)[0]
        if free.numel() == 0:
            raise MemoryError(
                f"Mirror Dimension full: {self.max_len} entries. "
                "Raise max_len or start a new store.")
        return int(free[0])

    @property
    def next_tag(self):
        """The monotone clock: one past the highest live tag."""
        live = self.t[self.t >= 0]
        return int(live.max()) + 1 if live.numel() else 0

    def write(self, k_r, k_i, v_r, v_i, position=None):
        """Write one entry under its logical tag.

        The tag is the address and the slot is only where the entry is parked,
        so writing never depends on storage order. A tag that is already
        present is **updated in place** rather than duplicated: two entries can
        never claim the same address, which is what went wrong when the slot
        was the address and a reordered store was written to again.
        """
        if position is None:
            position = self.next_tag
        slot = self._slot_of(position)
        if slot is None:
            slot = self._free_slot()
            self.pos += 1
        cp, sp = self._rotation(torch.as_tensor(position, device=self.device))
        self.k_r[slot] = k_r * cp - k_i * sp
        self.k_i[slot] = k_r * sp + k_i * cp
        self.v_r[slot] = v_r * cp - v_i * sp
        self.v_i[slot] = v_r * sp + v_i * cp
        self.t[slot] = position
        return slot

    def write_batch(self, k_r, k_i, v_r, v_i, start_pos=None):
        if start_pos is None:
            start_pos = self.next_tag
        T = k_r.shape[0]
        for t in range(T):
            self.write(k_r[t], k_i[t], v_r[t], v_i[t], position=start_pos + t)

    def read(self, positions):
        """Read entries by TAG, in the order given, still tag-rotated.

        Returns ``(k_r, k_i, v_r, v_i)`` of shape
        ``(len(positions), n_head, head_dim)``.
        """
        if isinstance(positions, int):
            positions = [positions]
        slots = []
        for tag in positions:
            s = self._slot_of(int(tag))
            if s is None:
                raise KeyError(f"no entry tagged position {tag}")
            slots.append(s)
        idx = torch.as_tensor(slots, device=self.device)
        return self.k_r[idx], self.k_i[idx], self.v_r[idx], self.v_i[idx]

    def size(self):
        return self.pos

    def recover(self, position):
        """Recover by TAG lookup, not slot: finds the entry whose embedded
        address equals `position`, then inverts the rotation by the angle the
        entry itself declares. Slot order is irrelevant."""
        matches = (self.t == position).nonzero(as_tuple=True)[0]
        if matches.numel() == 0:
            raise KeyError(f"no entry tagged position {position}")
        s = matches[0]
        true_pos = int(self.t[s].item())          # angle comes from the entry
        cp, sp = self._rotation(true_pos)
        kr = self.k_r[s] * cp + self.k_i[s] * sp
        ki = -self.k_r[s] * sp + self.k_i[s] * cp
        vr = self.v_r[s] * cp + self.v_i[s] * sp
        vi = -self.v_r[s] * sp + self.v_i[s] * cp
        return kr, ki, vr, vi

    def state_dict(self):
        return {
            "k_r": self.k_r.cpu(), "k_i": self.k_i.cpu(),
            "v_r": self.v_r.cpu(), "v_i": self.v_i.cpu(),
            "t": self.t.cpu(),
            "pos": self.pos,
            "n_head": self.n_head, "head_dim": self.head_dim,
            "max_len": self.max_len,
        }

    def save(self, path):
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path, device="cpu", dtype=torch.float32):
        sd = torch.load(path, map_location=device, weights_only=False)
        obj = cls(sd["n_head"], sd["head_dim"], sd["max_len"],
                  device=device, dtype=dtype)
        obj.k_r = sd["k_r"].to(device, dtype)
        obj.k_i = sd["k_i"].to(device, dtype)
        obj.v_r = sd["v_r"].to(device, dtype)
        obj.v_i = sd["v_i"].to(device, dtype)
        if "t" in sd:
            obj.t = sd["t"].to(device)
        else:
            # Legacy save without tags: slots were the addresses. Only the
            # occupied prefix is tagged, so the free slots stay writable.
            obj.t = torch.full((obj.max_len,), -1, dtype=torch.long, device=device)
            n = min(int(sd.get("pos", obj.max_len)), obj.max_len)
            obj.t[:n] = torch.arange(n, dtype=torch.long, device=device)
        obj.pos = sd["pos"]
        return obj


# =====================================================================
# Eternal KV — the diary
# =====================================================================
class EternalKV:
    """The Mirror Dimension grown into a diary: batched appends with
    auto-incrementing absolute tags, vectorized tag-ordered recovery,
    and a safetensors round-trip so the memory can live INSIDE a model
    checkpoint (as in Little Lumie's model.safetensors).

    The phase convention is the canonical MirrorDimension one: full-width
    per-channel rotation (one frequency per head_dim channel), NOT the
    RoPE half-width pairing.

    By Eric Yaka (Elbalor, The Digital Necromancer).
    """

    def __init__(self, n_head, head_dim, max_entries, device="cpu",
                 dtype=torch.float32):
        self.n_head = n_head
        self.head_dim = head_dim
        self.max_entries = max_entries
        self.device = device
        self.dtype = dtype
        self.k_r = torch.zeros(max_entries, n_head, head_dim, device=device, dtype=dtype)
        self.k_i = torch.zeros(max_entries, n_head, head_dim, device=device, dtype=dtype)
        self.v_r = torch.zeros(max_entries, n_head, head_dim, device=device, dtype=dtype)
        self.v_i = torch.zeros(max_entries, n_head, head_dim, device=device, dtype=dtype)
        # -1 = empty slot; the tag is the entry's own address.
        self.tags = torch.full((max_entries,), -1, dtype=torch.long, device=device)
        self.pos = 0
        # full-width phase frequencies (one per head_dim channel), as in
        # the canonical MirrorDimension - NOT the RoPE half-width pairing
        self.freqs = 1.0 / (10000.0 ** (
            torch.arange(head_dim, dtype=dtype, device=device) / head_dim))

    def _rotation(self, position):
        # position: (T,) -> cos/sin: (T, 1, head_dim) for broadcasting
        # over the (T, n_head, head_dim) payload.
        phi = position.to(self.dtype).unsqueeze(-1).unsqueeze(-1) * self.freqs
        return torch.cos(phi), torch.sin(phi)

    @torch.no_grad()
    def append(self, k_r, k_i, v_r, v_i):
        """Append a contiguous run; tags continue from next_tag.
        k_*, v_*: (T, n_head, head_dim)."""
        T = k_r.shape[0]
        if self.pos + T > self.max_entries:
            raise MemoryError(
                f"Eternal KV full: {self.pos}+{T} > {self.max_entries}. "
                "Raise max_entries or start a new volume.")
        tags = torch.arange(self.pos, self.pos + T, device=self.device)
        c, s = self._rotation(tags)
        kr, ki = k_r.to(self.device, self.dtype), k_i.to(self.device, self.dtype)
        vr, vi = v_r.to(self.device, self.dtype), v_i.to(self.device, self.dtype)
        self.k_r[self.pos:self.pos + T] = kr * c - ki * s
        self.k_i[self.pos:self.pos + T] = kr * s + ki * c
        self.v_r[self.pos:self.pos + T] = vr * c - vi * s
        self.v_i[self.pos:self.pos + T] = vr * s + vi * c
        self.tags[self.pos:self.pos + T] = tags
        self.pos += T
        return tags[-1].item() if T else None

    @torch.no_grad()
    def recover(self, tag_list, keep_rotation=False):
        """Recover entries by TAG lookup (storage order is irrelevant).
        Values always de-rotate to raw payload. Keys also de-rotate,
        unless keep_rotation=True: they come back as stored - rotated by
        their own absolute tags - which is the form the complex QSA zone
        needs so Hermitian scores depend only on tag distance."""
        live = self.tags[:self.pos]
        idx = (live.unsqueeze(0) == tag_list.to(self.device).unsqueeze(1)).nonzero(as_tuple=True)[1]
        if idx.numel() == 0:
            raise KeyError("no requested tags present in the Eternal KV")
        idx = idx[torch.argsort(live[idx])]
        t = live[idx]
        c, s = self._rotation(t)
        if keep_rotation:
            kr, ki = self.k_r[idx], self.k_i[idx]     # stored form (rotated)
        else:
            kr = self.k_r[idx] * c + self.k_i[idx] * s
            ki = -self.k_r[idx] * s + self.k_i[idx] * c
        vr = self.v_r[idx] * c + self.v_i[idx] * s
        vi = -self.v_r[idx] * s + self.v_i[idx] * c
        return kr, ki, vr, vi

    def size(self):
        return self.pos

    def state_dict(self):
        return {
            "mirror_keys_r": self.k_r[:self.pos].cpu(),
            "mirror_keys_i": self.k_i[:self.pos].cpu(),
            "mirror_values_r": self.v_r[:self.pos].cpu(),
            "mirror_values_i": self.v_i[:self.pos].cpu(),
            "mirror_tags": self.tags[:self.pos].cpu(),
            "mirror_next_tag": torch.tensor(self.pos),
            "mirror_n_head": torch.tensor(self.n_head),
            "mirror_head_dim": torch.tensor(self.head_dim),
        }

    @classmethod
    def from_state(cls, sd, device="cpu", dtype=torch.float32,
                   max_entries=None):
        obj = cls(int(sd["mirror_n_head"]), int(sd["mirror_head_dim"]),
                  max_entries or int(sd["mirror_next_tag"]),
                  device=device, dtype=dtype)
        obj.pos = int(sd["mirror_next_tag"])
        obj.k_r[:obj.pos] = sd["mirror_keys_r"].to(device, dtype)
        obj.k_i[:obj.pos] = sd["mirror_keys_i"].to(device, dtype)
        obj.v_r[:obj.pos] = sd["mirror_values_r"].to(device, dtype)
        obj.v_i[:obj.pos] = sd["mirror_values_i"].to(device, dtype)
        obj.tags[:obj.pos] = sd["mirror_tags"].to(device)
        return obj

    def save(self, path):
        """Save ONLY the live slice, keys stay float32: memory survives
        the round-trip at roundoff, not at bf16 quantization."""
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in self.state_dict().items()},
                  path)
        return path

    @classmethod
    def load(cls, path, device="cpu", dtype=torch.float32,
             max_entries=None):
        from safetensors.torch import load_file
        return cls.from_state(load_file(path), device=device, dtype=dtype,
                              max_entries=max_entries)


def l2_norm(a, b):
    """L2 norm of a complex tensor stored as (real, imag)."""
    return torch.sqrt((a**2 + b**2).sum()).item()
