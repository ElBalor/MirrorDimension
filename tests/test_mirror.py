"""Mirror Dimension — the six proofs, plus the tag-rope and memory layers.

M1  isometry        rotation preserves the complex norm
M2  conjugate       recovery is the exact inverse
M3  cross-distance  a needle written at t=10 survives 4,990 later writes
M4  relative offset Q.K depends only on delta-t, never on absolute position
M5  persistence     save -> reload -> recover is still exact
M6  shuffle         permuting storage and tags together changes nothing
M7  tag-rope        alpha=beta=0 reproduces the plain rotation exactly
M8  memory          append/gather/recent/state_dict round-trip

Run:  python tests/test_mirror.py        (or pytest tests/)
"""

import os
import tempfile

import torch

from mirror_dimension import (MirrorDimension, EternalKV, EternalMemory,
                              LayeredMemory, TagNativePhaseRoPE, l2_norm)

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_HEAD, HEAD_DIM, MAX_LEN = 4, 16, 10_000


def _pair(n_head=N_HEAD, head_dim=HEAD_DIM):
    return (torch.randn(n_head, head_dim, device=DEV),
            torch.randn(n_head, head_dim, device=DEV))


# ── M1 ────────────────────────────────────────────────────────────────
def test_m1_isometry():
    mirror = MirrorDimension(N_HEAD, HEAD_DIM, MAX_LEN, device=DEV)
    k_r, k_i = _pair()
    v_r, v_i = _pair()
    before = l2_norm(k_r, k_i)
    mirror.write(k_r, k_i, v_r, v_i, position=0)
    assert abs(before - l2_norm(mirror.k_r[0], mirror.k_i[0])) < 1e-5


# ── M2 ────────────────────────────────────────────────────────────────
def test_m2_conjugate_recovery():
    mirror = MirrorDimension(N_HEAD, HEAD_DIM, MAX_LEN, device=DEV)
    k_r, k_i = _pair()
    v_r, v_i = _pair()
    mirror.write(k_r, k_i, v_r, v_i, position=0)
    rec_r, rec_i, _, _ = mirror.recover(0)
    assert (rec_r - k_r).abs().max().item() < 1e-5
    assert (rec_i - k_i).abs().max().item() < 1e-5


# ── M3 ────────────────────────────────────────────────────────────────
def test_m3_cross_distance():
    mirror = MirrorDimension(N_HEAD, HEAD_DIM, MAX_LEN, device=DEV)
    needle_r = torch.full((N_HEAD, HEAD_DIM), 0.7351, device=DEV)
    needle_i = torch.full((N_HEAD, HEAD_DIM), -0.4221, device=DEV)
    mirror.write(needle_r, needle_i, needle_r, needle_i, position=10)
    for t in range(11, 5000):
        r, i = _pair()
        mirror.write(r * 0.01, i * 0.01, r * 0.01, i * 0.01, position=t)
    rec_r, rec_i, _, _ = mirror.recover(10)
    assert (rec_r - needle_r).abs().max().item() < 1e-5
    assert (rec_i - needle_i).abs().max().item() < 1e-5


# ── M4 ────────────────────────────────────────────────────────────────
def test_m4_relative_offset():
    q_r, q_i = _pair()
    key_r, key_i = _pair()

    def score(t_key, t_query):
        m = MirrorDimension(N_HEAD, HEAD_DIM, MAX_LEN, device=DEV)
        m.write(key_r, key_i, key_r, key_i, position=t_key)
        cp, sp = m._rotation(t_query)
        qr = q_r * cp - q_i * sp
        qi = q_r * sp + q_i * cp
        return (qr * m.k_r[t_key] + qi * m.k_i[t_key]).sum().item()

    assert abs(score(50, 100) - score(500, 550)) < 1e-4


# ── M5 ────────────────────────────────────────────────────────────────
def test_m5_persistence():
    mirror = EternalKV(N_HEAD, HEAD_DIM, 256, device=DEV)
    needle_r = torch.full((3, N_HEAD, HEAD_DIM), 0.7351, device=DEV)
    needle_i = torch.full((3, N_HEAD, HEAD_DIM), -0.4221, device=DEV)
    mirror.append(needle_r, needle_i, needle_r, needle_i)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "kv.safetensors")
        mirror.save(path)
        loaded = EternalKV.load(path, device=DEV)
        assert loaded.pos == mirror.pos
        rec_r, rec_i, _, _ = loaded.recover(torch.tensor([2], device=DEV))
        assert (rec_r - needle_r[2]).abs().max().item() < 1e-5
        assert (rec_i - needle_i[2]).abs().max().item() < 1e-5


# ── M6 ────────────────────────────────────────────────────────────────
def test_m6_shuffle():
    mirror = EternalKV(N_HEAD, HEAD_DIM, 512, device=DEV)
    k_r, k_i = _pair()
    needle_r = torch.full((N_HEAD, HEAD_DIM), 0.7351, device=DEV)
    needle_i = torch.full((N_HEAD, HEAD_DIM), -0.4221, device=DEV)
    tags = []
    for t in range(300):
        if t == 10:
            tags.append(mirror.append(needle_r[None], needle_i[None],
                                      needle_r[None], needle_i[None]))
        else:
            r, i = _pair()
            tags.append(mirror.append(r[None] * 0.01, i[None] * 0.01,
                                      r[None] * 0.01, i[None] * 0.01))
    n = mirror.pos
    perm = torch.randperm(n, device=DEV)
    for name in ("k_r", "k_i", "v_r", "v_i"):
        buf = getattr(mirror, name)
        buf[:n] = buf[perm]
    mirror.tags[:n] = mirror.tags[perm]

    rec_r, rec_i, _, _ = mirror.recover(torch.tensor([10], device=DEV))
    assert (rec_r - needle_r).abs().max().item() < 1e-5
    assert (rec_i - needle_i).abs().max().item() < 1e-5


# ── M7 ────────────────────────────────────────────────────────────────
def test_m7_tag_rope_reduces_to_plain_rotation():
    rope = TagNativePhaseRoPE(HEAD_DIM).to(DEV)
    m = MirrorDimension(N_HEAD, HEAD_DIM, 64, device=DEV)
    r, i = _pair()
    m.write(r, i, r, i, position=17)
    # The tag is the address; the slot is wherever it got parked.
    slot = m._slot_of(17)
    plain_r, plain_i = m.k_r[slot], m.k_i[slot]
    tags = torch.tensor([17], device=DEV)
    rot_r, rot_i = rope.rotate_tag_only(r[None], i[None], tags)
    assert torch.allclose(rot_r[0], plain_r, atol=1e-5), "tag phase drifted"
    assert torch.allclose(rot_i[0], plain_i, atol=1e-5)
    # alpha/beta start at zero, so the full rotation is the plain one too.
    full_r, full_i = rope.rotate(r[None], i[None], tags)
    assert torch.allclose(full_r[0], plain_r, atol=1e-5)


# ── M8 ────────────────────────────────────────────────────────────────
def test_m8_memory_roundtrip():
    mem = EternalMemory(2, 8, max_entries=64)
    for _ in range(10):
        r, i = torch.randn(2, 8), torch.randn(2, 8)
        mem.append(r[None], i[None], r[None], i[None])
    assert mem.size == 10 and mem.next_tag == 10

    k_r, k_i, res, v_r, v_i, tags = mem.recent(4)
    assert k_r.shape == (4, 2, 8) and tags.tolist() == [6, 7, 8, 9]

    got = mem.gather(torch.tensor([3, 7]))
    assert got[5].tolist() == [3, 7]

    sd = mem.state_dict()
    mem2 = EternalMemory(2, 8, max_entries=64)
    mem2.load_state_dict(sd)
    assert mem2.size == 10
    a, b = mem.gather(torch.tensor([5])), mem2.gather(torch.tensor([5]))
    assert torch.allclose(a[0], b[0]) and torch.allclose(a[4], b[4])

    layered = LayeredMemory(2, 2, 8, max_entries=64)
    r, i = torch.randn(2, 8), torch.randn(2, 8)
    layered.append_step([(r[None], i[None], r[None], i[None])] * 2)
    assert layered.size == 1
    assert len(layered.recent(1)) == 2


def _shuffle(mirror, perm):
    """Permute payloads and tags together, as a storage layer would."""
    for name in ("k_r", "k_i", "v_r", "v_i"):
        buf = getattr(mirror, name)
        buf[:] = buf[perm]
    mirror.t[:] = mirror.t[perm]


# ── M9 ────────────────────────────────────────────────────────────────
def test_m9_write_after_shuffle_updates_the_same_tag():
    """Writing a tag that already exists must update it, not duplicate it.

    This is the case the slot-as-address version got wrong: after a reorder,
    writing again at the same logical position put a second entry under the
    same tag and ``recover`` returned the stale one.
    """
    mirror = MirrorDimension(N_HEAD, HEAD_DIM, 64, device=DEV)
    for t in range(10):
        r, i = _pair()
        mirror.write(r, i, r, i, position=t)

    perm = torch.randperm(len(mirror.t), device=DEV)
    _shuffle(mirror, perm)

    new_r = torch.full((N_HEAD, HEAD_DIM), 0.4321, device=DEV)
    new_i = torch.full((N_HEAD, HEAD_DIM), -0.1234, device=DEV)
    mirror.write(new_r, new_i, new_r, new_i, position=5)

    tags = mirror.t[mirror.t >= 0]
    assert tags.unique().numel() == tags.numel(), "a tag was duplicated"
    assert len(tags) == 10, "a write created an eleventh entry"

    rec_r, rec_i, _, _ = mirror.recover(5)
    assert torch.allclose(rec_r, new_r, atol=1e-5), \
        "recover(5) returned the stale entry"
    assert torch.allclose(rec_i, new_i, atol=1e-5)

    # Every other entry is still exactly where it should be.
    for tag in range(10):
        if tag == 5:
            continue
        r, i, _, _ = mirror.recover(tag)
        assert torch.isfinite(r).all() and r.abs().max() > 0


def test_m9b_new_writes_never_collide_after_shuffle():
    mirror = MirrorDimension(N_HEAD, HEAD_DIM, 64, device=DEV)
    for t in range(6):
        r, i = _pair()
        mirror.write(r, i, r, i, position=t)
    perm = torch.randperm(len(mirror.t), device=DEV)
    _shuffle(mirror, perm)

    r, i = _pair()
    mirror.write(r, i, r, i)              # position=None -> fresh tag
    tags = mirror.t[mirror.t >= 0]
    assert tags.unique().numel() == tags.numel()
    assert tags.max().item() == 6
    assert mirror.size() == 7
    assert torch.allclose(mirror.recover(6)[0], r, atol=1e-5)

    # read() is tag-addressed too, and returns in the order asked.
    k_r, _, _, _ = mirror.read([6, 0])
    assert k_r.shape == (2, N_HEAD, HEAD_DIM)
    assert torch.allclose(k_r[0], mirror.k_r[mirror._slot_of(6)], atol=1e-6)


def test_m10_truncate_keeps_a_bounded_diary():
    """A training loop appends every step; a full diary retires, never raises."""
    mem = EternalMemory(2, 8, max_entries=32)
    payloads = []
    for _ in range(10):
        r, i = torch.randn(2, 8), torch.randn(2, 8)
        payloads.append((r, i))
        mem.append(r[None], i[None], r[None], i[None])

    mem.truncate(4)
    assert mem.size == 4
    # Survivors are re-stamped from zero (so append keeps working) and rotated
    # to compensate, so the payloads are still exactly the originals.
    assert mem.kv.tags[:4].tolist() == [0, 1, 2, 3]

    k_r, k_i, res, v_r, v_i, tags = mem.recent(4)
    assert tags.tolist() == [0, 1, 2, 3]
    for j in range(4):
        assert torch.allclose(v_r[j], payloads[6 + j][0], atol=1e-5), \
            f"payload {j} was corrupted by the re-stamp"

    # The clock keeps running from the new occupancy.
    r, i = torch.randn(2, 8), torch.randn(2, 8)
    mem.append(r[None], i[None], r[None], i[None])
    assert mem.size == 5 and mem.next_tag == 5
    assert torch.allclose(mem.recover_exact(4)[2], r, atol=1e-5)

    # Truncating to more than is held is a no-op, not an error.
    mem.truncate(99)
    assert mem.size == 5


TESTS = [test_m1_isometry, test_m2_conjugate_recovery, test_m3_cross_distance,
         test_m4_relative_offset, test_m5_persistence, test_m6_shuffle,
         test_m7_tag_rope_reduces_to_plain_rotation, test_m8_memory_roundtrip,
         test_m9_write_after_shuffle_updates_the_same_tag,
         test_m9b_new_writes_never_collide_after_shuffle,
         test_m10_truncate_keeps_a_bounded_diary]


if __name__ == "__main__":
    print("=" * 66)
    print("MIRROR DIMENSION — PROOF")
    print("=" * 66)
    print(f"device: {DEV}\n")
    n_pass = 0
    for t in TESTS:
        try:
            t()
            print(f"  [PASS] {t.__name__}")
            n_pass += 1
        except AssertionError as e:
            print(f"  [FAIL] {t.__name__} — {e}")
    print(f"\n{n_pass}/{len(TESTS)} PASSED")
    raise SystemExit(0 if n_pass == len(TESTS) else 1)
