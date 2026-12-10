r"""Tag-native phase RoPE: absolute address plus resonance, in one rotation.

``EternalKV`` stores an entry rotated by its own tag:

    k~_c = k_c * exp(i * t * omega_c),   omega_c = base^(-c / head_dim)

That is one unit-modulus scalar per channel (the "full-width" convention — one
frequency per channel, not RoPE's adjacent-pair half-width). Hermitian
conjugation inverts it exactly, so the entry is recoverable from its tag alone,
forever, in any storage order.

This module adds one more phase axis on top, without touching that recovery:

    u(t, x, c) = exp( i * ( t * omega_c  +  alpha_c * atan2(Im z_c, Re z_c) + beta_c ) )
                 \______  tag phase ____/   \_________ resonance phase _______/

* tag phase (``Phi_tag``) answers *where / when the entry sits*. Encoding it in
  the rotation means the Hermitian product of a query at tag ``t_i`` with a key
  at tag ``t_j`` keeps only ``exp(i (t_i - t_j) omega_c)``: the absolute tags
  cancel, ``Delta t`` survives, and 50,000 steps of separation cost exactly what
  adjacency costs.
* resonance phase (``Phi_res``) answers *what the entry resonates with*. It is
  read off the state's own argument, so two entries 3,000 tags apart can carry
  the same phase and interfere constructively, while two adjacent entries can
  cancel. No similarity threshold, no routing.

``alpha`` and ``beta`` start at exactly zero, which makes the module reduce to
the plain Eternal-RoPE rotation at initialisation. That matters: keys written
to ``EternalKV`` with ``keep_rotation=True`` are then consumable *directly*, and
the resonance axis is learned from a known-correct starting point instead of
perturbing it.

Values are deliberately excluded. They are stored under the tag rotation only,
so de-rotating by ``exp(-i t omega_c)`` always returns the exact payload no
matter which query is looking or what the resonance phase did.
"""

import torch
import torch.nn as nn

__all__ = ["TagNativePhaseRoPE", "tag_frequencies", "rotate_by_phase",
           "resonance_phase"]


def tag_frequencies(head_dim, base=10000.0, device=None, dtype=torch.float32):
    """omega_c = base^(-c / head_dim), one frequency per channel.

    Identical to ``MirrorDimension`` / ``EternalKV``. Keeping this formula
    byte-for-byte the same is what lets stored keys be consumed without
    re-stamping them.
    """
    c = torch.arange(head_dim, device=device, dtype=dtype)
    return 1.0 / (base ** (c / head_dim))


def rotate_by_phase(r, i, theta):
    """Multiply ``(r + i*imag)`` by ``exp(i * theta)``, broadcasting ``theta``."""
    c = torch.cos(theta)
    s = torch.sin(theta)
    return r * c - i * s, r * s + i * c


def resonance_phase(alpha, beta, r, i):
    """``theta_res = alpha * atan2(i, r) + beta`` (learned, per channel)."""
    return alpha * torch.atan2(i, r) + beta


class TagNativePhaseRoPE(nn.Module):
    """Tag phase + resonance phase, applied per head channel.

    Args:
        head_dim: per-head channel count.
        base: frequency base, same as ``EternalKV``'s (default 10000).
        learnable_resonance: if False, ``alpha``/``beta`` are frozen at zero and
            the module is exactly plain Eternal-RoPE.
    """

    def __init__(self, head_dim, base=10000.0, learnable_resonance=True):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.register_buffer("inv_freq", tag_frequencies(head_dim, base),
                             persistent=True)
        self.alpha = nn.Parameter(torch.zeros(head_dim))
        self.beta = nn.Parameter(torch.zeros(head_dim))
        if not learnable_resonance:
            self.alpha.requires_grad_(False)
            self.beta.requires_grad_(False)

    # -- phases ---------------------------------------------------------
    def tag_phase(self, tags, like):
        """Broadcast ``t * omega_c`` against a ``(..., T, head_dim)`` tensor."""
        lead = (1,) * (like.dim() - 2)
        t = tags.to(like.dtype).view(lead + (-1, 1))
        return t * self.inv_freq.view((1,) * (like.dim() - 1) + (-1,))

    def resonance(self, r, i):
        return resonance_phase(self.alpha, self.beta, r, i)

    # -- rotation -------------------------------------------------------
    def rotate(self, r, i, tags):
        """Full rotation: tag phase plus the state's own resonance phase."""
        theta = self.tag_phase(tags, r) + self.resonance(r, i)
        return rotate_by_phase(r, i, theta)

    def rotate_tag_only(self, r, i, tags):
        """Tag phase only — the exact inverse of what ``EternalKV`` stores."""
        return rotate_by_phase(r, i, self.tag_phase(tags, r))

    def rotate_resonance_only(self, r, i, theta_res):
        """Apply an already-known resonance phase (used for stored keys)."""
        return rotate_by_phase(r, i, theta_res)

    # -- diagnostics ----------------------------------------------------
    def relative_phase(self, tags_q, tags_k, q_r, q_i, k_r, k_i):
        """``Delta Psi = Delta phi_tag + Delta theta_res`` for one q/k pair.

        This is the scalar the Hermitian score turns into constructive or
        destructive interference: zero means the memory reinforces, pi means it
        cancels.
        """
        d_tag = ((tags_q.to(torch.float32) - tags_k.to(torch.float32)).unsqueeze(-1)
                 * self.inv_freq)
        d_res = self.resonance(q_r, q_i) - self.resonance(k_r, k_i)
        return d_tag + d_res
