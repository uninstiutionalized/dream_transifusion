"""Small pure-PyTorch Mamba-1 compatibility path.

The public SEMamba/RE-USE checkpoints use the standard Mamba-1 parameter
layout, but the upstream package imports CUDA-only ``selective_scan_cuda``.
This implementation intentionally uses the same parameter names and the
reference recurrence so the checkpoint can be loaded on CPU and Ascend.  It
is a correctness/reference path; the fused CUDA kernel remains preferable on
CUDA when available.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
import os


class Mamba(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dt_rank: str | int = "auto",
                 bias: bool = False, conv_bias: bool = True, **_: object):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.d_conv = d_conv
        self.dt_rank = (d_model + 15) // 16 if dt_rank == "auto" else int(dt_rank)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=bias)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                groups=self.d_inner, padding=d_conv - 1,
                                bias=conv_bias)
        self.activation = nn.SiLU()
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state,
                                bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        # Mamba stores A as log(1..d_state), and uses A=-exp(A_log).
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1)
                                             .repeat(self.d_inner, 1).float()))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        del args, kwargs
        bsz, seqlen, _ = hidden_states.shape
        xz = self.in_proj(hidden_states)
        x, z = xz.chunk(2, dim=-1)
        # Conv1d in the released Mamba implementation is causal.  The module
        # stores a right-padded kernel, so crop the extra right context.
        x = self.conv1d(x.transpose(1, 2))[..., :seqlen].transpose(1, 2)
        x = self.activation(x)
        params = self.x_proj(x)
        dt_raw, B, C = torch.split(params, [self.dt_rank, self.d_state,
                                             self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt_raw))
        # Keep the state calculation in fp32.  The fused Mamba kernel also
        # accumulates its recurrent state at higher precision, and doing so is
        # particularly important for fp16/bf16 NPU execution.
        state_dtype = torch.float32
        x_state = x.to(state_dtype)
        dt_state = dt.to(state_dtype)
        b_state = B.to(state_dtype)
        c_state = C.to(state_dtype)
        A = -torch.exp(self.A_log).to(device=x.device, dtype=state_dtype)
        state = torch.zeros(bsz, self.d_inner, self.d_state,
                            dtype=state_dtype, device=x.device)

        # The frame-by-frame fallback is numerically useful as a reference but
        # launches thousands of tiny NPU kernels for the 30-layer RE-USE model.
        # Scan the affine recurrence with pair composition instead.  A pair
        # (a, b) represents s' = a*s + b and composition is
        # (a2*a1, a2*b1+b2).  This avoids division by a prefix product, so
        # underflowed products remain finite and contribute zero.
        mode = os.environ.get("MAMBA_COMPAT_MODE", "scan").lower()
        if mode in {"scan", "parallel", "vectorized"}:
            dt_all = dt_state.unsqueeze(-1)
            a_prefix = torch.exp(dt_all * A.unsqueeze(0).unsqueeze(0))
            b_prefix = dt_all * b_state.unsqueeze(2) * x_state.unsqueeze(-1)
            step = 1
            while step < seqlen:
                a_prev, b_prev = a_prefix, b_prefix
                a_next, b_next = a_prev.clone(), b_prev.clone()
                a_next[:, step:] = a_prev[:, step:] * a_prev[:, :-step]
                b_next[:, step:] = a_prev[:, step:] * b_prev[:, :-step] + b_prev[:, step:]
                a_prefix, b_prefix = a_next, b_next
                step <<= 1
            local = b_prefix + a_prefix * state.unsqueeze(1)
            yc = (local * c_state.unsqueeze(2)).sum(-1)
            yc = yc + self.D.to(state_dtype).view(1, 1, -1) * x_state
            if os.environ.get("MAMBA_COMPAT_DEBUG") and not torch.isfinite(yc).all():
                print("MAMBA_COMPAT_SCAN_BAD", int((~torch.isfinite(yc)).sum()))
            y = yc.to(dtype=x.dtype) * self.activation(z)
            return self.out_proj(y)

        # The obvious reference implementation loops over every frame.  That
        # is prohibitively slow on CPU and leaves the NPU with tiny launches.
        # Within each short chunk the affine recurrence can be evaluated with
        # prefix products/sums; only the carry state crosses chunk boundaries.
        # A short chunk keeps exp(prefix) well-conditioned while reducing the
        # Python/device-launch overhead by roughly CHUNK frames.
        # Two frames keeps the prefix products well-conditioned for the
        # released checkpoints while still amortizing device launches.  Larger
        # chunks can underflow for the learned dt/A range; callers may increase
        # this only after a finite-value and parity check on their device.
        chunk = max(1, int(os.environ.get("MAMBA_COMPAT_CHUNK", "2")))
        ys = []
        for start in range(0, seqlen, chunk):
            stop = min(start + chunk, seqlen)
            dtc = dt_state[:, start:stop].unsqueeze(-1)
            # a[t] is the diagonal transition and b[t] is the input drive.
            log_a = dtc * A.unsqueeze(0)
            a = torch.exp(log_a)
            b = dtc * b_state[:, start:stop].unsqueeze(2) * x_state[:, start:stop].unsqueeze(-1)

            # state[t] = a[t] * state[t-1] + b[t].  For a chunk with initial
            # state s, p[t]=prod(a[:t]) and
            # state[t]=p[t]*(s + cumsum(b/p)).  Clamp the divisor only to
            # protect fp16 inputs; state_dtype is fp32 in normal operation.
            p = torch.cumprod(a, dim=1)
            denom = p.clamp_min(torch.finfo(state_dtype).tiny)
            local = p * (torch.cumsum(b / denom, dim=1) + state.unsqueeze(1))
            # Very negative A*dt products can underflow the prefix product;
            # dividing by that product then creates inf/nan even though the
            # original recurrence is perfectly finite.  Recompute only such
            # chunks with the exact recurrence.  This is uncommon for the
            # short chunks used on NPU, and keeps the normal path vectorized.
            if not torch.isfinite(local).all():
                if os.environ.get("MAMBA_COMPAT_DEBUG"):
                    print("MAMBA_COMPAT_RECURRENCE_FALLBACK", start, stop,
                          "bad", int((~torch.isfinite(local)).sum()))
                states = []
                carry = state
                for k in range(stop - start):
                    ak = a[:, k]
                    carry = ak * carry + b[:, k]
                    states.append(carry)
                local = torch.stack(states, dim=1)
            state = local[:, -1]
            c_chunk = c_state[:, start:stop].unsqueeze(2)
            if local.shape != (c_chunk.shape[0], c_chunk.shape[1], self.d_inner, c_chunk.shape[3]):
                raise RuntimeError(f"Mamba compat shape mismatch local={tuple(local.shape)} c={tuple(c_chunk.shape)} hidden={tuple(hidden_states.shape)}")
            yc = (local * c_chunk).sum(-1)
            yc = yc + self.D.to(state_dtype).view(1, 1, -1) * x_state[:, start:stop]
            if os.environ.get("MAMBA_COMPAT_DEBUG") and not torch.isfinite(yc).all():
                print("MAMBA_COMPAT_Y_BAD", start, stop,
                      int((~torch.isfinite(yc)).sum()))
            ys.append(yc)
        y = torch.cat(ys, dim=1).to(dtype=x.dtype)
        y = y * self.activation(z)
        return self.out_proj(y)
