"""Shape-stable Triton RMSNorm and split-half RoPE with explicit autograd.

Imported only for the optional CUDA fused path. FP32 reduction and the bf16
multiply boundaries match the eager recipe; no model parameters are replaced.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _norm_forward(X, W, Y, R, N, D: tl.constexpr, EPS: tl.constexpr, C: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, C)
    x = tl.load(X + row * D + col, col < D, 0).to(tl.float32)
    w = tl.load(W + col, col < D, 0).to(X.dtype.element_ty).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    z = (x * r).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + row * D + col, z * w, col < D)
    tl.store(R + row, r)


@triton.jit
def _norm_backward(X, W, R, G, DX, DW, N, D: tl.constexpr,
                   C: tl.constexpr, ROWS: tl.constexpr):
    group = tl.program_id(0)
    rows = group * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, C)
    valid = (rows[:, None] < N) & (cols[None, :] < D)
    x = tl.load(X + rows[:, None] * D + cols[None, :], valid, 0).to(tl.float32)
    dy = tl.load(G + rows[:, None] * D + cols[None, :], valid, 0).to(tl.float32)
    w = tl.load(W + cols, cols < D, 0).to(X.dtype.element_ty).to(tl.float32)
    r = tl.load(R + rows, rows < N, 0)
    z = x * r[:, None]
    dz = (dy * w[None, :]).to(X.dtype.element_ty).to(tl.float32)
    dx = r[:, None] * (dz - z * (tl.sum(dz * z, 1) / D)[:, None])
    tl.store(DX + rows[:, None] * D + cols[None, :], dx, valid)
    dw = (dy * z.to(X.dtype.element_ty).to(tl.float32)).to(X.dtype.element_ty).to(tl.float32)
    tl.store(DW + group * D + cols, tl.sum(dw, 0), cols < D)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).contiguous()
        n, d = flat.shape
        y = torch.empty_like(flat)
        r = torch.empty(n, device=x.device, dtype=torch.float32)
        _norm_forward[(n,)](flat, weight, y, r, n, d, eps, triton.next_power_of_2(d),
                             enable_fp_fusion=False)
        ctx.save_for_backward(flat, weight, r)
        ctx.shape = shape
        return y.view(shape)

    @staticmethod
    def backward(ctx, grad):
        x, weight, r = ctx.saved_tensors
        n, d = x.shape
        groups = triton.cdiv(n, 16)
        dx = torch.empty_like(x)
        partial = torch.empty((groups, d), device=x.device, dtype=torch.float32)
        _norm_backward[(groups,)](x, weight, r, grad.reshape(n, d).contiguous(), dx, partial,
                                  n, d, triton.next_power_of_2(d), 16,
                                  num_warps=4 if d <= 256 else 8, enable_fp_fusion=False)
        dw = partial.sum(0).to(x.dtype).to(weight.dtype)
        return dx.view(ctx.shape), dw, None


@triton.jit
def _rope(X, COS, SIN, Y, TOTAL, T, H: tl.constexpr,
          D: tl.constexpr, BROADCAST_BATCH: tl.constexpr, CT,
          BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // (D // 2), i % (D // 2)
    pos = row // H
    batch, time = pos // T, pos % T
    cpos = (0 if BROADCAST_BATCH else batch) * CT + tl.where(CT == 1, 0, time)
    c = tl.load(COS + cpos * (D // 2) + col, i < TOTAL, 0).to(tl.float32)
    s = tl.load(SIN + cpos * (D // 2) + col, i < TOTAL, 0).to(tl.float32)
    a = tl.load(X + row * D + col, i < TOTAL, 0).to(tl.float32)
    b = tl.load(X + row * D + col + D // 2, i < TOTAL, 0).to(tl.float32)
    ac = (a * c).to(X.dtype.element_ty).to(tl.float32)
    bs = (b * s).to(X.dtype.element_ty).to(tl.float32)
    bc = (b * c).to(X.dtype.element_ty).to(tl.float32)
    ass = (a * s).to(X.dtype.element_ty).to(tl.float32)
    ya, yb = (ac + bs, bc - ass) if BACKWARD else (ac - bs, bc + ass)
    tl.store(Y + row * D + col, ya, i < TOTAL)
    tl.store(Y + row * D + col + D // 2, yb, i < TOTAL)


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        # [B,T,H,D] keeps Q/K contiguous after their linear and norm kernels.
        x = x.transpose(1, 2).contiguous()
        cos, sin = cos.contiguous(), sin.contiguous()
        y = torch.empty_like(x)
        b, t, h, d = x.shape
        total = b * t * h * (d // 2)
        _rope[(triton.cdiv(total, 256),)](x, cos, sin, y, total, t, h, d,
                                         cos.shape[0] == 1, cos.shape[2], False, 256,
                                         enable_fp_fusion=False)
        ctx.save_for_backward(cos, sin)
        return y.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        grad = grad.transpose(1, 2).contiguous()
        out = torch.empty_like(grad)
        b, t, h, d = grad.shape
        total = b * t * h * (d // 2)
        _rope[(triton.cdiv(total, 256),)](grad, cos, sin, out, total, t, h, d,
                                         cos.shape[0] == 1, cos.shape[2], True, 256,
                                         enable_fp_fusion=False)
        return out.transpose(1, 2), None, None


def rms_norm(x, weight, eps):
    return _RMSNorm.apply(x, weight, eps)


def rotary(x, cos, sin):
    return _Rotary.apply(x, cos, sin)
