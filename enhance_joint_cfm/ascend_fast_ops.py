"""NPU equivalents of A800's explicit packing and RoPE autograd paths.

Packing indices come from a boolean mask and are therefore unique. RoPE
factors are fixed positions, so its backward needs only dx, not dcos/dsin.
No model parameter names, positional rules or loss boundaries change.
"""
import torch


class _IndexFirstAxis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, indices):
        ctx.save_for_backward(indices)
        ctx.input_shape = x.shape
        return x.index_select(0, indices)

    @staticmethod
    def backward(ctx, grad):
        indices, = ctx.saved_tensors
        # Each valid token appears once. No atomic sum/repeated-index handling
        # is needed, unlike the generic index_select backward.
        dx = grad.new_zeros(ctx.input_shape)
        dx.index_copy_(0, indices, grad)
        return dx, None


class _PadFirstAxis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, indices, size):
        ctx.save_for_backward(indices)
        result = x.new_zeros(size, *x.shape[1:])
        result.index_copy_(0, indices, x)
        return result

    @staticmethod
    def backward(ctx, grad):
        indices, = ctx.saved_tensors
        return grad.index_select(0, indices), None, None


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        import torch_npu
        ctx.save_for_backward(cos, sin)
        return torch_npu.npu_rotary_mul(x, cos, sin)

    @staticmethod
    def backward(ctx, grad):
        import torch_npu
        cos, sin = ctx.saved_tensors
        # Transpose of the split-half rotation. Native rotary_mul_backward
        # returns three gradients; the fixed RoPE factors need none of them.
        return torch_npu.npu_rotary_mul(grad.contiguous(), cos, -sin), None, None


def index_first_axis(x, indices):
    return _IndexFirstAxis.apply(x, indices)


def pad_first_axis(x, indices, size):
    return _PadFirstAxis.apply(x, indices, size)


def rotary(x, cos, sin):
    if cos.requires_grad or sin.requires_grad:
        raise ValueError('Fast RoPE requires fixed position factors')
    return _Rotary.apply(x, cos, sin)
