"""Checkpoint-compatible Mamba single-frame recurrence, FP32 SSM state."""
import types
import torch
import torch.nn.functional as F


def allocate(self, batch_size, max_seqlen=1, dtype=None, **kwargs):
    device = self.in_proj.weight.device
    dtype = dtype or self.in_proj.weight.dtype
    return (torch.zeros(batch_size, self.d_inner, self.d_conv, device=device, dtype=dtype),
            torch.zeros(batch_size, self.d_inner, self.d_state, device=device, dtype=torch.float32))


def step(self, hidden_states, conv_state, ssm_state):
    if hidden_states.shape[1] != 1:
        raise ValueError("Mamba.step consumes exactly one temporal frame")
    x, z = self.in_proj(hidden_states[:, 0]).chunk(2, dim=-1)
    conv_state.copy_(torch.cat((conv_state[:, :, 1:], x.unsqueeze(-1)), dim=-1))
    x = (conv_state * self.conv1d.weight[:, 0].unsqueeze(0)).sum(-1)
    if self.conv1d.bias is not None:
        x = x + self.conv1d.bias
    x = F.silu(x)
    dt, b, c = torch.split(self.x_proj(x), [self.dt_rank, self.d_state, self.d_state], dim=-1)
    dt = F.softplus(self.dt_proj(dt)).float()
    a = -self.A_log.float().exp()
    ssm_state.copy_(ssm_state * torch.exp(dt.unsqueeze(-1) * a)
                    + dt.unsqueeze(-1) * x.float().unsqueeze(-1) * b.float().unsqueeze(1))
    y = (ssm_state * c.float().unsqueeze(1)).sum(-1) + self.D.float() * x.float()
    y = y.to(x.dtype) * F.silu(z)
    return self.out_proj(y).unsqueeze(1), conv_state, ssm_state


def enable_portable_steps(model):
    """Attach only to this streaming instance; existing offline entrypoints unchanged."""
    count = 0
    for module in model.modules():
        if all(hasattr(module, k) for k in ('A_log', 'dt_proj', 'conv1d', 'x_proj')):
            module.allocate_inference_cache = types.MethodType(allocate, module)
            module.step = types.MethodType(step, module)
            count += 1
        if hasattr(module, 'mixer') and hasattr(module, 'norm'):
            if not hasattr(module, 'fused_add_norm'):
                module.fused_add_norm = False
    return count
