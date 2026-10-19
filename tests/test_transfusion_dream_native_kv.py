"""Small structural checks for the Dream native-KV Transfusion adapter."""
import torch
from torch import nn

from enhance_transfusion.layers import QwenSpec
from enhance_transfusion.model import DreamSemanticBranch, Transfusion
from enhance_transfusion.inference import enhance


def _rope(x, positions):
    dim = x.shape[-1]
    freq = torch.arange(0, dim, 2, device=positions.device).float() / dim
    angle = positions.float()[..., None] * 10000.0 ** -freq
    return (torch.cat((angle.cos(), angle.cos()), -1).to(x.dtype),
            torch.cat((angle.sin(), angle.sin()), -1).to(x.dtype))


class _FakeDreamAttention(nn.Module):
    def __init__(self, hidden=16, q_heads=4, kv_heads=1, head_dim=4):
        super().__init__()
        self.num_heads = q_heads
        self.num_key_value_heads = kv_heads
        self.head_dim = head_dim
        self.hidden_size = hidden
        self.q_proj = nn.Linear(hidden, q_heads * head_dim)
        self.k_proj = nn.Linear(hidden, kv_heads * head_dim)
        self.v_proj = nn.Linear(hidden, kv_heads * head_dim)
        self.o_proj = nn.Linear(q_heads * head_dim, hidden, bias=False)
        self.rotary_emb = _rope


class _FakeDreamLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(16)
        self.self_attn = _FakeDreamAttention()
        self.post_attention_layernorm = nn.LayerNorm(16)
        self.mlp = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16))


class _FakeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_FakeDreamLayer(), _FakeDreamLayer()])
        self.norm = nn.LayerNorm(16)


def _tiny_dream_transfusion(conditioning='gt_clean'):
    branch = DreamSemanticBranch.__new__(DreamSemanticBranch)
    nn.Module.__init__(branch)
    branch.decoder = _FakeDecoder()
    semantic = QwenSpec(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=1, head_dim=4)
    acoustic = QwenSpec(hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                        num_attention_heads=2, num_key_value_heads=1, head_dim=4)
    model = Transfusion(acoustic, semantic_spec=semantic, semantic_architecture='dream7b',
                        semantic_branch=branch, codebook_size=8, mel_dim=4,
                        noisy_mel_layout='prefix', semantic_fm_grad=True,
                        semantic_fm_conditioning=conditioning)
    model.configure_training({'semantic_mode': 'full', 'acoustic_mode': 'full',
                              'lora_rank': 2, 'lora_alpha': 4, 'lora_dropout': 0.0})
    return model


def test_dream_native_kv_shapes_and_fm_gradient():
    torch.manual_seed(7)
    model = _tiny_dream_transfusion()
    batch = {
        'condition': torch.randn(2, 3, 16),
        'condition_mask': torch.ones(2, 3, dtype=torch.bool),
        'codes': torch.tensor([[1, 2, 3], [2, 1, 0]]),
        'code_lengths': torch.tensor([3, 3]),
        'clean_mel': torch.randn(2, 5, 4),
        'noisy_mel': torch.randn(2, 5, 4),
        'mel_lengths': torch.tensor([5, 4]),
        'token_caps': torch.tensor([5, 5]),
    }
    loss, _ = model(batch, forced_modes=torch.zeros(2, dtype=torch.long))
    loss.backward()
    context = model.ntp(batch['condition'], batch['condition_mask'],
                        batch['codes'], batch['code_lengths'])[2]
    assert len(context.kv) == len(model.acoustic.layers) == 2
    assert context.kv[0][0].shape == (2, 1, 7, 4)
    assert model.semantic.layers[0].self_attn.k_proj.weight.grad.abs().sum() > 0
    assert model.acoustic.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0


def test_dream_semantic_uses_masked_dlm_loss_and_s3_mask_embedding():
    torch.manual_seed(11)
    model = _tiny_dream_transfusion()
    model.semantic_mask_ratio_min = model.semantic_mask_ratio_max = 1.0
    batch = {
        'condition': torch.randn(2, 3, 16),
        'condition_mask': torch.ones(2, 3, dtype=torch.bool),
        'codes': torch.tensor([[1, 2, 3, 4], [2, 1, 0, 0]]),
        'code_lengths': torch.tensor([4, 2]),
    }
    seen = {}
    hook = model.semantic.layers[0].input_layernorm.register_forward_pre_hook(
        lambda _module, inputs: seen.setdefault('input', inputs[0].detach().clone()))
    loss, accuracy, masked = model.dlm(
        batch['condition'], batch['condition_mask'], batch['codes'], batch['code_lengths'])
    hook.remove()
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert accuracy.ndim == 0 and masked.item() == 6
    prefix_width = batch['condition'].shape[1] + 1
    observed = seen['input'][:, prefix_width:prefix_width + batch['codes'].shape[1]]
    expected = model.s3_mask_embedding.to(observed.dtype)
    assert torch.allclose(observed[0, :4], expected[None].expand(4, -1))
    assert torch.allclose(observed[1, :2], expected[None].expand(2, -1))


def test_dream_fm_uses_clean_context_while_dlm_is_corrupted():
    torch.manual_seed(13)
    model = _tiny_dream_transfusion()
    model.semantic_mask_ratio_min = model.semantic_mask_ratio_max = 1.0
    batch = {
        'condition': torch.randn(2, 3, 16),
        'condition_mask': torch.ones(2, 3, dtype=torch.bool),
        'codes': torch.tensor([[1, 2, 3], [2, 1, 0]]),
        'code_lengths': torch.tensor([3, 3]),
        'clean_mel': torch.randn(2, 5, 4),
        'noisy_mel': torch.randn(2, 5, 4),
        'mel_lengths': torch.tensor([5, 5]),
        'token_caps': torch.tensor([5, 5]),
    }
    original = model.encode_semantics
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs.get('causal'))
        return original(*args, **kwargs)

    model.encode_semantics = record
    loss, metrics = model(batch, forced_modes=torch.zeros(2, dtype=torch.long),
                          ntp_weight=0.0, fm_weight=1.0)
    loss.backward()
    assert calls == [False]
    assert metrics['dlm_loss'] is not None
    assert model.semantic.layers[0].self_attn.k_proj.weight.grad.abs().sum() > 0


def test_dream_inference_runs_masked_steps_then_clean_context():
    torch.manual_seed(17)
    model = _tiny_dream_transfusion().eval()
    condition = torch.randn(1, 3, 16)
    condition_mask = torch.ones(1, 3, dtype=torch.bool)
    calls = []
    original = model.encode_semantics

    def record(*args, **kwargs):
        calls.append(kwargs.get('causal'))
        return original(*args, **kwargs)

    model.encode_semantics = record
    codes, lengths, context, capped = model.generate_dlm(
        condition, condition_mask, torch.tensor([4]), steps=2)
    assert codes.shape == (1, 4)
    assert lengths.tolist() == [4]
    assert not capped.any()
    assert calls == [False]
    assert context.mask.shape == (1, 8)
    assert context.mask[0, -4:].all()


def test_dream_dlm_latent_uses_last_masked_context_without_reencode():
    torch.manual_seed(23)
    model = _tiny_dream_transfusion('dlm_latent').eval()
    condition = torch.randn(1, 3, 16)
    condition_mask = torch.ones(1, 3, dtype=torch.bool)
    calls = []
    original = model.encode_semantics

    def record(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    model.encode_semantics = record
    _, _, context, _ = model.generate_dlm(
        condition, condition_mask, torch.tensor([4]), steps=2,
        conditioning='dlm_latent')
    assert calls == []
    assert context.mask.shape == (1, 8)
    assert context.kv[0][0].shape[-2] == 8


def test_dream_predicted_token_kv_reencodes_predicted_ids_for_fm():
    torch.manual_seed(29)
    model = _tiny_dream_transfusion('predicted_token_kv')
    batch = {
        'condition': torch.randn(1, 3, 16),
        'condition_mask': torch.ones(1, 3, dtype=torch.bool),
        'codes': torch.tensor([[1, 2, 3]]),
        'code_lengths': torch.tensor([3]),
        'clean_mel': torch.randn(1, 5, 4),
        'noisy_mel': torch.randn(1, 5, 4),
        'mel_lengths': torch.tensor([5]),
        'token_caps': torch.tensor([4]),
    }
    calls = []
    original = model.encode_semantics

    def record(*args, **kwargs):
        calls.append((args[2].detach().clone(), args[3].detach().clone()))
        return original(*args, **kwargs)

    model.encode_semantics = record
    loss, metrics = model(batch, forced_modes=torch.zeros(1, dtype=torch.long),
                          ntp_weight=0.0, fm_weight=1.0)
    loss.backward()
    # Exactly one re-encode is used for FM; the GT code sequence is never
    # passed to encode_semantics in this mode.
    assert len(calls) == 1
    assert calls[0][0].shape == (1, 4)
    assert calls[0][1].tolist() == [4]
    assert metrics['modes'].tolist() == [1]
    assert model.semantic.layers[0].self_attn.k_proj.weight.grad.abs().sum() > 0


def test_inference_orders_dlm_before_flow_and_uses_configured_steps():
    calls = []

    class FakeModel:
        semantic_architecture = 'dream7b'

        def encode_condition(self, prepared):
            calls.append('condition')
            return torch.zeros(1, 1, 2), torch.ones(1, 1, dtype=torch.bool)

        def generate_dlm(self, condition, condition_mask, caps, steps, temperature):
            calls.append(('dlm', steps))
            context = object()
            return torch.zeros(1, 2, dtype=torch.long), torch.tensor([2]), context, torch.tensor([False])

        def sample_mel(self, noisy_mel, mel_lengths, context, steps, cfg_strength, seed):
            assert context is not None
            calls.append(('flow', steps, cfg_strength))
            return torch.zeros(1, 2, 4)

    class FakeFrontend:
        def __call__(self, batch):
            return {
                'token_caps': torch.tensor([2]), 'noisy_mel': torch.zeros(1, 2, 4),
                'mel_lengths': torch.tensor([2]),
            }

    class FakeVocoder:
        def __call__(self, mel):
            return torch.zeros(1, 1, 240)

    cfg = {
        'inference': {'chunk_seconds': 0.01, 'overlap_seconds': 0.0,
                      'semantic_steps': 3, 'steps': 5, 'cfg_strength': 0.7,
                      'temperature': 0.0},
        'optim': {'mixed_precision': 'no'},
    }
    enhance(torch.zeros(240), FakeModel(), FakeFrontend(), FakeVocoder(), cfg, torch.device('cpu'))
    assert calls == ['condition', ('dlm', 3), ('flow', 5, 0.7)]
