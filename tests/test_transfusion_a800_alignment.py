"""Numerical and gradient acceptance for the A800-equivalent NPU fast path."""
import pytest
import torch

from enhance_dream.device import npu_available
from enhance_transfusion.ascend_fast_ops import index_first_axis, pad_first_axis


def test_unique_packing_backward_and_padding_holes():
    # gradcheck covers the custom backward including original masked holes.
    indices = torch.tensor([0, 2, 5, 7])
    x = torch.randn(8, 2, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a: pad_first_axis(index_first_axis(a, indices), indices, 8), (x,))
    out = pad_first_axis(index_first_axis(x, indices), indices, 8)
    assert torch.equal(out[indices], x[indices])
    assert out[[1, 3, 4, 6]].eq(0).all()


@pytest.mark.skipif(not npu_available(), reason='Ascend required')
def test_fast_rope_and_flat_norm_backward_match_native():
    from enhance_transfusion.layers import RMSNorm, rotary, rotary_factors
    torch.manual_seed(179)
    x = torch.randn(2, 37, 4, 128, dtype=torch.bfloat16, device='npu', requires_grad=True)
    norm = RMSNorm(128).to('npu')
    pos = torch.arange(37, device='npu')[None].expand(2, -1)
    factors = tuple(v.transpose(1, 2) for v in rotary_factors(pos, 128, 1e6, x.dtype, full_width=True))
    upstream = torch.randn_like(x)
    outputs, grads = [], []
    for fast in (False, True):
        norm.fast = fast
        out = rotary(norm(x), factors, 1e6, fast=fast)
        outputs.append(out)
        grads.append(torch.autograd.grad(out, (x, norm.weight), upstream))
    torch.testing.assert_close(*outputs, atol=.016, rtol=.016)
    for a, b in zip(*grads):
        assert float((a.float()-b.float()).norm()/a.float().norm()) < .02


@pytest.mark.skipif(not npu_available(), reason='Ascend required')
def test_full_length_semantics_use_tnd_and_cannot_see_future(monkeypatch):
    import torch_npu
    from enhance_transfusion.layers import QwenSpec
    from enhance_transfusion.model import Transfusion
    torch.manual_seed(82)
    spec = QwenSpec(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=128)
    model = Transfusion(spec, codebook_size=8, mel_dim=4, a800_fast_path=True).to('npu').eval()
    x = torch.randn(2, 37, 32, device='npu')
    mask = torch.ones(2, 37, dtype=torch.bool, device='npu')
    original = torch_npu.npu_fusion_attention
    calls = []
    def recorded(*args, **kwargs):
        calls.append((kwargs.get('input_layout'), kwargs.get('sparse_mode')))
        return original(*args, **kwargs)
    monkeypatch.setattr(torch_npu, 'npu_fusion_attention', recorded)
    with torch.no_grad(), torch.autocast('npu', dtype=torch.bfloat16):
        actual, _ = model.semantic_forward(x, mask)
        assert calls == [('TND', 2)] * spec.num_hidden_layers
        changed = x.clone()
        changed[:, 20:] = torch.randn_like(changed[:, 20:]) * 5
        perturbed, _ = model.semantic_forward(changed, mask)
        torch.testing.assert_close(actual[:, :20], perturbed[:, :20], rtol=0, atol=0)
        model.configure_fast_path(False)
        expected, _ = model.semantic_forward(x, mask)
        torch.testing.assert_close(actual, expected, rtol=.02, atol=.02)


def test_fast_curriculum_resume_and_legacy_frontend_default():
    import copy
    from enhance_transfusion.config import ROOT, load_config, validate_training_resume
    first, second = [load_config(ROOT / f'configs/transfusion/qwen3_06b_prefix_10s_fast_stage{i}.yaml')
                     for i in (1, 2)]
    validate_training_resume(second, first, first['optim']['max_updates'])
    changed = copy.deepcopy(second)
    changed['data']['spectral_device'] = 'cpu'
    with pytest.raises(ValueError, match='data.spectral_device'):
        validate_training_resume(changed, second, second['optim']['schedule_start_update'])
    legacy = load_config(ROOT / 'configs/transfusion/qwen3_06b_prefix_10s_stage1.yaml')
    saved = copy.deepcopy(legacy)
    del saved['data']['spectral_device']
    del saved['model']['a800_fast_path']
    validate_training_resume(legacy, saved, 10)


@pytest.mark.parametrize('extra', [[], ['--stop-after-updates', '0'],
                                  ['--stop-after-updates', '101'],
                                  ['--stop-after-updates', '2', '--resume', 'checkpoint.pt']])
def test_benchmark_requires_a_fresh_bounded_run(monkeypatch, extra):
    import sys
    from enhance_transfusion.train import main
    monkeypatch.setattr(sys, 'argv', ['train', '--config', 'unused.yaml', '--benchmark', *extra])
    with pytest.raises(ValueError, match='requires a fresh run'):
        main()


@pytest.mark.skipif(not npu_available(), reason='Ascend required')
@pytest.mark.parametrize('lengths', [(12000, 12000), (12000, 16017, 24191), (1024, 1283)])
def test_spectral_matches_cpu_per_utterance(lengths):
    import whisper
    import s3tokenizer
    import torchaudio.functional as AF
    from enhance_transfusion.data import Frontend  # bootstrap SenSE imports
    from enhance_transfusion.spectral import SpectralFrontend
    from sense.model.modules import get_bigvgan_mel_spectrogram
    torch.manual_seed(79)
    clean = torch.randn(len(lengths), max(lengths)) * .1
    noisy = clean + torch.randn_like(clean) * .02
    # A quiet utterance detects accidental cross-utterance max normalization.
    clean[0] *= 1e-3
    noisy[0] *= 1e-3
    frontend = SpectralFrontend('npu')
    with torch.autocast('npu', dtype=torch.bfloat16):
        actual = frontend(noisy, clean, lengths)
    for i, length in enumerate(lengths):
        c, n = clean[i, :length], noisy[i, :length]
        refs = dict(clean=get_bigvgan_mel_spectrogram(c[None])[0].T,
                    noisy=get_bigvgan_mel_spectrogram(n[None])[0].T,
                    whisper=whisper.log_mel_spectrogram(AF.resample(n, 24000, 16000), n_mels=128),
                    s3=s3tokenizer.log_mel_spectrogram(AF.resample(c, 24000, 16000), device='cpu'))
        for name, reference in refs.items():
            value = actual[name][i]
            assert value.device.type == 'npu' and value.dtype == torch.float32
            torch.testing.assert_close(value.cpu(), reference, atol=2e-3, rtol=2e-4)
