"""Keep oracle CTC speech separate from the noisy acoustic condition."""
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from enhance_joint_cfm.config import ROOT, load_config, validate_training_resume
from enhance_joint_cfm.ctc_latent_cfm import CTCLatentCFM
from enhance_joint_cfm.data import Frontend
from enhance_joint_cfm.inference import enhance
from urgent_validation.infer import continuous_condition_args


def clean_config(stage=1):
    return load_config(ROOT / f'configs/transfusion/ctc_clean_latent_cfm_20k40k_stage{stage}.yaml')


def test_clean_ctc_preserves_curriculum_and_rejects_noisy_resume():
    first, second = clean_config(), clean_config(2)
    validate_training_resume(second, first, 20000)
    assert first['batch']['frames_per_rank'] == 76800
    assert first['model']['cfm_depth'] == 22
    baseline = load_config(ROOT / 'configs/transfusion/ctc_latent_cfm_20k40k_stage1.yaml')
    assert first['batch'] == baseline['batch'] and first['optim'] == baseline['optim']
    assert first['data'] == baseline['data']
    with pytest.raises(ValueError, match='mismatch: model'):
        validate_training_resume(second, baseline, 20000)
    assert continuous_condition_args(first, Path('/inputs/noisy')) == ['--clean-input', '/inputs/clean']
    assert continuous_condition_args(baseline, Path('/inputs/noisy')) == []


class RecordingEncoder(nn.Module):
    def forward(self, input_values, **kwargs):
        self.seen = input_values.clone()
        return SimpleNamespace(last_hidden_state=input_values[:, :4, None].expand(-1, -1, 8))


def encoder(source):
    model = CTCLatentCFM.__new__(CTCLatentCFM)
    nn.Module.__init__(model)
    model.register_parameter('anchor', nn.Parameter(torch.zeros(1), requires_grad=False))
    model.semantic = nn.Module()
    model.semantic.wav2vec2 = RecordingEncoder()
    model.ctc_condition_source = source
    model.conv_kernels, model.conv_strides = (1,), (1,)
    return model


def test_frontend_encoder_routes_clean_but_preserves_noisy_mel():
    torch.set_num_threads(1)
    cfg = clean_config()
    cfg['data']['spectral_device'] = 'cpu'
    noisy_cfg = copy.deepcopy(cfg)
    noisy_cfg['model']['ctc_condition_source'] = 'noisy'
    generator = torch.Generator().manual_seed(12)
    clean = torch.randn(1, 4800, generator=generator) * .1
    noisy = clean + torch.randn(1, 4800, generator=generator) * .2
    raw = dict(clean=clean, degraded=noisy, valid_lengths=torch.tensor([4800]))
    frontend = Frontend(cfg, 'cpu', targets=False)
    actual = frontend(raw)
    reference = Frontend(noisy_cfg, 'cpu', targets=False)(raw)
    torch.testing.assert_close(actual['noisy_mel'], reference['noisy_mel'], atol=0, rtol=0)
    torch.testing.assert_close(actual['source_audio'], noisy, atol=0, rtol=0)
    torch.testing.assert_close(actual['clean_audio'], clean, atol=0, rtol=0)
    model = encoder('clean')
    model.encode_ctc_latent(actual)
    expected = encoder('noisy')
    expected.encode_ctc_latent(dict(source_audio=clean, wave_lengths=[4800]))
    torch.testing.assert_close(model.semantic.wav2vec2.seen, expected.semantic.wav2vec2.seen,
                               atol=0, rtol=0)
    with pytest.raises(ValueError, match='clean_audio'):
        model.encode_ctc_latent(reference)
    with pytest.raises(ValueError, match='aligned'):
        frontend(dict(degraded=noisy, valid_lengths=torch.tensor([4800])))


def test_generation_slices_clean_and_noisy_at_identical_offsets():
    cfg = clean_config()
    cfg['optim']['mixed_precision'] = 'no'
    cfg['inference'].update(chunk_seconds=.1, overlap_seconds=.025)
    noisy, clean = torch.arange(5000).float(), torch.arange(5000).float() + 10000
    seen = []

    def frontend(raw):
        seen.append(raw)
        width = raw['degraded'].shape[1]
        return dict(source_audio=raw['degraded'], clean_audio=raw['clean'],
                    wave_lengths=[width], noisy_mel=raw['degraded'][..., None],
                    mel_lengths=torch.tensor([width]))

    class Model:
        semantic_architecture = 'ctc_latent_cfm'
        ctc_condition_source = 'clean'

        def encode_ctc_latent(self, batch):
            assert torch.all(batch['clean_audio'] - batch['source_audio'] == 10000)
            return batch['clean_audio'][..., None], batch['mel_lengths']

        def _prefix_pad_latent(self, latent, lengths, width):
            return latent

        def sample_mel(self, noisy_mel, lengths, text_embed, **kwargs):
            assert torch.all(text_embed - noisy_mel == 10000)
            return noisy_mel

    output, records = enhance(noisy, Model(), frontend, lambda x: x, cfg,
                              torch.device('cpu'), clean_wav=clean)
    assert [row['start'] for row in records] == [0, 1800, 3600]
    torch.testing.assert_close(output, noisy)
    with pytest.raises(ValueError, match='aligned'):
        enhance(noisy, Model(), frontend, lambda x: x, cfg, torch.device('cpu'))
