import torch
import pytest
from torch import nn
import train
from enhance_dream.mot_gse import GSEMel, MoTGSE
from enhance_dream.mot_transfusion import MoTTransfusion, MoTTransfusionConfig


@pytest.mark.parametrize('flow_mode', ['gaussian', 'noisy_bridge'])
def test_waveform_adapter_uses_clean_targets_and_degraded_conditions(monkeypatch, flow_mode):
    class Condition(nn.Module):
        def __init__(self, hidden_size, **kwargs):
            super().__init__()
            self.proj = nn.Linear(1, hidden_size)
        def freeze_feature_extractors(self):
            pass
        def forward(self, wav, sample_rate, target_len):
            return self.proj(wav[:, ::320, None])
    core = MoTTransfusion(MoTTransfusionConfig(vocab_size=64, hidden_size=32,
        intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, s3_vocab_size=16, flow_dim=100, flow_mode=flow_mode))
    monkeypatch.setattr('enhance_dream.mot_gse.FusionConditionEncoder', Condition)
    monkeypatch.setattr(MoTTransfusion, 'from_pretrained', lambda *a, **k: core)
    model = MoTGSE(qwen_path='unused', condition_kwargs={'condition_dropout': 0}, flow_mode=flow_mode)
    class Codec:
        device = torch.device('cpu')
        sample_rate = 16000
        def encode_wav_with_lengths(self, wav, **kwargs):
            torch.testing.assert_close(wav, batch['clean'][:, 0])
            return torch.tensor([[1,2,3,4], [4,3,0,0]]), torch.tensor([4,2])
    batch = {'clean': torch.randn(2, 1, 1280) * .1, 'degraded': torch.randn(2, 1, 1280) * .1,
             'valid_lengths': torch.tensor([1280, 640])}
    loss, metrics = train.compute_loss_and_metrics(batch, Codec(), model, torch.device('cpu'),
        16000, .15, .95, .1, 'uniform', 'random', 1, 3)
    loss.backward()
    assert torch.isfinite(loss)
    assert metrics['ntp_tokens'] == 6 and metrics['mask_ratio'] == 0
    assert metrics['flow_loss'] > 0 and metrics['ntp_loss'] > 0
    assert model.condition_encoder.proj.weight.grad.abs().sum() > 0
    if flow_mode == 'noisy_bridge':
        assert not hasattr(model.model, 'noisy_flow_proj')
        assert 'flow/relative_velocity_mse' in metrics
        model.eval()
        probe, mels = model.flow_probe(source_audio=batch['degraded'][:, 0],
            clean_audio=batch['clean'][:, 0], clean_codes=torch.tensor([[1,2,3,4], [4,3,0,0]]),
            code_lengths=torch.tensor([4,2]), valid_lengths=batch['valid_lengths'],
            source_sample_rate=16000, steps=2)
        assert probe['sampled_mel_mse'] >= 0
        assert mels['sampled'].shape == mels['clean'].shape


def test_mel_lengths_and_padding_are_per_utterance():
    extractor = GSEMel()
    assert extractor(torch.randn(1, 16000), 16000).shape == (1, 93, 100)
    assert extractor(torch.randn(1, 160000), 16000).shape == (1, 937, 100)


def test_config_keeps_baseline_data_and_global_batch():
    parser = train._build_parser()
    base = train._load_config_defaults('configs/train_varlen_s3_sense_16k_whisper_lw_native162m_stage1.yaml', parser)
    mot = train._load_config_defaults('configs/mot/train_qwen3_mot_gse_stage1.yaml', parser)
    for key in ['clean_sources', 'noise_sources', 'rir_sources', 'sample_rate', 'codec_sample_rate',
                'degradation_config', 'length_bucket_boundaries_sec', 'seconds', 'whisper_path',
                'whisper_layer_weighting', 'samples_per_epoch', 'seed', 'max_steps']:
        assert mot[key] == base[key], key
    assert mot['batch_size'] * mot['grad_accum_steps'] == base['batch_size'] * base['grad_accum_steps'] == 16


def test_24k_trainer_preserves_high_band_audio_for_flow():
    """Only the S3 copy may lose frequencies above the 16 kHz Nyquist limit."""
    source_rate = 24000
    time = torch.arange(2400) / source_rate
    clean = (.1 * torch.sin(2 * torch.pi * 10000 * time))[None, None]
    degraded = clean * .5

    class Codec:
        device = torch.device('cpu')
        sample_rate = 16000

        def encode_wav_with_lengths(self, wav, sample_rate, valid_lengths):
            assert sample_rate == 16000 and wav.shape == (1, 1600)
            assert valid_lengths.tolist() == [1600]
            # The S3 input is correctly bandlimited at 8 kHz.
            assert wav.square().mean() < clean.square().mean() * .01
            return torch.tensor([[1, 2, 3, 4, 5]]), torch.tensor([5])

    class Model(nn.Module):
        is_mot_gse = True

        def forward(self, source_audio, clean_audio, source_sample_rate,
                    valid_lengths, clean_codes, **kwargs):
            assert source_sample_rate == 24000
            assert valid_lengths.tolist() == [2400]
            torch.testing.assert_close(clean_audio, clean[:, 0])
            torch.testing.assert_close(source_audio, degraded[:, 0])
            assert clean_codes.shape == (1, 5)
            # Both flow target and degraded condition still contain 10 kHz.
            mel = GSEMel()(clean_audio, source_sample_rate)
            bandlimited = train.AF.resample(train.AF.resample(clean_audio, 24000, 16000), 16000, 24000)
            low_mel = GSEMel()(bandlimited, source_sample_rate)
            assert (mel[..., -10:].mean() - low_mel[..., -10:].mean()).item() > 2
            return mel.mean(), {'token_acc': 0., 'top5_acc': 0., 'masked_tokens': 5,
                                'nonfinite_logits': 0.}

    batch = {'clean': clean, 'degraded': degraded, 'valid_lengths': torch.tensor([2400])}
    loss, metrics = train.compute_loss_and_metrics(batch, Codec(), Model(), torch.device('cpu'),
        source_rate, .15, .95, .1, 'uniform', 'random', 1, 3)
    assert torch.isfinite(loss) and metrics['mask_ratio'] == 0


def test_24k_config_keeps_corpus_and_semantic_rates():
    parser = train._build_parser()
    old = train._load_config_defaults('configs/mot/train_qwen3_mot_gse_stage1.yaml', parser)
    current = train._load_config_defaults('configs/mot/train_qwen3_mot_gse_24k_stage1.yaml', parser)
    for key in ['clean_sources', 'noise_sources', 'rir_sources', 'length_bucket_boundaries_sec',
                'seconds', 'seed', 'max_steps']:
        assert current[key] == old[key], key
    # The retired 16 kHz recipe uses one GPU; current 24 kHz runs use two.
    assert 2 * current['batch_size'] * current['grad_accum_steps'] == old['batch_size'] * old['grad_accum_steps'] == 16
    assert current['sample_rate'] == 24000
    assert current['codec_sample_rate'] == current['whisper_sample_rate'] == 16000
    assert current['degradation_config'] == 'configs/degradation/v2_stage1_balanced.yaml'


def test_bridge_configs_match_effective_batch_and_training_budget():
    parser = train._build_parser()
    for stage in ['stage1', 'stage2']:
        base = train._load_config_defaults(f'configs/mot/train_qwen3_mot_gse_24k_{stage}.yaml', parser)
        bridge = train._load_config_defaults(f'configs/mot/train_qwen3_mot_gse_bridge_24k_{stage}.yaml', parser)
        for key in ['clean_sources', 'noise_sources', 'rir_sources', 'sample_rate', 'codec_sample_rate',
                    'seconds', 'max_steps', 'lr', 'warmup_steps', 'degradation_config', 'seed']:
            assert base[key] == bridge[key], key
        assert 2 * bridge['batch_size'] * bridge['grad_accum_steps'] == 2 * base['batch_size'] * base['grad_accum_steps'] == 16
        assert bridge['flow_mode'] == 'noisy_bridge'
        assert bridge['report_to'] == 'wandb'
