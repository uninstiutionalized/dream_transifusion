"""G2P real training path: corpus, waveform/Mel, CFG, gradients and EMA resume."""
import copy
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from enhance_cfm.train import load_config
from enhance_cfm.g2p import G2PFrontend, build_g2p_cfm, pack_records
from enhance_cfm.g2p_corpus import load_g2p_duration_tables, validate_training_record
from enhance_cfm.g2p_data import G2PPairs
from enhance_cfm.melo_phonemes import load_vocabulary
from scripts.pack_g2p_training_cache import pack

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/sense_cfm_ascend/g2p_22x1024_10s_20k40k_8npu.yaml'


@pytest.fixture
def corpus(tmp_path):
    cfg = load_config(CONFIG)
    vocab = load_vocabulary(cfg['semantic_tokenizer']['vocabulary'])
    audio_root = tmp_path/'audio'
    audio_root.mkdir()
    rows = []
    for i, length in enumerate([12000, 16000]):
        wave = .2*np.sin(np.arange(length)*.1).astype('float32')
        path = audio_root/f'sample_{i}.wav'
        sf.write(path, wave, 24000, subtype='FLOAT')
        rows.append(dict(id=f'sample_{i}', audio_path=str(path), text='hello', normalized_text='hello',
            language='en', melo_language='EN', frontend=vocab['version'],
            upstream_revision=vocab['upstream_revision'], source_sha256='test_resources',
            vocabulary_sha256=vocab['sha256'], phone_ids=[0, 19, 20, 0], tone_ids=[7]*4,
            language_ids=[2]*4, phoneme_length=4, status='ok', complete_utterance=True,
            decoded_duration_verified=True, decoded_duration=length/24000))
    cache = tmp_path/'cache'
    cache.mkdir()
    (cache/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (cache/'summary.json').write_text(json.dumps(dict(partial=True)))
    policy = dict(version=2, scenarios=dict(identity=dict(probability=1.,
        difficulty_weights=dict(none=1.), variants=[dict(weight=1., effects=[])])))
    (tmp_path/'policy.yaml').write_text(yaml.safe_dump(policy))
    parent = tmp_path/'parent.yaml'
    parent.write_text(yaml.safe_dump(dict(noise_sources=[], rir_sources=[])))
    packed = tmp_path/'packed'
    pack([cache], packed, parent_recipe=parent, audio_root=audio_root, diagnostic=True)
    cfg['data'].update(recipe=str(packed/'recipe.yaml'), duration_index=str(packed/'duration_index.json'),
                       training_audio_root=str(audio_root))
    for stage in cfg['stages']:
        stage['degradation'] = str(tmp_path/'policy.yaml')
    cfg['model'].update(dim=64, depth=2, heads=2, dim_head=32, conv_layers=1, checkpoint_activations=False)
    return cfg, rows


def training_classes(cfg):
    # Use exactly the classes selected by enhance_cfm.train, not a toy loss.
    sys.path.insert(0, cfg['sense_src'])
    from sense.model import CFM, DiT
    return CFM, DiT


def test_whole_utterance_dataset_and_batched_mel(corpus):
    cfg, rows = corpus
    training_classes(cfg)
    pairs = G2PPairs(cfg, 1)
    examples = [pairs[(0, i, 20+i, (0, 1))] for i in range(2)]
    assert [e['clean'].numel() for e in examples] == [12000, 16000]
    assert all(e['metadata']['crop_start'] == 0 for e in examples)
    assert all(torch.equal(e['clean'], e['degraded']) for e in examples)
    features = G2PFrontend('cpu', cfg['semantic_tokenizer']['vocabulary'], 'cpu')(examples)
    from sense.model.modules import MelSpec
    mel = MelSpec(target_sample_rate=24000, n_mel_channels=100, hop_length=256,
                  n_fft=1024, win_length=1024, mel_spec_type='bigvgan')
    assert features['lens'].tolist() == [46, 62]
    for i, e in enumerate(examples):
        reference = mel(e['clean'][None]).transpose(1, 2)[0]
        # Compare physical Mel magnitudes: log magnifies ~1e-8 FP32 FFT noise
        # in the nearly silent bins of this pure-tone fixture.
        torch.testing.assert_close(features['inp'][i, :len(reference)].exp(), reference.exp(),
                                   atol=3e-8, rtol=2e-5)
    assert features['text'].shape == (2, 4, 3)
    assert features['text'][0, 0, 0] == 0  # Genuine boundary survives padding.


def test_formal_training_rejects_diagnostic_or_modified_cache(corpus):
    cfg, _ = corpus
    specs = yaml.safe_load(Path(cfg['data']['recipe']).read_text())['clean_sources']
    options = dict(vocab_path=cfg['semantic_tokenizer']['vocabulary'], audio_root=cfg['data']['training_audio_root'])
    with pytest.raises(ValueError, match='diagnostic'):
        load_g2p_duration_tables(cfg['data']['duration_index'], specs, **options)
    tables = load_g2p_duration_tables(cfg['data']['duration_index'], specs, diagnostic=True,
                                    source_sha256='test_resources', **options)
    assert len(tables[0]) == 2
    with pytest.raises(ValueError, match='protocol changed'):
        load_g2p_duration_tables(cfg['data']['duration_index'], specs, diagnostic=True,
                                 source_sha256='different_validation_frontend', **options)
    descriptor = json.loads(Path(specs[0]['filelist']).read_text())
    with Path(descriptor['durations']).open('wb') as f:
        f.write(b'\0'*8)
    with pytest.raises(ValueError, match='Modified G2P durations'):
        load_g2p_duration_tables(cfg['data']['duration_index'], specs, diagnostic=True, **options)


def test_validation_and_cropped_transcripts_never_enter_training(corpus):
    cfg, rows = corpus
    opts = dict(audio_root=cfg['data']['training_audio_root'], vocabulary=load_vocabulary())
    with pytest.raises(ValueError, match='validation'):
        validate_training_record(dict(rows[0], dataset='URGENT200'), **opts)
    with pytest.raises(ValueError, match='complete'):
        validate_training_record(dict(rows[0], decoded_duration=10.01), **opts)
    with pytest.raises(ValueError, match='Mel length'):
        validate_training_record(dict(rows[0], phoneme_length=100, phone_ids=[0]*100,
                                     tone_ids=[7]*100, language_ids=[2]*100), **opts)


def test_cfm_loss_updates_embeddings_and_restores_ema(corpus, tmp_path):
    from ema_pytorch import EMA
    cfg, rows = corpus
    cfm, dit = training_classes(cfg)
    cfg['cfm']['cond_drop_prob'] = 0.
    torch.set_num_threads(1)
    torch.manual_seed(77)
    model = build_g2p_cfm(cfg, cfm_class=cfm, dit_class=dit)
    ema = EMA(model, include_online_model=False, update_after_step=0, update_every=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7.5e-5, foreach=False, fused=False)
    features = dict(inp=torch.randn(2, 12, 100), noisy_inp=torch.randn(2, 12, 100),
                    text=pack_records(rows, [12, 12]), lens=torch.tensor([12, 12]))
    before = model.transformer.text_embed.phonemes.phone.weight.detach().clone()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss, _, pred = model(**features)
        assert torch.isfinite(loss) and pred.shape == features['inp'].shape
        loss.backward()
        optimizer.step()
        ema.update()
    assert not torch.equal(before, model.transformer.text_embed.phonemes.phone.weight)
    for table in (model.transformer.text_embed.phonemes.tone, model.transformer.text_embed.phonemes.language):
        assert table.weight.grad is not None and table.weight.grad.abs().sum() > 0
    path = tmp_path/'model_2.pt'
    torch.save(dict(model_state_dict=model.state_dict(), ema_model_state_dict=ema.state_dict(),
                    optimizer_state_dict=optimizer.state_dict()), path)
    checkpoint = torch.load(path, weights_only=False)
    restored = build_g2p_cfm(cfg, cfm_class=cfm, dit_class=dit)
    restored.load_state_dict(checkpoint['model_state_dict'], strict=True)
    random.seed(5)
    torch.manual_seed(5)
    expected = model(**features)[0]
    random.seed(5)
    torch.manual_seed(5)
    torch.testing.assert_close(restored(**features)[0], expected, rtol=0, atol=0)
    # Load the EMA into the actual validation model and execute CFG sampling.
    # Training and validation intentionally load different SenSE package roots;
    # verify their checkpoint interchange in separate processes, as the worker does.
    validation_cfg = tmp_path/'validation.yaml'
    validation_cfg.write_text(yaml.safe_dump(cfg))
    inputs = tmp_path/'inputs.pt'
    torch.save(features, inputs)
    result = tmp_path/'validation.pt'
    code = '''
import sys, torch, yaml
from enhance_cfm.g2p import build_g2p_cfm
from enhance_dream.sense_flow_decoder import _load_ema_checkpoint
cfg = yaml.safe_load(open(sys.argv[1]))
model = build_g2p_cfm(cfg)
_load_ema_checkpoint(model, sys.argv[2], torch.device('cpu'))
features = torch.load(sys.argv[3], weights_only=True)
cond = features['noisy_inp'][:1]
args = dict(x=cond, cond=torch.zeros_like(cond), cond_noisy=cond,
            text=features['text'][:1], time=torch.tensor([.5]),
            drop_audio_cond=False, drop_noisy_audio_cond=False, drop_text=False)
with torch.inference_mode():
    prediction = model.transformer(**args)
    samples, _ = model.sample(cond=cond, cond_noisy=cond, text=features['text'][:1],
        duration=torch.tensor([12]), lens=torch.tensor([0]), no_ref_audio=True,
        steps=8, cfg_strength=.5, cfg_null_mode='token_and_noisy', seed=0)
torch.save(dict(prediction=prediction, samples=samples), sys.argv[4])
'''
    subprocess.run([sys.executable, '-c', code, str(validation_cfg), str(path), str(inputs), str(result)], check=True)
    actual = torch.load(result, weights_only=True)
    assert actual['samples'].shape == (1, 12, 100) and torch.isfinite(actual['samples']).all()
    cond = features['noisy_inp'][:1]
    with torch.no_grad():
        expected = ema.ema_model.transformer(x=cond, cond=torch.zeros_like(cond), cond_noisy=cond,
            text=features['text'][:1], time=torch.tensor([.5]),
            drop_audio_cond=False, drop_noisy_audio_cond=False, drop_text=False)
    torch.testing.assert_close(actual['prediction'], expected, atol=1e-6, rtol=1e-6)


def test_cfg_drops_phonemes_and_noisy_mel_together(corpus):
    cfg, rows = corpus
    cfm, dit = training_classes(cfg)
    cfg['cfm']['cond_drop_prob'] = 1.
    model = build_g2p_cfm(cfg, cfm_class=cfm, dit_class=dit)
    observed = {}
    def capture(module, args, kwargs):
        observed.update({key:kwargs[key] for key in ('drop_text', 'drop_audio_cond', 'drop_noisy_audio_cond')})
    model.transformer.register_forward_pre_hook(capture, with_kwargs=True)
    text = pack_records(rows, [12, 12])
    model(inp=torch.randn(2, 12, 100), noisy_inp=torch.randn(2, 12, 100), text=text, lens=torch.tensor([12, 12]))
    assert observed == dict(drop_text=True, drop_audio_cond=True, drop_noisy_audio_cond=True)
    changed = text.clone()
    changed[..., 0] = 30
    torch.testing.assert_close(model.transformer.text_embed(text, 12, drop_text=True),
                               model.transformer.text_embed(changed, 12, drop_text=True), rtol=0, atol=0)
