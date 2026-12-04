"""Full-utterance reference-transcript G2P validation; no transcript cropping."""
import hashlib
import json
from pathlib import Path

from .queue import atomic_json


def load_validation_cache(path, manifest_path, rows, vocabulary):
    from enhance_cfm.melo_phonemes import canonical_language, validate_record
    cache = json.loads(Path(path).read_text())
    if (cache.get('split') != 'validation'
            or cache['manifest_sha256'] != hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
            or cache['vocabulary_sha256'] != vocabulary['sha256']):
        raise ValueError('G2P validation cache/manifest/vocabulary mismatch')
    all_rows = json.loads(Path(manifest_path).read_text())['rows']
    if set(cache['records']) != {r['id'] for r in all_rows}:
        raise ValueError('Incomplete G2P validation cache')
    for row in rows:
        record = cache['records'][row['id']]
        validate_record(record, vocabulary)
        if (record['text'] != row['text'] or record['language'] != canonical_language(row['language'])
                or record['source_sha256'] != cache['source_sha256']):
            raise ValueError('G2P validation transcript/language/provenance mismatch')
    return cache


def infer(spec, checkpoint, rows, output):
    import copy
    import soundfile as sf
    import torch
    import torchaudio.functional as AF
    from enhance_cfm.g2p import build_g2p_cfm, pack_records
    from enhance_cfm.melo_phonemes import load_vocabulary
    from enhance_dream.sense_flow_decoder import _load_ema_checkpoint, load_bigvgan_vocoder

    cfg, p = copy.deepcopy(spec['training_config']), spec['policy']
    cfg['model']['checkpoint_activations'] = False
    token = cfg['semantic_tokenizer']
    vocab = load_vocabulary(token['vocabulary'])
    cache = load_validation_cache(token['validation_cache'], p['dataset'], rows, vocab)
    if (cache['source_sha256'] != token['source_sha256'] or hashlib.sha256(
            Path(token['validation_cache']).read_bytes()).hexdigest() != token['validation_cache_sha256']):
        raise ValueError('G2P validation cache changed since training started')
    device = torch.device('npu:0')
    model = build_g2p_cfm(cfg)
    _load_ema_checkpoint(model, checkpoint, torch.device('cpu'))
    model = model.eval().requires_grad_(False).to(device)
    vocoder = load_bigvgan_vocoder(local_path=p['vocoder'], device=device)
    from sense.model.modules import MelSpec
    mel = MelSpec(n_fft=1024, win_length=1024, hop_length=256,
                  n_mel_channels=100, target_sample_rate=24000, mel_spec_type='bigvgan').cpu()
    strength = p['cfg_strength'] if cfg['cfm']['cond_drop_prob'] else 0.
    if p['cfg_null_mode'] != 'token_and_noisy':
        raise ValueError('G2P CFG must drop both phonemes and noisy Mel, matching training')
    protocol = dict(tokenizer='g2p', semantic_source='reference_transcript_oracle', weights='ema',
                    vocabulary_sha256=vocab['sha256'], source_sha256=cache['source_sha256'],
                    inference_mode='whole_utterance', chunk_seconds=None,
                    duration_note='Training excludes >10s; validation retains all 200 full utterances without timestamps.',
                    comparable_chunk_protocol=False, cfm_steps=p['cfm_steps'], cfg_strength=strength,
                    cfg_null_mode='token_and_noisy', sway_sampling_coef=-1., match_rms=True,
                    normalization='preserve_input_amplitude', dsp_device='cpu')
    atomic_json(Path(spec['output'])/'inference_protocol.json', protocol)
    output = Path(output)
    with torch.inference_mode(), (output.parent/'inference_manifest.jsonl').open('a') as log:
        for index, row in enumerate(rows):
            target = output/(row['id']+'.wav')
            if target.exists():
                continue
            data, sr = sf.read(row['noisy'], dtype='float32', always_2d=True)
            wave = torch.from_numpy(data.mean(1).copy())
            if wave.numel()/sr > cfg['inference']['max_seconds']:
                raise ValueError('G2P whole-utterance duration exceeds configured capacity')
            if sr != 24000:
                wave = AF.resample(wave, sr, 24000)
            cond = mel(wave[None]).transpose(1, 2).to(device)
            frames = cond.shape[1]
            text = pack_records([cache['records'][row['id']]], [frames], token['vocabulary']).to(device)
            generated, _ = model.sample(cond=cond, cond_noisy=cond, text=text,
                duration=torch.tensor([frames], device=device), lens=torch.zeros(1, dtype=torch.long, device=device),
                steps=p['cfm_steps'], cfg_strength=strength, sway_sampling_coef=-1.,
                no_ref_audio=True, seed=p['seed'], cfg_null_mode='token_and_noisy')
            audio = vocoder(generated.transpose(1, 2).float()).reshape(-1).cpu()
            audio = torch.nn.functional.pad(audio, (0, max(0, wave.numel()-audio.numel())))[:wave.numel()]
            audio *= wave.square().mean().sqrt() / audio.square().mean().sqrt().clamp_min(1e-8)
            if not torch.isfinite(audio).all():
                raise FloatingPointError('Nonfinite G2P validation waveform')
            sf.write(target, audio.clamp(-1, 1).numpy(), 24000, subtype='PCM_16')
            log.write(json.dumps(dict(id=row['id'], frames=frames, output=str(target),
                                      phonemes=cache['records'][row['id']]['phoneme_length']))+'\n')
            log.flush()
            print('G2P_VALIDATION_AUDIO', index+1, '/', len(rows), row['id'], flush=True)
