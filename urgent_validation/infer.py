"""Inference adapters for validation; reuse deployed model/front-end implementations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .queue import ROOT, atomic_json, read


def continuous_condition_args(config, inputs):
    """Preserve the checkpoint's clean/noisy CTC condition in generation."""
    model = config['model']
    if (model.get('semantic_architecture') == 'ctc_latent_cfm'
            and model.get('ctc_condition_source', 'noisy') == 'clean'):
        return ['--clean-input', str(Path(inputs).parent / 'clean')]
    return []


def decoder_config(cfg, family='cfm'):
    if family == 'legacy_cfm':
        arch = dict(cfg['model']['arch'])
        mel = dict(cfg['model']['mel_spec'])
        vocab = 4096
        variant = ('hotstart' if cfg['model'].get('hotstart') else
                   'legacy_hotstart' if cfg['model'].get('legacy_input_hotstart') else 'standard')
    else:
        arch = dict(cfg['model'])
        vocab = arch.pop('text_num_embeds', 4096)
        mel = dict(n_fft=1024, win_length=1024, hop_length=256, n_mel_channels=100,
                   target_sample_rate=24000, mel_spec_type='bigvgan')
        variant = 'standard'
    arch['checkpoint_activations'] = False
    return dict(model=dict(backbone='DiT', arch=arch, text_num_embeds=vocab, mel_spec=mel)), variant


def make_decoder(spec, checkpoint, cfg, family='cfm'):
    import yaml
    from enhance_dream.sense_flow_decoder import SenseFlowDecoder
    config, variant = decoder_config(cfg, family)
    path = Path(spec['output']) / 'cfm_inference.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    p = spec['policy']
    # No-CFG training must not be evaluated with an untrained null branch.
    drop = (cfg['model']['conditioning']['cond_drop_prob'] if family == 'legacy_cfm'
            else cfg['cfm']['cond_drop_prob'])
    strength = p['cfg_strength'] if drop else 0.0
    decoder = SenseFlowDecoder(fm_config_path=path, fm_ckpt_path=checkpoint, device='npu:0',
        vocoder_path=p['vocoder'], nfe_step=p['cfm_steps'], cfg_strength=strength,
        cfg_null_mode=p['cfg_null_mode'], sway_sampling_coef=-1., seed=p['seed'],
        ode_method='euler', match_rms=True, fm_variant=variant)
    return decoder, dict(weights='ema', variant=variant, cfg_strength=strength,
                        cfg_null_mode=p['cfg_null_mode'], sway_sampling_coef=-1., match_rms=True)


def cfm(spec, checkpoint, rows, output):
    if spec['training_config'].get('semantic_tokenizer', {}).get('type') == 'g2p':
        from .g2p import infer
        return infer(spec, checkpoint, rows, output)
    import soundfile as sf
    import torch
    from enhance_dream.inference import (_resample_waveform, _fit_restored_length,
        _varlen_chunk_starts, _scale_sample_count, _stitch_chunks_with_crossfade,
        _peak_normalize_waveform)
    from enhance_dream.s3tokenizer_target import S3TokenizerTarget
    cfg, p = spec['training_config'], spec['policy']
    decoder, protocol = make_decoder(spec, checkpoint, cfg, spec['family'])
    token_cfg = cfg.get('semantic_tokenizer', {})
    longcat = token_cfg.get('type') == 'longcat_semantic'
    source = token_cfg.get('semantic_source', 'clean')
    if source not in ('clean', 'noisy'):
        raise ValueError(f'Unknown semantic source {source}')
    if longcat:
        from enhance_cfm.longcat_frontend import (_load_semantic_tokenizer,
            validate_longcat_waveform_config, encode_official_longcat_semantics)
        validate_longcat_waveform_config(token_cfg)
        tokenizer = _load_semantic_tokenizer(Path(token_cfg['longcat_root']),
                                              Path(token_cfg['checkpoint']), torch.device('npu:0'))
    else:
        tokenizer = S3TokenizerTarget(device=torch.device('npu:0'), sample_rate=16000)
    protocol.update(tokenizer='longcat' if longcat else 's3', semantic_source=source,
                    normalization='peak_per_utterance' if longcat else 'preserve_input_amplitude',
                    longcat_scale=32767.0 if longcat else None)
    atomic_json(Path(spec['output']) / 'inference_protocol.json', protocol)

    def load(path, rate):
        data, sr = sf.read(path, dtype='float32', always_2d=True)
        wave = _resample_waveform(torch.from_numpy(data.mean(1).copy()), sr, rate)
        return _peak_normalize_waveform(wave) if longcat else wave

    def to24(n):
        return _scale_sample_count(n, source_sample_rate=16000, target_sample_rate=24000)

    cap, hop = round(p['chunk_seconds']*16000), round((p['chunk_seconds']-p['overlap_seconds'])*16000)
    with torch.inference_mode(), (output.parent / 'inference_manifest.jsonl').open('a') as log:
        for index, row in enumerate(rows):
            target = output / (row['id'] + '.wav')
            if target.exists():
                continue
            semantic = load(row[source], 16000)
            noisy16, noisy24 = load(row['noisy'], 16000), load(row['noisy'], 24000)
            total = noisy16.numel()
            semantic = _fit_restored_length(semantic, total)
            noisy24 = _fit_restored_length(noisy24, to24(total))
            parts, starts24, chunks = [], [], []
            for start in _varlen_chunk_starts(total, cap, hop):
                valid = min(cap, total-start)
                wave = semantic[start:start+valid][None].to('npu:0')
                lens = torch.tensor([valid], device='npu:0')
                if longcat:
                    codes, lengths, _, _ = encode_official_longcat_semantics(tokenizer, wave, lens)
                else:
                    codes, lengths = tokenizer.encode_wav_with_lengths(wave, sample_rate=16000)
                codes = codes[:, :int(lengths[0])]
                begin, size = to24(start), to24(valid)
                condition = noisy24[begin:begin+size]
                if total > cap:
                    condition = _fit_restored_length(condition, to24(cap))
                restored = decoder.decode_to_wav(codes, condition_wav=condition[None],
                    condition_sample_rate=24000, valid_lengths=torch.tensor([size], device='npu:0'),
                    code_lengths=lengths)[0]
                parts.append(_fit_restored_length(restored, size))
                starts24.append(begin)
                chunks.append(dict(start=start, valid=valid, tokens=int(lengths[0])))
            result = _stitch_chunks_with_crossfade(parts, starts24, to24(total))
            if not torch.isfinite(result).all():
                raise FloatingPointError(row['id'])
            temporary = target.with_suffix('.tmp.wav')
            sf.write(temporary, result.cpu().numpy(), 24000, subtype='PCM_16')
            temporary.replace(target)
            log.write(json.dumps(dict(id=row['id'], chunks=chunks))+'\n')
            log.flush()
            print(f'URGENT200_INFER {index+1}/{len(rows)} {row["id"]}', flush=True)


def semantic_longcat(spec, checkpoint, rows, output):
    from argparse import Namespace
    import torch
    import yaml
    from scripts.infer_batch import _prepare_model
    from enhance_dream.audio_backend import AudioBackend
    from enhance_dream.inference import enhance_one_file
    companion = Path(spec['policy']['longcat_decoder'])
    cfg = yaml.safe_load((companion.parent / 'resolved_config.yaml').read_text())
    decoder, protocol = make_decoder(spec, companion, cfg)
    args = Namespace(**spec['training_config'])
    args.sense_load_decoder = False
    backend, model, _, step = _prepare_model(args, checkpoint, torch.device('npu:0'))
    backend = AudioBackend(name='longcat_semantic', tokenizer=backend.tokenizer, decoder=decoder,
        codebook_size=backend.codebook_size, token_rate=backend.token_rate, legacy_codec=backend.legacy_codec)
    protocol.update(semantic_source='dream_predicted_longcat', companion_checkpoint=str(companion),
                    semantic_step=step, semantic_steps=spec['policy']['semantic_steps'])
    atomic_json(Path(spec['output'])/'inference_protocol.json', protocol)
    with torch.inference_mode():
        for row in rows:
            target = output/(row['id']+'.wav')
            if target.exists():
                continue
            info = enhance_one_file(degraded_path=row['noisy'], output_path=str(target),
                audio_backend=backend, model=model, steps=spec['policy']['semantic_steps'],
                temperature=0., source_sample_rate=16000, chunk_seconds=10., overlap_seconds=1.,
                chunk_batch_size=1, variable_length=True)
            atomic_json(output.parent/(row['id']+'.tokens.json'), info)


def semantic_run_config(spec):
    """Freeze semantic args and pin the companion CFM architecture and vocoder.

    A historical semantic run can point at a different (e.g. 28-layer) CFM.
    Overriding only its weights is insufficient for the fixed 22-layer decoder.
    """
    import yaml
    cfg = dict(spec['training_config'])
    directory = Path(spec['output'])/'inference_run'
    directory.mkdir(exist_ok=True)
    if cfg.get('audio_backend') == 's3_sense':
        companion = Path(spec['policy']['s3_decoder'])
        decoder, variant = decoder_config(yaml.safe_load(
            (companion.parent/'resolved_config.yaml').read_text()))
        path = directory/'cfm.yaml'
        path.write_text(yaml.safe_dump(decoder, sort_keys=False))
        cfg.update(sense_fm_config=str(path), sense_fm_ckpt=str(companion),
                   sense_fm_variant=variant, sense_vocoder_path=spec['policy']['vocoder'])
    atomic_json(directory/'config.json', cfg)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    spec = read(args.request)
    output = Path(spec['output'])/'audio'
    output.mkdir(parents=True, exist_ok=True)
    p = spec['policy']
    rows = read(p['dataset'])['rows']
    if spec.get('diagnostic_limit'):
        rows = rows[:spec['diagnostic_limit']]
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(p['seed'])
    family = spec['family']
    # Never load optimizer moments onto the inference NPU. Keep the exact
    # model/EMA weights and serialized config, but strip training-only state.
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    saved_update = payload.get('update', payload.get('step'))
    if saved_update != spec['update']:
        raise ValueError(f'Checkpoint step {saved_update} != request {spec["update"]}')
    if family in ('cfm', 'legacy_cfm'):
        compact = {k: payload[k] for k in ('ema_model_state_dict', 'model_state_dict') if k in payload}
    elif family == 'continuous':
        compact = {k: payload[k] for k in ('format', 'config', 'update', 'model', 'initialization') if k in payload}
    else:
        compact = {k: payload[k] for k in ('step', 'model_trainable', 'args', 'audio_backend') if k in payload}
    light = args.checkpoint.parent/'inference_weights.pt'
    torch.save(compact, light)
    del compact, payload
    args.checkpoint = light
    if family in ('cfm', 'legacy_cfm') or (family == 'semantic' and spec['training_config'].get('audio_backend') == 'longcat_semantic'):
        from enhance_dream.device import set_device, resolve_device
        set_device(resolve_device('npu:0'))
    if family in ('cfm', 'legacy_cfm'):
        cfm(spec, args.checkpoint, rows, output)
    elif family == 'semantic' and spec['training_config'].get('audio_backend') == 'longcat_semantic':
        semantic_longcat(spec, args.checkpoint, rows, output)
    else:
        inputs = output.parent/'inputs/noisy'
        if family == 'continuous':
            command = [sys.executable, '-m', 'enhance_joint_cfm.inference', '--checkpoint', str(args.checkpoint),
                '--input', str(inputs), '--output-dir', str(output), '--device', 'npu:0',
                '--steps', str(p['cfm_steps']), '--semantic-steps', str(p['semantic_steps']),
                '--cfg-strength', str(p['cfg_strength']), '--chunk-seconds', str(p['chunk_seconds']),
                '--overlap-seconds', str(p['overlap_seconds']), '--seed', str(p['seed']),
                '--vocoder-path', p['vocoder']]
            command += continuous_condition_args(spec['training_config'], inputs)
            atomic_json(output.parent/'inference_protocol.json', dict(weights='model',
                semantic_source=spec['training_config']['model']['semantic_architecture'],
                ctc_condition_source=spec['training_config']['model'].get('ctc_condition_source', 'noisy'),
                semantic_steps=(None if spec['training_config']['model']['semantic_architecture'] == 'ctc_latent_cfm'
                                else p['semantic_steps']),
                cfm_steps=p['cfm_steps'], sampler='uniform_euler',
                cfg_strength=p['cfg_strength'], match_rms=False))
        else:
            entry = ['-m', 'enhance_ar.inference'] if family == 'ar' else ['scripts/infer_batch.py']
            command = [sys.executable, *entry, '--run-dir', str(semantic_run_config(spec)),
                '--checkpoint', str(args.checkpoint), '--input-dir', str(inputs), '--output-dir', str(output),
                '--device', 'npu:0', '--sense-fm-ckpt', p['s3_decoder'], '--sense-nfe-step', str(p['cfm_steps']),
                '--sense-cfg-strength', str(p['cfg_strength']), '--sense-cfg-null-mode', p['cfg_null_mode'],
                '--sense-seed', str(p['seed']), '--chunk-seconds', str(p['chunk_seconds']),
                '--overlap-seconds', str(p['overlap_seconds']), '--seed', str(p['seed']),
                '--temperature', '0', '--skip-existing']
            if family != 'ar':
                command += ['--steps', str(p['semantic_steps']), '--chunk-batch-size', '1', '--file-batch-size', '1']
            atomic_json(output.parent/'inference_protocol.json', dict(weights='model_trainable',
                semantic_source=spec['training_config'].get('model_arch', 'dream'),
                companion_checkpoint=p['s3_decoder'], cfg_strength=p['cfg_strength']))
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
