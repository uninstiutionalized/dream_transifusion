"""Replay a registered S3 oracle run with raw and peak-normalized noisy input."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
import torch

from enhance_dream.audio_backend import AudioBackend
from enhance_dream.device import resolve_device, set_device
from enhance_dream.inference import enhance_one_file
from enhance_dream.sense_flow_decoder import SenseFlowDecoder
from infer_clean_s3_cfm import check_module
from probe_timuse_paper_gt_gain import CachedTokens


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def stats(wave):
    return dict(rms=float(np.sqrt(np.mean(wave ** 2))),
                peak=float(np.max(np.abs(wave))),
                rail_fraction=float(np.mean((wave >= 32767 / 32768) | (wave <= -1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--device', default='npu:0')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    out, original = Path(plan['output']), Path(plan['original_output'])
    out.mkdir(exist_ok=True, parents=True)
    if (out / 'gain_probe_results.json').exists():
        raise FileExistsError('Probe already has results; do not overwrite')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = set_device(resolve_device(args.device))
    record = dict(project='dream-gsr', name=out.name, config=plan,
                  status='running', records=[], node=socket.gethostname(),
                  device=str(device), started_at=time.time())
    save(out / 'wandb_probe_metrics.json', record)
    digest = hashlib.sha256()
    with Path(plan['checkpoint']).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    record['checkpoint_sha256'] = digest.hexdigest()
    decoder = SenseFlowDecoder(fm_config_path=plan['cfm_config'], fm_ckpt_path=plan['checkpoint'],
        vocoder_path=plan['vocoder_path'], device=device, nfe_step=8, cfg_strength=.5,
        cfg_null_mode=plan['cfg_null_mode'], seed=0, sway_sampling_coef=-1.,
        ode_method='euler', match_rms=True)
    for name, model in [('cfm', decoder.fm_model), ('cfm_transformer', decoder.fm_model.transformer),
                        ('bigvgan', decoder.vocoder)]:
        check_module(name, model, device)
    print('GAIN_PROBE_CONFIG', json.dumps(plan), flush=True)
    try:
        for mode in ('none', 'peak'):
            directory = out / mode
            directory.mkdir(exist_ok=True)
            for key in plan['ids']:
                target = directory / (key + '.wav')
                if target.exists():
                    raise FileExistsError(target)
                token_path, = original.glob('shard*/' + key + '.tokens.json')
                chunks = json.loads(token_path.read_text())['chunks']
                oracle = CachedTokens(chunks, device)
                backend = AudioBackend(name='s3_sense', tokenizer=oracle, decoder=decoder,
                                       codebook_size=4096, token_rate=50.)
                source = Path(plan['input_dir']) / (key + '.flac')
                with torch.inference_mode():
                    info = enhance_one_file(str(source), str(target), audio_backend=backend,
                        model=oracle, steps=2, temperature=0., source_sample_rate=16000,
                        chunk_seconds=10., overlap_seconds=1., chunk_batch_size=1,
                        variable_length=True, noisy_normalization=mode, output_peak_guard=False)
                assert info['token_chunks'] == chunks
                wave, sr = sf.read(target)
                previous, old_sr = sf.read(original / (key + '.wav'))
                assert wave.shape == previous.shape and sr == old_sr == 24000
                delta = wave - previous
                row = dict(id=key, noisy_normalization=mode, token_chunks_unchanged=True,
                    seconds=len(wave) / sr, output_stats=stats(wave), old_stats=stats(previous),
                    output_peak_before_pcm=info['output_peak_before_guard'],
                    max_abs_diff=float(np.max(np.abs(delta))),
                    rmse=float(np.sqrt(np.mean(delta ** 2))),
                    identical_samples_fraction=float(np.mean(wave == previous)))
                record['records'].append(row)
                save(out / 'gain_probe_results.json', record['records'])
                save(out / 'wandb_probe_metrics.json', record)
                print('GAIN_PROBE_RESULT', json.dumps(row), flush=True)
        summary = {}
        for mode in ('none', 'peak'):
            rows = [r for r in record['records'] if r['noisy_normalization'] == mode]
            summary[mode] = dict(count=len(rows), bit_identical_files=sum(r['max_abs_diff'] == 0 for r in rows),
                max_abs_diff=max(r['max_abs_diff'] for r in rows),
                mean_rmse=float(np.mean([r['rmse'] for r in rows])),
                rail_files=sum(r['output_stats']['rail_fraction'] > 0 for r in rows))
        record.update(status='complete', summary=summary, finished_at=time.time())
        save(out / 'gain_probe_summary.json', summary)
        print('GAIN_PROBE_COMPLETE', json.dumps(summary), flush=True)
    except Exception as error:
        record.update(status='error', error=repr(error))
        raise
    finally:
        save(out / 'wandb_probe_metrics.json', record)


if __name__ == '__main__':
    main()
