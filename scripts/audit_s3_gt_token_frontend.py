"""Compare saved oracle S3 tokens with raw, current, and training frontends."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import s3tokenizer

from enhance_dream.device import resolve_device, set_device
from enhance_dream.inference import _resample_waveform, _peak_normalize_waveform, _fit_restored_length
from enhance_dream.s3tokenizer_target import S3TokenizerTarget
from enhance_dream.sense_flow_decoder import _bootstrap_sense_inference_modules
from online_degrade_pairs.audio_file_dataset import load_audio, convert_channels


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    out = Path(plan['output'])
    target = out / 'token_frontend_audit.json'
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = set_device(resolve_device('npu:0'))
    tokenizer = S3TokenizerTarget(device=device, sample_rate=16000)
    _bootstrap_sense_inference_modules()
    source = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/model/paper_frontend.py')
    spec = importlib.util.spec_from_file_location('training_paper_frontend_audit', source)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    resampler = __import__('torchaudio').transforms.Resample(24000, 16000).to(device)
    original = Path(plan['original_output'])
    records = []
    record = dict(project='dream-gsr', name=out.name+'-token-frontend', status='running',
                  config=plan, device=str(device), started_at=time.time())
    save(out / 'wandb_token_frontend.json', record)
    for key in plan['ids']:
        token_path, = original.glob('shard*/'+key+'.tokens.json')
        old = json.loads(token_path.read_text())
        wave, sr = load_audio(old['clean_path'])
        mono = convert_channels(wave, 1)
        raw16 = _resample_waveform(mono, sr, 16000).flatten()
        clean24 = _peak_normalize_waveform(_resample_waveform(mono, sr, 24000)).flatten()
        canonical16 = _resample_waveform(clean24, 24000, 16000).flatten()
        variants = {'raw16': [], 'current24_peak16': [], 'training24_peak_chunk16': []}
        comparisons = []
        for chunk in old['chunks']:
            start, valid = chunk['start_sample'], chunk['valid_samples']
            old_ids = torch.tensor(chunk['token_ids'])
            codes_by_mode = {}
            for mode, full_wave in [('raw16', raw16), ('current24_peak16', canonical16)]:
                window = _fit_restored_length(full_wave[start:start+valid], valid).unsqueeze(0)
                codes, lengths = tokenizer.encode_wav_with_lengths(window, sample_rate=16000)
                codes_by_mode[mode] = codes[0, :int(lengths[0])].cpu()
            start24, valid24 = round(start * 1.5), round(valid * 1.5)
            window24 = _fit_restored_length(clean24[start24:start24+valid24], valid24).to(device)
            mel = reference.s3_log_mel_real(resampler(window24))
            batch, lengths = s3tokenizer.padding([mel])
            codes, lengths = tokenizer.model.quantize(batch, lengths.to(device))
            codes_by_mode['training24_peak_chunk16'] = codes[0, :int(lengths[0])].cpu()
            row = dict(start_sample=start, tokens=old_ids.numel(), comparisons={})
            for mode, codes in codes_by_mode.items():
                if codes.shape != old_ids.shape:
                    raise ValueError(f'Token length mismatch: {key} {mode} {codes.shape} {old_ids.shape}')
                variants[mode].append(dict(chunk, token_ids=codes.tolist()))
                row['comparisons'][mode] = dict(mismatches=int((codes != old_ids).sum()),
                                                 identical=bool(torch.equal(codes, old_ids)))
            row['current_vs_training_mismatches'] = int((codes_by_mode['current24_peak16'] != codes_by_mode['training24_peak_chunk16']).sum())
            comparisons.append(row)
        save(out / (key + '.token_variants.json'), dict(clean_path=old['clean_path'], variants=variants))
        item = dict(id=key, clean_sr=sr, raw_peak=float(mono.abs().max()), chunks=comparisons)
        records.append(item)
        save(target, dict(status='running', files=records))
        print('S3_FRONTEND_RESULT', json.dumps(item), flush=True)
    summary = {}
    total = sum(c['tokens'] for r in records for c in r['chunks'])
    for mode in ['raw16','current24_peak16','training24_peak_chunk16']:
        mismatch = sum(c['comparisons'][mode]['mismatches'] for r in records for c in r['chunks'])
        summary[mode] = dict(tokens=total, mismatches=mismatch, token_match_fraction=1-mismatch/total,
            identical_files=sum(all(c['comparisons'][mode]['identical'] for c in r['chunks']) for r in records))
    summary['current_vs_training_mismatches'] = sum(c['current_vs_training_mismatches'] for r in records for c in r['chunks'])
    save(target, dict(status='complete', summary=summary, files=records))
    record.update(status='complete', summary=summary, finished_at=time.time())
    save(out / 'wandb_token_frontend.json', record)
    print('S3_FRONTEND_COMPLETE', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
