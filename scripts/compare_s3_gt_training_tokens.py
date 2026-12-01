"""Run current OracleTokens and the real CFM PaperFrontend on matched windows."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SENSE = ROOT.parent / 'gse_baseline/SenSE/src'
sys.path[:0] = [str(ROOT), str(SENSE)]

import torch
import s3tokenizer
from sense.model.paper_frontend import PaperFrontend, s3_log_mel_real
from enhance_dream.device import resolve_device, set_device
from enhance_dream.inference import _peak_normalize_waveform, _resample_waveform
from enhance_dream.s3tokenizer_target import S3TokenizerTarget, DEFAULT_S3_DOWNLOAD_ROOT
from online_degrade_pairs.audio_file_dataset import load_audio, convert_channels
from online_degrade_pairs.audio_sources import FileListSource, _prepare_waveform
from scripts.infer_urgent_gt_token_cfm_4npu import OracleTokens


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def tokens_diff(a, b):
    a, b = a.cpu().flatten(), b.cpu().flatten()
    n = min(a.numel(), b.numel())
    indices = (a[:n] != b[:n]).nonzero().flatten().tolist()
    return dict(length_a=a.numel(), length_b=b.numel(), compared=n,
                mismatches=len(indices), positions=indices,
                match_fraction=(n-len(indices))/n if n else None,
                identical=torch.equal(a, b))


def numeric_diff(a, b):
    a, b = a.cpu().float(), b.cpu().float()
    if a.shape != b.shape:
        return dict(shape_a=list(a.shape), shape_b=list(b.shape))
    diff = (a-b).double()
    return dict(shape=list(a.shape), max_abs=float(diff.abs().max()),
                rmse=float(diff.square().mean().sqrt()),
                relative_l2=float(diff.norm()/b.double().norm().clamp_min(1e-30)))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--ids', nargs='+', default=['fileid_348','fileid_984','fileid_296',
                                              'fileid_1','fileid_205','fileid_409'])
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'results.json').exists():
        raise FileExistsError(args.output/'results.json')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = set_device(resolve_device('npu:0'))
    frontend = PaperFrontend(device, DEFAULT_S3_DOWNLOAD_ROOT)
    tokenizer = S3TokenizerTarget(device=device, sample_rate=16000, model=frontend.s3)
    cache = ROOT/'runs/inference_urgent26_s3_cfm60k_clean_gt_fixed_20261129'
    noisy_root = ROOT.parents[1]/'dataset/urgent2026_test/track1/nonblind_test_noisy'
    captured = {}
    original_quantize = frontend.s3.quantize

    def quantize(mel, lengths, *a, **kw):
        result = original_quantize(mel, lengths, *a, **kw)
        captured.update(mel=mel.detach().cpu().clone(),
                        mel_lengths=lengths.detach().cpu().clone(),
                        token_lengths=result[1].detach().cpu().clone())
        return result

    frontend.s3.quantize = quantize
    source_paths = [Path(sys.modules[PaperFrontend.__module__].__file__),
                    ROOT/'online_degrade_pairs/audio_sources.py',
                    ROOT/'online_degrade_pairs/audio_file_dataset.py',
                    ROOT/'enhance_dream/s3tokenizer_target.py',
                    ROOT/'enhance_dream/npu_spectral.py',
                    ROOT/'scripts/infer_urgent_gt_token_cfm_4npu.py', Path(__file__)]
    record = dict(project='dream-gsr', name=args.output.name, status='running',
                  started_at=time.time(), device=str(device), physical_npu=7,
                  model='speech_tokenizer_v1', checkpoint_root=DEFAULT_S3_DOWNLOAD_ROOT,
                  learning_rate=None, warmup_steps=None, cond_drop_prob=None, cfg_strength=None,
                  precision=str(next(frontend.s3.parameters()).dtype),
                  model_device=str(next(frontend.s3.parameters()).device),
                  dsp_device=str(frontend.dsp_device), ids=args.ids,
                  source_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in source_paths},
                  note='Frozen token diagnostic; no CFM/vocoder forward. Training crops fixed to GT windows; no degradation needed for clean-token branch.')
    write(args.output/'wandb_metrics.json', record)
    print('PROBE_START', json.dumps(record), flush=True)
    rows, pairs, all_codes = [], [], []
    tensors = {}
    for key in args.ids:
        token_path, = cache.glob('shard*/'+key+'.tokens.json')
        saved = json.loads(token_path.read_text())
        audio, sr = load_audio(saved['clean_path'])
        mono = convert_channels(audio, 1)
        infer24 = _peak_normalize_waveform(_resample_waveform(mono, sr, 24000))
        infer16 = _resample_waveform(infer24, 24000, 16000).flatten()
        train24, _ = _prepare_waveform(audio, sr, 24000, 1, True)
        noisy, nsr = load_audio(noisy_root/(key+'.flac'))
        total = _resample_waveform(convert_channels(noisy,1), nsr,16000).numel()
        oracle = OracleTokens(tokenizer, infer16, total)
        manifest = args.output/(key+'.filelist.json')
        clean_path = Path(saved['clean_path'])
        write(manifest, dict(root=str(clean_path.parent), files=[clean_path.name]))
        for index, chunk in enumerate(saved['chunks']):
            valid, start = chunk['valid_samples'], chunk['start_sample']
            old_codes = torch.tensor(chunk['token_ids'])
            assert start == oracle.starts[index]
            oracle.encode_condition(torch.zeros(1, chunk['window_samples']), target_len=old_codes.numel())
            current = oracle.oracle_codes(old_codes.numel(), torch.tensor([old_codes.numel()],device=device))[0].cpu()
            infer_mel = captured['mel'][0].clone()
            start24 = round(start*1.5)
            valid24 = min(240000, train24.shape[-1]-start24)
            source = FileListSource('probe', manifest, 1, 24000, valid24,
                                    random_crop=True, normalize=True, variable_length=True)
            with patch('online_degrade_pairs.audio_file_dataset.random.randint', return_value=start24):
                item = source[0]
            assert item['metadata']['sample_offset'] == start24
            wave24 = item['clean'].flatten()
            assert torch.equal(wave24, train24.flatten()[start24:start24+valid24].clamp(-1,1))
            pair = dict(clean=wave24, degraded=wave24.clone())
            batch = frontend([pair])
            train = batch['text'][0].cpu()
            train = train[train >= 0]
            train_mel = captured['mel'][0].clone()
            npu16 = frontend.resampler(wave24.to(device))
            cpu16 = _resample_waveform(wave24,24000,16000)
            # Isolate DSP formula, resampling device, and crop order.
            infer_window = oracle.clean[start:start+valid]
            same_wave_mel = s3_log_mel_real(infer_window.to(device)).cpu()
            same_wave_codes, lengths = frontend.s3.quantize(same_wave_mel[None].to(device),
                torch.tensor([same_wave_mel.shape[-1]], device=device))
            same_wave_codes = same_wave_codes[0,:int(lengths[0])].cpu()
            cpu_codes, cpu_lengths = tokenizer.encode_wav_with_lengths(cpu16, sample_rate=16000)
            cpu_codes = cpu_codes[0,:int(cpu_lengths[0])].cpu()
            npu_codes, npu_lengths = tokenizer.encode_wav_with_lengths(npu16, sample_rate=16000)
            npu_codes = npu_codes[0,:int(npu_lengths[0])].cpu()
            variants = dict(saved=old_codes, gt=current, training=train,
                            training_mel_same_gt_wave=same_wave_codes,
                            cropped_cpu_resample=cpu_codes, cropped_npu_resample=npu_codes)
            comparisons = {name:tokens_diff(a,b) for name,a,b in [
                ('gt_vs_saved',current,old_codes), ('gt_vs_training',current,train),
                ('same_wave_training_mel_vs_gt',same_wave_codes,current),
                ('cropped_npu_vs_training',npu_codes,train),
                ('cpu_vs_npu_resample',cpu_codes,npu_codes),
                ('cpu_crop_vs_gt',cpu_codes,current)]}
            row = dict(id=key, chunk=index, clean_path=saved['clean_path'], sample_rate=sr,
                       seconds=valid/16000, start_sample=start,
                       input24=numeric_diff(infer24,train24),
                       resample_device=numeric_diff(cpu16,npu16),
                       crop_order=numeric_diff(infer_window,cpu16),
                       same_wave_mel=numeric_diff(infer_mel,same_wave_mel),
                       gt_vs_training_mel=numeric_diff(infer_mel,train_mel), comparisons=comparisons,
                       token_ids={k:v.tolist() for k,v in variants.items()})
            rows.append(row); pairs.append(pair); all_codes.append(train)
            tensors[key+f':{index}'] = dict(wave24=wave24,gt16=infer_window,
                training16=npu16.cpu(), gt_mel=infer_mel,training_mel=train_mel)
            print('WINDOW', json.dumps({k:v for k,v in row.items() if k!='token_ids'}),flush=True)
            write(args.output/'progress.json',rows)
    # Real mixed-length training batch; preserve the actual frontend's padding.
    batch = frontend(pairs)
    for i,(row,single) in enumerate(zip(rows,all_codes)):
        mixed = batch['text'][i].cpu()
        mixed = mixed[mixed>=0]
        row['comparisons']['mixed_batch_vs_single'] = tokens_diff(mixed,single)
        row['token_ids']['training_mixed_batch'] = mixed.tolist()
    summary = {}
    for name in rows[0]['comparisons']:
        comparisons = [r['comparisons'][name] for r in rows]
        total = sum(c['compared'] for c in comparisons)
        mismatch = sum(c['mismatches'] for c in comparisons)
        summary[name] = dict(tokens=total,mismatches=mismatch,match_fraction=1-mismatch/total,
            identical_windows=sum(c['identical'] for c in comparisons),windows=len(rows),
            length_mismatch_windows=sum(c['length_a']!=c['length_b'] for c in comparisons))
    torch.save(tensors,args.output/'intermediates.pt')
    write(args.output/'results.json',dict(summary=summary,rows=rows))
    record.update(status='complete',summary=summary,finished_at=time.time(),mixed_batch=len(pairs))
    write(args.output/'wandb_metrics.json',record)
    print('COMPLETE',json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
