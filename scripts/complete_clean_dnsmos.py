#!/usr/bin/env python3
"""Find missing old-clean scores, then score original calibrated DNSMOS.

Stereo is downmixed as in the training loader. OVRL/SIG/BAK use the same
9.01-second windows, 1-second hops and calibration as evaluation/dnsmos.py.
P808 is not evaluated: it is not part of the clean quality criterion.
CPU ONNX is the reference. Hybrid uses the original CPU spectral frontend
and an Ascend CNN, checks reference windows and fully rechecks borderline clips.
The original whole-model OM backend is diagnostic only.
"""
import argparse
import csv
import json
import math
import os
import sys
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def discover(output):
    import yaml
    config = yaml.safe_load((ROOT / 'runs/sense_cfm_data_index/data_clean24k_indexed.yaml').read_text())
    jobs, counts = [], {}
    for spec in config['clean_sources']:
        name = spec['name']
        parent = json.loads(Path(spec['filelist']).read_text())
        root = Path(json.loads((ROOT / 'configs/manifests' / f'{name}.json').read_text())['root'])
        with (ROOT / 'outputs/dnsmos_clean_speech/by_source' / name / 'dnsmos.csv').open() as handle:
            scores = {r['utt_id']: float(r['OVRL']) for r in csv.DictReader(handle)}
        missing = []
        for rel in parent['files']:
            path = Path(parent['root']) / rel
            key = str(path.relative_to(root))
            if key not in scores or not math.isfinite(scores[key]):
                missing.append(dict(source=name, utt_id=key, filename=str(path)))
        jobs.extend(missing)
        counts[name] = dict(files=len(parent['files']), missing=len(missing))
    output.mkdir(parents=True, exist_ok=True)
    (output / 'missing_jobs.json').write_text(json.dumps(jobs, indent=2) + '\n')
    (output / 'coverage_before.json').write_text(json.dumps(counts, indent=2) + '\n')
    print(json.dumps(counts), flush=True)


def score(args):
    import librosa
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    from evaluation.ascend_om import OmRunner

    jobs = json.loads((args.output / 'missing_jobs.json').read_text())
    prefix = {'cpu': 'scores_cpu', 'om': 'scores', 'hybrid': 'scores_final'}[args.backend]
    result = args.output / (f'{prefix}_shard{args.shard_index}.jsonl' if args.num_shards > 1 else f'{prefix}.jsonl')
    done = set()
    paths = list(args.output.glob(prefix + '*.jsonl'))
    if args.backend == 'hybrid':
        paths += list(args.output.glob('scores_cpu*.jsonl'))
    for path in paths:
        done.update(json.loads(line)['filename'] for line in path.read_text().splitlines())
    pending = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard_index and j['filename'] not in done]
    if args.limit:
        pending = pending[:args.limit]
    model = OmRunner(args.om, device_id=args.device) if args.backend != 'cpu' else None
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    reference = ort.InferenceSession(str(ROOT / 'evaluation/DNSMOS/sig_bak_ovr.onnx'),
                                    sess_options=opts, providers=['CPUExecutionProvider'])
    frontend = ort.InferenceSession(str(args.frontend), sess_options=opts,
        providers=['CPUExecutionProvider']) if args.backend == 'hybrid' else None
    print('[DNSMOS]', args.backend, 'calibrated OVRL, pending', len(pending), flush=True)
    t0 = time.monotonic()
    parity = []
    for index, job in enumerate(pending):
        audio, sr = sf.read(job['filename'], dtype='float64', always_2d=True)
        channels = audio.shape[1]
        audio = audio.mean(axis=1)
        duration = len(audio) / sr
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        if len(audio) == 0 or not np.isfinite(audio).all():
            raise ValueError(f'Invalid audio: {job}')
        while len(audio) < 144160:
            audio = np.append(audio, audio)
        hops = int(np.floor(len(audio) / 16000) - 9.01) + 1
        raw_scores, calibrated = [], []
        max_ovrl_error = 0.0
        for hop in range(hops):
            segment = audio[hop * 16000:hop * 16000 + 144160].astype('float32')[None]
            features = frontend.run(None, {'input_1': segment})[0] if frontend else segment
            raw = (model(features)[0] if model else reference.run(None, {'input_1': segment})[0]).reshape(-1)[:3]
            if model and hop in {0, hops // 2, hops - 1}:
                expected = reference.run(None, {'input_1': segment})[0].reshape(-1)
                error = float(np.max(np.abs(raw - expected)))
                # CANN convolution accumulation differs slightly even in FP32.
                # Check every clip, and resolve all near-cutoff clips below
                # with the original ONNX reference instead of trusting rounding.
                ovrl_error = float(abs(np.polyval([-0.06766283, 1.11546468, 0.04602535], raw[2]) -
                                      np.polyval([-0.06766283, 1.11546468, 0.04602535], expected[2])))
                max_ovrl_error = max(max_ovrl_error, ovrl_error)
                if args.backend == 'om' and error > 5e-3:
                    raise ValueError(f'OM/ONNX mismatch {error}: {job}')
                parity.append(dict(filename=job['filename'], hop=hop, max_absolute_error=error,
                                   calibrated_ovrl_error=ovrl_error))
            raw_scores.append(raw)
            calibrated.append([
                np.polyval([-0.08397278, 1.22083953, 0.0052439], raw[0]),
                np.polyval([-0.13166888, 1.60915514, -0.39604546], raw[1]),
                np.polyval([-0.06766283, 1.11546468, 0.04602535], raw[2]),
            ])
        raw, cal = np.mean(raw_scores, axis=0), np.mean(calibrated, axis=0)
        om_ovrl = float(cal[2])
        boundary_recheck = model is not None and (abs(om_ovrl - 3.40) <= max(0.01, 5 * max_ovrl_error) or max_ovrl_error > 0.003)
        if boundary_recheck:
            raw_scores, calibrated = [], []
            for hop in range(hops):
                segment = audio[hop * 16000:hop * 16000 + 144160].astype('float32')[None]
                value = reference.run(None, {'input_1': segment})[0].reshape(-1)
                raw_scores.append(value)
                calibrated.append([
                    np.polyval([-0.08397278, 1.22083953, 0.0052439], value[0]),
                    np.polyval([-0.13166888, 1.60915514, -0.39604546], value[1]),
                    np.polyval([-0.06766283, 1.11546468, 0.04602535], value[2]),
                ])
            raw, cal = np.mean(raw_scores, axis=0), np.mean(calibrated, axis=0)
        row = dict(job, len_in_sec=duration, sr=16000, original_sample_rate=sr, channels=channels,
                   num_hops=hops, SIG_raw=float(raw[0]), BAK_raw=float(raw[1]), OVRL_raw=float(raw[2]),
                   SIG=float(cal[0]), BAK=float(cal[1]), OVRL=float(cal[2]),
                   om_ovrl=om_ovrl, boundary_recheck=boundary_recheck, max_reference_ovrl_error=max_ovrl_error,
                   backend='CPU ONNX reference' if model is None else ('CPU ONNX boundary recheck' if boundary_recheck else
                       ('CPU original DSP + Ascend FP32 CNN' if frontend else 'Ascend ACL OM FP32')))
        if not all(math.isfinite(row[k]) for k in ('SIG', 'BAK', 'OVRL')):
            raise ValueError(f'Nonfinite DNSMOS score: {row}')
        with result.open('a') as handle:
            handle.write(json.dumps(row) + '\n')
        print('[DNSMOS]', index + 1, '/', len(pending), job['utt_id'], 'OVRL', row['OVRL'],
              'elapsed', round(time.monotonic() - t0, 2), flush=True)
    (args.output / f'parity_shard{args.shard_index}_{len(done)}.json').write_text(json.dumps(parity, indent=2) + '\n')
    print('[DNSMOS] complete', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['discover', 'score'])
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/clean_dnsmos_completion_20261008')
    parser.add_argument('--om', type=Path)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=int(os.environ.get('WORLD_SIZE', '1')))
    parser.add_argument('--shard-index', type=int, default=int(os.environ.get('RANK', '0')))
    parser.add_argument('--device', type=int, default=int(os.environ.get('LOCAL_RANK', '0')))
    parser.add_argument('--backend', choices=['cpu', 'om', 'hybrid'], default='cpu')
    parser.add_argument('--frontend', type=Path)
    parser.add_argument('--cpu-workers', type=int, default=1)
    args = parser.parse_args()
    if args.mode == 'discover':
        discover(args.output)
    else:
        if args.cpu_workers > 1:
            if args.backend != 'cpu':
                parser.error('--cpu-workers requires --backend cpu')
            processes = [subprocess.Popen([sys.executable, __file__, 'score', '--output', str(args.output),
                '--backend', 'cpu', '--num-shards', str(args.cpu_workers), '--shard-index', str(i)])
                for i in range(args.cpu_workers)]
            statuses = [process.wait() for process in processes]
            if any(statuses):
                raise RuntimeError(f'CPU DNSMOS worker failures: {statuses}')
            return
        if args.backend != 'cpu' and not args.om:
            parser.error('--om is required for score')
        if args.backend == 'hybrid' and not args.frontend:
            parser.error('--frontend is required for hybrid scoring')
        score(args)


if __name__ == '__main__':
    main()
