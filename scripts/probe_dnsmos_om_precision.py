#!/usr/bin/env python3
"""Compare selected real waveform windows with the original CPU ONNX model."""
import argparse
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.ascend_om import OmRunner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--om', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frontend', type=Path)
    args = parser.parse_args()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    cpu = ort.InferenceSession(str(ROOT / 'evaluation/DNSMOS/sig_bak_ovr.onnx'), sess_options=opts,
                               providers=['CPUExecutionProvider'])
    npu = OmRunner(args.om)
    frontend = ort.InferenceSession(str(args.frontend), sess_options=opts, providers=['CPUExecutionProvider']) if args.frontend else None
    jobs = json.loads((ROOT / 'runs/clean_dnsmos_completion_20261008/missing_jobs.json').read_text())
    selected = [jobs[0], jobs[1], next(x for x in jobs if x['utt_id'].endswith('ex04-ex01_disgusted_001.wav'))]
    rows = []
    for job in selected:
        waveform, rate = sf.read(job['filename'], always_2d=True)
        waveform = librosa.resample(waveform.mean(axis=1), orig_sr=rate, target_sr=16000)
        for start in [0, len(waveform) // 2, len(waveform) - 144160]:
            x = waveform[start:start + 144160].astype('float32')[None]
            begin = time.monotonic()
            expected = cpu.run(None, {'input_1': x})[0].reshape(-1)
            seconds = time.monotonic() - begin
            begin = time.monotonic()
            features = frontend.run(None, {'input_1': x})[0] if frontend else x
            frontend_seconds = time.monotonic() - begin
            actual = npu(features)[0].reshape(-1)
            row = dict(file=job['utt_id'], start=start, cpu=expected.tolist(), npu=actual.tolist(),
                       cpu_seconds=seconds, frontend_seconds=frontend_seconds,
                       maximum_raw_error=float(np.abs(expected - actual).max()),
                       calibrated_ovrl_error=float(abs(np.polyval([-0.06766283,1.11546468,0.04602535],expected[2]) -
                           np.polyval([-0.06766283,1.11546468,0.04602535],actual[2]))))
            rows.append(row)
            print(row, flush=True)
    args.output.write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
