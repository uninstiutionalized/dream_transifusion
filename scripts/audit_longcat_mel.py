#!/usr/bin/env python3
"""Compare the actual CFM training Mel formula with inference, without weights."""
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    import torch_npu  # noqa
    import torchaudio
    import soundfile as sf
    from enhance_dream.sense_flow_decoder import _bootstrap_sense_inference_modules
    _bootstrap_sense_inference_modules()
    from sense.model.modules import MelSpec
    from sense.model.backbones.dit import TextEmbedding
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    ref_path = ROOT.parent/'SenSE/src/sense/model/paper_frontend.py'
    spec = importlib.util.spec_from_file_location('audit_paper_frontend', ref_path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    mel = MelSpec(n_fft=1024, win_length=1024, hop_length=256, n_mel_channels=100,
                  target_sample_rate=24000, mel_spec_type='bigvgan').to('npu:0')
    meta = json.loads((ROOT/'runs/longcat_alignment_audit_20261111/inputs_meta.json').read_text())
    output = ROOT/'runs/longcat_alignment_audit_20261111/mel_audit.json'
    result = {'comparisons': [], 'token_position_audit': []}
    with torch.inference_mode():
        for ident in (1, 101, 1001):
            path = Path(meta['input_dir'])/f'fileid_{ident}.flac'
            audio, sr = sf.read(path, dtype='float32')
            wave = torchaudio.functional.resample(torch.from_numpy(audio[:10*sr]), sr, 24000)
            npu = wave.to('npu:0')
            train = reference._bigvgan_mel_batch([npu])[0]
            infer = mel(npu[None])[0].T
            cpu = reference._bigvgan_mel_batch([wave])[0]
            delta = (train-infer).abs()
            cpu_delta = (train.cpu()-cpu).abs()
            row = {'id': ident, 'samples24': len(wave), 'train_shape': list(train.shape),
                   'infer_shape': list(infer.shape), 'train_infer_max_abs': float(delta.max()),
                   'train_infer_mean_abs': float(delta.mean()),
                   'cpu_npu_max_abs': float(cpu_delta.max()), 'cpu_npu_mean_abs': float(cpu_delta.mean())}
            result['comparisons'].append(row)
            print('MEL_AUDIT', json.dumps(row), flush=True)
        # Actual TextEmbedding behavior, shared byte-for-byte by both source trees.
        emb = TextEmbedding(8192, 512, mask_padding=True, conv_layers=4).to('npu:0').eval()
        for n in (167, 500):
            text = torch.arange(n, device='npu:0')[None]
            y = emb(text, 937)
            active = y[0].abs().sum(-1)>0
            row = {'tokens': n, 'mel_frames': 937, 'active_positions': int(active.sum()),
                   'last_active_position': int(torch.where(active)[0][-1]),
                   'nonzero_after_token_end': bool(active[n:].any())}
            result['token_position_audit'].append(row)
            print('TOKEN_POSITION_AUDIT', json.dumps(row), flush=True)
        # Mixed-batch reflect padding should preserve each training sample.
        short = npu[:48000]
        batch = reference._bigvgan_mel_batch([short, npu])
        single = mel(short[None])[0].T
        result['mixed_batch_short'] = {'train_shape': list(batch[0].shape), 'infer_shape': list(single.shape),
            'max_abs': float((batch[0]-single).abs().max())}
    output.write_text(json.dumps(result, indent=2)+'\n')
    print('MEL_AUDIT_COMPLETE', output, flush=True)


if __name__ == '__main__':
    main()
