"""Compare cached NPU oracle tokens with the CPU S3 reference on bad cases."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from enhance_dream.inference import _resample_waveform, _peak_normalize_waveform
from enhance_dream.s3tokenizer_target import S3TokenizerTarget
from online_degrade_pairs.audio_file_dataset import load_audio, convert_channels


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    original = ROOT / 'gse_baseline/runs/gse_baseline_urgent/timuse_paper_ft9k_clean_s3_20261129'
    out = ROOT / 'gse_baseline/runs/gse_baseline_urgent/timuse_paper_gt_audit_20261129'
    tokenizer = S3TokenizerTarget(device='cpu', sample_rate=16000)
    results = []
    for key in ('fileid_1', 'fileid_296', 'fileid_626', 'fileid_331'):
        p, = original.glob('shard*/' + key + '.tokens.json')
        data = json.loads(p.read_text())
        assert len(data['chunks']) == 1
        cached = torch.tensor(data['chunks'][0]['token_ids'])
        clean, sr = load_audio(data['clean_path'])
        clean = convert_channels(clean, 1)
        clean24 = _peak_normalize_waveform(_resample_waveform(clean, sr, 24000))
        clean16 = _resample_waveform(clean24, 24000, 16000)
        codes, lengths = tokenizer.encode_wav_with_lengths(clean16, sample_rate=16000)
        codes = codes[0, :int(lengths[0])]
        assert codes.shape == cached.shape
        row = {'id': key, 'tokens': len(codes), 'cpu_npu_equal_fraction': float((codes == cached).float().mean()),
               'different_positions': (codes != cached).nonzero().flatten().tolist()}
        results.append(row)
        (out / 's3_cpu_probe.json').write_text(json.dumps(results, indent=2))
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
