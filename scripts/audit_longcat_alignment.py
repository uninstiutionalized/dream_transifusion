#!/usr/bin/env python3
"""Read-only audit of legacy CFM versus official LongCat token conventions."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='npu:0')
    args = p.parse_args()
    import torch
    import torchaudio
    import soundfile as sf
    from enhance_cfm.longcat_frontend import _load_semantic_tokenizer
    if args.device.startswith('npu'):
        import torch_npu  # noqa
        torch.npu.set_device(args.device)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    model_root = ROOT.parent / 'LongCat-Audio-Codec'
    tokenizer = _load_semantic_tokenizer(model_root, model_root/'ckpts/LongCatAudioCodec_encoder.pt', device)
    feature_cpu = copy.deepcopy(tokenizer.feature_extractor).cpu()
    meta = json.loads((ROOT/'runs/longcat_alignment_audit_20261111/inputs_meta.json').read_text())
    clean_root = Path(meta['semantic_input_dir'])
    result = {'device': str(device), 'cases': [], 'read_only': True}
    cpu_test = None

    def tokens(wave, scale, pad=0):
        n = wave.numel()
        x = wave.to(device).reshape(1, -1)
        if pad:
            x = torch.nn.functional.pad(x, (0, max(0, pad-n)))
        c, lengths, _, _ = tokenizer(x * scale, torch.tensor([n], device=device))
        length = int(lengths[0])
        return c[0, :length].cpu(), length

    def compare(a, b):
        n = min(a.numel(), b.numel())
        return {'n_a': a.numel(), 'n_b': b.numel(), 'equal_fraction': float((a[:n] == b[:n]).float().mean())}

    with torch.inference_mode():
        for ident, cap in [(1, 2.0), (1, 10.0), (1001, 10.0), (101, 10.0)]:
            wav, sr = sf.read(clean_root/f'fileid_{ident}.flac', dtype='float32')
            w = torch.from_numpy(wav[:round(cap*sr)])
            w16 = torchaudio.functional.resample(w, sr, 16000)
            w24 = torchaudio.functional.resample(w, sr, 24000)
            train16 = torchaudio.functional.resample(w24, 24000, 16000)
            legacy, n = tokens(w16, 1.0)
            official, n2 = tokens(w16, 32767.0)
            train_legacy, _ = tokens(train16, 1.0)
            padded, _ = tokens(w16, 1.0, math.ceil(w16.numel()/960)*960)
            official_padded, _ = tokens(w16, 32767.0, math.ceil(w16.numel()/960)*960)
            row = {'id': ident, 'cap_seconds': cap, 'samples16': w16.numel(),
                   'legacy_vs_official': compare(legacy, official),
                   'direct16_vs_train24to16': compare(legacy, train_legacy),
                   'legacy_hop_padding': compare(legacy, padded),
                   'official_hop_padding': compare(official, official_padded),
                   'legacy_unique': len(legacy.unique()), 'official_unique': len(official.unique()),
                   'legacy_codes': legacy.tolist(), 'official_codes': official.tolist(),
                   'mel_frames': w24.numel()//256,
                   'token_positions_fraction': n/(w24.numel()//256)}
            if cap == 2.0:
                cpu_test = (w16, legacy, official)
                for scale in (1.0, 32767.0):
                    batched, _ = tokens(w16, scale, 160000)
                    row[f'pad_to_10s_scale_{scale}'] = compare(legacy if scale == 1 else official, batched)
                lengths = torch.tensor([w16.numel()])
                for scale in (1.0, 32767.0):
                    cf, _ = feature_cpu(w16[None]*scale, lengths)
                    nf, _ = tokenizer.feature_extractor(w16[None].to(device)*scale, lengths.to(device))
                    delta = (cf - nf.cpu()).abs()
                    row[f'cpu_npu_feature_scale_{scale}'] = {'max_abs': float(delta.max()), 'mean_abs': float(delta.mean())}
            result['cases'].append(row)
            (args.output/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
            print('AUDIT_CASE', json.dumps({k:v for k,v in row.items() if not k.endswith('_codes')}), flush=True)
        # Verify the LongCat preemphasis replicate-pad operation independently.
        pad_rows = []
        for shape in [(1, 198, 400), (1, 998, 400), (2, 998, 400)]:
            x = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)/10000
            expected = torch.nn.functional.pad(x, (1, 0), mode='replicate')
            actual = torch.nn.functional.pad(x.to(device), (1, 0), mode='replicate').cpu()
            pad_rows.append({'shape': shape, 'max_abs': float((actual-expected).abs().max()), 'equal': bool(torch.equal(actual, expected))})
        result['replicate_padding'] = pad_rows
        # Full tokenizer CPU reference on exactly the same waveform and weights.
        tokenizer.cpu()
        wave, legacy, official = cpu_test
        cpu_rows = []
        for scale, reference in [(1.0, legacy), (32767.0, official)]:
            c, lens, _, _ = tokenizer(wave[None]*scale, torch.tensor([wave.numel()]))
            cpu_rows.append({'scale': scale, **compare(reference, c[0, :int(lens[0])])})
        result['cpu_npu_tokens'] = cpu_rows
        (args.output/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
        print('AUDIT_COMPLETE', json.dumps({'padding': pad_rows, 'cpu_npu_tokens': cpu_rows}), flush=True)


if __name__ == '__main__':
    main()
