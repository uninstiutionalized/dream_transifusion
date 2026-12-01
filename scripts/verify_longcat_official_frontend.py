#!/usr/bin/env python3
"""Require exact CFM-token parity with the official LongCat wrapper before training."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    import yaml
    import torch
    import torch_npu  # noqa
    import torchaudio
    import soundfile as sf
    from torch.nn.utils.rnn import pad_sequence
    from enhance_cfm.longcat_frontend import LongCatSemanticFrontend, validate_longcat_waveform_config
    from enhance_dream.longcat_semantic_target import LongCatSemanticTarget
    cfg = yaml.safe_load(args.config.read_text())
    tc = cfg['semantic_tokenizer']
    validate_longcat_waveform_config(tc)
    sys.path.insert(0, cfg['sense_src'])
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.npu.set_device(0)
    frontend = LongCatSemanticFrontend('npu:0', tc['longcat_root'], tc['checkpoint'])
    reference = LongCatSemanticTarget(root=tc['longcat_root'], device='npu:0',
        encoder_ckpt=os.environ.get('LONGCAT_SEMANTIC_CHECKPOINT', tc['checkpoint']))
    clean_root = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean/0')
    waves = []
    for ident, seconds in [(1, 2), (101, 10), (1001, 10)]:
        audio, sr = sf.read(clean_root/f'fileid_{ident}.flac', dtype='float32')
        waves.append(torchaudio.functional.resample(torch.from_numpy(audio[:seconds*sr]), sr, 24000))
    rows = []
    with torch.inference_mode():
        for selected in ([waves[0]], [waves[1]], [waves[2]], [waves[0], waves[2]]):
            batch = frontend([{'clean': w, 'degraded': w.clone()} for w in selected])
            w16 = [frontend.resampler(w.to('npu:0')) for w in selected]
            lengths = torch.tensor([len(w) for w in w16], device='npu:0')
            codes, code_lengths = reference.encode_wav_with_lengths(
                pad_sequence(w16, batch_first=True), sample_rate=16000, valid_lengths=lengths)
            for i in range(len(selected)):
                n = int(code_lengths[i])
                actual = batch['text'][i]
                assert int((actual >= 0).sum()) == n, (actual.shape, n)
                same = bool(torch.equal(actual[:n], codes[i, :n]))
                assert same, f'CFM / official wrapper token mismatch at {len(selected)} rows / row {i}'
                assert bool((actual[n:] == -1).all())
                assert torch.equal(batch['inp'][i], batch['noisy_inp'][i])
                assert batch['inp'].device.type == 'npu' and batch['text'].device.type == 'npu'
                rows.append({'batch': len(selected), 'row': i, 'samples24': len(selected[i]),
                             'tokens': n, 'exact_official_match': same})
    result = {'status': 'passed', 'waveform_convention': tc['waveform_convention'],
              'waveform_scale': tc['waveform_scale'], 'cases': rows}
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print('LONGCAT_OFFICIAL_FRONTEND_VERIFIED', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
