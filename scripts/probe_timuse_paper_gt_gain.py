"""Replay saved GT tokens while changing only noisy-waveform normalization."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
import torch

from enhance_dream import inference
from enhance_dream.audio_backend import AudioBackend
from enhance_dream.device import resolve_device, set_device
from enhance_dream.sense_flow_decoder import SenseFlowDecoder


class CachedTokens:
    sample_rate = 16000
    codebook_size = 4096
    token_rate = 50.0

    def __init__(self, chunks, device):
        self.chunks, self.device, self.index = chunks, device, 0

    def eval(self):
        return self

    def encode_wav_with_lengths(self, wav, *, sample_rate, valid_lengths=None):
        chunk = self.chunks[self.index]
        assert len(wav) == 1 and sample_rate == self.sample_rate
        valid = int(valid_lengths[0]) if valid_lengths is not None else wav.shape[-1]
        assert valid == chunk['valid_samples'], (valid, chunk)
        codes = torch.tensor([chunk['token_ids']], device=self.device, dtype=torch.long)
        return codes, torch.tensor([codes.shape[1]], device=self.device, dtype=torch.long)

    def encode_condition(self, wav, **kwargs):
        return torch.zeros(1, kwargs['target_len'], 1, device=self.device)

    def oracle_codes(self, target_num_tokens, code_lengths):
        chunk = self.chunks[self.index]
        codes = torch.tensor([chunk['token_ids']], device=self.device, dtype=torch.long)
        assert codes.shape[1] == target_num_tokens == int(code_lengths[0])
        self.index += 1
        return codes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='npu:0')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = set_device(resolve_device(args.device))
    original = ROOT / 'gse_baseline/runs/gse_baseline_urgent/timuse_paper_ft9k_clean_s3_20261129'
    out = ROOT / 'gse_baseline/runs/gse_baseline_urgent/timuse_paper_gt_audit_20261129'
    meta = json.loads((original / 'inference_meta.json').read_text())
    audit = json.loads((out / 'audio_audit.json').read_text())
    rows = sorted(audit['rows'], key=lambda r: int(r['id'].split('_')[-1]))
    # Six uniform positions plus clipped and non-clipped regression examples.
    ids = list(dict.fromkeys([rows[i]['id'] for i in np.linspace(0, len(rows)-1, 6, dtype=int)]
                            + ['fileid_296', 'fileid_626', 'fileid_331', 'fileid_1001']))
    (out / 'probe_selection.json').write_text(json.dumps({'ids': ids,
        'selection': 'six evenly spaced IDs plus four diagnostic cases; not a representative quality estimate'}, indent=2))
    decoder = SenseFlowDecoder(fm_config_path=meta['cfm_config'], fm_ckpt_path=meta['checkpoint'],
        vocoder_path=meta['vocoder_path'], device=device, nfe_step=8, cfg_strength=.5,
        cfg_null_mode='token_only', seed=0, sway_sampling_coef=-1., ode_method='euler', match_rms=True)
    normalize = inference._peak_normalize_waveform
    records = []
    for mode in ('normalized', 'original_gain'):
        directory = out / mode
        directory.mkdir(exist_ok=True)
        inference._peak_normalize_waveform = normalize if mode == 'normalized' else lambda wav: wav
        for key in ids:
            path = directory / (key + '.wav')
            if path.exists():
                raise FileExistsError(path)
            token_path, = original.glob('shard*/' + key + '.tokens.json')
            chunks = json.loads(token_path.read_text())['chunks']
            oracle = CachedTokens(chunks, device)
            backend = AudioBackend(name='s3_sense', tokenizer=oracle, decoder=decoder,
                                   codebook_size=4096, token_rate=50.)
            raw_stats = []
            raw_decode = decoder.decode_to_wav

            def capture(*args, **kwargs):
                result = raw_decode(*args, **kwargs)
                raw_stats.append({'peak': float(result.abs().max()),
                                  'outside_pcm_range_fraction': float((result.abs() > 1).float().mean())})
                return result

            decoder.decode_to_wav = capture
            try:
                with torch.inference_mode():
                    info = inference.enhance_one_file(str(Path(meta['input_dir']) / (key + '.flac')), str(path),
                        audio_backend=backend, model=oracle, steps=2, temperature=0., source_sample_rate=16000,
                        chunk_seconds=10., overlap_seconds=1., chunk_batch_size=1, variable_length=True)
                assert info['token_chunks'] == chunks
            finally:
                decoder.decode_to_wav = raw_decode
            wave, sr = sf.read(path)
            previous, previous_sr = sf.read(original / (key + '.wav'))
            assert len(wave) == len(previous) and sr == previous_sr
            record = {'id': key, 'mode': mode, 'raw_chunks': raw_stats,
                'rms': float(np.sqrt(np.mean(wave ** 2))),
                'rail_fraction': float(np.mean((wave >= 32767/32768) | (wave <= -1))),
                'max_abs_diff_to_completed_run': float(np.max(np.abs(wave - previous))),
                'rmse_to_completed_run': float(np.sqrt(np.mean((wave - previous) ** 2)))}
            records.append(record)
            (out / 'gain_probe_results.json').write_text(json.dumps(records, indent=2))
            print(json.dumps(record), flush=True)
    inference._peak_normalize_waveform = normalize
    (out / 'wandb_probe_metrics.json').write_text(json.dumps({'project': 'dream-gsr',
        'name': out.name, 'status': 'complete', 'config': {'checkpoint': meta['checkpoint'],
        'learning_rate': None, 'warmup_steps': None, 'cond_drop_prob': None,
        'cfm_steps': 8, 'cfg_strength': .5, 'cfg_null_mode': 'token_only', 'seed': 0,
        'device': str(device), 'batch_per_device': 1, 'ids': ids,
        'token_source': 'identical cached clean S3 tokens from completed run'}, 'records': records}, indent=2))


if __name__ == '__main__':
    main()
