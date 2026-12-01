#!/usr/bin/env python3
"""URGENT oracle-token CFM reconstruction, sharded over four local NPUs."""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import torch, soundfile as sf
from online_degrade_pairs.audio_file_dataset import load_audio, convert_channels
from enhance_dream.audio_backend import build_s3_tokenizer_target, build_longcat_semantic_target
from enhance_dream.sense_flow_decoder import SenseFlowDecoder, DEFAULT_VOCODER_DIR
from enhance_dream.device import resolve_device, set_device
from enhance_dream.audio_backend import AudioBackend
from enhance_dream.inference import (enhance_one_file, _resample_waveform,
    _resample_mono_batch, _fit_restored_length, _varlen_chunk_starts,
    _scale_sample_lengths, _peak_normalize_waveform)


class OracleTokens:
    """Replace only Dream prediction; use the production waveform pipeline."""
    def __init__(self, tokenizer, clean, total_samples, perturb='clean', seed=0):
        self.tokenizer = tokenizer
        self.device = tokenizer.device
        self.clean = _fit_restored_length(clean.flatten(), total_samples)
        self.starts = _varlen_chunk_starts(total_samples, 160000, 144000)
        self.index = 0
        if perturb not in ('clean', 'shuffle', 'random'):
            raise ValueError(f'Unknown token perturbation: {perturb}')
        self.perturb = perturb
        self.codebook_size = int(tokenizer.codebook_size)
        self.generator = torch.Generator(device='cpu').manual_seed(int(seed))

    def eval(self):
        return self

    def encode_condition(self, wav, **kwargs):
        self.width = wav.shape[-1]
        return torch.zeros(wav.shape[0], kwargs['target_len'], 1, device=self.device)

    def oracle_codes(self, target_num_tokens, code_lengths):
        start = self.starts[self.index]
        self.index += 1
        valid = min(160000, self.clean.numel() - start)
        chunk = _fit_restored_length(self.clean[start:start+valid], self.width).unsqueeze(0)
        chunk = _resample_mono_batch(chunk, 16000, self.tokenizer.sample_rate, self.device)
        lengths = _scale_sample_lengths(torch.tensor([valid], device=self.device),
            source_sample_rate=16000, target_sample_rate=self.tokenizer.sample_rate,
            max_samples=chunk.shape[-1])
        codes, actual = self.tokenizer.encode_wav_with_lengths(chunk,
            sample_rate=self.tokenizer.sample_rate, valid_lengths=lengths)
        if int(actual[0]) != int(code_lengths[0]) or int(actual[0]) != target_num_tokens:
            raise ValueError(f'Clean/noisy window token length mismatch: {actual} / {code_lengths}')
        codes = codes[:, :target_num_tokens]
        if self.perturb == 'shuffle':
            order = torch.randperm(target_num_tokens, generator=self.generator)
            codes = codes[:, order.to(device=codes.device)]
        elif self.perturb == 'random':
            random_codes = torch.randint(
                low=0, high=self.codebook_size, size=tuple(codes.shape),
                generator=self.generator, device='cpu', dtype=torch.long,
            )
            codes = random_codes.to(device=codes.device)
        self._last_pred_codes = codes.detach().cpu()
        return codes


def make_mel_shuffle_transform(seed: int):
    generator = torch.Generator(device='cpu').manual_seed(int(seed))

    def transform(mel, lengths):
        shuffled = mel.clone()
        for row, length in enumerate(lengths.tolist()):
            n = int(length)
            order = torch.randperm(n, generator=generator, device='cpu')
            shuffled[row, :n] = mel[row, order.to(device=mel.device)]
        return shuffled

    return transform

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--backend', choices=('s3_sense','longcat_semantic'), required=True)
    p.add_argument('--cfm-config', required=True, type=Path); p.add_argument('--cfm-ckpt', required=True, type=Path)
    p.add_argument('--input-dir', required=True, type=Path); p.add_argument('--clean-dir', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path); p.add_argument('--worker-index', type=int, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--cfg-null-mode', choices=('token_and_noisy', 'token_only'), default='token_and_noisy')
    p.add_argument('--cfg-strength', type=float, default=0.5)
    p.add_argument('--cfm-seed', type=int, default=0)
    p.add_argument('--noisy-normalization', choices=('none', 'peak'), default='peak',
                   help='Use none for the paper baseline; peak reproduces older oracle runs.')
    p.add_argument('--vocoder-path', type=Path, default=DEFAULT_VOCODER_DIR)
    p.add_argument('--token-perturb', choices=('clean', 'shuffle', 'random'), default='clean')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mel-perturb', choices=('none', 'shuffle'), default='none')
    p.add_argument('--mel-seed', type=int, default=0)
    p.add_argument('--file-ids', nargs='+', help='Optional explicit file IDs for a diagnostic subset.')
    args=p.parse_args()
    if not 0 <= args.worker_index < args.workers:
        p.error('worker-index must be in [0, workers)')
    out=args.output_dir / f'shard{args.worker_index}'; out.mkdir(parents=True, exist_ok=True)
    if (out/'manifest.jsonl').exists():
        raise FileExistsError(f'Refusing to overwrite existing inference: {out}')
    device=set_device(resolve_device(f'npu:{args.worker_index}'))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    ns=argparse.Namespace(device=str(device), audio_codebook_size=4096 if args.backend=='s3_sense' else 8192,
        audio_token_rate=50.0 if args.backend=='s3_sense' else 1000.0/60.0,
        sample_rate=16000, s3tokenizer_download_root=None, s3tokenizer_model_name=None,
        longcat_root='/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/LongCat-Audio-Codec',
        longcat_encoder_config=None, longcat_encoder_ckpt='/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/LongCat-Audio-Codec/ckpts/LongCatAudioCodec_encoder.pt')
    tokenizer = build_s3_tokenizer_target(ns) if args.backend=='s3_sense' else build_longcat_semantic_target(ns)
    decoder=SenseFlowDecoder(fm_config_path=args.cfm_config, fm_ckpt_path=args.cfm_ckpt, device=device,
        nfe_step=8, cfg_strength=args.cfg_strength, cfg_null_mode=args.cfg_null_mode,
        seed=args.cfm_seed, sway_sampling_coef=-1.0,
        ode_method='euler', match_rms=True, vocoder_path=args.vocoder_path)
    from infer_clean_s3_cfm import check_module
    modules = [('cfm', decoder.fm_model), ('cfm_transformer', decoder.fm_model.transformer),
               ('bigvgan', decoder.vocoder)]
    if args.backend == 's3_sense':
        modules.insert(0, ('s3_encoder', tokenizer.model))
    for name, model in modules:
        check_module(name, model, device)
    print('GT_CONFIG', json.dumps(dict(device=str(device), cfm_checkpoint=str(args.cfm_ckpt),
          cfm_config=str(args.cfm_config), cfg_strength=args.cfg_strength,
          cfg_null_mode=args.cfg_null_mode, cfm_seed=args.cfm_seed, cfm_nfe=8,
          vocoder_path=str(args.vocoder_path), batch_size=1,
          noisy_normalization=args.noisy_normalization, output_peak_guard=False,
          match_rms=True, output_subtype='PCM_16')), flush=True)
    if args.mel_perturb == 'shuffle':
        decoder.condition_mel_transform = make_mel_shuffle_transform(
            int(args.mel_seed) + args.worker_index * 1_000_000
        )
    clean={x.stem:x for x in args.clean_dir.glob('fileid_*.*')}; inputs=sorted(args.input_dir.glob('fileid_*.*'))
    if args.file_ids:
        selected = set(args.file_ids)
        missing = selected - {x.stem for x in inputs}
        if missing:
            raise FileNotFoundError(f'Missing requested input IDs: {sorted(missing)}')
        inputs = [x for x in inputs if x.stem in selected]
    inputs=[x for i,x in enumerate(inputs) if i%args.workers==args.worker_index]
    manifest=(out/'manifest.jsonl').open('w'); started=time.monotonic(); rows=[]
    for j, noisy_path in enumerate(inputs,1):
        clean_path=clean.get(noisy_path.stem)
        if clean_path is None: raise FileNotFoundError(f'missing clean for {noisy_path.stem}')
        clean_w,sr=load_audio(str(clean_path)); noisy_w,nsr=load_audio(str(noisy_path))
        # CFM training loads clean audio at 24 kHz, peak-normalizes it, then
        # LongCat-resamples to 16 kHz.  Reproduce that order for oracle tokens.
        clean_w24 = _peak_normalize_waveform(
            _resample_waveform(convert_channels(clean_w,1), sr, 24000)
        )
        clean_w=_resample_waveform(clean_w24, 24000, 16000).flatten()
        noisy_w=_resample_waveform(convert_channels(noisy_w,1), nsr, 16000).flatten()
        if abs(clean_w.numel()-noisy_w.numel()) > 1:
            raise ValueError('Clean/noisy duration mismatch')
        # Offset by worker and file index so each shard has deterministic but
        # distinct perturbations without depending on scheduling order.
        oracle_seed = int(args.seed) + args.worker_index * 1_000_000 + j
        oracle=OracleTokens(tokenizer, clean_w, noisy_w.numel(),
                            perturb=args.token_perturb, seed=oracle_seed)
        backend=AudioBackend(name=args.backend, tokenizer=tokenizer, decoder=decoder,
            codebook_size=tokenizer.codebook_size, token_rate=tokenizer.token_rate)
        op=out/(noisy_path.stem+'.wav')
        with torch.inference_mode():
            info=enhance_one_file(str(noisy_path),str(op),audio_backend=backend,
                model=oracle,steps=2,temperature=0.0,source_sample_rate=16000,
                chunk_seconds=10.0,overlap_seconds=1.0,chunk_batch_size=1,variable_length=True,
                noisy_normalization=args.noisy_normalization,output_peak_guard=False)
        chunks=info.pop('token_chunks');info.pop('pred_token_ids',None)
        tp=out/(noisy_path.stem+'.tokens.json'); tp.write_text(json.dumps({'chunks':chunks,'clean_path':str(clean_path)}))
        row=dict(info, clean_path=str(clean_path), token_ids_path=str(tp),
                 semantic_source='clean_gt', token_perturb=args.token_perturb,
                 token_seed=oracle_seed, mel_perturb=args.mel_perturb,
                 mel_seed=args.mel_seed)
        rows.append(row); manifest.write(json.dumps(row)+'\n'); manifest.flush()
        if j==1 or j%20==0 or j==len(inputs):
            print('GT_PROGRESS', args.worker_index, j, len(inputs),
                  'token_perturb=', args.token_perturb, flush=True)
    manifest.close(); (out/'summary.json').write_text(json.dumps({
        'processed': len(rows), 'seconds': time.monotonic()-started,
        'backend': args.backend, 'token_perturb': args.token_perturb,
        'seed': args.seed, 'mel_perturb': args.mel_perturb,
        'mel_seed': args.mel_seed,
        'cfg_strength': args.cfg_strength, 'cfg_null_mode': args.cfg_null_mode,
        'cfm_seed': args.cfm_seed, 'cfm_nfe': 8,
        'noisy_normalization': args.noisy_normalization, 'output_peak_guard': False,
        'match_rms': True, 'output_subtype': 'PCM_16',
        'cfm_checkpoint': str(args.cfm_ckpt), 'cfm_config': str(args.cfm_config),
        'vocoder_path': str(args.vocoder_path), 'device': str(device),
        'file_ids': args.file_ids,
    }, indent=2))

if __name__=='__main__': main()
