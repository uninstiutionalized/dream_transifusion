"""Existing 24 kHz online pairs, selectable FP32 DSP, NPU frozen encoders."""
from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torchaudio.functional as AF
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from enhance_dream.condition_encoder import WhisperSemanticEncoder
from enhance_dream.sense_flow_decoder import _bootstrap_sense_inference_modules


_bootstrap_sense_inference_modules()


class WhisperCondition(WhisperSemanticEncoder):
    def __init__(self, hidden_size, whisper_path):
        super().__init__(hidden_size=hidden_size, whisper_path=whisper_path,
                         layer_weighting=True, dropout=0.0)

    def forward(self, mels, lengths):
        self.whisper.eval()
        rows = [None] * mels.shape[0]
        # Batch equal-length examples; do not let Whisper attend to right padding.
        grouped = {}
        for i, length in enumerate(lengths):
            grouped.setdefault(int(length), []).append(i)
        for length, indices in grouped.items():
            index = torch.tensor(indices, device=mels.device)
            with torch.no_grad():
                features = self._extract_features(mels[index, :, :length].to(self.whisper.conv1.weight.dtype))
            mixed = self.whisper.ln_post(self.layer_mix(features))
            projected = self.projector(mixed.float())
            for j, i in enumerate(indices):
                rows[i] = projected[j]
        padded = pad_sequence(rows, batch_first=True)
        sizes = torch.tensor([row.shape[0] for row in rows], device=padded.device)
        mask = torch.arange(padded.shape[1], device=padded.device)[None] < sizes[:, None]
        return padded, mask


class Frontend:
    """Explicit DSP placement; caches never move implicitly with DDP/model.to()."""
    def __init__(self, cfg, device, targets=True):
        import whisper
        from sense.model.modules import MelSpec
        self.device = torch.device(device)
        self.cfg = cfg
        self.spectral = None
        if cfg['data'].get('spectral_device', 'npu') == 'npu':
            if self.device.type != 'npu':
                raise ValueError('spectral_device=npu requires an NPU')
            from .spectral import SpectralFrontend
            self.spectral = SpectralFrontend(self.device)
        self.whisper_mel = whisper.log_mel_spectrogram
        self.mel = MelSpec(n_fft=1024, n_mel_channels=100, target_sample_rate=24000,
                           hop_length=256, win_length=1024, mel_spec_type='bigvgan').cpu().eval()
        self.s3 = None
        if targets:
            import s3tokenizer
            self.s3 = s3tokenizer.load_model('speech_tokenizer_v1',
                download_root=os.environ.get('TRANSFUSION_S3_PATH', cfg['s3_path'])).to(device).eval()
            self.s3.requires_grad_(False)
        self.last_devices = {}

    def transfer(self, tensor):
        return tensor.to(self.device)

    @torch.no_grad()
    def __call__(self, batch):
        import s3tokenizer
        if isinstance(batch, list):
            batch = {'degraded': pad_sequence([row['degraded'] for row in batch], batch_first=True),
                     'clean': pad_sequence([row['clean'] for row in batch], batch_first=True),
                     'valid_lengths': torch.tensor([row['clean'].numel() for row in batch])}
        wav = batch['degraded'].detach().float()
        if self.spectral is None:
            wav = wav.cpu()
        clean = batch.get('clean')
        if clean is not None:
            clean = clean.detach().float()
            if self.spectral is None:
                clean = clean.cpu()
        if wav.ndim == 3:
            wav = wav.mean(1)
            if clean is not None:
                clean = clean.mean(1)
        clean_ctc = (self.cfg['model'].get('semantic_architecture') == 'ctc_latent_cfm'
                     and self.cfg['model'].get('ctc_condition_source', 'noisy') == 'clean')
        if clean_ctc and (clean is None or clean.shape != wav.shape):
            raise ValueError('Clean CTC condition requires aligned clean and noisy waveforms')
        lengths = batch['valid_lengths'].cpu().long().tolist()
        whisper_mels, s3_mels, clean_mels, noisy_mels = [], [], [], []
        if self.spectral is not None:
            features = self.spectral(wav, clean, lengths)
            whisper_mels, noisy_mels = features['whisper'], features['noisy']
            if clean is not None:
                clean_mels = features['clean']
                if self.s3 is not None:
                    s3_mels = features['s3']
        for i, length in enumerate(lengths if self.spectral is None else []):
            source = wav[i, :length]
            # STFT reflection needs sufficient samples even for sub-20ms input.
            source = F.pad(source, (0, max(0, 1024 - length)))
            source16 = AF.resample(source, 24000, 16000)
            whisper_mels.append(self.whisper_mel(source16, n_mels=128))
            noisy_mels.append(self.mel(source[None])[0].transpose(0, 1))
            if clean is not None:
                target = F.pad(clean[i, :length], (0, max(0, 1024 - length)))
                clean_mels.append(self.mel(target[None])[0].transpose(0, 1))
                if self.s3 is not None:
                    target16 = AF.resample(target, 24000, 16000)
                    s3_mels.append(s3tokenizer.log_mel_spectrogram(target16, device='cpu'))
        result = {
            # NativeLatentCFM needs the same degraded waveform that produced
            # the Whisper condition. Keep it on the selected accelerator and
            # retain valid lengths so padded samples never enter the encoder.
            'source_audio': self.transfer(wav),
            'whisper_mel': self.transfer(pad_sequence([x.T for x in whisper_mels], batch_first=True).transpose(1, 2)),
            'whisper_lengths': [x.shape[-1] for x in whisper_mels],
            'noisy_mel': self.transfer(pad_sequence(noisy_mels, batch_first=True)),
            'mel_lengths': torch.tensor([x.shape[0] for x in noisy_mels], device=self.device),
            'token_caps': torch.tensor([max(8, math.ceil(n / 24000 * 50 * self.cfg['inference']['token_length_slack']) + 8)
                                        for n in lengths], device=self.device),
            'audio_seconds': sum(lengths) / 24000,
            'wave_lengths': lengths,
        }
        if clean is not None:
            if clean_ctc:
                result['clean_audio'] = self.transfer(clean)
            result['clean_mel'] = self.transfer(pad_sequence(clean_mels, batch_first=True))
            if self.s3 is not None:
                mel_batch, mel_lengths = s3tokenizer.padding(s3_mels)
                s3_input, s3_lengths = self.transfer(mel_batch), self.transfer(mel_lengths)
                # S3 v1 codes are discrete training targets.  The surrounding
                # trainer autocast context is useful for the trainable DLM/CFM,
                # but letting it reach the frozen quantizer makes tiny CPU/NPU
                # Mel differences flip hundreds of code ids.  Keep this target
                # encode in FP32 on both spectral placements; the measured cost
                # is small compared with the model step and restores frontend
                # parity (the FP32 CPU/NPU probe differs by only one code).
                with torch.autocast(device_type=s3_input.device.type, enabled=False):
                    codes, code_lengths = self.s3.quantize(s3_input.float(), s3_lengths)
                result['codes'], result['code_lengths'] = codes.long().clone(), code_lengths.long().clone()
        self.last_devices = {'spectral_dsp': 'cpu' if self.spectral is None else str(self.device),
                             'spectral_dtype': 'torch.float32',
                             'whisper_features': str(result['whisper_mel'].device),
                             'noisy_mel': str(result['noisy_mel'].device),
                             's3_model': None if self.s3 is None else str(next(self.s3.parameters()).device)}
        if clean is not None and self.s3 is not None:
            self.last_devices.update(s3_input=str(s3_input.device), s3_output=str(codes.device),
                                     s3_input_dtype=str(s3_input.dtype))
        return result


def create_loader(cfg, *, num_processes=1, rank=0, cursor=(0, 0), stress=False):
    """Already sharded effective batches. Never pass through Accelerate's loader sharding."""
    import yaml
    from enhance_cfm.data import Pairs, collate_pairs, worker_init
    from .batching import EffectiveFrameSampler, load_duration_tables
    data = cfg['data']
    if data['loader'] != 'frame_pairs' or data['batching'] != 'dynamic_frames':
        raise ValueError('Fixed-item training loaders were removed; use a dynamic_frames stage config')
    spec = cfg['batch']
    recipe = yaml.safe_load(Path(data['config']).read_text())
    durations = load_duration_tables(data['duration_index'], recipe['clean_sources'])
    dataset = Pairs({'seed': cfg['seed'], 'data': {'recipe': data['config']},
                     'batch': spec, 'stages': [{'degradation': data['degradation']}] * 2},
                    max(1, cfg['training_stage']))
    if any(len(table) != len(source) for table, source in zip(durations, dataset.sources)):
        raise ValueError('Clean source length differs from duration table')
    sampler = EffectiveFrameSampler(durations, [s['weight'] for s in recipe['clean_sources']],
        frame_budget=spec['frames_per_rank'], max_samples=spec['max_samples'],
        max_seconds=spec['max_seconds'], reference_world_size=spec['reference_world_size'],
        world_size=num_processes, rank=rank, window_samples=spec['window_samples'],
        seed=cfg['seed'], cursor=cursor, stress=stress)
    workers = data['num_workers']
    kwargs = {'multiprocessing_context': 'spawn', 'persistent_workers': True,
              'prefetch_factor': 1} if workers else {}
    return torch.utils.data.DataLoader(dataset, batch_sampler=sampler,
        collate_fn=collate_pairs, num_workers=workers, worker_init_fn=worker_init,
        generator=torch.Generator().manual_seed(cfg['seed'] + rank), **kwargs)


def fixture_batches(cfg, durations=(2, 5, 10), count=2):
    """Deterministic real training recordings for validation/performance, no eval data."""
    import json
    import soundfile as sf
    import yaml
    data = yaml.safe_load(Path(cfg['data']['config']).read_text())
    source = next(x for x in data['clean_sources'] if x.get('filelist'))
    manifest = json.loads(Path(source['filelist']).read_text())
    manifest_root = Path(manifest.get('root', data.get('root', '.'))) if isinstance(manifest, dict) else Path(data['root'])
    if isinstance(manifest, dict) and manifest.get('format') == 'packed_paths_v1':
        from online_degrade_pairs.packed_paths import PackedRelativePaths
        manifest = PackedRelativePaths(source['filelist'])
    elif isinstance(manifest, dict):
        manifest = manifest.get('files', manifest.get('paths'))
    rows = []
    for item in manifest:
        filename = item if isinstance(item, str) else item['path']
        filename = str(Path(filename) if Path(filename).is_absolute() else manifest_root / filename)
        info = sf.info(filename)
        if info.duration >= max(durations):
            audio, sr = sf.read(filename, dtype='float32', always_2d=True)
            tensor = torch.from_numpy(audio.T.copy()).mean(0)
            if sr != 24000:
                tensor = AF.resample(tensor, sr, 24000)
            rows.append((filename, tensor))
        if len(rows) >= count:
            break
    if not rows:
        raise ValueError('No real training fixture of sufficient length')
    result = []
    for duration in durations:
        clean = torch.stack([rows[i % len(rows)][1][:int(duration * 24000)] for i in range(count)])
        rng = torch.Generator().manual_seed(cfg['seed'] + int(duration * 100))
        sigma = clean.square().mean(-1, keepdim=True).sqrt() * 0.31622777
        noisy = clean + torch.randn(clean.shape, generator=rng) * sigma
        result.append({'clean': clean, 'degraded': noisy,
                       'valid_lengths': torch.full((count,), clean.shape[-1]),
                       'sources': [rows[i % len(rows)][0] for i in range(count)],
                       'degradation': 'fixed additive Gaussian noise, 10 dB SNR'})
    return result
