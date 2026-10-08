"""Exact selected files through the existing mixed-rate and scene-based pipeline."""
import random
import numpy as np
import torch
import yaml
from pathlib import Path
from online_degrade_pairs.audio_sources import build_clean_source
from online_degrade_pairs.asset_sources import build_weighted_file_pool
from online_degrade_pairs.audio_degrader_v2 import AudioDegraderV2
from online_degrade_pairs.degradation_policy_v2 import DegradationPolicyV2


class Pairs:
    def __init__(self, config, stage):
        self.stage = stage
        recipe = yaml.safe_load(Path(config['data']['recipe']).read_text())
        self.sources = [build_clean_source(s, sample_rate=24000,
            sample_size=round(config['batch']['max_seconds'] * 24000), audio_channels=1,
            variable_length=True, random_crop=True) for s in recipe['clean_sources']]
        # Cheap readiness check, matching the reference without changing old
        # loaders' behavior. Never filter missing files or redraw replacements.
        for source in self.sources:
            manifest = getattr(source, 'manifest', None)
            if manifest is not None:
                for index in {0, len(manifest) // 2, len(manifest) - 1}:
                    path = manifest.resolve(index)
                    if not path.is_file():
                        raise FileNotFoundError(f'Missing audio in {source.name}: {path}')
        self.degrader = AudioDegraderV2(sample_rate=24000,
            policy=DegradationPolicyV2.from_yaml(config['stages'][stage-1]['degradation'],
                                                seed=config['seed'], deterministic=True),
            noise_pool=build_weighted_file_pool(recipe['noise_sources']),
            rir_pool=build_weighted_file_pool(recipe['rir_sources'], filter_rir_names=True))

    def __getitem__(self, ticket):
        source, index, seed, cursor = ticket
        # Worker scheduling/prefetch does not change crop, effects, or effect randomness.
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.random.default_generator.manual_seed(seed)
        row = self.sources[source][index]
        clean = row['clean']
        # Variable-length waveforms carry their valid length directly. Keep the
        # scalar valid_length in traces, not the dense per-sample CPU mask.
        metadata = {k: v for k, v in row['metadata'].items() if k != 'padding_mask'}
        degraded, effects = self.degrader(clean, return_info=True,
            original_sample_rate=metadata.get('original_sample_rate'),
            sample_key=f'{seed}|{source}|{index}|{self.stage}')
        return dict(clean=clean.squeeze(0), degraded=degraded.squeeze(0),
            cursor=cursor, metadata=dict(**metadata, stage=self.stage, draw_seed=seed,
                                        source_index=source, degradation=effects))


def collate_pairs(rows):
    return rows


def worker_init(worker):
    torch.set_num_threads(1)
