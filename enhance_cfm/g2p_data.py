"""Whole-utterance cached phonemes + the same scene degradation as S3 CFM."""
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from online_degrade_pairs.audio_sources import _prepare_waveform
from online_degrade_pairs.audio_file_dataset import load_audio
from online_degrade_pairs.asset_sources import build_weighted_file_pool
from online_degrade_pairs.audio_degrader_v2 import AudioDegraderV2
from online_degrade_pairs.degradation_policy_v2 import DegradationPolicyV2
from .g2p_corpus import G2PRecords, validate_training_record
from .melo_phonemes import eligible_utterance, load_vocabulary


class G2PPairs:
    def __init__(self, config, stage):
        self.stage = stage
        self.audio_root = config['data']['training_audio_root']
        self.vocabulary = load_vocabulary(config['semantic_tokenizer']['vocabulary'])
        recipe = yaml.safe_load(Path(config['data']['recipe']).read_text())
        self.sources = [G2PRecords(s['filelist']) for s in recipe['clean_sources']]
        self.degrader = AudioDegraderV2(sample_rate=24000,
            policy=DegradationPolicyV2.from_yaml(config['stages'][stage-1]['degradation'],
                                                seed=config['seed'], deterministic=True),
            noise_pool=build_weighted_file_pool(recipe['noise_sources']),
            rir_pool=build_weighted_file_pool(recipe['rir_sources'], filter_rir_names=True))

    def __getitem__(self, ticket):
        source, index, seed, cursor = ticket
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.random.default_generator.manual_seed(seed)
        record = self.sources[source][index]
        validate_training_record(record, audio_root=self.audio_root, vocabulary=self.vocabulary)
        audio, sr = load_audio(record['audio_path'])
        duration = audio.shape[-1] / sr
        if not eligible_utterance(duration, record['text']):
            raise ValueError('Decoded G2P audio is not a complete 0.5..10s utterance; never crop')
        if abs(duration-record['decoded_duration']) > .002:
            raise ValueError('G2P audio duration changed after cache preparation')
        clean, metadata = _prepare_waveform(audio, sr, 24000, 1, normalize=True)
        if clean.shape[-1] > 240000:
            raise ValueError('Resampled whole utterance exceeds 10s; never crop')
        clean = clean.clamp(-1, 1)
        degraded, effects = self.degrader(clean, return_info=True,
            original_sample_rate=metadata['original_sample_rate'],
            sample_key=f'{seed}|{source}|{index}|{self.stage}')
        return dict(clean=clean.squeeze(0), degraded=degraded.squeeze(0),
            cursor=cursor, phonemes=record,
            metadata=dict(**metadata, path=record['audio_path'], id=record['id'],
                          language=record['language'], source_index=source, stage=self.stage,
                          draw_seed=seed, complete_utterance=True, crop_start=0,
                          phoneme_length=record['phoneme_length'], degradation=effects))
