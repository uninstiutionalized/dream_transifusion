"""Frame budgets, equivalent physical worlds, and original batch boundaries."""
import json
import math
import pickle
import struct
import tempfile
import unittest
from collections import Counter
from itertools import islice
from pathlib import Path

from enhance_transfusion.frame_sampler import FrameSampler
from enhance_transfusion.batching import EffectiveFrameSampler, PackedDurations, load_duration_tables, reference_batch_slices
from enhance_transfusion.config import load_config, validate_training_resume


class DurationBatchingTests(unittest.TestCase):
    def sampler(self, world=8, rank=0, **kwargs):
        return EffectiveFrameSampler([[.5, 3., 7.]*100, [2., 5.]*100, [12., 30.]*100],
            [.7, .2, .1], frame_budget=76800, max_samples=128, max_seconds=30,
            reference_world_size=8, world_size=world, rank=rank, window_samples=8192, **kwargs)

    def test_same_effective_draws_four_and_eight(self):
        eight = [iter(self.sampler(8, r)) for r in range(8)]
        four = [iter(self.sampler(4, r)) for r in range(4)]
        sizes = set()
        for _ in range(30):
            full = [next(it) for it in eight]
            accumulated = [next(it) for it in four]
            sizes.add(len(full[0]))
            self.assertEqual(len({len(b) for b in full}), 1)
            for rank in range(4):
                self.assertEqual(accumulated[rank], full[rank] + full[rank+4])
            self.assertEqual(Counter(t for b in full for t in b),
                             Counter(t for b in accumulated for t in b))
        self.assertGreater(len(sizes), 1)

    def test_matches_cfm_sampler_and_consumed_cursor(self):
        sampler = self.sampler()
        expected = FrameSampler(sampler.samplers[0].durations, [.7,.2,.1],
            frame_budget=76800, max_samples=128, max_seconds=30, world_size=8,
            rank=0, window_samples=8192)
        stream = iter(sampler)
        for wanted in islice(expected, 7):
            self.assertEqual(next(stream), wanted)
        cursor = wanted[0][-1]
        # Prefetch may dispatch future draws, but checkpoint uses the consumed cursor.
        upcoming = [next(stream) for _ in range(4)]
        self.assertEqual(list(islice(self.sampler(cursor=cursor), 4)), upcoming)

    def test_caps_and_language_distribution(self):
        sampler = self.sampler().samplers[0]
        counts = Counter()
        for window in range(10):
            batches = sampler.window(window)
            for batch in batches:
                self.assertLessEqual(len(batch)//8, 128)
                self.assertLessEqual(max(r[0] for r in batch)*len(batch)//8, 76800)
                counts.update(row[1] for row in batch)
        for source, prob in enumerate((.7,.2,.1)):
            self.assertLess(abs(counts[source]/sum(counts.values())-prob), .01)

    def test_original_batches_are_not_subdivided(self):
        eight = [iter(self.sampler(8, r)) for r in range(8)]
        four = [iter(self.sampler(4, r)) for r in range(4)]
        for _ in range(20):
            expected = [next(it) for it in eight]
            for rank, stream in enumerate(four):
                raw = next(stream)
                slices = reference_batch_slices(len(raw), 2, 1, frame_budget=76800)
                self.assertEqual([raw[a:b] for a,b in slices], [expected[rank], expected[rank+4]])
        self.assertEqual(reference_batch_slices(40, 1, 938, frame_budget=38400), [(0,40)])
        # Over-budget batches must fail rather than silently split into more passes.
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            reference_batch_slices(82, 2, 938, frame_budget=38400)
        with self.assertRaisesRegex(ValueError, 'equal'):
            reference_batch_slices(81, 2, 938, frame_budget=38400)

    def test_ten_second_config_and_sampler(self):
        cfg = load_config('configs/transfusion/qwen3_06b_prefix_10s_stage1.yaml')
        self.assertEqual(cfg['batch']['max_seconds'], 10)
        self.assertEqual(cfg['batch']['frames_per_rank'], 38400)
        self.assertEqual(cfg['batch']['micro_frames'], 0)
        sampler = FrameSampler([[.5, 7., 30.]*100], [1], frame_budget=38400,
            max_samples=128, max_seconds=10, world_size=8, window_samples=8192)
        for rows in sampler.window(0):
            self.assertLessEqual(max(r[0] for r in rows), 938)
            self.assertLessEqual(max(r[0] for r in rows)*len(rows)//8, 38400)
        second = load_config('configs/transfusion/qwen3_06b_prefix_10s_stage2.yaml')
        validate_training_resume(second, cfg, cfg['optim']['max_updates'])

    def test_packed_duration_validation_and_pickle(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'duration.f32le'
            p.write_bytes(struct.pack('<fff', .5, 7.5, 30))
            durations = PackedDurations(p, 3)
            self.assertEqual([durations[i] for i in range(3)], [.5, 7.5, 30])
            encoded = pickle.dumps(durations)
            self.assertLess(len(encoded), 1024)
            self.assertEqual(pickle.loads(encoded)[2], 30)
            with self.assertRaises(ValueError):
                PackedDurations(p, 4)
            with self.assertRaises(IndexError):
                durations[-1]
            descriptor = Path(directory) / 'paths.json'
            descriptor.write_text(json.dumps(dict(format='packed_paths_v1', num_files=3, source_sha256='before')))
            index = Path(directory) / 'index.json'
            index.write_text(json.dumps(dict(format='ordered_durations_f32le_v1', sources=[dict(
                name='a', num_files=3, filelist=str(descriptor), source_sha256='before', durations_f32le=str(p))])))
            specs = [dict(name='a', filelist=str(descriptor))]
            self.assertEqual(load_duration_tables(index, specs)[0][1], 7.5)
            descriptor.write_text(json.dumps(dict(format='packed_paths_v1', num_files=3, source_sha256='changed')))
            with self.assertRaisesRegex(ValueError, 'no longer matches'):
                load_duration_tables(index, specs)


    def test_config_entries_and_resume(self):
        for variant in ('', '_no_noisy'):
            first = load_config(f'configs/transfusion/qwen3_06b_prefix_10s{variant}_stage1.yaml')
            second = load_config(f'configs/transfusion/qwen3_06b_prefix_10s{variant}_stage2.yaml')
            self.assertEqual(first['data']['batching'], 'dynamic_frames')
            self.assertEqual(first['conditioning'], dict(pred_condition_prob=0., cond_drop_prob=.2))
            self.assertEqual(first['model']['semantic_mode'], 'full')
            self.assertEqual(first['model']['acoustic_mode'], 'full')
            validate_training_resume(second, first, 100000)


if __name__ == '__main__':
    unittest.main()
