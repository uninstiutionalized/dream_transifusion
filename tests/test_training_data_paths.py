"""Training adapters must reject missing migrated corpora before model loading."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from online_degrade_pairs.asset_sources import build_weighted_file_pool
from online_degrade_pairs.audio_sources import FileListSource
from online_degrade_pairs.filelist_manifest import FileListManifest
from online_degrade_pairs.pair_collator import _make_dataloader


class TrainingDataPathsTests(unittest.TestCase):
    def test_npu_workers_use_spawn(self):
        with patch.object(torch, "npu", SimpleNamespace(is_available=lambda: True), create=True):
            with patch("online_degrade_pairs.pair_collator.DataLoader") as loader:
                _make_dataloader([], batch_size=1, shuffle=False, num_workers=2, pin_memory=False,
                                 drop_last=False, collate_fn=None, prefetch_factor=2)
                self.assertEqual(loader.call_args.kwargs["multiprocessing_context"], "spawn")

    def test_zero_workers_do_not_set_multiprocessing_context(self):
        with patch("online_degrade_pairs.pair_collator.DataLoader") as loader:
            _make_dataloader([], batch_size=1, shuffle=False, num_workers=0, pin_memory=False,
                             drop_last=False, collate_fn=None, prefetch_factor=2)
            self.assertNotIn("multiprocessing_context", loader.call_args.kwargs)

    def test_non_npu_workers_keep_existing_context(self):
        with patch.object(torch, "npu", SimpleNamespace(is_available=lambda: False), create=True):
            with patch("online_degrade_pairs.pair_collator.DataLoader") as loader:
                _make_dataloader([], batch_size=1, shuffle=False, num_workers=2, pin_memory=False,
                                 drop_last=False, collate_fn=None, prefetch_factor=2)
                self.assertNotIn("multiprocessing_context", loader.call_args.kwargs)

    def test_absent_corpus_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = FileListManifest("missing-corpus", Path(directory) / "missing", ["a.wav"])
            with self.assertRaisesRegex(FileNotFoundError, "missing-corpus.*not ready"):
                manifest.validate_sample_paths("train.json")

    def test_partial_corpus_is_not_silently_filtered(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.wav").write_bytes(b"fixture")
            manifest = FileListManifest("partial", root, ["a.wav", "b.wav", "c.wav"])
            with self.assertRaisesRegex(FileNotFoundError, "2/3 sampled"):
                manifest.validate_sample_paths("train.json")
            self.assertEqual(len(manifest), 3)

    def test_absolute_entries_do_not_require_unused_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "a.wav"
            audio.write_bytes(b"fixture")
            manifest = FileListManifest("absolute", root / "unused", [str(audio)])
            manifest.validate_sample_paths("train.json")

    def test_valid_relative_entries_keep_their_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = ["b.wav", "a.wav"]
            for name in files:
                (root / name).write_bytes(b"fixture")
            manifest = FileListManifest("relative", root, files)
            manifest.validate_sample_paths("train.json")
            self.assertEqual(manifest.files, files)

    def test_training_adapters_fail_before_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "manifest.json"
            path.write_text(json.dumps({"name": "missing", "root": str(root), "files": ["a.wav"]}))
            with self.assertRaises(FileNotFoundError):
                FileListSource(name="missing", filelist=path, weight=1, sample_rate=16000, sample_size=16000)
            with self.assertRaises(FileNotFoundError):
                build_weighted_file_pool([{"name": "missing", "type": "filelist", "filelist": str(path)}])


if __name__ == "__main__":
    unittest.main()
