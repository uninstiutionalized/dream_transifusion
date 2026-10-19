"""Fail before allocating NPUs if oracle references are missing or mispaired."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.infer_clean_s3_cfm import paired_files


class CleanS3PairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.noisy = Path(self.temp.name) / "noisy"
        self.clean = Path(self.temp.name) / "clean"
        self.noisy.mkdir()
        self.clean.mkdir()
        sf.write(self.noisy / "fileid_0.flac", np.zeros(16000), 16000)
        sf.write(self.clean / "fileid_0.flac", np.ones(24000) * 0.01, 24000)

    def test_aligned_different_sample_rates(self):
        rows = paired_files(self.noisy, self.clean, 1)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["noisy_sr"], rows[0]["clean_sr"]), (16000, 24000))

    def test_noisy_cannot_be_used_as_clean(self):
        with self.assertRaisesRegex(ValueError, "same file"):
            paired_files(self.noisy, self.noisy, 1)

    def test_wrong_reference_id(self):
        (self.clean / "fileid_0.flac").rename(self.clean / "fileid_1.flac")
        with self.assertRaisesRegex(ValueError, "Pair mismatch"):
            paired_files(self.noisy, self.clean, 1)

    def test_unaligned_duration(self):
        sf.write(self.clean / "fileid_0.flac", np.zeros(24000 * 2), 24000)
        with self.assertRaisesRegex(ValueError, "Unaligned durations"):
            paired_files(self.noisy, self.clean, 1)

    def test_duplicate_reference(self):
        sf.write(self.clean / "fileid_0.wav", np.zeros(24000), 24000)
        with self.assertRaisesRegex(ValueError, "Duplicate audio ID"):
            paired_files(self.noisy, self.clean, 1)


if __name__ == "__main__":
    unittest.main()
