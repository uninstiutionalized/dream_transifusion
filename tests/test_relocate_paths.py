"""Regression checks for the server path migration (no accelerator required)."""

import json
import unittest

from scripts.relocate_paths import (
    CKPT_ROOT,
    CODE_ROOT,
    DATA_ROOT,
    LEGACY_DATA_ROOT,
    OLD_ACCOUNT,
    REPO_ROOT,
    relocate_json_text,
    relocate_value,
)


class RelocatePathsTests(unittest.TestCase):
    def test_dataset_split_is_preserved(self):
        source = f"{OLD_ACCOUNT}/datasets/MLS/mls_german/train/audio/1/2/1_2_3.flac"
        self.assertEqual(relocate_value(source), str(DATA_ROOT / "MLS/mls_german/train/audio/1/2/1_2_3.flac"))

    def test_incorrect_local_training_root_is_repaired(self):
        source = str(LEGACY_DATA_ROOT / "LibriTTS-R/train-clean-100/a.wav")
        self.assertEqual(relocate_value(source), str(DATA_ROOT / "LibriTTS-R/train-clean-100/a.wav"))

    def test_unlisted_benchmark_path_is_preserved(self):
        source = str(LEGACY_DATA_ROOT / "VoiceBench/results.json")
        self.assertEqual(relocate_value(source), source)

    def test_specific_weight_prefix_precedes_code_root(self):
        source = f"{OLD_ACCOUNT}/remote/code/SenSE/ckpts/SenSE_Base/SenSE_CFM.safetensors"
        self.assertEqual(relocate_value(source), str(CKPT_ROOT / "SenSE/SenSE_Base/SenSE_CFM.safetensors"))
        self.assertEqual(relocate_value(f"{OLD_ACCOUNT}/remote/code/SenSE"), str(CODE_ROOT / "gse_baseline/SenSE"))
        self.assertEqual(relocate_value(f"{OLD_ACCOUNT}/remote/code/unipase"), str(CODE_ROOT / "gse_baseline/unipase"))

    def test_local_and_source_server_weight_paths(self):
        for source in (
            "ckpts/whisper/large-v3.pt",
            str(REPO_ROOT / "ckpts/whisper/large-v3.pt"),
            f"{OLD_ACCOUNT}/remote/code/dream-gsr/ckpts/whisper/large-v3.pt",
        ):
            self.assertEqual(relocate_value(source), str(CKPT_ROOT / "whisper/large-v3.pt"))

    def test_json_preserves_transcript_and_formatting(self):
        source = '{ "path": "%s/datasets/expresso/read/a.wav", "duration": 2.500, "text_written": "Why?", "relative_path": "read/a.wav" }\n' % OLD_ACCOUNT
        result = relocate_json_text(source)
        self.assertEqual(result, source.replace(f"{OLD_ACCOUNT}/datasets", str(DATA_ROOT)))
        self.assertEqual(json.loads(result)["text_written"], "Why?")

    def test_token_list_and_non_paths_are_not_changed(self):
        payload = {"token_list": [".", "..", "<asr>"], "language": "de", "weight": 1.5}
        self.assertEqual(relocate_value(payload), payload)

    def test_relocation_is_idempotent(self):
        source = {"dream_path": "Dream-org/Dream-v0-Instruct-7B", "root": f"{OLD_ACCOUNT}/datasets/expresso"}
        relocated = relocate_value(source)
        self.assertEqual(relocate_value(relocated), relocated)


if __name__ == "__main__":
    unittest.main()
