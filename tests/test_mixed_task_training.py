import random

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from online_degrade_pairs.mixed_task_dataset import MixedTaskDataset
from online_degrade_pairs.pair_collator import MixedTaskCollator
from train import _build_parser, _load_config_defaults, compute_loss_and_metrics


class _BucketDataset(Dataset):
    def __init__(self, task, boundaries, weights):
        self.task = task
        self.bucket_boundaries_sec = boundaries
        self.bucket_weights = weights

    def __len__(self):
        return 100

    def __getitem__(self, index):
        return {"task": self.task, "metadata": {"length_bucket": int(index)}}

    def summary(self):
        return [{"name": self.task}]


def test_mixed_dataset_preserves_task_marginal_with_extra_asr_bucket():
    se = _BucketDataset("se", [3.0, 10.0], [6.0, 4.0])
    asr = _BucketDataset("asr", [3.0, 10.0, 15.0], [1.0, 2.0, 7.0])
    mixed = MixedTaskDataset(
        se,
        asr,
        asr_probability=0.25,
        samples_per_epoch=100,
        length_bucketing=True,
    )

    assert abs(sum(mixed.bucket_weights) - 1.0) < 1e-8
    recovered_asr_probability = sum(
        bucket * conditional
        for bucket, conditional in zip(
            mixed.bucket_weights, mixed.asr_probability_by_bucket
        )
    )
    assert abs(recovered_asr_probability - 0.25) < 1e-8
    assert mixed.asr_probability_by_bucket[-1] == 1.0
    assert mixed[2]["task"] == "asr"


class _CountingDegrader:
    def __init__(self):
        self.calls = 0

    def __call__(self, clean, **kwargs):
        self.calls += 1
        return clean + 0.25, {"applied": ["noise"]}


def test_mixed_collator_bypasses_gigaspeech_style_none_degradation():
    degrader = _CountingDegrader()
    collator = MixedTaskCollator(degrader, se_prompt_sampler=None)
    asr_audio = torch.linspace(-0.5, 0.5, 12).unsqueeze(0)
    batch = collator(
        [
            {
                "task": "asr",
                "clean": asr_audio,
                "transcript": "hello world",
                "prompt": "transcribe in lowercase",
                "metadata": {"degradation_mode": "none", "source_name": "gigaspeech"},
            },
            {
                "task": "se",
                "clean": torch.zeros(1, 8),
                "metadata": {"source_name": "clean"},
            },
        ]
    )

    assert degrader.calls == 1
    torch.testing.assert_close(batch["degraded"][0, :, :12], asr_audio)
    assert batch["degrade_info"][0]["bypassed"] is True
    assert batch["degrade_info"][0]["applied"] == []
    assert batch["degrade_info"][1]["applied"] == ["noise"]
    assert batch["valid_lengths"].tolist() == [12, 8]
    assert batch["transcript"] == ["hello world", ""]


class _FakeCodec:
    sample_rate = 100
    device = torch.device("cpu")

    def __init__(self):
        self.encoded_batch_sizes = []

    def encode_wav_with_lengths(self, audio, *, sample_rate, valid_lengths):
        self.encoded_batch_sizes.append(audio.shape[0])
        return torch.zeros(audio.shape[0], 3, dtype=torch.long), torch.full(
            (audio.shape[0],), 3, dtype=torch.long
        )


class _CapturingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.kwargs = None

    def forward(self, **kwargs):
        self.kwargs = kwargs
        return self.weight.square(), {
            "task": "mixed",
            "token_acc": 0.4,
            "top5_acc": 0.8,
            "prediction_mode_fraction": 0.2,
            "masked_tokens": 9.0,
            "nonfinite_logits": 0.0,
            "per_sample_loss": [1.0, 1.2, 0.8],
            "se_loss": 1.1,
            "asr_loss": 0.8,
            "se_token_acc": 0.3,
            "asr_token_acc": 0.6,
            "se_top5_acc": 0.7,
            "asr_top5_acc": 1.0,
        }


def test_compute_loss_splits_tasks_and_skips_codec_for_asr():
    random.seed(0)
    codec = _FakeCodec()
    model = _CapturingModel()
    batch = {
        "clean": torch.randn(3, 1, 20),
        "degraded": torch.randn(3, 1, 20),
        "valid_lengths": torch.tensor([15, 20, 10]),
        "task": ["se", "asr", "se"],
        "transcript": ["", "recognized text", ""],
        "prompt": ["restore", "transcribe", "restore"],
        "degrade_info": [
            {"applied": ["noise"]},
            {"applied": []},
            {"applied": ["reverb"]},
        ],
    }
    loss, metrics = compute_loss_and_metrics(
        batch=batch,
        codec=codec,
        model=model,
        device=torch.device("cpu"),
        source_sample_rate=100,
        mask_ratio_min=0.5,
        mask_ratio_max=0.5,
        mask_full_prob=0.0,
        mask_schedule="uniform",
        mask_pattern="random",
        span_mask_min=1,
        span_mask_max=2,
        asr_mask_ratio=1.0,
    )

    assert torch.isfinite(loss)
    assert codec.encoded_batch_sizes == [2]
    assert model.kwargs["task"] == "mixed"
    assert model.kwargs["se_batch"]["source_audio"].shape[0] == 2
    assert model.kwargs["asr_batch"]["source_audio"].shape[0] == 1
    assert model.kwargs["asr_batch"]["transcripts"] == ["recognized text"]
    assert model.kwargs["asr_batch"]["mask_ratio"] == 1.0
    assert metrics["task/asr_frac"] == 1 / 3
    assert metrics["ce_asr"] == 0.8
    assert metrics["ce_se"] == 1.1


def test_stage_asr_config_inherits_se_sources_and_gigaspeech_policy():
    defaults = _load_config_defaults(
        "configs/train_varlen_s3_sense_v2_stage1_asr.yaml",
        _build_parser(),
    )
    assert defaults["asr_probability"] == 0.2
    assert defaults["seconds"] == 10
    assert defaults["asr_max_seconds"] == 15
    assert len(defaults["clean_sources"]) > 0
    assert len(defaults["asr_sources"]) == 14
    clean_weights = {
        source["name"]: float(source["weight"])
        for source in defaults["clean_sources"]
    }
    total_clean_weight = sum(clean_weights.values())
    mls_names = {
        "mls_german",
        "mls_dutch",
        "mls_french",
        "mls_spanish",
        "mls_italian",
        "mls_portuguese",
        "mls_polish",
    }
    assert clean_weights["aishell3"] / total_clean_weight == pytest.approx(1 / 9)
    assert sum(clean_weights[name] for name in mls_names) / total_clean_weight == pytest.approx(
        2 / 9
    )
    assert (
        sum(
            weight
            for name, weight in clean_weights.items()
            if name != "aishell3" and name not in mls_names
        )
        / total_clean_weight
        == pytest.approx(6 / 9)
    )
    asr_weights = {
        source["name"]: float(source["weight"])
        for source in defaults["asr_sources"]
    }
    english_asr_names = {
        "common_voice_en",
        "libritts_r",
        "vctk",
        "expresso",
        "gigaspeech_xs",
    }
    chinese_asr_names = {"aishell3", "esd"}
    total_asr_weight = sum(asr_weights.values())
    assert (
        sum(asr_weights[name] for name in english_asr_names) / total_asr_weight
        == pytest.approx(0.4)
    )
    assert (
        sum(asr_weights[name] for name in mls_names) / total_asr_weight
        == pytest.approx(0.4)
    )
    chinese_asr_weight = sum(asr_weights[name] for name in chinese_asr_names)
    assert chinese_asr_weight / total_asr_weight == pytest.approx(0.2)
    assert asr_weights["aishell3"] / chinese_asr_weight == pytest.approx(
        4 / 5
    )
    gigaspeech = next(
        source for source in defaults["asr_sources"] if source["name"] == "gigaspeech_xs"
    )
    assert gigaspeech["degradation_mode"] == "none"
