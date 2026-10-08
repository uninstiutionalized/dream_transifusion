import torch

from train import compute_loss_and_metrics


class DummyCodec:
    device = torch.device("cpu")
    sample_rate = 8000

    @staticmethod
    def encode_wav(audio):
        return torch.zeros((audio.shape[0], 4), dtype=torch.long)


class DummyModel:
    def __call__(self, **kwargs):
        return torch.tensor(2.0, requires_grad=True), {
            "token_acc": 0.25,
            "top5_acc": 0.5,
            "prediction_mode_fraction": 0.4,
            "masked_tokens": 8,
            "nonfinite_logits": 0,
            "per_sample_loss": [1.0, 3.0],
        }


def test_loss_breakdown_uses_per_sample_degradation_metadata():
    batch = {
        "clean": torch.zeros(2, 1, 80),
        "degraded": torch.zeros(2, 1, 80),
        "prompt": ["", ""],
        "degrade_info": [
            {"applied": []},
            {"applied": ["codec", "microphone"]},
        ],
    }
    loss, metrics = compute_loss_and_metrics(
        batch=batch,
        codec=DummyCodec(),
        model=DummyModel(),
        device=torch.device("cpu"),
        source_sample_rate=8000,
        mask_ratio_min=0.5,
        mask_ratio_max=0.5,
        mask_full_prob=1.0,
        mask_schedule="uniform",
        mask_pattern="random",
        span_mask_min=1,
        span_mask_max=2,
    )

    assert loss.item() == 2.0
    assert metrics["ce_full_mask"] == 2.0
    assert metrics["ce_clean_like"] == 1.0
    assert metrics["ce_degraded"] == 3.0
    assert metrics["ce_codec"] == 3.0
    assert metrics["ce_microphone"] == 3.0
    assert "ce_packet_loss" not in metrics
