"""NPU spectral frontends must match CPU without complex-magnitude NPU ops."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import torch
from torch import nn

from enhance_dream.condition_encoder import MelAcousticEncoder, WhisperSemanticEncoder
from enhance_dream.device import npu_available
from enhance_dream.s3tokenizer_target import S3TokenizerTarget


class DummyWhisper(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(128, 8, 3, padding=1)
        self.conv2 = nn.Conv1d(8, 8, 3, stride=2, padding=1)
        self.blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.register_buffer("positional_embedding", torch.zeros(1500, 8))
        self.ln_post = nn.LayerNorm(8)


class DummyS3(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))

    def quantize(self, mel, lengths):
        self.seen_device = mel.device.type
        self.seen_mel = mel.cpu()
        return torch.zeros(mel.shape[0], 1, dtype=torch.long, device=mel.device), torch.ones_like(lengths)


@unittest.skipUnless(npu_available(), "Ascend runtime required")
class AscendSpectralFrontendTests(unittest.TestCase):
    def test_mel_matches_cpu_and_keeps_projector_gradients(self):
        reference = MelAcousticEncoder(hidden_size=8, n_mels=16, d_model=16)
        model = deepcopy(reference).to("npu")
        audio = torch.randn(2, 1, 16000)
        expected = reference(audio, sample_rate=24000)
        output = model(audio.to("npu"), sample_rate=24000)
        # The NPU convolution/LayerNorm path introduces a sub-4e-4 FP32
        # rounding difference after the frontend; the Mel itself is checked
        # at 2e-3/2e-4 in the dedicated parity smoke.
        torch.testing.assert_close(output.cpu(), expected, atol=4e-4, rtol=4e-4)
        output.square().mean().backward()
        self.assertIsNotNone(model.projector[1].weight.grad)
        self.assertTrue(bool(torch.isfinite(model.projector[1].weight.grad).all()))
        self.assertNotIn("_cpu_mel", model._modules)

    def test_whisper_frontend_runs_on_cpu_encoder_on_npu(self):
        import whisper

        frontend = whisper.log_mel_spectrogram
        with patch("enhance_dream.condition_encoder._load_openai_whisper_encoder", return_value=(DummyWhisper(), frontend)):
            reference = WhisperSemanticEncoder(hidden_size=8, whisper_path="fixture", layer_weighting=True)
        model = deepcopy(reference).to("npu")
        audio = torch.randn(1, 1, 16000)
        expected = reference(audio, sample_rate=16000)
        output = model(audio.to("npu"), sample_rate=16000)
        torch.testing.assert_close(output.cpu(), expected, atol=2e-4, rtol=2e-4)
        output.square().mean().backward()
        self.assertIsNotNone(model.layer_mix.logits.grad)
        self.assertEqual(next(model.whisper.parameters()).device.type, "npu")

    def test_s3_frontend_stays_on_npu(self):
        import s3tokenizer

        model = DummyS3()
        target = S3TokenizerTarget(model=model, device="npu", sample_rate=16000)
        with patch("s3tokenizer.log_mel_spectrogram") as observed:
            codes, _ = target.encode_wav_with_lengths(torch.randn(1, 16000, device="npu"))
        observed.assert_not_called()
        self.assertEqual(model.seen_device, "npu")
        self.assertEqual(codes.device.type, "npu")
        self.assertTrue(bool(torch.isfinite(model.seen_mel).all()))


if __name__ == "__main__":
    unittest.main()
