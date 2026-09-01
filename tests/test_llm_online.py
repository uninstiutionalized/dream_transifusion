from pathlib import Path

import torch
from torch import nn
from omegaconf import OmegaConf

from sense.model.llm_online_batch import LLMOnlineBatchProcessor
from sense.model.trainer_llm import Trainer_LLM


class FakeAccelerator:
    is_main_process = False

    @staticmethod
    def wait_for_everyone():
        pass

    @staticmethod
    def unwrap_model(module):
        return module


class FakeMainAccelerator(FakeAccelerator):
    is_main_process = True


class TinyModelWithFrozenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2, 2)
        self.head = nn.Linear(2, 2)
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False


class FakeEMA:
    def __init__(self, model):
        self.model = model

    def state_dict(self):
        return {
            "initted": torch.tensor(True),
            "step": torch.tensor(1),
            **{f"ema_model.{key}": value.detach().clone() for key, value in self.model.state_dict().items()},
        }


class FakeS3:
    def __init__(self):
        self.sample_rate = None

    def encode(self, waveform, valid_lengths, *, sample_rate):
        self.sample_rate = sample_rate
        codes = torch.tensor([[1, 2, 3], [4, 5, 0]], device=waveform.device)
        lengths = torch.tensor([3, 2], device=waveform.device)
        return codes, lengths


class FakeMel(nn.Module):
    def forward(self, waveform):
        frames = waveform.shape[-1] // 160
        return torch.zeros(waveform.shape[0], 80, frames, device=waveform.device)


def test_online_llm_batch_uses_16k_clean_s3_targets_and_appends_eos():
    s3 = FakeS3()
    processor = LLMOnlineBatchProcessor(
        "speech_tokenizer_v1",
        None,
        "cpu",
        sample_rate=16_000,
        token_eos=4098,
        mel_spec_module=FakeMel(),
        s3_encoder=s3,
    )
    batch = {
        "clean": torch.zeros(2, 1, 1600),
        "degraded": torch.zeros(2, 1, 1600),
        "valid_lengths": torch.tensor([1600, 1280]),
    }
    mel, mel_lens, targets, target_lens, noisy, wav_lens = processor(batch, None, "cpu")
    assert s3.sample_rate == 16_000
    assert mel.shape == (2, 10, 80)
    assert mel_lens.tolist() == [10, 8]
    assert target_lens.tolist() == [4, 3]
    assert targets.tolist() == [[1, 2, 3, 4098], [4, 5, 4098, -1]]
    assert noisy.shape == (2, 1600)
    assert torch.equal(wav_lens, batch["valid_lengths"])


def test_stage1_config_matches_dream_gsr_16k_data_contract():
    path = Path(__file__).parents[1] / "src/sense/configs/SenSE_LLM_Online_16k_Stage1.yaml"
    cfg = OmegaConf.load(path)
    assert cfg.data.sample_rate == 16_000
    assert cfg.data.data_config == "configs/data/en_zh_mls_612_v2.yaml"
    assert cfg.data.degradation_config == "configs/degradation/v2_stage1_balanced_16k.yaml"
    assert list(cfg.data.length_bucket_boundaries_sec) == [3.0, 4.5, 6.0, 7.5, 9.0, 10.0]
    assert cfg.optim.max_updates == 50_000
    assert cfg.model.arch.freeze_encoder is True
    assert cfg.model.mel_spec.n_mel_channels == 128
    assert cfg.model.mel_spec.target_sample_rate == 16_000
    assert cfg.ckpts.resume is False


def test_stage2_config_resumes_at_absolute_150k_with_scheduler_restart():
    path = Path(__file__).parents[1] / "src/sense/configs/SenSE_LLM_Online_16k_Stage2.yaml"
    cfg = OmegaConf.load(path)
    assert cfg.data.degradation_config == "configs/degradation/v2_stage2_hard_16k.yaml"
    assert cfg.optim.max_updates == 150_000
    assert cfg.optim.learning_rate == 1.0e-5
    assert cfg.optim.num_warmup_updates == 0
    assert cfg.optim.scheduler_restart_update == 50_000
    assert cfg.ckpts.save_dir == "ckpts/SenSE_LLM_Base_online_16k_stage1"
    assert cfg.ckpts.resume is True


def test_restarted_zero_warmup_scheduler_uses_stage_learning_rate():
    trainer = Trainer_LLM.__new__(Trainer_LLM)
    parameter = nn.Parameter(torch.zeros(()))
    trainer.learning_rate = 1.0e-5
    trainer.optimizer = torch.optim.AdamW([parameter], lr=1.0e-12)
    trainer._reset_optimizer_learning_rate()
    scheduler = trainer._build_scheduler(total_updates=100_000, warmup_updates=0)
    assert trainer.optimizer.param_groups[0]["lr"] == 1.0e-5
    trainer.optimizer.step()
    scheduler.step()
    assert 0 < trainer.optimizer.param_groups[0]["lr"] < 1.0e-5


def test_scheduler_restarts_only_at_stage_boundary(tmp_path):
    trainer = Trainer_LLM.__new__(Trainer_LLM)
    trainer.auto_resume = True
    trainer.checkpoint_path = str(tmp_path)
    trainer.accelerator = FakeAccelerator()
    trainer.model = nn.Linear(1, 1)
    trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=1.0e-5)
    trainer.scheduler = trainer._build_scheduler(total_updates=100, warmup_updates=0)
    trainer.learning_rate = 1.0e-5
    trainer.grad_accumulation_steps = 1

    checkpoint = {
        "model_state_dict": trainer.model.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "ema_model_state_dict": {},
        "scheduler_state_dict": trainer.scheduler.state_dict(),
        "update": 50,
    }
    checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"] = 1.0e-12
    torch.save(checkpoint, tmp_path / "model_last.pt")
    assert trainer.load_checkpoint(scheduler_restart_update=50) == 50
    assert trainer.optimizer.param_groups[0]["lr"] == 1.0e-5

    checkpoint["update"] = 60
    checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"] = 8.0e-6
    checkpoint["scheduler_state_dict"]["last_epoch"] = 10
    torch.save(checkpoint, tmp_path / "model_last.pt")
    assert trainer.load_checkpoint(scheduler_restart_update=50) == 60
    assert trainer.optimizer.param_groups[0]["lr"] == 8.0e-6
    assert trainer.scheduler.last_epoch == 10


def test_periodic_checkpoint_is_compact_and_rotated(tmp_path):
    from safetensors.torch import load_file
    from sense.infer.utils_infer import load_checkpoint

    trainer = Trainer_LLM.__new__(Trainer_LLM)
    trainer.accelerator = FakeMainAccelerator()
    trainer.model = TinyModelWithFrozenEncoder()
    trainer.ema_model = FakeEMA(trainer.model)
    trainer.checkpoint_path = str(tmp_path)
    trainer.keep_last_n_checkpoints = 2

    for update in (10, 20, 30):
        trainer.save_checkpoint(update)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "model_20.safetensors",
        "model_30.safetensors",
    ]
    state = load_file(tmp_path / "model_30.safetensors")
    assert "ema_model.head.weight" in state
    assert not any(key.startswith("ema_model.encoder.") for key in state)

    restored = TinyModelWithFrozenEncoder()
    encoder_before = restored.encoder.weight.detach().clone()
    load_checkpoint(restored, str(tmp_path / "model_30.safetensors"), "cpu")
    assert torch.equal(restored.encoder.weight, encoder_before)
    assert torch.equal(restored.head.weight, trainer.model.head.weight)
