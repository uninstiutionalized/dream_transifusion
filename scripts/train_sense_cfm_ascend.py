#!/usr/bin/env python3
"""Reproduce the 9k SenSE CFM enhancement fine-tune on Ascend NPUs."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_CONFIG = REPO_ROOT / "configs/sense_cfm_ascend/repro_9000.yaml"


def _resolve(path: str | Path, base: Path = REPO_ROOT) -> Path:
    value = Path(path).expanduser()
    return (value if value.is_absolute() else base / value).resolve()


def _load_config(path: Path):
    cfg = OmegaConf.load(str(path))
    cfg.data.data_config = str(_resolve(cfg.data.data_config))
    cfg.data.degradation_config = str(_resolve(cfg.data.degradation_config))
    cfg.model.s3.download_root = str(_resolve(cfg.model.s3.download_root))
    if cfg.checkpoints.get("init_checkpoint"):
        cfg.checkpoints.init_checkpoint = str(_resolve(cfg.checkpoints.init_checkpoint))
    cfg.checkpoints.output_dir = str(_resolve(cfg.checkpoints.output_dir))
    cfg.sense_src = str(_resolve(cfg.sense_src))
    return cfg


def _import_npu_backend() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("torch_npu is required for this Ascend training entry point") from exc
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        raise RuntimeError("torch_npu imported, but no allocated Ascend NPU is available")


def _configure_cpu_frontend_threads() -> None:
    """Cap host threads used by audio decoding and DataLoader workers.

    The waveform frontend now runs on NPU.  DataLoader workers still perform
    file I/O and stochastic degradation on CPU, so keeping their thread pool
    bounded avoids host oversubscription without moving model work back to CPU.
    """
    value = int(os.environ.get("CFM_CPU_THREADS", "4"))
    if value < 1:
        raise ValueError("CFM_CPU_THREADS must be positive")
    torch.set_num_threads(value)
    torch.set_num_interop_threads(1)
    # These libraries may be initialized after this function.  The explicit
    # CFM_CPU_THREADS setting must override node-wide VC defaults.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_NUM_THREADS"):
        os.environ[name] = str(value)
    print(
        f"CFM_CPU_THREADS value={value} torch_threads={torch.get_num_threads()} "
        f"interop={torch.get_num_interop_threads()}",
        flush=True,
    )


class CPUFrontendBatchProcessor:
    """Run unsupported spectral frontends on CPU and return real tensors to NPU."""

    def __init__(
        self,
        model_name: str,
        download_root: str,
        mel_spec_kwargs: dict,
        device: torch.device,
    ):
        from sense.data.s3_tokens import S3TokenizerEncoder
        from sense.model.modules import MelSpec

        self.device = device
        # S3Tokenizer is the dominant frontend cost. Keep its model and
        # waveform on the allocated accelerator; Mel/STFT remains CPU-backed
        # because its torch/torchaudio operators are not reliable on Ascend.
        self.s3 = S3TokenizerEncoder(model_name, download_root, device)
        self.last_s3_s = 0.0
        self.last_mel_s = 0.0
        self.last_transfer_s = 0.0
        # Keep this separate from CFM.mel_spec. Moving a submodule of the
        # DDP-wrapped CFM back to CPU would break multi-NPU buffer broadcasts.
        self.mel_spec = MelSpec(**mel_spec_kwargs).to("cpu").eval()

    @staticmethod
    def _mono(waveform: torch.Tensor, device: torch.device) -> torch.Tensor:
        waveform = waveform.detach().to(device=device, dtype=torch.float32)
        if waveform.ndim == 3:
            waveform = waveform.mean(1)
        if waveform.ndim != 2:
            raise ValueError(f"Expected [B,C,T] or [B,T], got {tuple(waveform.shape)}")
        return waveform

    @torch.no_grad()
    def __call__(self, batch, _model, _device):
        clean_cpu = self._mono(batch["clean"], torch.device("cpu"))
        degraded_cpu = self._mono(batch["degraded"], torch.device("cpu"))
        clean = clean_cpu.to(self.device)
        valid = batch["valid_lengths"].detach().to(device=self.device, dtype=torch.long)

        start = time.perf_counter()
        codes, code_lengths = self.s3.encode(clean, valid, mel_device="cpu")
        self.last_s3_s = time.perf_counter() - start
        positions = torch.arange(codes.shape[1], device=codes.device).unsqueeze(0)
        codes = codes.masked_fill(positions >= code_lengths.unsqueeze(1), -1)

        start = time.perf_counter()
        clean_mel = self.mel_spec(clean_cpu).permute(0, 2, 1)
        noisy_mel = self.mel_spec(degraded_cpu).permute(0, 2, 1)
        self.last_mel_s = time.perf_counter() - start
        mel_lengths = (valid.float() * clean_mel.shape[1] / clean.shape[-1]).round().long()
        mel_lengths = mel_lengths.clamp(min=1, max=clean_mel.shape[1])

        start = time.perf_counter()
        result = tuple(
            value.to(self.device, non_blocking=False)
            for value in (clean_mel, noisy_mel, mel_lengths, codes, code_lengths)
        )
        self.last_transfer_s = time.perf_counter() - start
        return result


class NPUFrontendBatchProcessor:
    """NPU-native waveform frontend for the SenSE CFM training loop.

    DataLoader workers still decode and degrade audio on the host.  Once a
    batch reaches this object, waveform resampling, BigVGAN Mel extraction,
    S3 log-Mel extraction and S3 quantization all stay on the allocated NPU.
    The CPUFrontendBatchProcessor above remains an explicit reference path for
    parity checks and CPU-only debugging; it is never selected implicitly.
    """

    def __init__(self, model_name: str, download_root: str, device: torch.device):
        import s3tokenizer
        from enhance_dream.npu_spectral import NPUAudioFrontend
        from sense.data.s3_tokens import S3TokenizerEncoder

        self.device = torch.device(device)
        if self.device.type != "npu":
            raise ValueError(f"NPUFrontendBatchProcessor requires an NPU, got {self.device}")
        self.s3 = S3TokenizerEncoder(model_name, download_root, self.device)
        self.frontend = NPUAudioFrontend(self.device)
        self.last_s3_s = 0.0
        self.last_mel_s = 0.0
        self.last_transfer_s = 0.0
        self._s3_padding = s3tokenizer.padding

    @staticmethod
    def _mono(waveform: torch.Tensor, device: torch.device) -> torch.Tensor:
        waveform = waveform.detach().to(device=device, dtype=torch.float32)
        if waveform.ndim == 3:
            waveform = waveform.mean(1)
        if waveform.ndim != 2:
            raise ValueError(f"Expected [B,C,T] or [B,T], got {tuple(waveform.shape)}")
        return waveform

    @torch.no_grad()
    def __call__(self, batch, _model, _device):
        clean = self._mono(batch["clean"], self.device)
        degraded = self._mono(batch["degraded"], self.device)
        valid = batch["valid_lengths"].detach().to(device=self.device, dtype=torch.long)

        if hasattr(torch, "npu"):
            torch.npu.synchronize()
        start = time.perf_counter()
        clean16 = self.frontend.resample(clean, 24000, 16000)
        source_width = int(clean.shape[-1])
        row_limits = (valid.float() * clean16.shape[-1] / source_width).round().long()
        row_limits = row_limits.clamp(min=1, max=int(clean16.shape[-1]))
        mels = [
            self.frontend.s3_log_mel(row[: int(length)])
            for row, length in zip(clean16, row_limits.tolist())
        ]
        mel_batch, mel_lengths = self._s3_padding(mels)
        codes, code_lengths = self.s3.model.quantize(
            mel_batch.to(self.device), mel_lengths.to(self.device)
        )
        if hasattr(torch, "npu"):
            torch.npu.synchronize()
        self.last_s3_s = time.perf_counter() - start
        codes, code_lengths = codes.long(), code_lengths.long()
        positions = torch.arange(codes.shape[1], device=self.device).unsqueeze(0)
        codes = codes.masked_fill(positions >= code_lengths.unsqueeze(1), -1)

        if hasattr(torch, "npu"):
            torch.npu.synchronize()
        start = time.perf_counter()
        clean_mel = self.frontend.bigvgan_mel(clean).permute(0, 2, 1)
        noisy_mel = self.frontend.bigvgan_mel(degraded).permute(0, 2, 1)
        if hasattr(torch, "npu"):
            torch.npu.synchronize()
        self.last_mel_s = time.perf_counter() - start
        mel_lengths = (valid.float() * clean_mel.shape[1] / clean.shape[-1]).round().long()
        mel_lengths = mel_lengths.clamp(min=1, max=clean_mel.shape[1])

        self.last_transfer_s = 0.0
        return clean_mel, noisy_mel, mel_lengths, codes, code_lengths


def _build_trainer_class():
    from sense.model.trainer_cfm import Trainer_CFM
    from sense.model.utils import exists
    from torch.optim.lr_scheduler import LinearLR, SequentialLR
    from tqdm import tqdm

    class AscendCFMTrainer(Trainer_CFM):
        """SenSE trainer with an exact update limit and NPU-safe diagnostics."""

        def save_checkpoint(self, update, last=False):
            from urgent_validation.queue import due, enqueue
            # Validation checkpoints must survive last.pt replacement/rotation.
            keep = self.keep_last_n_checkpoints
            self.keep_last_n_checkpoints = -1
            try:
                super().save_checkpoint(update, last=last)
                if not last and self.is_main and due(update):
                    config = OmegaConf.to_container(
                        OmegaConf.load(Path(self.checkpoint_path) / 'config.yaml'), resolve=True)
                    enqueue(Path(self.checkpoint_path) / f'model_{update}.pt', update, 'legacy_cfm', config)
            finally:
                self.keep_last_n_checkpoints = keep

        def train_exact(
            self,
            train_dataloader,
            *,
            max_updates: int,
            resumable_with_seed: int,
        ) -> int:
            generator = torch.Generator()
            generator.manual_seed(resumable_with_seed)
            del generator  # The supplied DataLoader already owns its sampler.

            # Preserve SenSE's scheduler math. Accelerate advances this scheduler
            # once per process, so multiplying by world size yields the same
            # update-domain curve as the original two-GPU run.
            warmup_updates = self.num_warmup_updates * self.accelerator.num_processes
            total_updates = math.ceil(
                len(train_dataloader) / self.grad_accumulation_steps
            ) * self.epochs
            decay_updates = total_updates - warmup_updates
            if decay_updates <= 0:
                raise ValueError(
                    f"Invalid schedule: total={total_updates}, warmup={warmup_updates}"
                )
            warmup_scheduler = LinearLR(
                self.optimizer,
                start_factor=1e-8,
                end_factor=1.0,
                total_iters=warmup_updates,
            )
            decay_scheduler = LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=1e-8,
                total_iters=decay_updates,
            )
            self.scheduler = SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, decay_scheduler],
                milestones=[warmup_updates],
            )
            pre_shard_batches = len(train_dataloader)
            if self.is_main:
                print("CFM_DATALOADER_PREPARE_BEGIN", flush=True)
            train_dataloader, self.scheduler = self.accelerator.prepare(
                train_dataloader, self.scheduler
            )
            if self.is_main:
                print("CFM_DATALOADER_PREPARE_END", flush=True)
            if self.is_main:
                print("CFM_RESUME_LOAD_BEGIN", flush=True)
            start_update = self.load_checkpoint()
            if self.is_main:
                print(f"CFM_RESUME_LOAD_END update={start_update}", flush=True)
            global_update = start_update
            if self.is_main:
                print(
                    "CFM_TRAINING_SETUP "
                    f"device={self.accelerator.device} processes={self.accelerator.num_processes} "
                    f"pre_shard_batches={pre_shard_batches} "
                    f"batches_per_rank={len(train_dataloader)} start_update={start_update} "
                    f"max_updates={max_updates} schedule_updates={total_updates}",
                    flush=True,
                )
            if start_update >= max_updates:
                if self.is_main:
                    print(f"CFM_ALREADY_COMPLETE update={start_update}", flush=True)
                self.accelerator.end_training()
                return start_update

            orig_epoch_steps = len(train_dataloader)
            start_step = start_update * self.grad_accumulation_steps
            skipped_epoch = int(start_step // orig_epoch_steps)
            skipped_batch = start_step % orig_epoch_steps
            last_saved_update = start_update if start_update % self.last_per_updates == 0 else -1
            should_stop = False

            for epoch in range(skipped_epoch, self.epochs):
                self.model.train()
                if epoch == skipped_epoch and skipped_batch:
                    current_dataloader = self.accelerator.skip_first_batches(
                        train_dataloader, num_batches=skipped_batch
                    )
                    progress_initial = math.ceil(
                        skipped_batch / self.grad_accumulation_steps
                    )
                else:
                    current_dataloader = train_dataloader
                    progress_initial = 0

                progress = tqdm(
                    range(math.ceil(len(train_dataloader) / self.grad_accumulation_steps)),
                    desc=f"Epoch {epoch + 1}/{self.epochs}",
                    unit="update",
                    disable=not self.accelerator.is_local_main_process,
                    initial=progress_initial,
                )
                for batch in current_dataloader:
                    update_start = time.perf_counter()
                    with self.accelerator.accumulate(self.model):
                        frontend_start = time.perf_counter()
                        (
                            clean_mel,
                            noisy_mel,
                            mel_lengths,
                            text_inputs,
                            _audio_token_lengths,
                        ) = self.batch_processor(
                            batch,
                            self.accelerator.unwrap_model(self.model),
                            self.accelerator.device,
                        )
                        frontend_s = time.perf_counter() - frontend_start
                        frontend_parts = (
                            f" s3_s={getattr(self.batch_processor, 'last_s3_s', 0.0):.3f}"
                            f" mel_s={getattr(self.batch_processor, 'last_mel_s', 0.0):.3f}"
                            f" transfer_s={getattr(self.batch_processor, 'last_transfer_s', 0.0):.3f}"
                        )
                        if self.accelerator.device.type == "npu":
                            torch.npu.synchronize()
                        compute_start = time.perf_counter()
                        loss, _cond, _pred = self.model(
                            clean_mel,
                            noisy_mel,
                            text=text_inputs,
                            lens=mel_lengths,
                            noise_scheduler=self.noise_scheduler,
                        )
                        if not bool(torch.isfinite(loss).item()):
                            raise FloatingPointError(
                                f"Non-finite CFM loss at update {global_update + 1}: {loss.item()}"
                            )
                        self.accelerator.backward(loss)
                        if self.max_grad_norm > 0 and self.accelerator.sync_gradients:
                            self.accelerator.clip_grad_norm_(
                                self.model.parameters(), self.max_grad_norm
                            )
                        self.optimizer.step()
                        self.scheduler.step()
                        self.optimizer.zero_grad()
                        if self.accelerator.device.type == "npu":
                            torch.npu.synchronize()
                        compute_s = time.perf_counter() - compute_start

                    if self.accelerator.sync_gradients:
                        if self.is_main:
                            self.ema_model.update()
                        global_update += 1
                        progress.update(1)
                        lr = self.scheduler.get_last_lr()[0]
                        if self.is_main and getattr(self, "tensorboard_writer", None) is not None:
                            elapsed = time.perf_counter() - update_start
                            writer = self.tensorboard_writer
                            writer.add_scalar("train/loss", loss.item(), global_update)
                            writer.add_scalar("train/learning_rate", lr, global_update)
                            writer.add_scalar("perf/frontend_seconds", frontend_s, global_update)
                            writer.add_scalar("perf/compute_seconds", compute_s, global_update)
                            writer.add_scalar("perf/update_seconds", elapsed, global_update)
                            writer.add_scalar("perf/updates_per_second", 1.0 / max(elapsed, 1e-9), global_update)
                            writer.flush()
                        progress.set_postfix(
                            update=str(global_update),
                            loss=f"{loss.item():.4f}",
                            lr=f"{lr:.2e}",
                        )
                        if self.is_main and (global_update <= 3 or global_update % 10 == 0):
                            print(
                                f"CFM_STEP update={global_update} loss={loss.item():.6f} "
                                f"lr={lr:.8e} frontend_s={frontend_s:.3f} "
                                f"compute_s={compute_s:.3f} total_s={time.perf_counter() - update_start:.3f}"
                                f"{frontend_parts}",
                                flush=True,
                            )

                    if (
                        global_update > 0
                        and global_update % self.last_per_updates == 0
                        and self.accelerator.sync_gradients
                    ):
                        self.save_checkpoint(global_update, last=True)
                        last_saved_update = global_update
                    from urgent_validation.queue import due as urgent_validation_due
                    if (
                        global_update > 0
                        and (global_update % self.save_per_updates == 0 or urgent_validation_due(global_update))
                        and self.accelerator.sync_gradients
                    ):
                        self.save_checkpoint(global_update)
                    if global_update >= max_updates:
                        should_stop = True
                        break

                progress.close()
                if should_stop:
                    break

            if global_update != max_updates:
                raise RuntimeError(
                    f"Training ended at update {global_update}, expected {max_updates}"
                )
            if last_saved_update != global_update:
                self.save_checkpoint(global_update, last=True)
            self.accelerator.wait_for_everyone()
            if self.is_main:
                print(f"CFM_TRAINING_COMPLETE update={global_update}", flush=True)
            self.accelerator.end_training()
            return global_update

    return AscendCFMTrainer


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-config", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--batch-size-per-device", type=int)
    parser.add_argument("--allow-world-size-mismatch", action="store_true")
    parser.add_argument(
        "--tensorboard-logdir",
        type=Path,
        help="TensorBoard event directory (rank 0 only). Defaults to <output-dir>/tensorboard.",
    )
    return parser.parse_args()


def main() -> None:
    cli = _parse_args()
    cfg = _load_config(cli.config.expanduser().resolve())
    if cli.data_config is not None:
        cfg.data.data_config = str(cli.data_config.expanduser().resolve())
    if cli.output_dir is not None:
        cfg.checkpoints.output_dir = str(cli.output_dir.expanduser().resolve())
    tensorboard_logdir = (
        cli.tensorboard_logdir.expanduser().resolve()
        if cli.tensorboard_logdir is not None
        else _resolve(cfg.checkpoints.output_dir) / "tensorboard"
    )
    if cli.max_updates is not None:
        cfg.optim.max_updates = int(cli.max_updates)
    if cli.batch_size_per_device is not None:
        cfg.data.batch_size_per_device = int(cli.batch_size_per_device)
    if int(cfg.optim.max_updates) < 1 or int(cfg.data.batch_size_per_device) < 1:
        raise ValueError("max_updates and batch_size_per_device must be positive")

    sense_src = Path(str(cfg.sense_src))
    if not sense_src.is_dir():
        raise FileNotFoundError(f"SenSE source directory not found: {sense_src}")
    sys.path.insert(0, str(sense_src))
    _import_npu_backend()
    _configure_cpu_frontend_threads()
    # VC exports global RANK/WORLD_SIZE but (one NPU per task) omits
    # LOCAL_RANK. Accelerate uses LOCAL_RANK to select its MULTI_NPU path;
    # without it, distributed jobs silently fall back to MULTI_CPU/cpu:0.
    # Each VC task sees its allocated card as logical npu:0.
    if os.environ.get("LOCAL_RANK") is None and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        if torch.npu.device_count() != 1:
            raise RuntimeError("Missing LOCAL_RANK with multiple visible NPUs; use accelerate launch")
        os.environ["LOCAL_RANK"] = "0"
    # CPU mode is not supported by this Ascend-only entry point.
    os.environ.setdefault("ACCELERATE_USE_CPU", "false")
    print(
        "CFM_DEVICE_PROBE "
        f"torch_npu_available={torch.npu.is_available()} "
        f"npu_count={torch.npu.device_count()} "
        f"accelerate_use_cpu={os.environ.get('ACCELERATE_USE_CPU', '<unset>')} "
        f"rank={os.environ.get('RANK', '<unset>')} "
        f"world={os.environ.get('WORLD_SIZE', '<unset>')}",
        flush=True,
    )
    torch.multiprocessing.set_start_method("spawn", force=True)
    print(
        f"CFM_START rank={os.environ.get('RANK', '0')} config={cli.config} ",
        f"output_dir={cfg.checkpoints.output_dir}",
        flush=True,
    )

    from sense.data import create_online_dataloader
    from sense.model import CFM, DiT
    from sense.model.checkpoint import load_pretrained_cfm
    hotstart = bool(cfg.model.get("hotstart", False))
    legacy_hotstart = bool(cfg.model.get("legacy_input_hotstart", False))
    cold_start = bool(cfg.model.get("cold_start", False))
    if hotstart and legacy_hotstart:
        raise ValueError("hotstart and legacy_input_hotstart are mutually exclusive")
    if hotstart or legacy_hotstart:
        from sense_hotstart_arch import HotStartCFM, HotStartDiT, LegacyInputHotStartCFM

    model_cls = (
        HotStartCFM if hotstart else LegacyInputHotStartCFM if legacy_hotstart else CFM
    )
    # The legacy-input variant deliberately uses the original DiT projection.
    dit_cls = HotStartDiT if hotstart else DiT
    model = model_cls(
        transformer=dit_cls(
            **OmegaConf.to_container(cfg.model.arch, resolve=True),
            text_num_embeds=4096,
            mel_dim=int(cfg.model.mel_spec.n_mel_channels),
        ),
        mel_spec_kwargs=OmegaConf.to_container(cfg.model.mel_spec, resolve=True),
        vocab_char_map=None,
        frac_lengths_mask=tuple(cfg.model.conditioning.clean_mask_ratio),
        frac_lengths_mask_noisy=tuple(cfg.model.conditioning.noisy_mask_ratio),
        audio_drop_prob=float(cfg.model.conditioning.audio_drop_prob),
        noisy_audio_drop_prob=0.0,
        text_drop_prob=0.0,
        cond_drop_prob=float(cfg.model.conditioning.cond_drop_prob),
    )
    if hotstart:
        # The hot-start bridge is a new objective and is trained from scratch;
        # do not load the original noisy-condition CFM checkpoint.
        print("CFM_HOTSTART_ARCH init=random_from_scratch", flush=True)
    elif cold_start:
        print(
            f"CFM_COLD_START rank={os.environ.get('RANK', '0')} init=random_from_scratch",
            flush=True,
        )
    else:
        load_pretrained_cfm(model, cfg.checkpoints.init_checkpoint)
    if hotstart:
        print(f"CFM_INIT_SKIPPED rank={os.environ.get('RANK', '0')} reason=from_scratch", flush=True)
    elif legacy_hotstart:
        print(
            f"CFM_LEGACY_HOTSTART rank={os.environ.get('RANK', '0')} "
            "init=pretrained_cfm noisy_source=true noisy_condition=zeros",
            flush=True,
        )
    elif cold_start:
        print(f"CFM_INIT_SKIPPED rank={os.environ.get('RANK', '0')} reason=cold_start", flush=True)
    else:
        print(
            f"CFM_INIT_LOADED rank={os.environ.get('RANK', '0')} ",
            f"checkpoint={cfg.checkpoints.init_checkpoint}",
            flush=True,
        )

    loader = create_online_dataloader(
        cfg.data.data_config,
        cfg.data.degradation_config,
        sample_rate=int(cfg.data.sample_rate),
        min_original_sample_rate=int(cfg.data.min_original_sample_rate),
        seconds=float(cfg.data.seconds),
        batch_size=int(cfg.data.batch_size_per_device),
        num_workers=int(cfg.data.num_workers),
        samples_per_epoch=int(cfg.data.samples_per_epoch),
        variable_length=bool(cfg.data.variable_length),
    )
    print(
        f"CFM_DATA_READY rank={os.environ.get('RANK', '0')} ",
        f"batches={len(loader)}",
        flush=True,
    )

    Trainer = _build_trainer_class()
    trainer = Trainer(
        model,
        epochs=int(cfg.optim.epochs),
        learning_rate=float(cfg.optim.learning_rate),
        num_warmup_updates=int(cfg.optim.num_warmup_updates),
        save_per_updates=int(cfg.checkpoints.save_every_updates),
        keep_last_n_checkpoints=int(cfg.checkpoints.keep_last_n_checkpoints),
        checkpoint_path=str(cfg.checkpoints.output_dir),
        batch_size_per_gpu=int(cfg.data.batch_size_per_device),
        batch_size_type="sample",
        grad_accumulation_steps=int(cfg.optim.grad_accumulation_steps),
        max_grad_norm=float(cfg.optim.max_grad_norm),
        logger=None,
        last_per_updates=int(cfg.checkpoints.save_last_every_updates),
        log_samples=False,
        bnb_optimizer=False,
        mel_spec_type=str(cfg.model.mel_spec.mel_spec_type),
        model_cfg_dict=OmegaConf.to_container(cfg, resolve=True),
        auto_resume=bool(cfg.checkpoints.auto_resume),
    )
    if trainer.accelerator.device.type != "npu":
        raise RuntimeError(
            "Accelerate selected "
            f"{trainer.accelerator.device}; refusing to run CFM on CPU. "
            "For VC multi-task jobs LOCAL_RANK must be set before Accelerator initialization."
        )
    expected_processes = int(cfg.data.global_batch_size) // int(cfg.data.batch_size_per_device)
    if (
        trainer.accelerator.num_processes != expected_processes
        and not cli.allow_world_size_mismatch
    ):
        raise RuntimeError(
            f"Expected {expected_processes} processes for global batch "
            f"{cfg.data.global_batch_size}, got {trainer.accelerator.num_processes}"
        )
    trainer.batch_processor = NPUFrontendBatchProcessor(
        str(cfg.model.s3.model_name),
        str(cfg.model.s3.download_root),
        trainer.accelerator.device,
    )
    if trainer.is_main:
        print(f"CFM_FRONTEND_READY s3=npu mel=npu model={trainer.accelerator.device}", flush=True)

    output_dir = Path(str(cfg.checkpoints.output_dir))
    if trainer.is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, output_dir / "config.yaml")
        runtime = {
            "device": str(trainer.accelerator.device),
            "num_processes": trainer.accelerator.num_processes,
            "batch_size_per_device": int(cfg.data.batch_size_per_device),
            "global_batch_size": int(cfg.data.batch_size_per_device)
            * trainer.accelerator.num_processes,
            "max_updates": int(cfg.optim.max_updates),
            "sense_src": str(sense_src),
        }
        (output_dir / "runtime.json").write_text(
            json.dumps(runtime, indent=2) + "\n", encoding="utf-8"
        )
        try:
            from torch.utils.tensorboard import SummaryWriter
        except Exception as exc:
            raise RuntimeError(
                "TensorBoard logging requires torch.utils.tensorboard; install tensorboard in the Ascend image"
            ) from exc
        tensorboard_logdir.mkdir(parents=True, exist_ok=True)
        trainer.tensorboard_writer = SummaryWriter(log_dir=str(tensorboard_logdir), flush_secs=10)
        print(f"CFM_TENSORBOARD logdir={tensorboard_logdir}", flush=True)
    else:
        trainer.tensorboard_writer = None
    trainer.accelerator.wait_for_everyone()
    trainer.train_exact(
        loader,
        max_updates=int(cfg.optim.max_updates),
        resumable_with_seed=int(cfg.seed),
    )
    if trainer.tensorboard_writer is not None:
        trainer.tensorboard_writer.close()


if __name__ == "__main__":
    main()
