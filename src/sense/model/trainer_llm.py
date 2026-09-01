from __future__ import annotations

import gc
import math
import os

import torch
import wandb
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from ema_pytorch import EMA
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset, SequentialSampler
from tqdm import tqdm

from sense.model import LLM_LLaMA
from sense.model.dataset import DynamicBatchSampler, collate_fn
from sense.model.utils import default, exists

# trainer

class Trainer_LLM:
    def __init__(
        self,
        model: LLM_LLaMA,
        epochs,
        learning_rate,
        num_warmup_updates=20000,
        save_per_updates=1000,
        keep_last_n_checkpoints: int = -1,  # -1 to keep all, 0 to not save intermediate, > 0 to keep last N checkpoints
        checkpoint_path=None,
        batch_size_per_gpu=32,
        batch_size_type: str = "sample",
        max_samples=32,
        grad_accumulation_steps=1,
        max_grad_norm=1.0,
        noise_scheduler: str | None = None,
        duration_predictor: torch.nn.Module | None = None,
        logger: str | None = "wandb",  # "wandb" | "tensorboard" | None
        wandb_project="test_u3se",
        wandb_run_name="test_run",
        wandb_resume_id: str = None,
        log_samples: bool = False,
        last_per_updates=None,
        accelerate_kwargs: dict = dict(),
        ema_kwargs: dict = dict(),
        bnb_optimizer: bool = False,
        mel_spec_type: str = "vocos",  # "vocos" | "bigvgan"
        is_local_vocoder: bool = False,  # use local path vocoder
        local_vocoder_path: str = "",  # local vocoder path
        model_cfg_dict: dict = dict(),  # training config
        max_updates: int | None = None,
        auto_resume: bool = True,
        scheduler_restart_update: int | None = None,
        batch_processor=None,
    ):
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

        if logger == "wandb" and not wandb.api.api_key:
            logger = None
        self.log_samples = log_samples

        self.accelerator = Accelerator(
            log_with=logger if logger == "wandb" else None,
            kwargs_handlers=[ddp_kwargs],
            gradient_accumulation_steps=grad_accumulation_steps,
            **accelerate_kwargs,
        )

        self.logger = logger
        if self.logger == "wandb":
            if exists(wandb_resume_id):
                init_kwargs = {"wandb": {"resume": "allow", "name": wandb_run_name, "id": wandb_resume_id}}
            else:
                init_kwargs = {"wandb": {"resume": "allow", "name": wandb_run_name}}

            if not model_cfg_dict:
                model_cfg_dict = {
                    "epochs": epochs,
                    "learning_rate": learning_rate,
                    "num_warmup_updates": num_warmup_updates,
                    "batch_size_per_gpu": batch_size_per_gpu,
                    "batch_size_type": batch_size_type,
                    "max_samples": max_samples,
                    "grad_accumulation_steps": grad_accumulation_steps,
                    "max_grad_norm": max_grad_norm,
                    "noise_scheduler": noise_scheduler,
                }
            model_cfg_dict["gpus"] = self.accelerator.num_processes
            self.accelerator.init_trackers(
                project_name=wandb_project,
                init_kwargs=init_kwargs,
                config=model_cfg_dict,
            )

        elif self.logger == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=f"runs/{wandb_run_name}")

        self.model = model
        self.learning_rate = float(learning_rate)
        self.max_updates = None if max_updates is None else int(max_updates)
        self.auto_resume = bool(auto_resume)
        self.scheduler_restart_update = (
            None if scheduler_restart_update is None else int(scheduler_restart_update)
        )
        self.batch_processor = batch_processor
        # self.wavlm = self._reload_wavLM_large(device=self.accelerator.device)
        # self.tokenizer = s3tokenizer.load_model("speech_tokenizer_v1", download_root="src/S3Tokenizer/s3tokenizer/ckpts").to(self.accelerator.device)

        if self.is_main:
            self.ema_model = EMA(model, include_online_model=False, **ema_kwargs)
            self.ema_model.to(self.accelerator.device)

            print(f"Using logger: {logger}")
            if grad_accumulation_steps > 1:
                print(
                    "Gradient accumulation checkpointing with per_updates now, old logic per_steps used with before f992c4e"
                )

        self.epochs = epochs
        self.num_warmup_updates = num_warmup_updates
        self.save_per_updates = save_per_updates
        self.keep_last_n_checkpoints = keep_last_n_checkpoints
        self.last_per_updates = default(last_per_updates, save_per_updates)
        self.checkpoint_path = default(checkpoint_path, "ckpts/test_u3se")

        self.batch_size_per_gpu = batch_size_per_gpu
        self.batch_size_type = batch_size_type
        self.max_samples = max_samples
        self.grad_accumulation_steps = grad_accumulation_steps
        self.max_grad_norm = max_grad_norm

        self.noise_scheduler = noise_scheduler

        self.duration_predictor = duration_predictor

        if bnb_optimizer:
            import bitsandbytes as bnb

            self.optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=learning_rate)
        else:
            self.optimizer = AdamW(model.parameters(), lr=learning_rate)
        self.model, self.optimizer = self.accelerator.prepare(self.model, self.optimizer)

    @property
    def is_main(self):
        return self.accelerator.is_main_process

    def _frozen_encoder_prefixes(self) -> tuple[str, ...]:
        model = self.accelerator.unwrap_model(self.model)
        encoder = getattr(model, "encoder", None)
        parameters = list(encoder.parameters()) if encoder is not None else []
        return ("encoder.",) if parameters and not any(parameter.requires_grad for parameter in parameters) else ()

    @staticmethod
    def _without_prefixes(state_dict, prefixes: tuple[str, ...]):
        if not prefixes:
            return state_dict
        return {key: value for key, value in state_dict.items() if not key.startswith(prefixes)}

    @staticmethod
    def _load_compact_state(module, state_dict, allowed_missing_prefixes: tuple[str, ...]):
        incompatible = module.load_state_dict(state_dict, strict=False)
        disallowed_missing = [
            key for key in incompatible.missing_keys if not key.startswith(allowed_missing_prefixes)
        ]
        if disallowed_missing or incompatible.unexpected_keys:
            raise RuntimeError(
                "Checkpoint state mismatch: "
                f"missing={disallowed_missing[:10]}, unexpected={incompatible.unexpected_keys[:10]}"
            )

    def save_checkpoint(self, update, last=False):
        self.accelerator.wait_for_everyone()
        if self.is_main:
            frozen_prefixes = self._frozen_encoder_prefixes()
            model_state = self._without_prefixes(
                self.accelerator.unwrap_model(self.model).state_dict(),
                frozen_prefixes,
            )
            ema_state = self._without_prefixes(
                self.ema_model.state_dict(),
                tuple(f"ema_model.{prefix}" for prefix in frozen_prefixes),
            )
            if not os.path.exists(self.checkpoint_path):
                os.makedirs(self.checkpoint_path)
            if last:
                checkpoint = dict(
                    model_state_dict=model_state,
                    optimizer_state_dict=self.optimizer.state_dict(),
                    ema_model_state_dict=ema_state,
                    scheduler_state_dict=self.scheduler.state_dict(),
                    update=update,
                )
                self.accelerator.save(checkpoint, f"{self.checkpoint_path}/model_last.pt")
                print(f"Saved last checkpoint at update {update}")
            else:
                if self.keep_last_n_checkpoints == 0:
                    return
                from safetensors.torch import save_file

                inference_state = {
                    key: value.detach().cpu().contiguous()
                    for key, value in ema_state.items()
                    if torch.is_tensor(value)
                }
                save_file(inference_state, f"{self.checkpoint_path}/model_{update}.safetensors")
                if self.keep_last_n_checkpoints > 0:
                    checkpoints = [
                        f
                        for f in os.listdir(self.checkpoint_path)
                        if f.startswith("model_")
                        and f.endswith((".pt", ".safetensors"))
                        and f != "model_last.pt"
                    ]
                    checkpoints.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))
                    while len(checkpoints) > self.keep_last_n_checkpoints:
                        oldest_checkpoint = checkpoints.pop(0)
                        os.remove(os.path.join(self.checkpoint_path, oldest_checkpoint))
                        print(f"Removed old checkpoint: {oldest_checkpoint}")

    def load_checkpoint(self, *, scheduler_restart_update: int | None = None):
        if not self.auto_resume:
            return 0
        if (
            not exists(self.checkpoint_path)
            or not os.path.exists(self.checkpoint_path)
            or not any(filename.endswith((".pt", ".safetensors")) for filename in os.listdir(self.checkpoint_path))
        ):
            return 0

        self.accelerator.wait_for_everyone()
        if "model_last.pt" in os.listdir(self.checkpoint_path):
            latest_checkpoint = "model_last.pt"
        else:
            # Updated to consider pretrained models for loading but prioritize training checkpoints
            all_checkpoints = [
                f
                for f in os.listdir(self.checkpoint_path)
                if (f.startswith("model_") or f.startswith("pretrained_")) and f.endswith((".pt", ".safetensors"))
            ]

            # First try to find regular training checkpoints
            training_checkpoints = [f for f in all_checkpoints if f.startswith("model_") and f != "model_last.pt"]
            if training_checkpoints:
                latest_checkpoint = sorted(
                    training_checkpoints,
                    key=lambda x: int("".join(filter(str.isdigit, x))),
                )[-1]
            else:
                # If no training checkpoints, use pretrained model
                latest_checkpoint = next(f for f in all_checkpoints if f.startswith("pretrained_"))

        if latest_checkpoint.endswith(".safetensors"):  # always a pretrained checkpoint
            from safetensors.torch import load_file

            checkpoint = load_file(f"{self.checkpoint_path}/{latest_checkpoint}", device="cpu")
            checkpoint = {"ema_model_state_dict": checkpoint}
        elif latest_checkpoint.endswith(".pt"):
            # checkpoint = torch.load(f"{self.checkpoint_path}/{latest_checkpoint}", map_location=self.accelerator.device)  # rather use accelerator.load_state ಥ_ಥ
            checkpoint = torch.load(
                f"{self.checkpoint_path}/{latest_checkpoint}", weights_only=True, map_location="cpu"
            )

        # patch for backward compatibility, 305e3ea
        for key in ["ema_model.mel_spec.mel_stft.mel_scale.fb", "ema_model.mel_spec.mel_stft.spectrogram.window"]:
            if key in checkpoint["ema_model_state_dict"]:
                del checkpoint["ema_model_state_dict"][key]

        frozen_prefixes = self._frozen_encoder_prefixes()
        if self.is_main:
            self._load_compact_state(
                self.ema_model,
                checkpoint["ema_model_state_dict"],
                tuple(f"ema_model.{prefix}" for prefix in frozen_prefixes),
            )

        if "update" in checkpoint or "step" in checkpoint:
            # patch for backward compatibility, with before f992c4e
            if "step" in checkpoint:
                checkpoint["update"] = checkpoint["step"] // self.grad_accumulation_steps
                if self.grad_accumulation_steps > 1 and self.is_main:
                    print(
                        "F5-TTS WARNING: Loading checkpoint saved with per_steps logic (before f992c4e), will convert to per_updates according to grad_accumulation_steps setting, may have unexpected behaviour."
                    )
            # patch for backward compatibility, 305e3ea
            for key in ["mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"]:
                if key in checkpoint["model_state_dict"]:
                    del checkpoint["model_state_dict"][key]

            self._load_compact_state(
                self.accelerator.unwrap_model(self.model),
                checkpoint["model_state_dict"],
                frozen_prefixes,
            )
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            update = checkpoint["update"]
            restart_scheduler = scheduler_restart_update is not None and update == scheduler_restart_update
            if self.scheduler and not restart_scheduler:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if restart_scheduler:
                self._reset_optimizer_learning_rate()
                if self.is_main:
                    print(
                        f"Restarted scheduler at update {update} with learning rate {self.learning_rate:g}",
                        flush=True,
                    )
        else:
            checkpoint["model_state_dict"] = {
                k.replace("ema_model.", ""): v
                for k, v in checkpoint["ema_model_state_dict"].items()
                if k not in ["initted", "update", "step"]
            }
            self._load_compact_state(
                self.accelerator.unwrap_model(self.model),
                checkpoint["model_state_dict"],
                frozen_prefixes,
            )
            update = 0

        del checkpoint
        gc.collect()
        return update

    def _build_scheduler(self, total_updates: int, warmup_updates: int):
        if total_updates <= 0:
            raise ValueError(f"Scheduler needs positive total updates, got {total_updates}")
        if warmup_updates < 0 or warmup_updates >= total_updates:
            raise ValueError(
                f"Training needs more total updates than warmup updates: "
                f"total={total_updates}, warmup={warmup_updates}"
            )
        decay_updates = total_updates - warmup_updates
        if warmup_updates == 0:
            return LinearLR(self.optimizer, start_factor=1.0, end_factor=1e-8, total_iters=decay_updates)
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
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[warmup_updates],
        )

    def _reset_optimizer_learning_rate(self):
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate
            param_group["initial_lr"] = self.learning_rate
    
    def train(self, train_dataset: Dataset | DataLoader, num_workers=16, resumable_with_seed: int = None):

        if exists(resumable_with_seed):
            generator = torch.Generator()
            generator.manual_seed(resumable_with_seed)
        else:
            generator = None

        if isinstance(train_dataset, DataLoader):
            train_dataloader = train_dataset
        elif self.batch_size_type == "sample":
            train_dataloader = DataLoader(
                train_dataset,
                collate_fn=collate_fn,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=True,
                batch_size=self.batch_size_per_gpu,
                shuffle=True,
                generator=generator,
            )
        elif self.batch_size_type == "frame":
            self.accelerator.even_batches = False
            sampler = SequentialSampler(train_dataset)
            batch_sampler = DynamicBatchSampler(
                sampler,
                self.batch_size_per_gpu,
                max_samples=self.max_samples,
                random_seed=resumable_with_seed,  # This enables reproducible shuffling
                drop_residual=False,
            )
            train_dataloader = DataLoader(
                train_dataset,
                collate_fn=collate_fn,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=True,
                batch_sampler=batch_sampler,
            )
        else:
            raise ValueError(f"batch_size_type must be either 'sample' or 'frame', but received {self.batch_size_type}")

        #  accelerator.prepare() dispatches batches to devices;
        #  which means the length of dataloader calculated before, should consider the number of devices
        warmup_updates = (
            self.num_warmup_updates * self.accelerator.num_processes
        )  # consider a fixed warmup steps while using accelerate multi-gpu ddp
        # otherwise by default with split_batches=False, warmup steps change with num_processes
        updates_per_epoch = math.ceil(len(train_dataloader) / self.grad_accumulation_steps)
        total_updates = self.max_updates or (updates_per_epoch * self.epochs)
        scheduler_updates = total_updates
        if self.scheduler_restart_update is not None:
            scheduler_updates -= self.scheduler_restart_update
            if scheduler_updates <= 0:
                raise ValueError(
                    f"Scheduler restart must precede max_updates: "
                    f"restart={self.scheduler_restart_update}, max_updates={total_updates}"
                )
        if warmup_updates >= scheduler_updates:
            raise ValueError(
                f"Training needs more scheduler updates than warmup updates: "
                f"total={scheduler_updates}, warmup={warmup_updates}"
            )
        self.scheduler = self._build_scheduler(scheduler_updates, warmup_updates)
        train_dataloader, self.scheduler = self.accelerator.prepare(
            train_dataloader, self.scheduler
        )  # actual multi_gpu updates = single_gpu updates / gpu nums
        start_update = self.load_checkpoint(scheduler_restart_update=self.scheduler_restart_update)
        if self.scheduler_restart_update is not None and start_update < self.scheduler_restart_update:
            raise ValueError(
                f"Stage checkpoint predates scheduler restart: "
                f"checkpoint_update={start_update}, restart={self.scheduler_restart_update}"
            )
        global_update = start_update
        effective_epochs = max(self.epochs, math.ceil(total_updates / max(1, updates_per_epoch)))

        if exists(resumable_with_seed):
            orig_epoch_step = len(train_dataloader)
            start_step = start_update * self.grad_accumulation_steps
            skipped_epoch = int(start_step // orig_epoch_step)
            skipped_batch = start_step % orig_epoch_step
            skipped_dataloader = self.accelerator.skip_first_batches(train_dataloader, num_batches=skipped_batch)
        else:
            skipped_epoch = 0

        for epoch in range(skipped_epoch, effective_epochs):
            self.model.train()
            if exists(resumable_with_seed) and epoch == skipped_epoch:
                progress_bar_initial = math.ceil(skipped_batch / self.grad_accumulation_steps)
                current_dataloader = skipped_dataloader
            else:
                progress_bar_initial = 0
                current_dataloader = train_dataloader

            # Set epoch for the batch sampler if it exists
            if hasattr(train_dataloader, "batch_sampler") and hasattr(train_dataloader.batch_sampler, "set_epoch"):
                train_dataloader.batch_sampler.set_epoch(epoch)

            progress_bar = tqdm(
                range(math.ceil(len(train_dataloader) / self.grad_accumulation_steps)),
                desc=f"Epoch {epoch + 1}/{effective_epochs}",
                unit="update",
                disable=not self.accelerator.is_local_main_process,
                initial=progress_bar_initial,
            )

            for batch in current_dataloader:
                with self.accelerator.accumulate(self.model):
                    if self.batch_processor is None:
                        noisy_wav = batch["noisy_audio"]
                        audio_lengths = batch["audio_lengths"]
                        noisy_mel_spec = batch["noisy_mel"].permute(0, 2, 1)
                        mel_lengths = batch["mel_lengths"]
                        tgt_tokens = batch["audio_tokens"]
                        tgt_tokens_lens = batch["audio_token_lengths"]
                    else:
                        (
                            noisy_mel_spec,
                            mel_lengths,
                            tgt_tokens,
                            tgt_tokens_lens,
                            noisy_wav,
                            audio_lengths,
                        ) = self.batch_processor(
                            batch, self.accelerator.unwrap_model(self.model), self.accelerator.device
                        )

                    outputs = self.model(noisy_mel_spec, mel_lengths, tgt_tokens, tgt_tokens_lens, noisy_wav, audio_lengths)
                    loss = outputs["loss"]
                    
                    self.accelerator.backward(loss)

                    if self.max_grad_norm > 0 and self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()

                if self.accelerator.sync_gradients:
                    if self.is_main:
                        self.ema_model.update()

                    global_update += 1
                    progress_bar.update(1)
                    current_lr = self.scheduler.get_last_lr()[0]
                    progress_bar.set_postfix(
                        update=str(global_update), 
                        loss=f"{loss.item():.4f}", 
                        lr=f"{current_lr:.2e}"
                    )

                if self.accelerator.is_local_main_process:
                    self.accelerator.log(
                        {"loss": loss.item(), "lr": self.scheduler.get_last_lr()[0]}, step=global_update
                    )
                    if self.logger == "tensorboard":
                        self.writer.add_scalar("loss", loss.item(), global_update)
                        self.writer.add_scalar("lr", self.scheduler.get_last_lr()[0], global_update)

                if global_update % self.last_per_updates == 0 and self.accelerator.sync_gradients:
                    self.save_checkpoint(global_update, last=True)
                
                if global_update % self.save_per_updates == 0 and self.accelerator.sync_gradients:
                    self.save_checkpoint(global_update)

                if self.max_updates is not None and global_update >= self.max_updates:
                    break

            if self.max_updates is not None and global_update >= self.max_updates:
                break


        self.save_checkpoint(global_update, last=True)

        self.accelerator.end_training()
