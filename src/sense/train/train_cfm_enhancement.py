"""Train / fine-tune SenSE CFM as a no-reference speech-enhancement acoustic stage."""

import os
from importlib.resources import files
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from sense.data import create_online_dataloader
from sense.model import CFM, Trainer_CFM
from sense.model.checkpoint import load_pretrained_cfm
from sense.model.enhancement_batch import EnhancementBatchProcessor
from sense.train.console_logging import enable_console_file_logging


os.chdir(str(files("sense").joinpath("../..")))


def _resolve_init_checkpoint(cfg) -> str | None:
    """Return a checkpoint path, or None when training from scratch."""
    if "init_checkpoint" not in cfg.ckpts:
        return None
    init_checkpoint = cfg.ckpts.init_checkpoint
    if init_checkpoint is None or OmegaConf.is_none(init_checkpoint):
        return None
    path = str(init_checkpoint).strip()
    if not path or path.lower() in {"null", "none"}:
        return None
    return path


@hydra.main(version_base="1.3", config_path=str(files("sense").joinpath("configs")), config_name="SenSE_CFM_Enhancement_FT")
def main(cfg):
    log_path = enable_console_file_logging(HydraConfig.get().runtime.output_dir)
    print(f"Console output is being logged to {log_path}", flush=True)
    if int(cfg.data.sample_rate) != 24_000:
        raise ValueError("The SenSE BigVGAN CFM enhancement path requires sample_rate=24000")
    if int(cfg.data.min_original_sample_rate) < 24_000:
        raise ValueError("min_original_sample_rate must be >= 24000 for clean speech")
    save_dir = Path(str(cfg.ckpts.save_dir))
    saved = list(save_dir.glob("model_*.pt")) if save_dir.is_dir() else []
    if bool(cfg.ckpts.resume) and not saved:
        raise FileNotFoundError(f"ckpts.resume=true but no Trainer checkpoint exists in {save_dir}")
    if not bool(cfg.ckpts.resume) and saved:
        raise FileExistsError(
            f"Refusing to start a fresh run in non-empty checkpoint directory {save_dir}; "
            "choose a new ckpts.save_dir or set ckpts.resume=true"
        )

    model_cls = hydra.utils.get_class(f"sense.model.{cfg.model.backbone}")
    model = CFM(
        transformer=model_cls(
            **cfg.model.arch,
            text_num_embeds=4096,
            mel_dim=cfg.model.mel_spec.n_mel_channels,
        ),
        mel_spec_kwargs=cfg.model.mel_spec,
        vocab_char_map=None,
        frac_lengths_mask=tuple(cfg.model.conditioning.clean_mask_ratio),
        frac_lengths_mask_noisy=tuple(cfg.model.conditioning.noisy_mask_ratio),
        audio_drop_prob=float(cfg.model.conditioning.audio_drop_prob),
        noisy_audio_drop_prob=0.0,
        text_drop_prob=0.0,
        cond_drop_prob=float(cfg.model.conditioning.cond_drop_prob),
    )
    init_checkpoint = _resolve_init_checkpoint(cfg)
    if init_checkpoint is None:
        print("ckpts.init_checkpoint is unset; training CFM from scratch", flush=True)
    else:
        print(f"Loading pretrained CFM from {init_checkpoint}", flush=True)
        load_pretrained_cfm(model, init_checkpoint)

    loader = create_online_dataloader(
        cfg.data.data_config,
        cfg.data.degradation_config,
        sample_rate=int(cfg.data.sample_rate),
        min_original_sample_rate=int(cfg.data.min_original_sample_rate),
        seconds=float(cfg.data.seconds),
        batch_size=int(cfg.data.batch_size_per_gpu),
        num_workers=int(cfg.data.num_workers),
        samples_per_epoch=cfg.data.samples_per_epoch,
        variable_length=bool(cfg.data.variable_length),
    )

    trainer = Trainer_CFM(
        model,
        epochs=int(cfg.optim.epochs),
        learning_rate=float(cfg.optim.learning_rate),
        num_warmup_updates=int(cfg.optim.num_warmup_updates),
        save_per_updates=int(cfg.ckpts.save_per_updates),
        keep_last_n_checkpoints=int(cfg.ckpts.keep_last_n_checkpoints),
        checkpoint_path=str(cfg.ckpts.save_dir),
        batch_size_per_gpu=int(cfg.data.batch_size_per_gpu),
        batch_size_type="sample",
        grad_accumulation_steps=int(cfg.optim.grad_accumulation_steps),
        max_grad_norm=float(cfg.optim.max_grad_norm),
        logger=cfg.ckpts.logger,
        wandb_project="CFM-SenSE-Enhancement",
        wandb_run_name=str(cfg.run_name),
        last_per_updates=int(cfg.ckpts.last_per_updates),
        log_samples=False,
        bnb_optimizer=bool(cfg.optim.bnb_optimizer),
        mel_spec_type=str(cfg.model.mel_spec.mel_spec_type),
        model_cfg_dict=OmegaConf.to_container(cfg, resolve=True),
        auto_resume=bool(cfg.ckpts.resume),
    )
    trainer.batch_processor = EnhancementBatchProcessor(
        str(cfg.model.s3.model_name),
        cfg.model.s3.download_root,
        trainer.accelerator.device,
    )
    trainer.train(loader, resumable_with_seed=int(cfg.seed))


if __name__ == "__main__":
    main()
