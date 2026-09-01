"""Train a SenSE semantic LLM from scratch with Dream-GSR online degradation."""

import os
import random
from importlib.resources import files
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from sense.data import create_dream_gsr_dataloader
from sense.model import Trainer_LLM
from sense.model.llm_online_batch import LLMOnlineBatchProcessor
from sense.train.console_logging import enable_console_file_logging


os.chdir(str(files("sense").joinpath("../..")))


@hydra.main(
    version_base="1.3",
    config_path=str(files("sense").joinpath("configs")),
    config_name="SenSE_LLM_Online_16k_Stage1",
)
def main(cfg):
    log_path = enable_console_file_logging(HydraConfig.get().runtime.output_dir)
    print(f"Console output is being logged to {log_path}", flush=True)
    if int(cfg.data.sample_rate) != 16_000:
        raise ValueError("This SenSE Whisper LLM training path requires data.sample_rate=16000")
    if str(cfg.model.arch.encoder_name) != "whisper":
        raise ValueError("The Dream-GSR reference experiment uses the Whisper encoder")
    if int(cfg.model.arch.vocab_size) != 4096 or int(cfg.model.token_eos) != 4098:
        raise ValueError("S3Tokenizer-v1 requires vocab_size=4096 and token_eos=4098")

    seed = int(cfg.seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    save_dir = Path(str(cfg.ckpts.save_dir))
    saved = list(save_dir.glob("model_*.pt")) if save_dir.is_dir() else []
    if bool(cfg.ckpts.resume) and not saved:
        raise FileNotFoundError(f"ckpts.resume=true but no Trainer checkpoint exists in {save_dir}")
    if not bool(cfg.ckpts.resume) and saved:
        raise FileExistsError(
            f"Refusing to start a random-initialized run in non-empty checkpoint directory {save_dir}; "
            "choose a new ckpts.save_dir or set ckpts.resume=true"
        )

    model_cls = hydra.utils.get_class(f"sense.model.{cfg.model.backbone}")
    model = model_cls(**cfg.model.arch)
    loader = create_dream_gsr_dataloader(
        cfg.data.dream_gsr_root,
        cfg.data.data_config,
        cfg.data.degradation_config,
        sample_rate=int(cfg.data.sample_rate),
        seconds=float(cfg.data.seconds),
        batch_size=int(cfg.data.batch_size_per_gpu),
        num_workers=int(cfg.data.num_workers),
        samples_per_epoch=cfg.data.samples_per_epoch,
        variable_length=bool(cfg.data.variable_length),
        length_bucketing=bool(cfg.data.length_bucketing),
        length_bucket_boundaries_sec=list(cfg.data.length_bucket_boundaries_sec),
        duration_index_dir=cfg.data.duration_index_dir,
        degradation_seed=int(cfg.data.degradation_seed),
    )

    trainer = Trainer_LLM(
        model,
        epochs=int(cfg.optim.epochs),
        learning_rate=float(cfg.optim.learning_rate),
        num_warmup_updates=int(cfg.optim.num_warmup_updates),
        save_per_updates=int(cfg.ckpts.save_per_updates),
        keep_last_n_checkpoints=int(cfg.ckpts.keep_last_n_checkpoints),
        checkpoint_path=str(save_dir),
        batch_size_per_gpu=int(cfg.data.batch_size_per_gpu),
        batch_size_type="sample",
        grad_accumulation_steps=int(cfg.optim.grad_accumulation_steps),
        max_grad_norm=float(cfg.optim.max_grad_norm),
        logger=cfg.ckpts.logger,
        wandb_project="LLM-SenSE-Online",
        wandb_run_name=str(cfg.run_name),
        last_per_updates=int(cfg.ckpts.last_per_updates),
        log_samples=False,
        bnb_optimizer=bool(cfg.optim.bnb_optimizer),
        mel_spec_type="whisper",
        model_cfg_dict=OmegaConf.to_container(cfg, resolve=True),
        max_updates=int(cfg.optim.max_updates),
        auto_resume=bool(cfg.ckpts.resume),
        scheduler_restart_update=cfg.optim.get("scheduler_restart_update"),
        accelerate_kwargs={"mixed_precision": str(cfg.optim.mixed_precision)},
    )
    trainer.batch_processor = LLMOnlineBatchProcessor(
        str(cfg.model.s3.model_name),
        cfg.model.s3.download_root,
        trainer.accelerator.device,
        sample_rate=int(cfg.data.sample_rate),
        token_eos=int(cfg.model.token_eos),
    )
    trainer.train(loader, resumable_with_seed=seed)


if __name__ == "__main__":
    main()
