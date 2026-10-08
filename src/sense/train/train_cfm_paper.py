"""Online SenSE Base CFM, explicit optimizer-update schedule, resumable stream."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from ema_pytorch import EMA
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from sense.data.duration_batching import (
    DurationBatchSampler,
    StressBatchSampler,
    prepare_duration_batches,
    select_stress_batches,
)
from sense.data.paper_online import FrameBatchSampler, PaperOnlineDataset, collate_pairs, worker_init
from sense.model import CFM, DiT
from sense.model.paper_frontend import PaperFrontend
from sense.train.cfm_tracking import log_wandb, start_wandb


def learning_rate_at(update, peak, warmup, total):
    """LR for a one-based optimizer update; schedule does not depend on world size."""
    if not 0 < warmup < total or not 1 <= update <= total:
        raise ValueError("Invalid schedule/update")
    return peak * (update / warmup if update <= warmup else (total - update) / (total - warmup))


def training_signature(config, data, world_size, batch_index=None):
    fields = {k: v for k, v in config.items() if k not in ("runtime", "wandb")}
    fields["runtime_math"] = {k: config["runtime"][k] for k in ("mixed_precision", "dsp_device")}
    fields["world_size"] = world_size
    # Descriptor content includes hashes of source path and duration manifests.
    paths = data["clean"] + data["noise"][config["noise_inventory"]] + data["rir"]
    fields["inventories"] = [json.loads(Path(p).read_text()) for p in paths]
    if batch_index is not None:
        fields["batch_index"] = batch_index.metadata["fingerprint"]
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def rng_state(device):
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "cpu": torch.get_rng_state()}
    if device.type != "cpu":
        state["accelerator"] = getattr(torch, device.type).get_rng_state(device).cpu()
    return state


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if device.type != "cpu":
        getattr(torch, device.type).set_rng_state(state["accelerator"], device)


def save_checkpoint(accelerator, model, optimizer, ema, config, signature, output, update):
    state = rng_state(accelerator.device)
    states = [None] * accelerator.num_processes
    if accelerator.num_processes > 1:
        torch.distributed.all_gather_object(states, state)
    else:
        states[0] = state
    if accelerator.is_main_process:
        checkpoint = {
            "model_state_dict": accelerator.unwrap_model(model).state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "ema_model_state_dict": ema.state_dict(),
            "scheduler_state_dict": {"completed_updates": update},
            "update": update,
            "rng_states": states,
            "config": config,
            "signature": signature,
            "format": "sense_paper_online_v1",
            "world_size": accelerator.num_processes,
            "scaler_state_dict": accelerator.scaler.state_dict() if accelerator.scaler else None,
        }
        target = output / f"model_{update}.pt"
        temporary = output / f"model_{update}.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(target)
        link = output / "model_last.pt.tmp"
        link.unlink(missing_ok=True)
        link.symlink_to(target.name)
        link.replace(output / "model_last.pt")
        keep = int(config["runtime"]["keep_checkpoints"])
        if keep > 0:
            old = sorted(output.glob("model_[0-9]*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
            for path in old[:-keep]:
                path.unlink()
        print(f"CHECKPOINT update={update} path={target}", flush=True)
    accelerator.wait_for_everyone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="src/sense/configs/SenSE_CFM_Paper_Online.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-updates", type=int, help="Absolute update limit; does not alter the LR schedule")
    parser.add_argument(
        "--stress-test", action="store_true", help="Repeat extreme real batches, up to 6 diagnostic updates"
    )
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    config = OmegaConf.to_container(
        OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.set)), resolve=True
    )
    runtime, optim, batch_cfg = config["runtime"], config["optim"], config["batch"]
    if config.get("stress_test") and not args.stress_test:
        raise ValueError("A resolved stress-test config cannot be used for ordinary training or resume")
    if args.stress_test:
        if args.resume or args.stop_after_updates is None or not 1 <= args.stop_after_updates <= 6:
            raise ValueError("Stress test requires --stop-after-updates 1..6 and cannot resume")
        if batch_cfg.get("sampling") != "duration":
            raise ValueError("Stress test requires duration batching")
        # Include this altered data stream in the resume signature.
        config["stress_test"] = "extreme_real_batches_v1"
    if not 0 < optim["warmup_updates"] < optim["total_updates"]:
        raise ValueError("Require 0 < warmup_updates < total_updates")
    if optim["accumulation"] < 1 or runtime["save_every"] < 1 or runtime["num_workers"] < 0:
        raise ValueError("Invalid accumulation/save/worker count")
    torch.set_num_threads(runtime["threads"])
    accelerator = Accelerator(
        mixed_precision=runtime["mixed_precision"],
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    if accelerator.num_processes > 1 and int(os.environ.get("LOCAL_WORLD_SIZE", "1")) != accelerator.num_processes:
        raise ValueError("This runner supports a single node only")
    output = args.output.resolve()
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    if not args.resume and (output / "model_last.pt").exists():
        raise FileExistsError("Output contains a checkpoint; pass --resume explicitly")
    data = json.loads(Path(config["data"]).read_text())
    dataset = PaperOnlineDataset(data, config["degradation"], config["noise_inventory"], batch_cfg["max_seconds"])
    # Missing sampling preserves compatibility with the old random-stream config.
    sampling = batch_cfg.get("sampling", "random")
    if sampling not in ("random", "duration"):
        raise ValueError(f"Unknown batch sampling mode: {sampling}")
    batch_index = None
    if sampling == "duration":
        divisor = accelerator.num_processes * optim["accumulation"]
        if batch_cfg["global_frames"] % divisor:
            raise ValueError("global_frames must be divisible by world_size * accumulation")
        with accelerator.main_process_first():
            batch_index = prepare_duration_batches(
                dataset.clean,
                Path(config["data"]).parent / "duration_batches",
                frame_budget=batch_cfg["global_frames"] // divisor,
                max_samples=batch_cfg["max_samples"],
                max_seconds=batch_cfg["max_seconds"],
            )
        accelerator.print(f"BATCH_INDEX batches={len(batch_index)} path={batch_index.descriptor}")
    signature = training_signature(config, data, accelerator.num_processes, batch_index)
    stress_cases = select_stress_batches(batch_index, dataset.clean) if args.stress_test else None
    if stress_cases:
        accelerator.print("STRESS_CASES " + json.dumps(stress_cases))
    set_seed(config["seed"])
    model = CFM(
        DiT(**config["model"], text_num_embeds=4096, mel_dim=100),
        mel_spec_kwargs={
            "target_sample_rate": 24000,
            "n_mel_channels": 100,
            "hop_length": 256,
            "win_length": 1024,
            "n_fft": 1024,
            "mel_spec_type": "bigvgan",
        },
        **config["cfm"],
    )
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optim["learning_rate"],
        betas=tuple(optim["betas"]),
        weight_decay=optim["weight_decay"],
        eps=optim["eps"],
    )
    model, optimizer = accelerator.prepare(model, optimizer)
    # Same EMA implementation and defaults as upstream Trainer_CFM.
    ema = (
        EMA(accelerator.unwrap_model(model), include_online_model=False).to(accelerator.device)
        if accelerator.is_main_process
        else None
    )
    frontend = PaperFrontend(accelerator.device, config["s3_root"], runtime["dsp_device"])
    start = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("signature") != signature:
            raise ValueError("Resume config/data/world size changed; use an identical training recipe")
        accelerator.unwrap_model(model).load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if ema is not None:
            ema.load_state_dict(checkpoint["ema_model_state_dict"], strict=True)
        if accelerator.scaler and checkpoint["scaler_state_dict"]:
            accelerator.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start = int(checkpoint["update"])
        restore_rng(checkpoint["rng_states"][accelerator.process_index], accelerator.device)
        del checkpoint
    else:
        set_seed(config["seed"] + accelerator.process_index)
    end = min(args.stop_after_updates or optim["total_updates"], optim["total_updates"])
    if end <= start:
        raise ValueError(f"Stop update {end} must exceed resume update {start}")
    sampler_kwargs = {
        "seed": config["seed"],
        "rank": accelerator.process_index,
        "world_size": accelerator.num_processes,
        "accumulation": optim["accumulation"],
        "start_update": start,
        "end_update": end,
    }
    if args.stress_test:
        sampler = StressBatchSampler(
            batch_index,
            stress_cases,
            **{k: v for k, v in sampler_kwargs.items() if k != "world_size"},
        )
    elif batch_index is not None:
        sampler = DurationBatchSampler(batch_index, **sampler_kwargs)
    else:
        sampler = FrameBatchSampler(
            dataset.clean,
            **sampler_kwargs,
            global_frames=batch_cfg["global_frames"],
            max_samples=batch_cfg["max_samples"],
            max_seconds=batch_cfg["max_seconds"],
        )
    kwargs = {
        "num_workers": runtime["num_workers"],
        "collate_fn": collate_pairs,
        "worker_init_fn": worker_init,
        "generator": torch.Generator().manual_seed(config["seed"]),
    }
    if runtime["num_workers"]:
        kwargs.update(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=2)
    # Already partitioned by sampler rank. Do not Accelerator.prepare the loader
    # (which would shard a second time and change the global frame budget).
    loader = DataLoader(dataset, batch_sampler=sampler, **kwargs)
    info = {
        "event": "START",
        "rank": accelerator.process_index,
        "world_size": accelerator.num_processes,
        "start_update": start,
        "stop_update": end,
        "total_updates": optim["total_updates"],
        "parameters": parameters,
        "cfm_device": str(next(model.parameters()).device),
        "s3_device": str(next(frontend.s3.parameters()).device),
        "dsp_device": str(frontend.dsp_device),
        "torch_version": torch.__version__,
        "signature": signature,
        "clean_files": len(dataset.clean),
        "noise_files": len(dataset.noise),
        "rir_files": len(dataset.rir),
        "local_microbatch_frame_budget": sampler.frame_budget,
        "global_frame_budget": batch_cfg["global_frames"],
        "batch_sampling": sampling,
        "batches_per_epoch": len(batch_index) if batch_index is not None else None,
        "stress_cases": stress_cases,
    }
    device_api = getattr(torch, accelerator.device.type) if accelerator.device.type in ("npu", "cuda") else None
    memory_device = next(model.parameters()).device
    if device_api is not None:
        properties = device_api.get_device_properties(memory_device)
        info.update(device_name=properties.name, device_total_bytes=properties.total_memory)
    print(json.dumps(info), flush=True)
    (output / f"runtime_rank{accelerator.process_index}.json").write_text(json.dumps(info, indent=2) + "\n")
    if accelerator.is_main_process:
        OmegaConf.save(OmegaConf.create(config), output / "resolved_config.yaml")
    wandb_enabled = config.get("wandb", {}).get("enabled", False)
    wandb_run = start_wandb(config, output, info, resume=bool(args.resume)) if accelerator.is_main_process else None
    accelerator.wait_for_everyone()
    iterator = iter(loader)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    trace = (output / f"pairs_rank{accelerator.process_index}.jsonl").open("a")
    metrics = (output / "metrics.jsonl").open("a") if accelerator.is_main_process else None
    memory_log = (
        (output / f"memory_rank{accelerator.process_index}.jsonl").open("a") if runtime.get("profile_memory") else None
    )
    for update in range(start + 1, end + 1):
        if memory_log and device_api is not None:
            device_api.synchronize()
            device_api.reset_peak_memory_stats(memory_device)
        began = time.monotonic()
        lr = learning_rate_at(update, optim["learning_rate"], optim["warmup_updates"], optim["total_updates"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss_sum, valid_frames, samples, padded_frames = 0.0, 0, 0, 0
        for micro in range(optim["accumulation"]):
            pairs = next(iterator)
            features = frontend(pairs)
            if update <= start + runtime["trace_updates"]:
                for row, pair in enumerate(pairs):
                    trace.write(
                        json.dumps(
                            dict(
                                update=update,
                                rank=accelerator.process_index,
                                mel_frames=int(features["lens"][row]),
                                s3_tokens=int((features["text"][row] >= 0).sum()),
                                **pair["metadata"],
                            )
                        )
                        + "\n"
                    )
                trace.flush()
            valid_frames += int(features["lens"].sum())
            padded_frames += features["inp"].shape[0] * features["inp"].shape[1]
            samples += len(pairs)
            sync = contextlib.nullcontext() if micro == optim["accumulation"] - 1 else accelerator.no_sync(model)
            with sync:
                with accelerator.autocast():
                    loss, _, _ = model(**features)
                finite = accelerator.reduce(torch.isfinite(loss).float(), reduction="sum")
                if int(finite) != accelerator.num_processes:
                    raise FloatingPointError(f"Nonfinite loss at update {update}")
                accelerator.backward(loss / optim["accumulation"])
            loss_sum += float(loss.detach()) / optim["accumulation"]
            del features, loss
        grad = accelerator.clip_grad_norm_(model.parameters(), optim["max_grad_norm"])
        if not torch.isfinite(grad):
            raise FloatingPointError(f"Nonfinite gradient at update {update}")
        optimizer.step()
        if accelerator.optimizer_step_was_skipped:
            raise FloatingPointError("Optimizer step skipped; refusing to count it as a paper update")
        optimizer.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update()
        if memory_log and device_api is not None:
            device_api.synchronize()
            free_bytes, total_bytes = device_api.mem_get_info(memory_device)
            memory = {
                "update": update,
                "rank": accelerator.process_index,
                "peak_allocated_bytes": device_api.max_memory_allocated(memory_device),
                "peak_reserved_bytes": device_api.max_memory_reserved(memory_device),
                "allocated_bytes": device_api.memory_allocated(memory_device),
                "reserved_bytes": device_api.memory_reserved(memory_device),
                "device_free_bytes": free_bytes,
                "device_total_bytes": total_bytes,
            }
            memory_log.write(json.dumps(memory) + "\n")
            memory_log.flush()
            print("MEMORY " + json.dumps(memory), flush=True)
        values = accelerator.reduce(
            torch.tensor([loss_sum, valid_frames, samples, padded_frames], device=accelerator.device), reduction="sum"
        )
        record = {
            "update": update,
            "loss": float(values[0]) / accelerator.num_processes,
            "lr": lr,
            "grad_norm": float(grad),
            "valid_frames": int(values[1]),
            "samples": int(values[2]),
            "padded_frames": int(values[3]),
            "padding_fraction": 1 - float(values[1] / values[3]),
            "seconds": time.monotonic() - began,
        }
        memory_by_rank = None
        if wandb_enabled and memory_log and device_api is not None:
            memory_values = accelerator.gather(
                torch.tensor(
                    [
                        [
                            memory[key] / 2**30
                            for key in ("peak_allocated_bytes", "peak_reserved_bytes", "device_free_bytes")
                        ]
                    ],
                    dtype=torch.float32,
                    device=accelerator.device,
                )
            )
            if accelerator.is_main_process:
                memory_by_rank = memory_values.cpu().tolist()
        if accelerator.is_main_process:
            metrics.write(json.dumps(record) + "\n")
            metrics.flush()
            print("STEP " + json.dumps(record), flush=True)
            if wandb_run is not None:
                log_wandb(wandb_run, record, memory_by_rank)
        if update % runtime["save_every"] == 0 or update == end:
            save_checkpoint(accelerator, model, optimizer, ema, config, signature, output, update)
            if wandb_run is not None:
                wandb_run.summary["last_checkpoint_update"] = update
                wandb_run.summary["last_checkpoint_path"] = str(output / f"model_{update}.pt")
    trace.close()
    if metrics:
        metrics.close()
    if memory_log:
        memory_log.close()
    if wandb_run is not None:
        wandb_run.summary["completed_updates"] = end
        wandb_run.finish()
    print(f"COMPLETE rank={accelerator.process_index} update={end}", flush=True)
    accelerator.end_training()


if __name__ == "__main__":
    main()
