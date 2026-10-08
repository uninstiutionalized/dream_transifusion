"""Optional rank-zero W&B tracking for the online CFM runner."""

from __future__ import annotations

import json
import uuid


def start_wandb(config, output, runtime_info, *, resume=False):
    """Initialize explicitly requested tracking; never silently fall back offline."""
    settings = config.get("wandb", {})
    if not settings.get("enabled", False):
        return None
    import wandb

    metadata_path = output / "wandb_run.json"
    previous = json.loads(metadata_path.read_text()) if resume and metadata_path.exists() else None
    mode = settings.get("mode", "online")
    if mode not in ("online", "offline"):
        raise ValueError("W&B mode must be online or offline")
    project = settings.get("project", "CFM-SenSE")
    entity = settings.get("entity")
    if previous and (previous["project"] != project or (entity and previous["entity"] != entity)):
        raise ValueError("Resume must use the original W&B entity/project")
    run = wandb.init(
        project=project,
        entity=entity or (previous["entity"] if previous else None),
        name=settings.get("name") or output.name,
        id=previous["id"] if previous else uuid.uuid4().hex[:8],
        resume="must" if previous and mode == "online" else None,
        mode=mode,
        dir=str(output),
        config=config,
        tags=["cfm", "emilia", "online-degradation", "gt-s3-tokens"],
        save_code=False,
    )
    if mode == "online" and run.offline:
        run.finish(exit_code=1)
        raise RuntimeError("Online W&B tracking was requested but the run is offline")
    run.define_metric("update")
    run.define_metric("train/*", step_metric="update")
    run.define_metric("memory/*", step_metric="update")
    run.config.update({"runtime_info": runtime_info}, allow_val_change=True)
    metadata = {"id": run.id, "entity": run.entity, "project": run.project, "url": run.url, "mode": mode}
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("WANDB " + json.dumps(metadata), flush=True)
    return run


def log_wandb(run, record, memory_by_rank=None):
    values = {"update": record["update"]}
    values.update({f"train/{key}": value for key, value in record.items() if key != "update"})
    values["train/cfm_loss"] = values.pop("train/loss")
    seconds = max(record["seconds"], 1e-9)
    values["train/frames_per_second"] = record["valid_frames"] / seconds
    values["train/audio_hours_per_step"] = record["valid_frames"] * 256 / 24000 / 3600
    if memory_by_rank is not None:
        names = ("peak_allocated_gib", "peak_reserved_gib", "end_free_gib")
        for rank, row in enumerate(memory_by_rank):
            values.update({f"memory/rank{rank}/{key}": value for key, value in zip(names, row)})
        values["memory/max_peak_allocated_gib"] = max(row[0] for row in memory_by_rank)
        values["memory/max_peak_reserved_gib"] = max(row[1] for row in memory_by_rank)
        values["memory/min_end_free_gib"] = min(row[2] for row in memory_by_rank)
    run.log(values, step=record["update"])
