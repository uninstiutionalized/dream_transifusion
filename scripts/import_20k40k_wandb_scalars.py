"""Import original per-update losses as six ordinary W&B runs.

Unlike compare_20k40k_training.py's 100-update custom charts, these runs
preserve every optimizer update and use W&B's native scalar-history panels.
This is a log snapshot, not a training launcher or a live log tailer.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
from uuid import uuid4

from compare_20k40k_training import NOTES, ROOT, RUNS, read_evaluations, read_training


def metric_values(row):
    result = {f"train/{key}": value for key, value in row.items()}
    if "fm_conditioned" in row and "fm_dropped" in row:
        result["train/condition_gap"] = row["fm_dropped"] - row["fm_conditioned"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", default="dream-gsr")
    parser.add_argument("--wandb-mode", choices=["offline", "online"], default="offline")
    args = parser.parse_args()
    import wandb

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "import_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Choose a new snapshot output directory: {manifest_path}")
    snapshot = datetime.now(timezone.utc).isoformat(timespec="seconds")
    group = "20k40k-per-step-" + snapshot.replace(":", "")
    manifest = dict(snapshot_utc=snapshot, entity=args.entity, project=args.project,
                    group=group, mode=args.wandb_mode, aggregation_updates=1, runs=[])

    def save_manifest():
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(manifest_path)

    evaluations = read_evaluations()
    # Capture every log before uploading, so upload time does not skew snapshots.
    sources = []
    for spec in RUNS:
        rows, provenance = read_training(spec)
        assert [row["update"] for row in rows] == list(range(1, rows[-1]["update"] + 1))
        entry = dict(model=spec["key"], label=spec["label"], id=uuid4().hex[:8],
                     last_update=rows[-1]["update"], history_rows=len(rows),
                     source_directory=str(ROOT / "runs" / spec["directory"]),
                     provenance=provenance, status="pending")
        manifest["runs"].append(entry)
        sources.append((spec, rows, entry))
    save_manifest()

    notes = [note for note in NOTES if not note.startswith("曲线每 100")]
    notes.append("每个 optimizer update 保留原始标量，不做分桶平均或预平滑；重复 update 保留最后一次记录。")
    for spec, rows, entry in sources:
        started = time.monotonic()
        print(f"IMPORT_START {spec['key']} rows={len(rows)} id={entry['id']}", flush=True)
        run = wandb.init(
            id=entry["id"], entity=args.entity, project=args.project, mode=args.wandb_mode,
            dir=str(out), name=spec["label"] + " / per-step", group=group,
            job_type="historical-training-scalar-import",
            tags=["20k40k", "comparison", "per-step", "snapshot"],
            config=dict(model=spec, snapshot_utc=snapshot, aggregation_updates=1,
                        source_provenance=entry["provenance"], notes=notes,
                        scope="Original log import only; no training or new evaluation"),
            settings=wandb.Settings(init_timeout=60),
        )
        entry.update(status="importing", url=run.url, directory=str(Path(run.dir).parent))
        save_manifest()
        run.define_metric("train/update")
        run.define_metric("train/*", step_metric="train/update", step_sync=True)
        for row in rows:
            run.log(metric_values(row), step=row["update"])
            if row["update"] % 10000 == 0:
                print(f"IMPORT_PROGRESS {spec['key']} update={row['update']}", flush=True)
        run.summary["import/source_rows"] = len(rows)
        run.summary["import/last_update"] = rows[-1]["update"]
        run.summary["import/aggregation_updates"] = 1
        run.summary["import/complete"] = True
        for key in ("fm_loss", "fm_conditioned", "fm_dropped", "semantic_ce", "token_accuracy"):
            values = [row[key] for row in rows[-500:] if key in row]
            if values:
                run.summary[f"last500/{key}"] = statistics.fmean(values)
        for evaluation in evaluations:
            if evaluation["model"] != spec["key"]:
                continue
            condition = {"clean GT": "clean_gt", "Dream 2 steps": "dream2",
                         "joint Dream 2 steps": "joint_dream2"}[evaluation["condition"]]
            for key in ("SIG", "BAK", "OVRL", "P808", "UTMOS", "NISQA_MOS", "CAcc", "WER", "CER"):
                run.summary[f"existing_eval/{condition}/{key}"] = evaluation[key]
        selected = {1, 1000, 10000, 20000, 20001, rows[-1]["update"]}
        entry["verification_samples"] = [metric_values(row) for row in rows if row["update"] in selected]
        run.finish()
        entry.update(status="finished", import_seconds=round(time.monotonic() - started, 2))
        save_manifest()
        print(f"IMPORT_FINISHED {spec['key']} {entry['url']}", flush=True)
    print(f"MANIFEST {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
