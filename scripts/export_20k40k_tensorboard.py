"""Export retained training histories with common TensorBoard tags.

Preserves individual optimizer updates. Source event files and training jobs
are untouched. Event wall times represent export time; compare the Step axis.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import tempfile
import time

from compare_20k40k_training import RUNS, read_training
from import_20k40k_wandb_scalars import metric_values


NAMES = {
    "s3": "S3_clean_8NPU",
    "longcat": "LongCat_official_8NPU",
    "dream": "Dream7B_joint_warmstart",
    "native": "Native_DLM_CFM",
    "ctc": "Frozen_CTC_CFM",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from tensorboard.compat.proto import event_pb2, summary_pb2
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    snapshot = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sources = [(spec, *read_training(spec)) for spec in RUNS]
    manifest = dict(snapshot_utc=snapshot, aggregation_updates=1, wall_time="export time; use Step axis", runs=[])
    # The no-TensorFlow GFile implementation reopens the file on every append.
    # Generate on node-local disk, then copy each complete event file to NFS.
    staging = tempfile.TemporaryDirectory(prefix="dream-gsr-tensorboard-")
    for spec, rows, provenance in sources:
        directory = out / NAMES[spec["key"]]
        local = Path(staging.name) / directory.name
        writer = EventFileWriter(str(local))
        for row in rows:
            summary = summary_pb2.Summary(value=[summary_pb2.Summary.Value(tag=tag, simple_value=value)
                for tag, value in metric_values(row).items()])
            writer.add_event(event_pb2.Event(wall_time=time.time(), step=row["update"], summary=summary))
        writer.close()
        count = 0
        for path in sorted(local.glob("events.out.tfevents.*")):
            for event in LegacyEventFileLoader(str(path)).Load():
                if not event.HasField("summary"):
                    continue
                original = rows[count]
                assert event.step == count + 1 == original["update"]
                expected = metric_values(original)
                actual = {value.tag: value.simple_value for value in event.summary.value}
                assert actual.keys() == expected.keys()
                assert all(math.isclose(actual[key], value, rel_tol=1e-6, abs_tol=1e-10)
                           for key, value in expected.items()), (spec["key"], event.step)
                count += 1
        assert count == len(rows)
        directory.mkdir()
        for path in local.glob("events.out.tfevents.*"):
            destination = directory / path.name
            temporary = directory / ("copying-" + path.name)
            shutil.copyfile(path, temporary)
            temporary.replace(destination)
        manifest["runs"].append(dict(model=spec["key"], name=directory.name, directory=str(directory),
                                     last_update=rows[-1]["update"], verified_rows=count, provenance=provenance))
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(f"TENSORBOARD_VERIFIED {spec['key']} steps={count} directory={directory}", flush=True)
    staging.cleanup()
    print(f"TENSORBOARD_LOGDIR {out}", flush=True)


if __name__ == "__main__":
    main()
