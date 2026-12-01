#!/usr/bin/env python3
"""OWSM evaluation of materialized training pairs, with crop-safe references.

Run inside the ESPnet image. Each transcribe worker uses a single visible NPU.
The score command reports original-text metrics only for untruncated pairs and
clean-ASR-reference consistency separately for the entire set.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def cache_dir(group):
    return Path(group["audio_dir"]) / "eval_asr/urgent2026"


def prepare(config):
    data = Path(config["reference_dir"])
    ids = [line.split()[0] for line in (data / "wav.scp").read_text().splitlines()]
    for group in config["groups"].values():
        out = cache_dir(group)
        out.mkdir(parents=True, exist_ok=True)
        paths = [Path(group["audio_dir"]) / f'{uid}.{group["extension"]}' for uid in ids]
        (out / "enhanced.scp").write_text("".join(f"{u} {p}\n" for u, p in zip(ids, paths)))
        for name in ("text", "utt2lang"):
            shutil.copy2(data / name, out / name)


def transcribe(config, job):
    import socket
    # ESPnet imports optional G2P resources from NLTK even for local BPE ASR.
    # Bound those incidental downloads so unavailable GitHub access cannot
    # hold model startup indefinitely. OWSM weights/tokenizer are local.
    socket.setdefaulttimeout(15)
    from enhance_dream.device import resolve_device, set_device
    from evaluation.urgent2026_asr import (
        OWSMRecognizer, generate_transcript_cache, load_evaluation_items, select_job,
    )
    device = set_device(resolve_device("npu:0"))
    model = str(Path(config["asr_model"]).resolve())
    recognizer = OWSMRecognizer(model_tag=model, device=str(device), beam_size=5)
    for name, group in config["groups"].items():
        if name == "clean":
            continue  # clean caches are already complete before this launch
        out = cache_dir(group)
        items = select_job(load_evaluation_items(
            out / "enhanced.scp", out / "text", out / "utt2lang"), num_splits=4, job=job)
        cache = out / f"transcripts.{job}.jsonl"
        if cache.exists():
            shutil.copy2(cache, cache.with_suffix(f".backup.{time.time_ns()}"))
        started = time.monotonic()
        records = generate_transcript_cache(items, cache, recognizer=recognizer, resume=True)
        result = {"group": name, "job": job, "count": len(records),
                  "seconds": time.monotonic() - started, "model": model,
                  "beam_size": 5, "device": str(device)}
        save(out / f"completion.{job}.json", result)
        print(json.dumps(result), flush=True)


def score(config):
    # ESPnet's text cleaner imports Whisper/Torch, but scoring is CPU-only and
    # should also work in a container without the Ascend driver mount.
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    from evaluation.urgent2026_score import (
        load_transcript_cache, score_transcripts, write_scoring_outputs,
    )
    pairs = [json.loads(line) for line in Path(config["pairs"]).read_text().splitlines()]
    expected = {row["id"] for row in pairs}
    full_ids = {row["id"] for row in pairs if not row["metadata"]["truncated"]}
    records = {}
    for name, group in config["groups"].items():
        rows = load_transcript_cache([cache_dir(group) / f"transcripts.{i}.jsonl" for i in range(1, 5)])
        if {r["utt_id"] for r in rows} != expected:
            raise ValueError(f"Incomplete/mismatched cache for {name}")
        records[name] = rows
    clean = {row["utt_id"]: row for row in records["clean"]}
    output = Path(config["output_dir"])
    report = {"num_pairs": len(pairs), "untruncated_pairs": len(full_ids),
              "asr": "OWSM v3.1 EBF, beam 5, URGENT whisper_basic normalization",
              "reference_notes": {
                  "original_text_untruncated": "Original Emilia metadata; no cropped utterances",
                  "clean_asr_all": "Pseudo reference: same recognizer on clean audio; not GT accuracy",
                  "language": "All groups use the same source metadata language labels",
                  "wer": "Whitespace tokenization; CER is more informative for Chinese/Japanese",
              }, "groups": {}}
    for name, rows in records.items():
        for row in rows:
            reference = clean[row["utt_id"]]
            for key in ("reference", "language_id", "model_tag", "beam_size"):
                if row[key] != reference[key]:
                    raise ValueError(f"{name}/{row['utt_id']} disagrees with clean on {key}")
        quality_source = json.loads(Path(config["groups"][name]["quality_summary"]).read_text())
        result = {"quality": quality_source["clean" if name == "clean" else "enhanced"]}
        profiles = {
            "original_text_untruncated": [r for r in rows if r["utt_id"] in full_ids],
            "clean_asr_all": [{**r, "reference": clean[r["utt_id"]]["hypothesis"]} for r in rows],
        }
        for profile, selected in profiles.items():
            scored, summary = score_transcripts(selected)
            summary["reference_type"] = profile
            summary["by_source_language"] = {
                lang: score_transcripts([r for r in selected if r["language_id"] == lang])[1]
                for lang in sorted({r["language_id"] for r in selected})
            }
            write_scoring_outputs(scored, summary, output / name / profile)
            result[profile] = summary
        report["groups"][name] = result
    save(output / "comparison.json", report)
    # Supersedes the old quality runner's hardcoded clean_gt_longcat label.
    import wandb
    (output / "wandb").mkdir(parents=True, exist_ok=True)
    with wandb.init(project="Dream-GSR-CFM", name=config["run_name"],
                    mode=os.environ.get("WANDB_MODE", "offline"),
                    dir=str(output / "wandb"), config=config) as run:
        metrics = {}
        for name, result in report["groups"].items():
            metrics.update({f"{name}/quality/{k}": v for k, v in result["quality"].items()})
            for profile in ("original_text_untruncated", "clean_asr_all"):
                metrics.update({f"{name}/{profile}/{k}": result[profile][k]
                                for k in ("WER", "CER", "CAcc", "num_utterances")})
        run.log(metrics)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "transcribe", "score"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--job", type=int, choices=(1, 2, 3, 4))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.command == "transcribe":
        if args.job is None:
            parser.error("transcribe requires --job")
        transcribe(config, args.job)
    elif args.command == "prepare":
        prepare(config)
    else:
        score(config)


if __name__ == "__main__":
    main()
