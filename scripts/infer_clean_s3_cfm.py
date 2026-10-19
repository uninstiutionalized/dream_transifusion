#!/usr/bin/env python3
"""Paired clean-S3 ablation: clean -> S3, noisy -> CFM Mel condition.

The parent validates all pairs and stages checkpoints once on node-local disk.
Each NPU worker extracts one disjoint shard's S3 codes once, then reuses exactly
those codes for every CFM. No Dream model or clean Mel condition is involved.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def paired_files(noisy_dir, clean_dir, expected_count):
    def index(directory):
        result = {}
        for path in sorted(Path(directory).rglob("*")):
            if path.suffix.lower() not in {".wav", ".flac"}:
                continue
            if path.stem in result:
                raise ValueError(f"Duplicate audio ID: {path}")
            result[path.stem] = path
        if not result:
            raise ValueError(f"No audio in {directory}")
        return result

    noisy, clean = index(noisy_dir), index(clean_dir)
    if len(noisy) != expected_count or set(noisy) != set(clean):
        raise ValueError(f"Pair mismatch: noisy={len(noisy)}, clean={len(clean)}, "
                         f"missing={sorted(set(noisy) - set(clean))[:10]}, "
                         f"extra={sorted(set(clean) - set(noisy))[:10]}")
    rows = []
    for key, path in noisy.items():
        if path.samefile(clean[key]):
            raise ValueError(f"Clean and noisy resolve to the same file: {key}")
        ni, ci = sf.info(path), sf.info(clean[key])
        if min(ni.frames, ci.frames) <= 0 or abs(ni.duration - ci.duration) > 0.001:
            raise ValueError(f"Unaligned durations for {key}: {ni.duration}, {ci.duration}")
        rows.append(dict(id=key, noisy=str(path.resolve()), clean=str(clean[key].resolve()),
                         duration=ni.duration, noisy_sr=ni.samplerate, clean_sr=ci.samplerate))
    return rows


def check_module(name, model, device):
    import torch
    params = list(model.parameters())
    assert params and all(p.device == device for p in params), name
    print("ORACLE_DEVICE", name, str(params[0].device), str(params[0].dtype), flush=True)

    def pre_hook(module, args, kwargs):
        tensors = [x for x in (*args, *kwargs.values()) if isinstance(x, torch.Tensor)]
        print("ORACLE_INPUT", name, [(str(x.device), str(x.dtype), list(x.shape))
                                    for x in tensors], flush=True)
        assert all(x.device == device for x in tensors), name
        handle.remove()

    handle = model.register_forward_pre_hook(pre_hook, with_kwargs=True)


def worker(args, pairs, checkpoints):
    import torch
    from enhance_dream.device import resolve_device, set_device
    from enhance_dream.inference import (
        _resample_waveform, _fit_restored_length, _varlen_chunk_starts,
        _scale_sample_count, _stitch_chunks_with_crossfade,
    )
    from enhance_dream.s3tokenizer_target import S3TokenizerTarget
    from enhance_dream.sense_flow_decoder import SenseFlowDecoder

    torch.set_num_threads(4)
    device = set_device(resolve_device(f"npu:{args.worker_index}"))
    out = Path(args.output_dir)
    rows = pairs[args.worker_index::args.workers]
    if not rows:
        raise ValueError("Empty shard")

    def load_mono(path):
        wave, sr = sf.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(wave.mean(axis=1)), sr

    def to24(count):
        return _scale_sample_count(count, source_sample_rate=16000, target_sample_rate=24000)

    tokenizer = S3TokenizerTarget(device=device, sample_rate=16000)
    check_module("s3", tokenizer.model, device)
    if hasattr(tokenizer.model, "encoder"):
        check_module("s3.encoder", tokenizer.model.encoder, device)
    prepared, token_manifest = [], []
    with torch.inference_mode():
        for row in rows:
            noisy, noisy_sr = load_mono(row["noisy"])
            clean, clean_sr = load_mono(row["clean"])
            noisy16 = _resample_waveform(noisy, noisy_sr, 16000)
            clean16 = _resample_waveform(clean, clean_sr, 16000)
            total = noisy16.numel()
            if abs(clean16.numel() - total) > 16:
                raise ValueError(f"Resampled pair mismatch: {row['id']}")
            clean16 = _fit_restored_length(clean16, total)
            noisy24 = _fit_restored_length(_resample_waveform(noisy, noisy_sr, 24000), to24(total))
            starts = _varlen_chunk_starts(total, 160000, 144000)
            chunks = []
            for start in starts:
                valid = min(160000, total - start)
                codes, lengths = tokenizer.encode_wav_with_lengths(
                    clean16[start:start + valid].unsqueeze(0), sample_rate=16000)
                assert codes.device == device and lengths.device == device
                codes = codes[0, :int(lengths[0])].cpu().tolist()
                chunks.append(dict(start16=start, valid16=valid, codes=codes))
            provenance = dict(**row, total16=total, chunks=chunks)
            token_manifest.append(provenance)
            prepared.append((provenance, noisy24))
        token_path = out / f"clean_s3_shard{args.worker_index}.json"
        write_json(token_path, token_manifest)
        token_hash = hashlib.sha256(token_path.read_bytes()).hexdigest()
        print(f"ORACLE_TOKENS_READY shard={args.worker_index} files={len(rows)} sha256={token_hash}", flush=True)
        del tokenizer
        gc.collect()
        torch.npu.empty_cache()

        for checkpoint in checkpoints:
            name = checkpoint["name"]
            model_out = out / name
            model_out.mkdir(exist_ok=True)
            decoder = SenseFlowDecoder(
                fm_ckpt_path=checkpoint.get("local_path", checkpoint["path"]), device=device,
                nfe_step=8, cfg_strength=0.5, cfg_null_mode="token_and_noisy",
                sway_sampling_coef=-1, seed=0, ode_method="euler", match_rms=True)
            check_module(f"{name}.cfm", decoder.fm_model, device)
            check_module(f"{name}.transformer", decoder.fm_model.transformer, device)
            check_module(f"{name}.vocoder", decoder.vocoder, device)
            started = time.monotonic()
            with (model_out / f"manifest_shard{args.worker_index}.jsonl").open("x") as manifest:
                for index, (row, noisy24) in enumerate(prepared):
                    parts, starts24 = [], []
                    for chunk in row["chunks"]:
                        start, valid = to24(chunk["start16"]), to24(chunk["valid16"])
                        condition = noisy24[start:start + valid]
                        # Match Dream's long-file tail padding before Mel extraction.
                        if row["total16"] > 160000:
                            condition = _fit_restored_length(condition, 240000)
                        codes = torch.tensor([chunk["codes"]], dtype=torch.long, device=device)
                        wave = decoder.decode_to_wav(
                            codes, condition_wav=condition.unsqueeze(0), condition_sample_rate=24000,
                            valid_lengths=torch.tensor([valid], device=device),
                            code_lengths=torch.tensor([codes.shape[1]], device=device))[0]
                        assert torch.isfinite(wave).all(), row["id"]
                        # Dream's restore_waveform_chunks also pads the vocoder
                        # tail to source duration, including native-length files.
                        wave = _fit_restored_length(wave, valid)
                        parts.append(wave)
                        starts24.append(start)
                    wave = (_stitch_chunks_with_crossfade(parts, starts24, to24(row["total16"]))
                            if len(parts) > 1 else parts[0])
                    output_path = model_out / f"{row['id']}.wav"
                    if output_path.exists():
                        raise FileExistsError(output_path)
                    sf.write(output_path, wave.numpy(), 24000, subtype="PCM_16")
                    manifest.write(json.dumps(dict(
                        id=row["id"], noisy=row["noisy"], clean=row["clean"],
                        checkpoint=checkpoint["path"], output=str(output_path),
                        output_samples=wave.numel(), chunks=len(parts),
                        clean_s3_sha256=token_hash)) + "\n")
                    manifest.flush()
                    if (index + 1) % 20 == 0 or index + 1 == len(rows):
                        print(f"ORACLE_PROGRESS {name} shard={args.worker_index} "
                              f"{index+1}/{len(rows)} elapsed={time.monotonic()-started:.1f}s", flush=True)
            write_json(model_out / f"summary_shard{args.worker_index}.json", dict(
                processed=len(rows), failed=0, seconds=time.monotonic()-started,
                checkpoint=checkpoint["path"], clean_s3_sha256=token_hash,
                peak_npu_allocated_bytes=torch.npu.max_memory_allocated(device)))
            del decoder
            gc.collect()
            torch.npu.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noisy-dir", required=True)
    parser.add_argument("--clean-dir", required=True)
    parser.add_argument("--checkpoints-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, choices=(1, 4), default=4)
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--expected-count", type=int, default=1023)
    parser.add_argument("--smoke", action="store_true", help="Select shortest, longest, and closest above 10s")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    pairs = paired_files(args.noisy_dir, args.clean_dir, args.expected_count)
    checkpoints = json.loads(Path(args.checkpoints_json).read_text())
    names = [row["name"] for row in checkpoints]
    if not names or len(set(names)) != len(names) or any(
            n in {".", ".."} or Path(n).name != n for n in names):
        raise ValueError("Checkpoint names must be unique directory names")
    for ckpt in checkpoints:
        if not Path(ckpt["path"]).is_file():
            raise FileNotFoundError(ckpt["path"])
    if args.smoke:
        ordered = sorted(pairs, key=lambda x: x["duration"])
        selected = [ordered[0], ordered[-1]]
        above_cap = [r for r in ordered if r["duration"] > 10]
        if above_cap:
            selected.append(above_cap[0])
        pairs = list({r["id"]: r for r in selected}.values())
    print("ORACLE_PAIRS", len(pairs), flush=True)
    if args.validate_only:
        print(json.dumps(pairs[:3], indent=2))
        return
    if args.worker_index is not None:
        worker(args, pairs, checkpoints)
        return

    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "inference_meta.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {out}")
    metadata = dict(status="preparing", noisy_dir=args.noisy_dir, clean_dir=args.clean_dir,
                    checkpoints=checkpoints, expected_files=len(pairs), workers=args.workers,
                    token_source="paired_clean_per_chunk", cfm_condition="noisy",
                    cfm_nfe=8, cfg_strength=0.5, cfg_null_mode="token_and_noisy",
                    seed=0, seed_policy="reset_per_decode", ode="euler", sway_sampling_coef=-1,
                    chunk_seconds=10, overlap_seconds=1, batch_per_device=1,
                    learning_rate=None, warmup_steps=None, cond_drop_prob=None)
    write_json(out / "inference_meta.json", metadata)
    write_json(out / "pairs.json", pairs)
    with tempfile.TemporaryDirectory(prefix="oracle-cfm-") as local_dir:
        staged = []
        for ckpt in checkpoints:
            path = Path(ckpt["path"])
            local_path = Path(local_dir) / (ckpt["name"] + path.suffix)
            print("ORACLE_STAGE", str(path), flush=True)
            shutil.copyfile(path, local_path)
            staged.append(dict(**ckpt, local_path=str(local_path)))
        staged_config = Path(local_dir) / "checkpoints.json"
        write_json(staged_config, staged)
        processes, handles = [], []
        env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                   OPENBLAS_NUM_THREADS="4", CFM_CPU_THREADS="4", PYTHONUNBUFFERED="1")
        metadata["status"] = "running"
        write_json(out / "inference_meta.json", metadata)
        try:
            for shard in range(args.workers):
                log = (out / f"shard{shard}.log").open("x")
                handles.append(log)
                command = [sys.executable, str(Path(__file__).resolve()),
                           "--noisy-dir", args.noisy_dir, "--clean-dir", args.clean_dir,
                           "--checkpoints-json", str(staged_config), "--output-dir", str(out),
                           "--workers", str(args.workers), "--worker-index", str(shard),
                           "--expected-count", str(args.expected_count)]
                if args.smoke:
                    command.append("--smoke")
                processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env))
            codes = [process.wait() for process in processes]
            if any(codes):
                raise RuntimeError(f"Oracle worker exit codes: {codes}; see {out}/shard*.log")
        except BaseException as exc:
            metadata.update(status="failed", error=repr(exc))
            write_json(out / "inference_meta.json", metadata)
            raise
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
            for handle in handles:
                handle.close()
    for name in names:
        assert len(list((out / name).glob("fileid_*.wav"))) == len(pairs), name
    metadata["status"] = "completed"
    write_json(out / "inference_meta.json", metadata)
    print("ORACLE_COMPLETED", str(out), flush=True)


if __name__ == "__main__":
    main()
