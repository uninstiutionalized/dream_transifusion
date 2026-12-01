#!/usr/bin/env python3
"""Noisy LongCat semantic tokens + noisy Mel -> trained CFM -> BigVGAN.

No Dream/S3 predictions or reference clean audio enter this inference path.
The parent stages both checkpoints once on node-local storage; workers own
disjoint file shards and preserve the existing 10 s / 1 s overlap convention.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def scan_inputs(directory, expected):
    files = sorted(Path(directory).glob("fileid_*.flac"))
    ids = [p.stem for p in files]
    if len(files) != expected or len(set(ids)) != expected:
        raise ValueError(f"Expected {expected} unique inputs, found {len(files)}")
    rows = []
    for p in files:
        info = sf.info(p)
        if info.frames <= 0 or info.channels != 1:
            raise ValueError(f"Invalid input: {p}")
        rows.append(dict(id=p.stem, input=str(p.resolve()),
                         frames=info.frames, sample_rate=info.samplerate))
    return rows


def audit_module(name, module, device):
    import torch
    parameters = list(module.parameters())
    if not parameters or any(p.device != device for p in parameters):
        raise RuntimeError(f"{name} parameters are not on {device}")
    record = dict(device=str(device), dtype=str(parameters[0].dtype),
                  parameters=sum(p.numel() for p in parameters))

    def first_forward(mod, args, kwargs):
        tensors = [x for x in (*args, *kwargs.values()) if isinstance(x, torch.Tensor)]
        if any(x.device != device for x in tensors):
            raise RuntimeError(f"{name} received tensors outside {device}")
        print("LONGCAT_INPUT", name,
              [(str(x.device), str(x.dtype), list(x.shape)) for x in tensors], flush=True)
        handle.remove()

    handle = module.register_forward_pre_hook(first_forward, with_kwargs=True)
    return record


def worker(args):
    import torch
    from enhance_dream.device import resolve_device, set_device
    from enhance_cfm.longcat_frontend import _load_semantic_tokenizer, encode_official_longcat_semantics
    from enhance_dream.sense_flow_decoder import SenseFlowDecoder
    from enhance_dream.inference import (
        _fit_restored_length, _resample_waveform, _scale_sample_count,
        _stitch_chunks_with_crossfade, _varlen_chunk_starts,
        _peak_normalize_waveform,
    )

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = set_device(resolve_device(f"npu:{args.worker_index}"))
    out = Path(args.output_dir)
    shard = out / f"shard{args.worker_index}"
    shard.mkdir()
    meta = json.loads((out / "inference_meta.json").read_text())
    rows = json.loads((out / "inputs.json").read_text())[args.worker_index::args.workers]
    semantic_rows = None
    if args.semantic_input_dir:
        semantic_rows = {
            row["id"]: row for row in scan_inputs(Path(args.semantic_input_dir), args.expected_count)
        }
    tokenizer_cfg = meta["training_config"]["semantic_tokenizer"]
    tokenizer = _load_semantic_tokenizer(
        Path(tokenizer_cfg["longcat_root"]), Path(args.local_semantic), device)
    decoder = SenseFlowDecoder(
        fm_config_path=out / "cfm_inference.yaml", fm_ckpt_path=args.local_cfm,
        device=device, nfe_step=8, cfg_strength=0.5,
        cfg_null_mode="token_and_noisy", seed=0, sway_sampling_coef=-1,
        ode_method="euler", match_rms=True)
    audit = {name: audit_module(name, module, device) for name, module in (
        ("longcat", tokenizer), ("cfm", decoder.fm_model),
        ("vocoder", decoder.vocoder))}
    embedding = decoder.fm_model.transformer.text_embed.text_embed
    if embedding.num_embeddings != 8193:
        raise RuntimeError(f"Wrong semantic vocabulary: {embedding.num_embeddings}")
    import alias_free_activation.torch.filter as filter_module
    audit.update(hostname=socket.gethostname(), device=str(device),
                 text_num_embeddings=embedding.num_embeddings,
                 padding_source=filter_module.__file__,
                 mel_device=str(decoder.mel_spec.dummy.device))
    if "index_select" not in Path(filter_module.__file__).read_text():
        raise RuntimeError("BigVGAN NPU replicate-padding fix is missing")
    write_json(shard / "devices.json", audit)
    print("LONGCAT_READY", args.worker_index, device, len(rows), flush=True)
    started = time.monotonic()

    def to24(count):
        return _scale_sample_count(count, source_sample_rate=16000, target_sample_rate=24000)

    def prepare_waveform(wave, source_rate, target_rate):
        wave = _resample_waveform(wave, source_rate, target_rate)
        # Materialized Pairs outputs already contain the training crop and
        # degradation gains. Renormalizing them changes the token condition.
        return wave if args.preserve_input_amplitude else _peak_normalize_waveform(wave)

    with torch.inference_mode(), (shard / "manifest.jsonl").open("x") as manifest:
        for index, row in enumerate(rows):
            begin = time.monotonic()
            audio, sr = sf.read(row["input"], dtype="float32")
            noisy = torch.from_numpy(audio)
            # External recordings follow the existing peak-normalized path;
            # exported training pairs must retain their post-degradation gain.
            noisy16 = prepare_waveform(noisy, sr, 16000)
            total = noisy16.numel()
            noisy24 = _fit_restored_length(
                prepare_waveform(noisy, sr, 24000),
                to24(total),
            )
            parts, starts24, chunks = [], [], []
            for start in _varlen_chunk_starts(total, 160000, 144000):
                valid = min(160000, total - start)
                semantic_path = row["input"] if semantic_rows is None else semantic_rows[row["id"]]["input"]
                semantic_audio, semantic_sr = sf.read(semantic_path, dtype="float32")
                semantic16 = prepare_waveform(torch.from_numpy(semantic_audio), semantic_sr, 16000)
                semantic16 = _fit_restored_length(semantic16, total)
                semantic_wave = semantic16[start:start + valid].unsqueeze(0).to(device)
                lengths = torch.tensor([valid], dtype=torch.long, device=device)
                codes, code_lengths, _, _ = encode_official_longcat_semantics(tokenizer, semantic_wave, lengths)
                count = int(code_lengths[0])
                codes = codes[:, :count].long()
                if count <= 0 or int(codes.min()) < 0 or int(codes.max()) >= 8192:
                    raise ValueError(f"Invalid LongCat tokens for {row['id']}")
                start24, valid24 = to24(start), to24(valid)
                condition = noisy24[start24:start24 + valid24]
                if total > 160000:
                    condition = _fit_restored_length(condition, 240000)
                wave = decoder.decode_to_wav(
                    codes, condition_wav=condition.unsqueeze(0),
                    condition_sample_rate=24000,
                    valid_lengths=torch.tensor([valid24], device=device),
                    code_lengths=torch.tensor([count], device=device))[0]
                if not torch.isfinite(wave).all():
                    raise ValueError(f"Nonfinite output for {row['id']}")
                parts.append(_fit_restored_length(wave, valid24))
                starts24.append(start24)
                chunks.append(dict(start16=start, valid16=valid,
                                   codes=codes[0].cpu().tolist()))
            restored = _stitch_chunks_with_crossfade(parts, starts24, to24(total))
            target = out / (row["id"] + ".wav")
            if target.exists():
                raise FileExistsError(target)
            sf.write(target, restored.numpy(), 24000, subtype="PCM_16")
            manifest.write(json.dumps(dict(**row, output=str(target),
                output_samples=restored.numel(), chunks=chunks,
                seconds=time.monotonic()-begin)) + "\n")
            manifest.flush()
            if index == 0 or (index + 1) % 20 == 0 or index + 1 == len(rows):
                print("LONGCAT_PROGRESS", args.worker_index, index+1, len(rows),
                      f"elapsed={time.monotonic()-started:.1f}", flush=True)
    write_json(shard / "summary.json", dict(processed=len(rows), failed=0,
        hostname=socket.gethostname(), device=str(device),
        seconds=time.monotonic()-started,
        peak_npu_allocated_bytes=torch.npu.max_memory_allocated(device)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 4, 8), default=4)
    parser.add_argument("--expected-count", type=int, default=1023)
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--local-cfm")
    parser.add_argument("--local-semantic")
    parser.add_argument("--semantic-input-dir", type=Path)
    parser.add_argument("--preserve-input-amplitude", action="store_true",
                        help="Keep post-crop/degradation amplitude of materialized training pairs")
    args = parser.parse_args()
    if args.worker_index is not None:
        worker(args)
        return
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "inference_meta.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing inference: {out}")
    rows = scan_inputs(args.input_dir, args.expected_count)
    semantic_input_dir = None
    semantic_source = "noisy_longcat_semantic"
    clean_reference_used = False
    if args.semantic_input_dir is not None:
        semantic_input_dir = args.semantic_input_dir.resolve()
        scan_inputs(semantic_input_dir, args.expected_count)
        semantic_source = "clean_reference_longcat_semantic"
        clean_reference_used = True
    cfg = yaml.safe_load((args.training_dir / "resolved_config.yaml").read_text())
    if cfg["semantic_tokenizer"]["type"] != "longcat_semantic":
        raise ValueError("Expected LongCat semantic training config")
    from enhance_cfm.longcat_frontend import validate_longcat_waveform_config
    validate_longcat_waveform_config(cfg["semantic_tokenizer"])
    arch = dict(cfg["model"])
    vocabulary = arch.pop("text_num_embeds")
    if vocabulary != 8192:
        raise ValueError("Expected LongCat 8192-code vocabulary")
    arch["checkpoint_activations"] = False
    inference_cfg = dict(model=dict(backbone="DiT", arch=arch, text_num_embeds=vocabulary,
        mel_spec=dict(n_fft=1024, win_length=1024, hop_length=256,
                      n_mel_channels=100, target_sample_rate=24000, mel_spec_type="bigvgan")))
    (out / "cfm_inference.yaml").write_text(yaml.safe_dump(inference_cfg, sort_keys=False))
    write_json(out / "inputs.json", rows)
    sources = [Path(__file__), ROOT / "enhance_cfm/longcat_frontend.py",
               ROOT / "enhance_dream/sense_flow_decoder.py",
               ROOT / "third_party/sense/model/cfm.py",
               ROOT / "third_party/sense/model/vocoder/BigVGAN/alias_free_activation/torch/filter.py",
               ROOT / "third_party/sense/model/vocoder/BigVGAN/alias_free_activation/torch/resample.py"]
    snapshot = out / "source_snapshot"
    for source in sources:
        destination = snapshot / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    meta = dict(status="preparing", checkpoint=str(args.checkpoint.resolve()),
        training_dir=str(args.training_dir.resolve()), training_config=cfg,
        semantic_source=semantic_source, clean_reference_used=clean_reference_used,
        semantic_steps=0, steps=8, cfg_strength=0.5, cfg_null_mode="token_and_noisy",
        semantic_waveform_convention=cfg["semantic_tokenizer"]["waveform_convention"],
        semantic_waveform_scale=cfg["semantic_tokenizer"]["waveform_scale"],
        input_peak_normalized=not args.preserve_input_amplitude,
        chunk_seconds=10.0, overlap_seconds=1.0, seed=0, batch_size=1,
        num_shards=args.workers, input_dir=str(args.input_dir.resolve()),
        expected=len(rows), processed=0, failed=0, checkpoint_weights="ema",
        semantic_input_dir=None if semantic_input_dir is None else str(semantic_input_dir),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    write_json(out / "inference_meta.json", meta)
    print("LONGCAT_STAGING", len(rows), args.workers, flush=True)
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="longcat-cfm-", dir="/tmp") as stage:
            local_cfm = Path(stage) / "cfm.pt"
            local_semantic = Path(stage) / "semantic.pt"
            shutil.copyfile(args.checkpoint, local_cfm)
            shutil.copyfile(cfg["semantic_tokenizer"]["checkpoint"], local_semantic)
            children, logs = [], []
            for i in range(args.workers):
                log = (out / f"shard{i}.log").open("x")
                logs.append(log)
                command = [sys.executable, "-u", str(Path(__file__).resolve()),
                    "--training-dir", str(args.training_dir.resolve()),
                    "--checkpoint", str(args.checkpoint.resolve()),
                    "--input-dir", str(args.input_dir.resolve()), "--output-dir", str(out),
                    "--workers", str(args.workers), "--worker-index", str(i),
                    "--expected-count", str(args.expected_count),
                    "--local-cfm", str(local_cfm), "--local-semantic", str(local_semantic)]
                if semantic_input_dir is not None:
                    command.extend(["--semantic-input-dir", str(semantic_input_dir)])
                if args.preserve_input_amplitude:
                    command.append("--preserve-input-amplitude")
                children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
            failed = [i for i,p in enumerate(children) if p.wait() != 0]
            for log in logs:
                log.close()
            if failed:
                raise RuntimeError(f"Failed inference shards: {failed}; inspect shard logs")
        summaries = [json.loads((out/f"shard{i}"/"summary.json").read_text()) for i in range(args.workers)]
        if len({s["hostname"] for s in summaries}) != 1:
            raise RuntimeError("Inference shards were not on one node")
        meta.update(processed=sum(s["processed"] for s in summaries), status="complete",
                    seconds=time.monotonic()-started, shard_summaries=summaries)
        expected_ids = {r["id"] for r in rows}
        if meta["processed"] != len(rows) or {p.stem for p in out.glob("fileid_*.wav")} != expected_ids:
            raise ValueError("Incomplete inference output")
        for row in rows:
            info = sf.info(out / (row["id"]+".wav"))
            expected_frames = round(row["frames"] * 24000 / row["sample_rate"])
            if info.samplerate != 24000 or info.channels != 1 or abs(info.frames - expected_frames) > 8:
                raise ValueError(f"Output format/length mismatch: {row['id']}")
        write_json(out / "inference_meta.json", meta)
        print("LONGCAT_INFERENCE_COMPLETE", len(rows), flush=True)
    except BaseException as exc:
        meta.update(status="error", error=repr(exc))
        write_json(out / "inference_meta.json", meta)
        raise


if __name__ == "__main__":
    main()
