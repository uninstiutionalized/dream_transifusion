#!/usr/bin/env python3
"""Dream-predicted LongCat semantic tokens -> LongCat SenSE CFM.

This is the inference counterpart of the LongCat semantic Dream training run.
Dream sees the noisy 16 kHz waveform and predicts LongCat semantic codes; the
same predicted codes and the native 24 kHz noisy waveform are then passed to
the LongCat-semantic CFM and BigVGAN decoder.  Workers are local processes on
one VC task so all NPU shards remain on one node.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class RandomSemanticDecoder:
    """Replace LongCat semantic ids with fixed-seed random vocabulary ids.

    This is deliberately a decoder-side wrapper: Dream still runs and its
    predicted ids are captured for auditing, while the CFM sees only the
    random ids.  The wrapper preserves the exact ``[B, L]`` shape and the
    valid-length metadata passed by the normal LongCat path.
    """

    def __init__(self, decoder, *, codebook_size: int, seed: int):
        import torch

        self._decoder = decoder
        self.backend_name = getattr(decoder, "backend_name", "longcat_semantic")
        self.sample_rate = int(decoder.sample_rate)
        self.device = decoder.device
        self.codebook_size = int(codebook_size)
        self.seed = int(seed)
        self._generator = torch.Generator(device="cpu")
        self._last_random_codes: list[list[int]] = []

    def begin_file(self, seed: int) -> None:
        self._generator.manual_seed(int(seed))
        self._last_random_codes = []

    @property
    def last_random_codes(self) -> list[list[int]]:
        return self._last_random_codes

    def decode_to_wav(self, codes, **kwargs):
        import torch

        if codes.ndim == 1:
            codes = codes.unsqueeze(0)
        if codes.ndim != 2:
            raise ValueError(f"Expected LongCat codes [B, L], got {tuple(codes.shape)}")
        random_codes_cpu = torch.randint(
            low=0,
            high=self.codebook_size,
            size=tuple(codes.shape),
            generator=self._generator,
            device="cpu",
            dtype=torch.long,
        )
        self._last_random_codes.extend(random_codes_cpu.tolist())
        random_codes = random_codes_cpu.to(device=codes.device)
        return self._decoder.decode_to_wav(random_codes, **kwargs)

    def __getattr__(self, name):
        # AudioBackend and diagnostics may inspect decoder attributes such as
        # ``backend_name``/``sample_rate``; delegate any unwrapped attribute.
        return getattr(self._decoder, name)


def write_json(path: Path, value: dict) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def make_cfm_config(training_dir: Path, output_dir: Path) -> Path:
    cfg = yaml.safe_load((training_dir / "resolved_config.yaml").read_text())
    if cfg["semantic_tokenizer"]["type"] != "longcat_semantic":
        raise ValueError("Expected a LongCat-semantic CFM training directory")
    from enhance_cfm.longcat_frontend import validate_longcat_waveform_config
    validate_longcat_waveform_config(cfg["semantic_tokenizer"])
    arch = dict(cfg["model"])
    vocabulary = int(arch.pop("text_num_embeds"))
    if vocabulary != 8192:
        raise ValueError(f"Expected 8192 semantic codes, got {vocabulary}")
    arch["checkpoint_activations"] = False
    inference_cfg = dict(
        model=dict(
            backbone="DiT",
            arch=arch,
            text_num_embeds=vocabulary,
            mel_spec=dict(
                n_fft=1024,
                win_length=1024,
                hop_length=256,
                n_mel_channels=100,
                target_sample_rate=24000,
                mel_spec_type="bigvgan",
            ),
        )
    )
    path = output_dir / "cfm_inference.yaml"
    path.write_text(yaml.safe_dump(inference_cfg, sort_keys=False))
    return path


def _scan_inputs(directory: Path, expected: int) -> list[Path]:
    import soundfile as sf

    paths = sorted(directory.glob("fileid_*.flac"))
    if len(paths) != expected or {p.stem for p in paths} != {f"fileid_{i}" for i in range(1, expected + 1)}:
        raise ValueError(f"Expected fileid_1..fileid_{expected}, found {len(paths)} files")
    for path in paths:
        info = sf.info(path)
        if info.frames <= 0 or info.channels != 1:
            raise ValueError(f"Invalid input audio: {path}")
    return paths


def worker(args: argparse.Namespace) -> None:
    import torch
    from enhance_dream.audio_backend import AudioBackend
    from enhance_dream.device import resolve_device, set_device
    from enhance_dream.inference import enhance_one_file
    from enhance_dream.sense_flow_decoder import SenseFlowDecoder
    from scripts.infer_batch import (
        _namespace_from_run_config,
        _prepare_model,
        _synchronize_device,
    )

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = set_device(resolve_device(f"npu:{args.worker_index}"))
    run_dir = args.run_dir.resolve()
    output = args.output_dir.resolve()
    shard_dir = output / f"shard{args.worker_index}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    paths = _scan_inputs(args.input_dir.resolve(), args.expected_count)
    paths = [p for i, p in enumerate(paths) if i % args.workers == args.worker_index]

    model_args = _namespace_from_run_config(run_dir / "config.json")
    # Use the node-local staged LongCat encoder.  The CFM decoder is injected
    # below because the Dream training backend intentionally leaves it unloaded.
    model_args.longcat_encoder_ckpt = str(Path(args.local_semantic).resolve())
    model_args.sense_load_decoder = False
    audio_backend, model, resolved_ckpt, dream_step = _prepare_model(
        model_args,
        Path(args.local_dream).resolve(),
        device,
        device_map="none",
    )
    decoder = SenseFlowDecoder(
        fm_config_path=args.cfm_config.resolve(),
        fm_ckpt_path=Path(args.local_cfm).resolve(),
        device=device,
        nfe_step=8,
        cfg_strength=0.5,
        cfg_null_mode="token_and_noisy",
        seed=0,
        sway_sampling_coef=-1.0,
        ode_method="euler",
        match_rms=True,
    )
    # _prepare_model built the LongCat tokenizer and a train-only placeholder;
    # retain that tokenizer and replace only the waveform decoder.
    audio_backend = AudioBackend(
        name="longcat_semantic",
        tokenizer=audio_backend.tokenizer,
        decoder=(
            RandomSemanticDecoder(
                decoder,
                codebook_size=audio_backend.codebook_size,
                seed=args.random_seed,
            )
            if args.semantic_source == "random"
            else decoder
        ),
        codebook_size=audio_backend.codebook_size,
        token_rate=audio_backend.token_rate,
        legacy_codec=audio_backend.legacy_codec,
    )
    # The first _prepare_model call loaded the Dream model.  The second call
    # would duplicate it, so discard its model and keep the already loaded one;
    # this assertion also makes accidental backend drift visible.
    if resolved_ckpt != Path(args.local_dream).resolve() or dream_step < 0:
        raise RuntimeError(f"Unexpected Dream checkpoint resolution: {resolved_ckpt} step={dream_step}")

    audit = {
        "hostname": __import__("socket").gethostname(),
        "device": str(device),
        "dream_checkpoint": str(resolved_ckpt),
        "dream_step": dream_step,
        "cfm_checkpoint": str(Path(args.local_cfm).resolve()),
        "dream_parameters_device": str(next(model.parameters()).device),
        "cfm_parameters_device": str(next(decoder.fm_model.parameters()).device),
        "vocoder_parameters_device": str(next(decoder.vocoder.parameters()).device),
        "semantic_steps": 2,
        "semantic_source": args.semantic_source,
        "random_seed": args.random_seed if args.semantic_source == "random" else None,
        "random_codebook_size": audio_backend.codebook_size if args.semantic_source == "random" else None,
        "cfm_steps": 8,
        "cfg_strength": 0.5,
        "temperature": 0.0,
        "seed": 0,
        "sway_sampling_coef": -1.0,
        "chunk_seconds": 10.0,
        "overlap_seconds": 1.0,
    }
    write_json(shard_dir / "devices.json", audit)
    print("DREAM_LONGCAT_READY", args.worker_index, device, len(paths), flush=True)

    rows = []
    started = time.monotonic()
    with (shard_dir / "manifest.jsonl").open("x") as manifest:
        for index, in_path in enumerate(paths, start=1):
            out_path = shard_dir / (in_path.stem + ".wav")
            begin = time.monotonic()
            if args.semantic_source == "random":
                # Derive a stable per-file stream so results do not depend on
                # worker scheduling or the order in which other files fail.
                file_seed = int.from_bytes(
                    hashlib.sha256(in_path.stem.encode("utf-8")).digest()[:8],
                    "little",
                ) ^ int(args.random_seed)
                audio_backend.decoder.begin_file(file_seed)
            info = enhance_one_file(
                degraded_path=str(in_path),
                output_path=str(out_path),
                audio_backend=audio_backend,
                model=model,
                steps=2,
                temperature=0.0,
                source_sample_rate=16000,
                chunk_seconds=10.0,
                overlap_seconds=1.0,
                chunk_batch_size=1,
                variable_length=True,
            )
            _synchronize_device(device)
            row = dict(info, input_path=str(in_path), output_path=str(out_path),
                       seconds=time.monotonic() - begin)
            token_ids = row.pop("pred_token_ids", None)
            token_chunks = row.pop("token_chunks", None)
            token_path = shard_dir / f"{in_path.stem}.tokens.json"
            if token_ids is not None:
                token_path.write_text(json.dumps({"input_path": str(in_path), "token_ids": token_ids, "chunks": token_chunks}, ensure_ascii=False))
                row["token_ids_path"] = str(token_path)
            if args.semantic_source == "random":
                random_token_path = shard_dir / f"{in_path.stem}.random_tokens.json"
                random_token_path.write_text(json.dumps({
                    "input_path": str(in_path),
                    "semantic_source": "random_longcat_token",
                    "random_seed": int(args.random_seed),
                    "codebook_size": int(audio_backend.codebook_size),
                    "token_ids": audio_backend.decoder.last_random_codes,
                }, ensure_ascii=False))
                row["random_token_ids_path"] = str(random_token_path)
            rows.append(row)
            manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
            manifest.flush()
            if index == 1 or index % 20 == 0 or index == len(paths):
                print("DREAM_LONGCAT_PROGRESS", args.worker_index, index, len(paths),
                      f"elapsed={time.monotonic()-started:.1f}", flush=True)
    write_json(shard_dir / "summary.json", {
        "processed": len(rows), "failed": 0,
        "hostname": audit["hostname"], "device": str(device),
        "seconds": time.monotonic() - started,
        "dream_step": dream_step,
        "semantic_steps": 2, "cfm_steps": 8,
        "semantic_source": args.semantic_source,
        "random_seed": args.random_seed if args.semantic_source == "random" else None,
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--dream-checkpoint", required=True, type=Path)
    parser.add_argument("--cfm-training-dir", required=True, type=Path)
    parser.add_argument("--cfm-checkpoint", required=True, type=Path)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-count", type=int, default=1023)
    parser.add_argument("--workers", type=int, choices=(1, 4, 8), default=4)
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--local-dream", type=Path)
    parser.add_argument("--local-cfm", type=Path)
    parser.add_argument("--local-semantic", type=Path)
    parser.add_argument("--cfm-config", type=Path)
    parser.add_argument(
        "--semantic-source",
        choices=("dream", "random"),
        default="dream",
        help="Use Dream-predicted ids or same-shape random LongCat ids for CFM.",
    )
    parser.add_argument("--random-seed", type=int, default=0)
    args = parser.parse_args()
    if args.worker_index is not None:
        worker(args)
        return
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "inference_meta.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing inference: {out}")
    inputs = _scan_inputs(args.input_dir.resolve(), args.expected_count)
    cfm_cfg = make_cfm_config(args.cfm_training_dir.resolve(), out)
    sources = [Path(__file__), ROOT / "enhance_dream/inference.py",
               ROOT / "enhance_dream/dream_audio_adapter.py",
               ROOT / "enhance_dream/longcat_semantic_target.py",
               ROOT / "enhance_dream/sense_flow_decoder.py",
               ROOT / "enhance_cfm/longcat_frontend.py",
               ROOT / "third_party/sense/model/cfm.py",
               ROOT / "third_party/sense/model/vocoder/BigVGAN/alias_free_activation/torch/filter.py",
               ROOT / "third_party/sense/model/vocoder/BigVGAN/alias_free_activation/torch/resample.py"]
    snapshot = out / "source_snapshot"
    for source in sources:
        dest = snapshot / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    meta = {
        "status": "preparing",
        "run_dir": str(args.run_dir.resolve()),
        "dream_checkpoint": str(args.dream_checkpoint.resolve()),
        "cfm_training_dir": str(args.cfm_training_dir.resolve()),
        "cfm_checkpoint": str(args.cfm_checkpoint.resolve()),
        "input_dir": str(args.input_dir.resolve()),
        "output_dir": str(out),
        "semantic_source": (
            "random_longcat_token" if args.semantic_source == "random"
            else "dream_predicted_longcat_semantic"
        ),
        "random_seed": args.random_seed if args.semantic_source == "random" else None,
        "random_codebook_size": 8192 if args.semantic_source == "random" else None,
        "semantic_waveform_convention": "official_pcm16_float",
        "semantic_waveform_scale": 32767.0,
        "clean_reference_used": False,
        "dream_step": 37500,
        "semantic_steps": 2,
        "steps": 8,
        "cfg_strength": 0.5,
        "cfg_null_mode": "token_and_noisy",
        "temperature": 0.0,
        "seed": 0,
        "sway_sampling_coef": -1.0,
        "chunk_seconds": 10.0,
        "overlap_seconds": 1.0,
        "num_shards": args.workers,
        "expected": len(inputs),
        "processed": 0,
        "failed": 0,
        "cfm_config": str(cfm_cfg),
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    write_json(out / "inference_meta.json", meta)
    print("DREAM_LONGCAT_STAGING", len(inputs), args.workers, flush=True)
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="dream-longcat-cfm-", dir="/tmp") as stage:
            local_dream = Path(stage) / "dream.pt"
            local_cfm = Path(stage) / "cfm.pt"
            local_semantic = Path(stage) / "semantic.pt"
            shutil.copyfile(args.dream_checkpoint, local_dream)
            shutil.copyfile(args.cfm_checkpoint, local_cfm)
            cfm_name = str(args.cfm_checkpoint)
            if cfm_name.endswith(".safetensors"):
                local_cfm = Path(stage) / "cfm.safetensors"
                shutil.copyfile(args.cfm_checkpoint, local_cfm)
            semantic_source = Path(json.loads((args.run_dir / "config.json").read_text())["longcat_encoder_ckpt"])
            shutil.copyfile(semantic_source, local_semantic)
            children, logs = [], []
            for i in range(args.workers):
                log = (out / f"shard{i}.log").open("x")
                logs.append(log)
                command = [sys.executable, "-u", str(Path(__file__).resolve()),
                           "--run-dir", str(args.run_dir.resolve()),
                           "--dream-checkpoint", str(args.dream_checkpoint.resolve()),
                           "--cfm-training-dir", str(args.cfm_training_dir.resolve()),
                           "--cfm-checkpoint", str(args.cfm_checkpoint.resolve()),
                           "--input-dir", str(args.input_dir.resolve()),
                           "--output-dir", str(out), "--expected-count", str(args.expected_count),
                           "--workers", str(args.workers), "--worker-index", str(i),
                           "--local-dream", str(local_dream), "--local-cfm", str(local_cfm),
                           "--local-semantic", str(local_semantic), "--cfm-config", str(cfm_cfg),
                           "--semantic-source", args.semantic_source,
                           "--random-seed", str(args.random_seed)]
                children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
            failed = [i for i, child in enumerate(children) if child.wait() != 0]
            for log in logs:
                log.close()
            if failed:
                raise RuntimeError(f"Failed inference shards: {failed}; inspect shard logs")
        summaries = [json.loads((out / f"shard{i}" / "summary.json").read_text()) for i in range(args.workers)]
        if len({s["hostname"] for s in summaries}) != 1:
            raise RuntimeError("Inference shards were not on one node")
        processed = sum(int(s["processed"]) for s in summaries)
        for i in range(args.workers):
            for wav in (out / f"shard{i}").glob("fileid_*.wav"):
                shutil.copy2(wav, out / wav.name)
        expected_ids = {p.stem for p in inputs}
        actual_ids = {p.stem for p in out.glob("fileid_*.wav")}
        if processed != len(inputs) or actual_ids != expected_ids:
            raise ValueError(f"Incomplete inference: processed={processed} files={len(actual_ids)}")
        manifest_paths = [out / f"shard{i}" / "manifest.jsonl" for i in range(args.workers)]
        (out / "manifest.jsonl").write_text("".join(p.read_text() for p in manifest_paths))
        meta.update(status="complete", processed=processed,
                    seconds=time.monotonic() - started,
                    shard_summaries=summaries)
        write_json(out / "inference_meta.json", meta)
        print("DREAM_LONGCAT_INFERENCE_COMPLETE", processed, flush=True)
    except BaseException as exc:
        meta.update(status="error", error=repr(exc), seconds=time.monotonic() - started)
        write_json(out / "inference_meta.json", meta)
        raise


if __name__ == "__main__":
    main()
