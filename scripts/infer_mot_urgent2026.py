#!/usr/bin/env python3
"""Run genuine MoT S3 autoregressive generation followed by MoT flow decoding.

This entry point is intentionally separate from ``infer_batch.py``: MoT
checkpoints contain the joint semantic/continuous model and must not be
decoded through the legacy SenSE CFM.  S3 tokens are generated one position at
a time from BOS and the noisy Whisper condition; the generated sequence is
then passed to the Gaussian or noisy-bridge flow sampler and BigVGAN.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from online_degrade_pairs.audio_file_dataset import load_audio  # noqa: E402
from enhance_dream.inference import (  # noqa: E402
    _stitch_chunks_with_crossfade,
    _varlen_chunk_starts,
)
from enhance_dream.mot_gse import MoTGSE  # noqa: E402
from enhance_dream.s3tokenizer_target import (  # noqa: E402
    DEFAULT_S3_DOWNLOAD_ROOT,
    S3TokenizerTarget,
)
from enhance_dream.sense_flow_decoder import load_bigvgan_vocoder  # noqa: E402
from train import cast_trainable_parameters, load_trainable_state  # noqa: E402


DEFAULT_DATA = Path(
    "/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label"
)
DEFAULT_WAV_SCP = DEFAULT_DATA / "data/non_blind/wav.scp"
DEFAULT_VOCODER = Path(
    "/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/src/sense/checkpoints/"
    "bigvgan_v2_24khz_100band_256x"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--wav-scp", type=Path, default=DEFAULT_WAV_SCP)
    p.add_argument(
        "--teacher-forced-clean-scp",
        type=Path,
        default=None,
        help=(
            "Clean/reference wav.scp for the oracle teacher-forced S3 baseline. "
            "When set, clean S3 codes replace autoregressive predictions."
        ),
    )
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    p.add_argument("--steps", type=int, choices=(1, 2, 4, 8), required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--chunk-seconds", type=float, default=10.0)
    p.add_argument("--overlap-seconds", type=float, default=1.0)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--vocoder-path", type=Path, default=DEFAULT_VOCODER)
    p.add_argument(
        "--s3tokenizer-download-root",
        type=Path,
        default=Path(DEFAULT_S3_DOWNLOAD_ROOT),
    )
    return p.parse_args()


def _resolve_cfg_path(value: str | None, run_dir: Path) -> str | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path.resolve())


def build_mot(run_dir: Path, checkpoint: Path, device: torch.device):
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_arch") != "mot_gse":
        raise ValueError(f"Expected a MoT checkpoint, got model_arch={cfg.get('model_arch')!r}")
    dtype = torch.bfloat16 if cfg.get("dtype", "bfloat16") == "bfloat16" else torch.float32
    condition_kwargs = dict(
        wavlm_path=_resolve_cfg_path(cfg.get("wavlm_path"), run_dir),
        wavlm_sample_rate=int(cfg.get("wavlm_sample_rate", 16000)),
        wavlm_layer_weighting=bool(cfg.get("wavlm_layer_weighting", False)),
        wavlm_layer_weighting_init=cfg.get("wavlm_layer_weighting_init", "uniform"),
        whisper_path=_resolve_cfg_path(cfg.get("whisper_path"), run_dir),
        whisper_sample_rate=int(cfg.get("whisper_sample_rate", 16000)),
        whisper_layer_weighting=bool(cfg.get("whisper_layer_weighting", False)),
        whisper_layer_weighting_init=cfg.get("whisper_layer_weighting_init", "uniform"),
        condition_mode=cfg.get("condition_mode", "semantic"),
        semantic_backbone=cfg.get("semantic_backbone", "whisper"),
        fusion_mode=cfg.get("fusion_mode", "concat_mlp"),
        condition_time_mode=cfg.get("condition_time_mode", "semantic_native"),
        condition_rate_hz=float(cfg.get("condition_rate_hz", 50.0)),
        fusion_hidden_size=int(cfg.get("fusion_hidden_size", 1024)),
        fusion_num_layers=int(cfg.get("fusion_num_layers", 2)),
        fusion_num_heads=int(cfg.get("fusion_num_heads", 8)),
        fusion_ffn_size=int(cfg.get("fusion_ffn_size", 4096)),
        condition_dropout=float(cfg.get("condition_dropout", 0.05)),
        sample_rate=int(cfg.get("sample_rate", 24000)),
        mel_n_fft=int(cfg.get("mel_n_fft", 1024)),
        mel_hop_length=int(cfg.get("mel_hop_length", 480)),
        mel_n_mels=int(cfg.get("mel_n_mels", 128)),
    )
    model = MoTGSE(
        qwen_path=_resolve_cfg_path(cfg["qwen_path"], run_dir),
        condition_kwargs=condition_kwargs,
        torch_dtype=dtype,
        ntp_loss_weight=float(cfg.get("ntp_loss_weight", 1.0)),
        flow_loss_weight=float(cfg.get("flow_loss_weight", 1.0)),
        flow_mode=cfg.get("flow_mode", "gaussian"),
    )
    # The training recipe keeps the Whisper stack frozen and its small
    # condition projection in float32 while the Qwen/flow core is bf16.
    cast_trainable_parameters(model, torch.float32)
    checkpoint_obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
    load_trainable_state(model, checkpoint_obj["model_trainable"])
    step = int(checkpoint_obj.get("step", -1))
    del checkpoint_obj
    model.eval().to(device)
    return model, cfg, step


def read_manifest(wav_scp: Path, data_root: Path) -> list[tuple[str, Path]]:
    rows: list[tuple[str, Path]] = []
    data_root = data_root.resolve()
    for line in wav_scp.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        utt, rel = line.split(maxsplit=1)
        path = Path(rel)
        if not path.is_absolute():
            path = data_root / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{utt}: missing input {path}")
        rows.append((utt, path))
    return rows


def index_manifest(wav_scp: Path, data_root: Path) -> dict[str, Path]:
    return dict(read_manifest(wav_scp, data_root))


def _mono_resample(path: Path, target_sr: int = 24000) -> torch.Tensor:
    wav, sr = load_audio(path)
    wav = wav.float().mean(dim=0) if wav.ndim == 2 else wav.float().reshape(-1)
    if int(sr) != target_sr:
        wav = AF.resample(wav[None], int(sr), target_sr)[0]
    return wav.contiguous()


@torch.inference_mode()
def generate_s3(model: MoTGSE, wav: torch.Tensor, token_rate: float = 50.0) -> torch.Tensor:
    """Generate S3 IDs from BOS using only the noisy waveform condition.

    The semantic branch is causal and never attends to acoustic positions, so
    its keys/values can be cached exactly as in a regular decoder. Caching the
    condition prefix and generated token history reduces each next-token call
    from a full quadratic joint pass to a single-token semantic pass while
    preserving the MoT semantic logits.
    """
    device = model.device
    wav = wav.to(device=device, dtype=torch.float32)
    token_len = max(1, int(round(float(wav.numel()) / 24000.0 * token_rate)))
    condition = model.condition_encoder(wav[None], sample_rate=24000, target_len=token_len)
    condition_mask = torch.ones(
        condition.shape[:2], dtype=torch.bool, device=device
    )
    branch = model.model.semantic_branch
    hidden_size = model.model.config.hidden_size
    del hidden_size  # documents that the cache operates in the branch space
    condition = condition.to(device=device, dtype=branch.embed_tokens.weight.dtype)
    prefix_len = int(condition.shape[1])

    # Run the continuous condition prefix through the semantic stack once,
    # retaining the per-layer K/V tensors needed by every generated token.
    prefix_hidden = condition
    keys: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    prefix_pos = torch.arange(prefix_len, device=device, dtype=torch.long)[None]
    prefix_mask = torch.zeros((1, 1, prefix_len, prefix_len), device=device, dtype=branch.embed_tokens.weight.dtype)
    prefix_mask = prefix_mask.masked_fill(
        ~torch.tril(torch.ones((prefix_len, prefix_len), device=device, dtype=torch.bool))[None, None],
        float("-inf"),
    )
    for block in branch.layers:
        normed = block.input_layernorm(prefix_hidden)
        q, k, v = block.self_attn.project(normed, prefix_pos, branch.rotary)
        attended = block.self_attn.attend(q, k, v, prefix_mask)
        prefix_hidden = prefix_hidden + block.self_attn.o_proj(attended)
        prefix_hidden = prefix_hidden + block.mlp(block.post_attention_layernorm(prefix_hidden))
        keys.append(k)
        values.append(v)

    current = torch.full(
        (1, 1), model.model.config.semantic_bos_token_id,
        dtype=torch.long, device=device,
    )
    generated: list[torch.Tensor] = []
    for token_index in range(token_len):
        token_hidden = branch.embed_tokens(current)
        token_pos = torch.full((1, 1), prefix_len + token_index, device=device, dtype=torch.long)
        for layer_index, block in enumerate(branch.layers):
            normed = block.input_layernorm(token_hidden)
            q, k, v = block.self_attn.project(normed, token_pos, branch.rotary)
            all_k = torch.cat((keys[layer_index], k), dim=2)
            all_v = torch.cat((values[layer_index], v), dim=2)
            token_mask = torch.zeros(
                (1, 1, 1, all_k.shape[2]), device=device,
                dtype=branch.embed_tokens.weight.dtype,
            )
            attended = block.self_attn.attend(q, all_k, all_v, token_mask)
            token_hidden = token_hidden + block.self_attn.o_proj(attended)
            token_hidden = token_hidden + block.mlp(block.post_attention_layernorm(token_hidden))
            keys[layer_index] = all_k
            values[layer_index] = all_v
        logits = model.model.semantic_head(branch.norm(token_hidden))[:, -1]
        next_id = logits.float().argmax(dim=-1, keepdim=True)
        generated.append(next_id)
        current = next_id
    return torch.cat(generated, dim=1)


@torch.inference_mode()
def decode_chunk(
    model: MoTGSE,
    vocoder: torch.nn.Module,
    wav: torch.Tensor,
    *,
    steps: int,
    seed: int,
    teacher_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    tokens = generate_s3(model, wav) if teacher_tokens is None else teacher_tokens
    tokens = tokens.to(device=model.device, dtype=torch.long).reshape(1, -1)
    noisy_mel = model.mel_spec(wav[None].to(model.device), 24000)
    num_frames = int(noisy_mel.shape[1])
    flow_mask = torch.ones((1, num_frames), dtype=torch.bool, device=model.device)
    condition = model.condition_encoder(
        wav[None].to(model.device), sample_rate=24000, target_len=int(tokens.shape[1])
    )
    condition_mask = torch.ones(condition.shape[:2], dtype=torch.bool, device=model.device)
    # Pack the semantic sequence for the flow pass. In the regular path this
    # is the autoregressively generated sequence; in the oracle ablation it is
    # the clean S3 sequence used by the training teacher-forcing path.
    bos = torch.full(
        (1, 1), model.model.config.semantic_bos_token_id,
        dtype=torch.long, device=model.device,
    )
    ids = torch.cat((bos, tokens.to(device=model.device, dtype=torch.long)), dim=1)
    token_mask = torch.ones_like(ids, dtype=torch.bool)
    gen = torch.Generator(device=model.device).manual_seed(int(seed))
    if model.model.config.flow_mode == "noisy_bridge":
        sampled = model.model.sample_flow(
            semantic_input_ids=ids,
            num_frames=num_frames,
            steps=steps,
            condition_embeds=condition,
            condition_mask=condition_mask,
            semantic_attention_mask=token_mask,
            flow_attention_mask=flow_mask,
            flow_source=noisy_mel,
        )
    else:
        sampled = model.model.sample_flow(
            semantic_input_ids=ids,
            num_frames=num_frames,
            steps=steps,
            condition_embeds=condition,
            condition_mask=condition_mask,
            semantic_attention_mask=token_mask,
            flow_attention_mask=flow_mask,
            noisy_flow_condition=noisy_mel,
            generator=gen,
        )
    wave = vocoder(sampled.permute(0, 2, 1).float())
    # BigVGAN checkpoints conventionally return [B, 1, T], while a few
    # versions return [B, T]. Normalize both to one-dimensional mono audio.
    if wave.ndim == 3:
        wave = wave[0].mean(dim=0)
    elif wave.ndim == 2:
        wave = wave[0]
    elif wave.ndim != 1:
        raise RuntimeError(f"Unexpected BigVGAN output shape {tuple(wave.shape)}")
    wave = wave.float().cpu()
    return wave


def run_one(
    model: MoTGSE,
    vocoder: torch.nn.Module,
    utt: str,
    path: Path,
    output_wav: Path,
    *,
    steps: int,
    chunk_samples: int,
    hop_samples: int,
    seed: int,
    clean_path: Path | None = None,
    tokenizer: S3TokenizerTarget | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    wav = _mono_resample(path)
    clean_wav = None
    if clean_path is not None:
        clean_wav = _mono_resample(clean_path)
        if clean_wav.numel() != wav.numel():
            # The paired URGENT files are aligned. Tolerate a small container
            # discrepancy while preserving the common chunk boundaries.
            n = min(int(clean_wav.numel()), int(wav.numel()))
            clean_wav = clean_wav[:n]
            wav = wav[:n]
        if tokenizer is None:
            raise ValueError("teacher-forced inference requires an S3 tokenizer")
    total = int(wav.numel())
    starts = _varlen_chunk_starts(total, chunk_samples, hop_samples)
    chunks: list[torch.Tensor] = []
    for chunk_idx, start in enumerate(starts):
        end = min(total, start + chunk_samples)
        piece = wav[start:end]
        teacher_tokens = None
        if clean_wav is not None:
            clean_piece = clean_wav[start:end]
            teacher_tokens, token_lengths = tokenizer.encode_wav_with_lengths(
                clean_piece[None], sample_rate=24000
            )
            teacher_tokens = teacher_tokens[:, : int(token_lengths[0])]
        decoded = decode_chunk(
            model, vocoder, piece, steps=steps, seed=seed + chunk_idx,
            teacher_tokens=teacher_tokens,
        )
        chunks.append(decoded[: end - start])
    result = _stitch_chunks_with_crossfade(chunks, starts, total)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), result.numpy(), 24000, subtype="PCM_16")
    return {
        "utt": utt,
        "input_path": str(path),
        "output_path": str(output_wav),
        "duration_sec": total / 24000.0,
        "num_chunks": len(starts),
        "teacher_forced_s3": clean_path is not None,
        "chunk_starts": starts,
        "elapsed_sec": round(time.time() - t0, 3),
    }


def main() -> None:
    cli = parse_args()
    run_dir = cli.run_dir.expanduser().resolve()
    checkpoint = cli.checkpoint.expanduser().resolve()
    output_dir = cli.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if cli.num_shards < 1 or not (0 <= cli.shard_index < cli.num_shards):
        raise ValueError("invalid shard index/num-shards")
    device = torch.device(cli.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    rows = read_manifest(cli.wav_scp.expanduser(), cli.data_root.expanduser())
    rows = [r for i, r in enumerate(rows) if i % cli.num_shards == cli.shard_index]
    if cli.limit > 0:
        rows = rows[: cli.limit]
    if not rows:
        raise RuntimeError("no manifest rows selected")
    clean_index = None
    tokenizer = None
    if cli.teacher_forced_clean_scp is not None:
        clean_index = index_manifest(
            cli.teacher_forced_clean_scp.expanduser(), cli.data_root.expanduser()
        )
        missing = [utt for utt, _ in rows if utt not in clean_index]
        if missing:
            raise RuntimeError(
                f"teacher-forced clean manifest is missing {len(missing)} utterances; "
                f"first={missing[:3]}"
            )
    torch.manual_seed(cli.seed)
    print(f"loading MoT checkpoint={checkpoint} device={device} rows={len(rows)}", flush=True)
    t0 = time.time()
    model, cfg, ckpt_step = build_mot(run_dir, checkpoint, device)
    if clean_index is not None:
        tokenizer = S3TokenizerTarget(
            model_name="speech_tokenizer_v1",
            download_root=cli.s3tokenizer_download_root.expanduser().resolve(),
            device=device,
            sample_rate=24000,
        )
    vocoder = load_bigvgan_vocoder(local_path=cli.vocoder_path.expanduser().resolve(), device=device)
    print(
        f"model ready step={ckpt_step} flow_mode={model.model.config.flow_mode} "
        f"cfg_strength={cfg.get('sense_cfg_strength', 0.5)} (MoT flow has no CFG) "
        f"load_sec={time.time() - t0:.1f}", flush=True,
    )
    chunk_samples = int(round(cli.chunk_seconds * 24000))
    hop_samples = int(round((cli.chunk_seconds - cli.overlap_seconds) * 24000))
    if chunk_samples <= 0 or hop_samples <= 0:
        raise ValueError("chunk/overlap settings produce a non-positive hop")
    manifest = output_dir / "manifest.jsonl"
    mode = "a" if cli.skip_existing and not cli.overwrite else "w"
    with manifest.open(mode, encoding="utf-8") as mf:
        for idx, (utt, path) in enumerate(rows, 1):
            out = output_dir / "wav" / f"{utt}.wav"
            if out.is_file() and cli.skip_existing and not cli.overwrite:
                print(f"[{idx}/{len(rows)}] skip {utt}", flush=True)
                continue
            rec = run_one(
                model, vocoder, utt, path, out, steps=cli.steps,
                chunk_samples=chunk_samples, hop_samples=hop_samples,
                seed=cli.seed + idx * 100003,
                clean_path=None if clean_index is None else clean_index[utt],
                tokenizer=tokenizer,
            )
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()
            print(
                f"[{idx}/{len(rows)}] {utt} duration={rec['duration_sec']:.2f}s "
                f"chunks={rec['num_chunks']} elapsed={rec['elapsed_sec']:.1f}s",
                flush=True,
            )
    meta = {
        "run_dir": str(run_dir), "checkpoint": str(checkpoint), "checkpoint_step": ckpt_step,
        "flow_mode": model.model.config.flow_mode, "steps": cli.steps,
        "cfg_strength_recorded": float(cfg.get("sense_cfg_strength", 0.5)),
        "cfg_applied": False,
        "true_autoregressive_s3": clean_index is None,
        "teacher_forced_s3": clean_index is not None,
        "teacher_forced_clean_scp": (
            None
            if cli.teacher_forced_clean_scp is None
            else str(cli.teacher_forced_clean_scp.resolve())
        ),
        "sample_rate": 24000, "token_rate": 50.0,
        "wav_scp": str(cli.wav_scp.resolve()), "data_root": str(cli.data_root.resolve()),
        "shard_index": cli.shard_index, "num_shards": cli.num_shards,
        "num_rows": len(rows), "chunk_seconds": cli.chunk_seconds,
        "overlap_seconds": cli.overlap_seconds,
    }
    (output_dir / "inference_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"done output={output_dir}", flush=True)


if __name__ == "__main__":
    main()
