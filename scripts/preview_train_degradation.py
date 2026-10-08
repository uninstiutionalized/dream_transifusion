#!/usr/bin/env python3
"""Dump clean/degraded listening samples from the real training data + V2 pipeline.

Uses the same config loading, noise/RIR pools, FileListSource crop/normalize path,
and AudioDegraderV2 as train.py. Stage 1 and Stage 2 share the same clean clips.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from online_degrade_pairs import build_degrader, build_weighted_file_pool
from online_degrade_pairs.audio_sources import build_clean_source
from online_degrade_pairs.length_buckets import load_duration_index, resolve_duration_index_path
from train import _build_parser, _load_config_defaults


STAGE1_CONFIG = PROJECT_ROOT / "configs" / "train_varlen_s3_sense_16k_wavlm_lw_lora64_stage1.yaml"
STAGE2_CONFIG = PROJECT_ROOT / "configs" / "train_varlen_s3_sense_16k_wavlm_lw_lora64_stage2.yaml"

DEFAULT_SOURCES = (
    "libritts_r",
    "vctk",
    "urgent26_ears",
    "urgent26_seniortalk",
    "expresso",
    "esd",
    "mls_french",
    "mls_german",
)

SCENARIO_LABELS = {
    "identity": "几乎不退化",
    "environmental": "环境噪声 / 混响",
    "device": "设备 / 带宽",
    "communication": "编解码 / 丢包",
    "hard_compound": "困难复合退化",
}

DIFFICULTY_LABELS = {
    "none": "none",
    "easy": "easy",
    "medium": "medium",
    "hard": "hard",
}


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-config", type=Path, default=STAGE1_CONFIG)
    parser.add_argument("--stage2-config", type=Path, default=STAGE2_CONFIG)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "demos" / "degradation_preview_16k_lw_lora64",
    )
    parser.add_argument("--seed", type=int, default=20260827)
    parser.add_argument("--num-pairs", type=int, default=8)
    parser.add_argument("--min-seconds", type=float, default=2.5)
    parser.add_argument("--max-listen-seconds", type=float, default=8.0)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Keep existing wavs/HTML and append newly sampled pairs/gallery items.",
    )
    parser.add_argument(
        "--clip-gallery",
        type=int,
        default=0,
        help="Also force-sample this many Stage 2 clips that include clipping.",
    )
    parser.add_argument(
        "--sources",
        nargs="*",
        default=list(DEFAULT_SOURCES),
        help="Clean source names to draw from (must exist in the train data_config).",
    )
    return parser.parse_args()


def load_train_args(config_path: Path) -> argparse.Namespace:
    parser = _build_parser()
    config_str = str(config_path)
    defaults = _load_config_defaults(config_str, parser)
    parser.set_defaults(**defaults)
    args, unknown = parser.parse_known_args(["--config", config_str])
    if unknown:
        raise RuntimeError(f"Unexpected leftover CLI from {config_path}: {unknown}")
    if not args.clean_sources:
        raise RuntimeError(f"{config_path} did not resolve clean_sources")
    if str(args.degradation_pipeline).lower() != "v2" or not args.degradation_config:
        raise RuntimeError(f"{config_path} is not a V2 degradation config")
    return args


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items() if key != "padding_mask"}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return None
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def waveform_to_numpy(wave: torch.Tensor, valid_length: int | None = None) -> np.ndarray:
    audio = wave.detach().cpu().float()
    if audio.ndim == 2:
        audio = audio[0]
    if valid_length is not None:
        audio = audio[: int(valid_length)]
    return np.clip(audio.numpy(), -1.0, 1.0)


def save_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")


def apply_degradation(degrader, clean: torch.Tensor, metadata: dict[str, Any]):
    original_sr = metadata.get("original_sample_rate")
    try:
        original_sr_int = int(original_sr) if original_sr is not None else None
    except (TypeError, ValueError):
        original_sr_int = None
    sample_key = "|".join(
        str(value)
        for value in (
            metadata.get("source_name", ""),
            metadata.get("path", ""),
            metadata.get("sample_offset", 0),
            metadata.get("valid_length", clean.shape[-1]),
        )
    )
    return degrader(
        clean,
        return_info=True,
        original_sample_rate=original_sr_int,
        sample_key=sample_key,
    )


def summarize_info(info: dict[str, Any]) -> dict[str, Any]:
    applied = [str(item) for item in info.get("applied", [])]
    summary = {
        "scenario": info.get("scenario"),
        "difficulty": info.get("difficulty"),
        "applied": applied,
        "snr_db": info.get("snr_db"),
        "codec_profile": info.get("codec_profile"),
        "lowpass_cutoff": info.get("lowpass_cutoff"),
        "downsample_rate": info.get("downsample_rate"),
        "clip_bound": info.get("clip_bound"),
        "packet_loss_rate": info.get("packet_loss_rate"),
        "packet_max_burst": info.get("packet_max_burst"),
        "noise_path": info.get("noise_path"),
        "rir_path": info.get("rir_path"),
        "microphone_highpass_hz": info.get("microphone_highpass_hz"),
        "microphone_lowpass_hz": info.get("microphone_lowpass_hz"),
    }
    return jsonable(summary)


def format_effects(info: dict[str, Any]) -> str:
    applied = info.get("applied") or []
    if not applied:
        return "identity（与 clean 相同或几乎相同）"
    parts = []
    for effect in applied:
        if effect == "noise" and info.get("snr_db") is not None:
            parts.append(f"noise {float(info['snr_db']):.1f} dB")
        elif effect == "codec" and info.get("codec_profile"):
            parts.append(f"codec {info['codec_profile']}")
        elif effect == "lowpass" and info.get("lowpass_cutoff") is not None:
            parts.append(f"lowpass {int(info['lowpass_cutoff'])} Hz")
        elif effect == "downsample" and info.get("downsample_rate") is not None:
            parts.append(f"downsample {int(info['downsample_rate'])} Hz")
        elif effect == "packet_loss" and info.get("packet_loss_rate") is not None:
            parts.append(f"packet loss {100.0 * float(info['packet_loss_rate']):.1f}%")
        elif effect == "clip" and info.get("clip_bound") is not None:
            parts.append(f"clip ±{float(info['clip_bound']):.2f}")
        else:
            parts.append(str(effect))
    return " + ".join(parts)


def load_source_map(args: argparse.Namespace, wanted: set[str]) -> dict[str, Any]:
    common = dict(
        sample_rate=args.sample_rate,
        sample_size=int(round(args.sample_rate * args.seconds)),
        audio_channels=args.audio_channels,
        random_crop=True,
        normalize=not args.no_normalize,
        variable_length=bool(args.variable_length),
    )
    return {
        str(spec["name"]): (spec, build_clean_source(spec, **common))
        for spec in args.clean_sources
        if str(spec["name"]) in wanted
    }


def candidate_indices(
    source,
    source_name: str,
    duration_index_dir: str | Path,
    min_seconds: float,
    max_seconds: float,
) -> list[int]:
    durations = load_duration_index(resolve_duration_index_path(duration_index_dir, source_name))
    chosen: list[int] = []
    for index, rel in enumerate(source.manifest.files):
        key = str(rel).replace("\\", "/")
        duration = durations.get(key)
        if duration is None:
            duration = durations.get(Path(key).stem)
        if duration is None:
            continue
        if min_seconds <= float(duration) <= max_seconds:
            chosen.append(index)
    if not chosen:
        raise RuntimeError(
            f"Source {source_name!r} has no utterances in [{min_seconds}, {max_seconds}] seconds"
        )
    return chosen


def load_clean_clip(source, index: int, max_listen_samples: int | None) -> dict[str, Any]:
    sample = source[index]
    clean = sample["clean"]
    metadata = dict(sample["metadata"])
    valid = int(metadata.get("valid_length", clean.shape[-1]))
    if max_listen_samples is not None and valid > max_listen_samples:
        clean = clean[:, :max_listen_samples].contiguous()
        metadata["valid_length"] = int(max_listen_samples)
        metadata["listen_truncated"] = True
    else:
        metadata["listen_truncated"] = False
    sample["clean"] = clean
    sample["metadata"] = metadata
    return sample


def sample_clean_from_source(
    source,
    source_name: str,
    indices: list[int],
    rng: random.Random,
    max_listen_samples: int,
    used: set[tuple[str, int]],
    attempts: int = 24,
) -> dict[str, Any]:
    errors: list[str] = []
    for _ in range(attempts):
        index = int(rng.choice(indices))
        key = (source_name, index)
        if key in used:
            continue
        try:
            sample = load_clean_clip(source, index, max_listen_samples)
        except Exception as exc:
            errors.append(f"{source_name}[{index}]: {exc}")
            continue
        used.add(key)
        sample["source_index"] = index
        return sample
    detail = "; ".join(errors[:4]) or "no unused index"
    raise RuntimeError(f"Failed to load a clean clip from {source_name}: {detail}")


def degrade_until_scenario(
    degrader,
    clean: torch.Tensor,
    metadata: dict[str, Any],
    scenario: str,
    rng: random.Random,
    max_tries: int = 400,
):
    for _ in range(max_tries):
        # Policy sampling uses the global `random` module.
        random.seed(rng.randrange(1 << 30))
        degraded, info = apply_degradation(degrader, clean, metadata)
        if str(info.get("scenario")) == scenario:
            return degraded, info
    raise RuntimeError(f"Could not sample scenario {scenario!r} in {max_tries} tries")


def degrade_until_effect(
    degrader,
    clean: torch.Tensor,
    metadata: dict[str, Any],
    effect: str,
    rng: random.Random,
    max_tries: int = 2000,
):
    for _ in range(max_tries):
        random.seed(rng.randrange(1 << 30))
        degraded, info = apply_degradation(degrader, clean, metadata)
        applied = [str(item) for item in info.get("applied", [])]
        if effect in applied:
            return degraded, info
    raise RuntimeError(f"Could not sample effect {effect!r} in {max_tries} tries")


def hydrate_saved_items(raw_items: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    items = []
    for raw in raw_items:
        item = dict(raw)
        if kind == "pair":
            for key in ("clean_wav", "stage1_wav", "stage2_wav"):
                item[key] = Path(item[key])
        else:
            item["clean_wav"] = Path(item["clean_wav"])
            item["degraded_wav"] = Path(item["degraded_wav"])
        items.append(item)
    return items


def pair_to_manifest(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item["id"],
        "source_name": item["source_name"],
        "metadata": item["metadata"],
        "stage1": item["stage1"],
        "stage2": item["stage2"],
        "clean_wav": str(item["clean_wav"]),
        "stage1_wav": str(item["stage1_wav"]),
        "stage2_wav": str(item["stage2_wav"]),
    }


def gallery_to_manifest(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "stage_name": item["stage_name"],
        "metadata": item["metadata"],
        "degraded": item["degraded"],
        "clean_wav": str(item["clean_wav"]),
        "degraded_wav": str(item["degraded_wav"]),
    }


def relative_href(path: Path, html_path: Path) -> str:
    return path.resolve().relative_to(html_path.parent.resolve()).as_posix()


def render_html(
    *,
    html_path: Path,
    pairs: list[dict[str, Any]],
    gallery: list[dict[str, Any]],
    stage1_args: argparse.Namespace,
    stage2_args: argparse.Namespace,
    sample_rate: int,
) -> None:
    def audio_cell(title: str, subtitle: str, wav_path: Path, extra_class: str = "") -> str:
        href = html.escape(relative_href(wav_path, html_path), quote=True)
        cls = f"cell {extra_class}".strip()
        return (
            f'<div class="{cls}">'
            f'<div class="cell-title">{html.escape(title)}</div>'
            f'<div class="cell-sub">{html.escape(subtitle)}</div>'
            f'<audio controls preload="none" src="{href}"></audio>'
            "</div>"
        )

    pair_cards = []
    for item in pairs:
        stage1 = item["stage1"]
        stage2 = item["stage2"]
        meta = item["metadata"]
        source = meta.get("source_name", "?")
        language = meta.get("language") or "unknown"
        duration = float(meta.get("valid_length", 0)) / float(sample_rate)
        pair_cards.append(
            f"""
<article class="card">
  <div class="card-head">
    <div>
      <div class="kicker">Paired · {html.escape(str(source))} · {html.escape(str(language))}</div>
      <h2>{html.escape(Path(str(meta.get("path", ""))).name)}</h2>
    </div>
    <div class="meta">{duration:.1f}s · 16 kHz · 同一句 clean</div>
  </div>
  <div class="grid grid-3">
    {audio_cell("Clean", "训练目标波形（峰值归一化后）", item["clean_wav"])}
    {audio_cell(
        "Stage 1",
        f"{stage1['scenario']} / {stage1['difficulty']} · {format_effects(stage1)}",
        item["stage1_wav"],
        "stage1",
    )}
    {audio_cell(
        "Stage 2",
        f"{stage2['scenario']} / {stage2['difficulty']} · {format_effects(stage2)}",
        item["stage2_wav"],
        "stage2",
    )}
  </div>
</article>
"""
        )

    gallery_cards = []
    for item in gallery:
        info = item["degraded"]
        meta = item["metadata"]
        gallery_cards.append(
            f"""
<article class="card">
  <div class="card-head">
    <div>
      <div class="kicker">{html.escape(item["stage_name"])} · {html.escape(str(info["scenario"]))} / {html.escape(str(info["difficulty"]))}</div>
      <h2>{html.escape(SCENARIO_LABELS.get(str(info["scenario"]), str(info["scenario"])))}</h2>
    </div>
    <div class="meta">{html.escape(str(meta.get("source_name", "")))} · {html.escape(Path(str(meta.get("path", ""))).name)}</div>
  </div>
  <div class="grid grid-2">
    {audio_cell("Clean", "同一句干净语音", item["clean_wav"])}
    {audio_cell(
        "Degraded",
        format_effects(info),
        item["degraded_wav"],
        "stage2" if item["stage_name"].endswith("2") else "stage1",
    )}
  </div>
</article>
"""
        )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dream-GSR · Stage1 / Stage2 在线退化试听</title>
<style>
  :root {{
    --bg: #101318;
    --bg-soft: #171c24;
    --card: #1c232e;
    --line: #2a3342;
    --text: #e8edf4;
    --muted: #9aa6b8;
    --stage1: #7eb6e0;
    --stage1-dim: rgba(126, 182, 224, 0.14);
    --stage2: #e0a07e;
    --stage2-dim: rgba(224, 160, 126, 0.16);
    --shadow: 0 18px 40px rgba(0, 0, 0, 0.28);
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--text); }}
  body {{
    font-family: "IBM Plex Sans", "Noto Sans SC", "Segoe UI", sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ width: min(1180px, calc(100% - 40px)); margin: 0 auto; padding: 36px 0 72px; }}
  .hero, .card, .note, .stat, .legend-item {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 16px;
  }}
  .hero {{
    background: linear-gradient(180deg, #1a2230 0%, var(--bg-soft) 100%);
    border-radius: 22px;
    padding: 32px 36px;
    box-shadow: var(--shadow);
  }}
  .eyebrow {{
    color: var(--stage1);
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
  }}
  .hero h1 {{
    margin: 8px 0 10px;
    font-size: clamp(26px, 4vw, 40px);
    letter-spacing: -0.03em;
  }}
  .hero p {{ color: var(--muted); max-width: 82ch; margin: 0 0 12px; }}
  code {{ color: #d5deea; }}
  .stats, .legend {{
    display: grid;
    gap: 12px;
    margin-top: 22px;
  }}
  .stats {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  .legend {{ grid-template-columns: repeat(2, minmax(0, 1fr)); margin: 18px 0 28px; }}
  .stat, .legend-item {{ padding: 14px 16px; }}
  .stat .label, .legend-item .desc, .kicker, .meta, .cell-sub, .note {{ color: var(--muted); }}
  .stat .value {{ font-size: 18px; font-weight: 600; letter-spacing: -0.03em; }}
  .section-title {{
    margin: 28px 0 12px;
    font-size: 13px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--muted);
  }}
  .card {{ padding: 18px; margin-bottom: 16px; box-shadow: var(--shadow); }}
  .card-head, .grid {{ display: flex; }}
  .card-head {{ justify-content: space-between; gap: 12px; align-items: baseline; margin-bottom: 14px; }}
  h2 {{ margin: 0; font-size: 20px; letter-spacing: -0.03em; }}
  .grid {{ display: grid; gap: 10px; }}
  .grid-3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  .grid-2 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .cell {{
    background: #151b24;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 12px;
    min-width: 0;
  }}
  .cell.stage1 {{ border-color: rgba(126, 182, 224, 0.55); background: var(--stage1-dim); }}
  .cell.stage2 {{ border-color: rgba(224, 160, 126, 0.55); background: var(--stage2-dim); }}
  .cell-title {{ font-weight: 600; }}
  .cell-sub {{ font-size: 12px; min-height: 2.6em; }}
  audio {{ width: 100%; margin-top: 10px; height: 36px; }}
  .note {{ padding: 16px 18px; font-size: 13px; }}
  @media (max-width: 900px) {{
    .stats, .legend, .grid-3, .grid-2 {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <div class="eyebrow">Training pipeline preview</div>
      <h1>16 kHz WavLM LoRA64 · Stage 1 / Stage 2 退化试听</h1>
      <p>
        干净语音来自训练配置实际使用的 <code>configs/data/en75_mls25.yaml</code>；
        退化走 <code>train.py</code> 同一套 V2 在线管线（峰值归一化、变长裁剪到最多 10 s、
        真实 noise / RIR 池、codec / packet loss 等）。
        下面每一行的 Stage 1 和 Stage 2 用的是<strong>同一句 clean</strong>，但各自按对应 policy 独立抽样。
      </p>
      <p>
        Stage 1 policy：<code>{html.escape(str(stage1_args.degradation_config))}</code>；
        Stage 2 policy：<code>{html.escape(str(stage2_args.degradation_config))}</code>。
        模型输入采样率 {sample_rate} Hz。同一时刻请只播放一条。
      </p>
      <div class="stats">
        <div class="stat">
          <div class="label">Clean mix</div>
          <div class="value">EN 75% / MLS 25%</div>
        </div>
        <div class="stat">
          <div class="label">Stage 1</div>
          <div class="value">balanced 16k</div>
        </div>
        <div class="stat">
          <div class="label">Stage 2</div>
          <div class="value">hard-tail 16k</div>
        </div>
      </div>
    </section>

    <section class="legend">
      <div class="legend-item">
        <div class="name">Stage 1 · v2_stage1_balanced_16k</div>
        <div class="desc">identity 12%，环境 53%（easy/medium），设备 25%，通信 10%；没有 hard_compound。</div>
      </div>
      <div class="legend-item">
        <div class="name">Stage 2 · v2_stage2_hard_16k</div>
        <div class="desc">identity 8%，环境 37%，设备 25%，通信 22%，hard_compound 8%；难度偏向 medium/hard。</div>
      </div>
    </section>

    <div class="section-title">同句对比 · 真实随机抽样</div>
    {''.join(pair_cards)}

    <div class="section-title">场景图鉴 · 强制抽到每个 scenario</div>
    {''.join(gallery_cards)}

    <p class="note">
      音频写在本页面同目录的 <code>wav/</code> 下，16-bit PCM。
      identity 样本可能听起来几乎等于 clean；Stage 2 的 hard_compound / 低 SNR / 丢包才会明显把语音打碎。
    </p>
  </div>
  <script>
    const players = Array.from(document.querySelectorAll("audio"));
    for (const player of players) {{
      player.addEventListener("play", () => {{
        for (const other of players) {{
          if (other !== player) other.pause();
        }}
      }});
    }}
  </script>
</body>
</html>
"""
    html_path.write_text(page, encoding="utf-8")


def main() -> None:
    cli = parse_cli()
    stage1_args = load_train_args(cli.stage1_config)
    stage2_args = load_train_args(cli.stage2_config)
    if stage1_args.sample_rate != stage2_args.sample_rate:
        raise RuntimeError("Stage 1 / Stage 2 sample rates differ")
    random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    rng = random.Random(cli.seed)

    print(f"[preview] loading noise/RIR pools from {stage1_args.data_config}")
    noise_pool = build_weighted_file_pool(stage1_args.noise_sources, filter_rir_names=False)
    rir_pool = build_weighted_file_pool(stage1_args.rir_sources, filter_rir_names=True)
    print(
        f"[preview] noise files={len(noise_pool):,} | rir files={len(rir_pool):,} | "
        f"sr={stage1_args.sample_rate} | max_seconds={stage1_args.seconds}"
    )

    stage1_degrader = build_degrader(
        stage1_args, noise_pool=noise_pool, rir_pool=rir_pool, deterministic=False
    )
    stage2_degrader = build_degrader(
        stage2_args, noise_pool=noise_pool, rir_pool=rir_pool, deterministic=False
    )
    if getattr(stage1_degrader, "unsupported_codec_profiles", None):
        print(f"[preview] unsupported codec profiles: {sorted(stage1_degrader.unsupported_codec_profiles)}")

    source_map = load_source_map(stage1_args, set(cli.sources))
    missing = [name for name in cli.sources if name not in source_map]
    if missing:
        raise RuntimeError(f"Requested sources not in data_config: {missing}")

    max_listen_samples = int(round(stage1_args.sample_rate * cli.max_listen_seconds))
    index_cache: dict[str, list[int]] = {}
    for name in cli.sources:
        spec, source = source_map[name]
        index_cache[name] = candidate_indices(
            source,
            name,
            stage1_args.duration_index_dir,
            cli.min_seconds,
            min(float(stage1_args.seconds), cli.max_listen_seconds + 2.0),
        )
        print(f"[preview] source {name} candidates={len(index_cache[name]):,} weight={spec.get('weight')}")

    output_dir = cli.output_dir
    wav_dir = output_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"

    used: set[tuple[str, int]] = set()
    pairs: list[dict[str, Any]] = []
    gallery: list[dict[str, Any]] = []
    if cli.append and manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        pairs = hydrate_saved_items(previous.get("pairs", []), "pair")
        gallery = hydrate_saved_items(previous.get("gallery", []), "gallery")
        for item in pairs:
            used.add((str(item["source_name"]), int(item.get("source_index", -1))))
        print(f"[preview] append mode | existing pairs={len(pairs)} gallery={len(gallery)}")

    start_id = 0 if not pairs else max(int(item["id"]) for item in pairs) + 1
    pair_sources = (cli.sources * ((cli.num_pairs + len(cli.sources) - 1) // max(1, len(cli.sources))))[: cli.num_pairs]

    for offset, source_name in enumerate(pair_sources):
        pair_id = start_id + offset
        _, source = source_map[source_name]
        sample = sample_clean_from_source(
            source,
            source_name,
            index_cache[source_name],
            rng,
            max_listen_samples,
            used,
        )
        clean = sample["clean"]
        metadata = sample["metadata"]
        valid_length = int(metadata.get("valid_length", clean.shape[-1]))
        random.seed(rng.randrange(1 << 30))
        stage1_wav, stage1_info = apply_degradation(stage1_degrader, clean, metadata)
        random.seed(rng.randrange(1 << 30))
        stage2_wav, stage2_info = apply_degradation(stage2_degrader, clean, metadata)

        stem = f"{pair_id:02d}_{source_name}"
        clean_path = wav_dir / f"{stem}_clean.wav"
        stage1_path = wav_dir / f"{stem}_stage1.wav"
        stage2_path = wav_dir / f"{stem}_stage2.wav"
        save_wav(clean_path, waveform_to_numpy(clean, valid_length), stage1_args.sample_rate)
        save_wav(stage1_path, waveform_to_numpy(stage1_wav, valid_length), stage1_args.sample_rate)
        save_wav(stage2_path, waveform_to_numpy(stage2_wav, valid_length), stage1_args.sample_rate)

        pair = {
            "id": pair_id,
            "source_name": source_name,
            "source_index": sample["source_index"],
            "metadata": jsonable(metadata),
            "stage1": summarize_info(stage1_info),
            "stage2": summarize_info(stage2_info),
            "clean_wav": clean_path,
            "stage1_wav": stage1_path,
            "stage2_wav": stage2_path,
        }
        pairs.append(pair)
        print(
            f"[preview] pair {pair_id:02d} {source_name} | "
            f"s1={pair['stage1']['scenario']}/{pair['stage1']['difficulty']} {pair['stage1']['applied']} | "
            f"s2={pair['stage2']['scenario']}/{pair['stage2']['difficulty']} {pair['stage2']['applied']}"
        )

    if not cli.append or not gallery:
        gallery_clean_name = "vctk" if "vctk" in source_map else cli.sources[0]
        _, gallery_source = source_map[gallery_clean_name]
        gallery_sample = sample_clean_from_source(
            gallery_source,
            gallery_clean_name,
            index_cache[gallery_clean_name],
            rng,
            max_listen_samples,
            used,
        )
        gallery_clean = gallery_sample["clean"]
        gallery_meta = gallery_sample["metadata"]
        gallery_valid = int(gallery_meta.get("valid_length", gallery_clean.shape[-1]))
        gallery_clean_path = wav_dir / f"gallery_{gallery_clean_name}_clean.wav"
        save_wav(gallery_clean_path, waveform_to_numpy(gallery_clean, gallery_valid), stage1_args.sample_rate)

        gallery_jobs = [
            ("stage1", stage1_degrader, "identity"),
            ("stage1", stage1_degrader, "environmental"),
            ("stage1", stage1_degrader, "device"),
            ("stage1", stage1_degrader, "communication"),
            ("stage2", stage2_degrader, "identity"),
            ("stage2", stage2_degrader, "environmental"),
            ("stage2", stage2_degrader, "device"),
            ("stage2", stage2_degrader, "communication"),
            ("stage2", stage2_degrader, "hard_compound"),
        ]
        for stage_name, degrader, scenario in gallery_jobs:
            degraded, info = degrade_until_scenario(
                degrader, gallery_clean, gallery_meta, scenario, rng
            )
            wav_path = wav_dir / f"gallery_{stage_name}_{scenario}.wav"
            save_wav(wav_path, waveform_to_numpy(degraded, gallery_valid), stage1_args.sample_rate)
            item = {
                "stage_name": "Stage 1" if stage_name == "stage1" else "Stage 2",
                "metadata": jsonable(gallery_meta),
                "degraded": summarize_info(info),
                "clean_wav": gallery_clean_path,
                "degraded_wav": wav_path,
            }
            gallery.append(item)
            print(
                f"[preview] gallery {stage_name} {scenario} | "
                f"{item['degraded']['difficulty']} {item['degraded']['applied']}"
            )

    clip_sources = [name for name in ("libritts_r", "vctk", "expresso", "mls_french") if name in source_map]
    if not clip_sources:
        clip_sources = list(cli.sources[:3])
    for clip_id in range(int(cli.clip_gallery)):
        source_name = clip_sources[clip_id % len(clip_sources)]
        _, source = source_map[source_name]
        sample = sample_clean_from_source(
            source,
            source_name,
            index_cache[source_name],
            rng,
            max_listen_samples,
            used,
        )
        clean = sample["clean"]
        metadata = sample["metadata"]
        valid_length = int(metadata.get("valid_length", clean.shape[-1]))
        degraded, info = degrade_until_effect(stage2_degrader, clean, metadata, "clip", rng)
        stem = f"gallery_clip_{clip_id:02d}_{source_name}"
        clean_path = wav_dir / f"{stem}_clean.wav"
        degraded_path = wav_dir / f"{stem}_stage2.wav"
        save_wav(clean_path, waveform_to_numpy(clean, valid_length), stage1_args.sample_rate)
        save_wav(degraded_path, waveform_to_numpy(degraded, valid_length), stage1_args.sample_rate)
        item = {
            "stage_name": "Stage 2 · clip",
            "metadata": jsonable(metadata),
            "degraded": summarize_info(info),
            "clean_wav": clean_path,
            "degraded_wav": degraded_path,
        }
        gallery.append(item)
        print(
            f"[preview] gallery clip {clip_id:02d} {source_name} | "
            f"{item['degraded']['difficulty']} {item['degraded']['applied']} "
            f"bound={item['degraded'].get('clip_bound')}"
        )

    html_path = output_dir / "index.html"
    render_html(
        html_path=html_path,
        pairs=pairs,
        gallery=gallery,
        stage1_args=stage1_args,
        stage2_args=stage2_args,
        sample_rate=int(stage1_args.sample_rate),
    )
    manifest = {
        "stage1_config": str(cli.stage1_config.resolve()),
        "stage2_config": str(cli.stage2_config.resolve()),
        "data_config": stage1_args.data_config,
        "stage1_degradation_config": stage1_args.degradation_config,
        "stage2_degradation_config": stage2_args.degradation_config,
        "sample_rate": stage1_args.sample_rate,
        "seed": cli.seed,
        "pairs": [pair_to_manifest(item) for item in pairs],
        "gallery": [gallery_to_manifest(item) for item in gallery],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[preview] wrote {html_path}")


if __name__ == "__main__":
    main()
