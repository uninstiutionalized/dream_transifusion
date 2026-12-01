#!/usr/bin/env python3
"""Build a self-contained listening demo HTML for URGENT 2026 Track 1 non-blind."""

from __future__ import annotations

import base64
import html
import io
import math
import re
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr")
TARGET_SR = 24000
PEAK = 0.95
N_SAMPLES = 10
RNG_SEED = 20260816

PATHS = {
    "noisy": Path(
        "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/"
        "track1/nonblind_with_label/simulation_non_blind/noisy/0"
    ),
    "any": Path(
        "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/AnyEnhance-v1/"
        "output/urgent2026_track1_nonblind_official360M"
    ),
    "sense": Path(
        "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/outputs/urgent2026_nonblind"
    ),
    "dream": ROOT / "outputs/s3sense_varlen_packet_110k_urgent_nonblind_winner/wav",
    "clean": Path(
        "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/"
        "track1/nonblind_with_label/simulation_non_blind/clean/0"
    ),
}

EXTS = {
    "noisy": ".flac",
    "any": ".flac",
    "sense": ".wav",
    "dream": ".wav",
    "clean": ".flac",
}

COLUMNS = [
    ("noisy", "Noisy", "含噪输入", False),
    ("any", "AnyEnhance", "Official 360M", True),
    ("sense", "SenSE", "Baseline", True),
    ("dream", "Dream-GSR", "Ours", True),
    ("clean", "Clean", "参考", False),
]


def parse_id(filename: str) -> str | None:
    match = re.search(r"(fileid_\d+)", str(filename))
    return match.group(1) if match else None


def load_dnsmos(path: Path, prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["id"] = df["filename"].map(parse_id)
    df = df.dropna(subset=["id"])
    return df.rename(
        columns={
            "OVRL": f"{prefix}_ovrl",
            "SIG": f"{prefix}_sig",
            "BAK": f"{prefix}_bak",
            "P808_MOS": f"{prefix}_p808",
            "len_in_sec": f"{prefix}_len",
        }
    )[
        [
            "id",
            f"{prefix}_ovrl",
            f"{prefix}_sig",
            f"{prefix}_bak",
            f"{prefix}_p808",
            f"{prefix}_len",
        ]
    ]


def resample_to_24k(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if sr == TARGET_SR:
        return audio
    gcd = math.gcd(int(sr), TARGET_SR)
    return resample_poly(audio, TARGET_SR // gcd, int(sr) // gcd).astype(np.float32)


def peak_normalize(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-8:
        return audio
    return (audio / peak * PEAK).astype(np.float32)


def wav_base64(audio: np.ndarray) -> str:
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(TARGET_SR)
        wav_file.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def fmt_score(value: float) -> str:
    return f"{value:.3f}"


def score_class(value: float, best: float) -> str:
    classes = ["score"]
    if abs(value - best) < 1e-9:
        classes.append("best")
    return " ".join(classes)


def build_html(rows: list[dict], means: dict[str, float], selected_ids: list[str]) -> str:
    cards = []
    for idx, row in enumerate(rows, start=1):
        best_ovrl = max(row["any_ovrl"], row["sense_ovrl"], row["dream_ovrl"])
        cells = []
        for key, title, subtitle, has_score in COLUMNS:
            extra = " ours" if key == "dream" else ""
            score_html = ""
            if has_score:
                value = row[f"{key}_ovrl"]
                score_html = (
                    f'<div class="{score_class(value, best_ovrl)}">'
                    f"<span>DNSMOS OVRL</span><strong>{fmt_score(value)}</strong></div>"
                )
            cells.append(
                f"""
                <div class="cell{extra}">
                  <div class="cell-head">
                    <div class="cell-title">{html.escape(title)}</div>
                    <div class="cell-sub">{html.escape(subtitle)}</div>
                  </div>
                  <audio controls preload="metadata" src="data:audio/wav;base64,{row['b64'][key]}"></audio>
                  {score_html}
                  <label class="spec-toggle">
                    <input type="checkbox" class="spec-check">
                    展示频谱
                  </label>
                  <canvas class="spec-canvas" width="360" height="140"></canvas>
                </div>
                """
            )
        cards.append(
            f"""
            <article class="card" id="{html.escape(row['id'])}">
              <header class="card-head">
                <div>
                  <div class="kicker">Sample {idx:02d} / 10</div>
                  <h2>{html.escape(row['id'])}</h2>
                </div>
                <div class="meta">
                  <span>{row['duration']:.2f} s</span>
                </div>
              </header>
              <div class="grid">{''.join(cells)}</div>
            </article>
            """
        )

    id_list = ", ".join(html.escape(x) for x in selected_ids)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dream-GSR Listening Demo · URGENT 2026 Track 1</title>
<style>
  :root {{
    --bg: #101318;
    --bg-soft: #171c24;
    --card: #1c232e;
    --line: #2a3342;
    --text: #e8edf4;
    --muted: #9aa6b8;
    --ours: #7ee0c8;
    --ours-dim: rgba(126, 224, 200, 0.14);
    --best: #d7b56d;
    --shadow: 0 18px 40px rgba(0, 0, 0, 0.28);
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--text); }}
  body {{
    font-family: "IBM Plex Sans", "Noto Sans SC", "Segoe UI", sans-serif;
    line-height: 1.5;
  }}
  a {{ color: var(--ours); }}
  .wrap {{ width: min(1280px, calc(100% - 40px)); margin: 0 auto; padding: 36px 0 72px; }}
  .hero {{
    background: linear-gradient(180deg, #1a2230 0%, var(--bg-soft) 100%);
    border: 1px solid var(--line);
    border-radius: 22px;
    padding: 32px 36px;
    box-shadow: var(--shadow);
  }}
  .hero h1 {{
    margin: 8px 0 10px;
    font-size: clamp(28px, 4vw, 42px);
    letter-spacing: -0.03em;
  }}
  .hero p {{ color: var(--muted); max-width: 78ch; margin: 0 0 12px; }}
  .eyebrow {{
    color: var(--ours);
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
  }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 18px;
  }}
  .toolbar button {{
    background: #151b24;
    color: var(--text);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 7px 14px;
    font: inherit;
    font-size: 13px;
    cursor: pointer;
  }}
  .toolbar button:hover {{ border-color: var(--ours); color: var(--ours); }}
  .stats {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-top: 22px;
  }}
  .stat, .legend-item, .card, .note {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 16px;
  }}
  .stat {{ padding: 14px 16px; }}
  .stat .label {{ color: var(--muted); font-size: 12px; }}
  .stat .value {{ font-size: 24px; font-weight: 600; letter-spacing: -0.03em; }}
  .stat.ours {{ border-color: rgba(126, 224, 200, 0.45); background: var(--ours-dim); }}
  .legend {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
    margin: 18px 0 28px;
  }}
  .legend-item {{ padding: 12px 14px; }}
  .legend-item.ours {{ border-color: rgba(126, 224, 200, 0.5); background: var(--ours-dim); }}
  .legend-item .name {{ font-weight: 600; }}
  .legend-item .desc {{ color: var(--muted); font-size: 12px; }}
  .card {{
    padding: 18px 18px 16px;
    margin-bottom: 16px;
    box-shadow: var(--shadow);
  }}
  .card-head, .meta, .cell-head {{
    display: flex;
    justify-content: space-between;
    gap: 12px;
    align-items: baseline;
  }}
  .card-head {{ margin-bottom: 14px; }}
  .kicker {{ color: var(--muted); font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; }}
  h2 {{ margin: 0; font-size: 22px; letter-spacing: -0.03em; }}
  .meta {{ color: var(--muted); font-size: 13px; }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
  }}
  .cell {{
    background: #151b24;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 12px;
    min-width: 0;
  }}
  .cell.ours {{
    border-color: rgba(126, 224, 200, 0.55);
    background: var(--ours-dim);
  }}
  .cell-title {{ font-weight: 600; }}
  .cell-sub {{ color: var(--muted); font-size: 12px; }}
  audio {{ width: 100%; margin-top: 10px; height: 36px; }}
  .score {{
    margin-top: 10px;
    display: flex;
    justify-content: space-between;
    color: var(--muted);
    font-size: 12px;
  }}
  .score strong {{ color: var(--text); font-size: 14px; }}
  .score.best strong {{ color: var(--best); }}
  .spec-toggle {{
    display: flex;
    align-items: center;
    gap: 6px;
    margin-top: 10px;
    color: var(--muted);
    font-size: 12px;
    cursor: pointer;
    user-select: none;
  }}
  .spec-toggle input {{ accent-color: var(--ours); }}
  .spec-canvas {{
    display: none;
    width: 100%;
    height: 140px;
    margin-top: 8px;
    border-radius: 8px;
    background: #0b0f14;
  }}
  .spec-canvas.show {{ display: block; }}
  .note {{ padding: 16px 18px; color: var(--muted); font-size: 13px; }}
  .note code {{ color: #d5deea; }}
  @media (max-width: 1100px) {{
    .grid, .legend, .stats {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <div class="eyebrow">Listening Demo</div>
      <h1>Dream-GSR · URGENT 2026 Track 1</h1>
      <p>
        Non-blind simulation 测试集听感对照。从 1023 条中用固定种子随机抽取 10 条
        （seed={RNG_SEED}），不按 DNSMOS 差距筛选。
        所有音频统一重采样到 24 kHz、峰值归一化后以 16-bit WAV 的 base64 内嵌，可离线打开。
      </p>
      <p>
        模型：<strong>Dream-GSR</strong>（S3-SenSE varlen packet, 110k, winner decode）对照
        AnyEnhance official 360M 与 SenSE。同一时刻只播放一条。勾选「展示频谱」后在对应音频下方绘制 log-STFT。
      </p>
      <div class="toolbar">
        <button type="button" id="show-all-spec">全部展示频谱</button>
        <button type="button" id="hide-all-spec">全部隐藏频谱</button>
      </div>
      <div class="stats">
        <div class="stat">
          <div class="label">AnyEnhance OVRL (full set)</div>
          <div class="value">{means['any']:.3f}</div>
        </div>
        <div class="stat">
          <div class="label">SenSE OVRL (full set)</div>
          <div class="value">{means['sense']:.3f}</div>
        </div>
        <div class="stat ours">
          <div class="label">Dream-GSR OVRL (full set)</div>
          <div class="value">{means['dream']:.3f}</div>
        </div>
      </div>
    </section>

    <section class="legend">
      <div class="legend-item"><div class="name">Noisy</div><div class="desc">含噪输入</div></div>
      <div class="legend-item"><div class="name">AnyEnhance</div><div class="desc">Official 360M</div></div>
      <div class="legend-item"><div class="name">SenSE</div><div class="desc">Baseline</div></div>
      <div class="legend-item ours"><div class="name">Dream-GSR</div><div class="desc">本方法</div></div>
      <div class="legend-item"><div class="name">Clean</div><div class="desc">参考语音</div></div>
    </section>

    {''.join(cards)}

    <section class="note">
      随机抽取：{id_list}。音频为 24 kHz mono PCM WAV，base64 内嵌。
      DNSMOS 仅作参考标注，不参与选条。Checkpoint：
      <code>runs/train_s3_sense_en75+mls25_varlen_packet_lora_24k/checkpoint_step_00110000.pt</code>
    </section>
  </div>
  <script>
    const players = Array.from(document.querySelectorAll("audio"));
    players.forEach((el) => {{
      el.addEventListener("play", () => {{
        players.forEach((other) => {{
          if (other !== el) other.pause();
        }});
      }});
    }});

    function fftRadix2(re, im) {{
      const n = re.length;
      let j = 0;
      for (let i = 1; i < n; i += 1) {{
        let bit = n >> 1;
        while (j & bit) {{
          j ^= bit;
          bit >>= 1;
        }}
        j ^= bit;
        if (i < j) {{
          const tr = re[i]; re[i] = re[j]; re[j] = tr;
          const ti = im[i]; im[i] = im[j]; im[j] = ti;
        }}
      }}
      for (let len = 2; len <= n; len <<= 1) {{
        const ang = -2 * Math.PI / len;
        const wlenRe = Math.cos(ang);
        const wlenIm = Math.sin(ang);
        for (let i = 0; i < n; i += len) {{
          let wr = 1;
          let wi = 0;
          for (let k = 0; k < len / 2; k += 1) {{
            const ur = re[i + k];
            const ui = im[i + k];
            const vr = re[i + k + len / 2] * wr - im[i + k + len / 2] * wi;
            const vi = re[i + k + len / 2] * wi + im[i + k + len / 2] * wr;
            re[i + k] = ur + vr;
            im[i + k] = ui + vi;
            re[i + k + len / 2] = ur - vr;
            im[i + k + len / 2] = ui - vi;
            const nwr = wr * wlenRe - wi * wlenIm;
            wi = wr * wlenIm + wi * wlenRe;
            wr = nwr;
          }}
        }}
      }}
    }}

    function colorMap(t) {{
      const x = Math.max(0, Math.min(1, t));
      const r = Math.round(255 * Math.min(1, Math.max(0, 1.4 * x - 0.15)));
      const g = Math.round(255 * Math.min(1, Math.max(0, 1.6 * x - 0.55)));
      const b = Math.round(255 * Math.min(1, 0.18 + 0.9 * (1 - x) * x + 0.55 * x));
      return [r, g, b];
    }}

    let audioCtx = null;
    function getAudioCtx() {{
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      return audioCtx;
    }}

    async function renderSpectrogram(audioEl, canvas) {{
      if (canvas.dataset.ready === "1") return;
      const response = await fetch(audioEl.src);
      const raw = await response.arrayBuffer();
      const buffer = await getAudioCtx().decodeAudioData(raw.slice(0));
      const samples = buffer.getChannelData(0);
      const fftSize = 1024;
      const hop = 256;
      const bins = fftSize / 2;
      const nFrames = Math.max(1, Math.floor((samples.length - fftSize) / hop) + 1);
      const windowArr = new Float32Array(fftSize);
      for (let i = 0; i < fftSize; i += 1) {{
        windowArr[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (fftSize - 1));
      }}
      const mag = new Float32Array(nFrames * bins);
      let minDb = Infinity;
      let maxDb = -Infinity;
      for (let f = 0; f < nFrames; f += 1) {{
        const re = new Float32Array(fftSize);
        const im = new Float32Array(fftSize);
        const off = f * hop;
        for (let i = 0; i < fftSize; i += 1) {{
          re[i] = (samples[off + i] || 0) * windowArr[i];
        }}
        fftRadix2(re, im);
        for (let b = 0; b < bins; b += 1) {{
          const db = 20 * Math.log10(Math.hypot(re[b], im[b]) / fftSize + 1e-12);
          mag[f * bins + b] = db;
          if (db < minDb) minDb = db;
          if (db > maxDb) maxDb = db;
        }}
      }}
      const lo = maxDb - 80;
      const w = canvas.width;
      const h = canvas.height;
      const ctx = canvas.getContext("2d");
      const img = ctx.createImageData(w, h);
      for (let x = 0; x < w; x += 1) {{
        const frame = Math.min(nFrames - 1, Math.floor(x * nFrames / w));
        for (let y = 0; y < h; y += 1) {{
          const bin = Math.min(bins - 1, Math.floor((1 - y / (h - 1)) * (bins - 1)));
          const t = (mag[frame * bins + bin] - lo) / (maxDb - lo + 1e-6);
          const [r, g, b] = colorMap(t);
          const p = (y * w + x) * 4;
          img.data[p] = r;
          img.data[p + 1] = g;
          img.data[p + 2] = b;
          img.data[p + 3] = 255;
        }}
      }}
      ctx.putImageData(img, 0, 0);
      ctx.fillStyle = "rgba(232, 237, 244, 0.78)";
      ctx.font = "11px sans-serif";
      ctx.fillText("12 kHz", 6, 14);
      ctx.fillText("0", 6, h - 6);
      canvas.dataset.ready = "1";
    }}

    async function setSpec(check, on) {{
      const cell = check.closest(".cell");
      const canvas = cell.querySelector(".spec-canvas");
      const audio = cell.querySelector("audio");
      check.checked = on;
      if (on) {{
        canvas.classList.add("show");
        try {{
          await renderSpectrogram(audio, canvas);
        }} catch (err) {{
          canvas.classList.remove("show");
          check.checked = false;
          console.error(err);
        }}
      }} else {{
        canvas.classList.remove("show");
      }}
    }}

    document.querySelectorAll(".spec-check").forEach((check) => {{
      check.addEventListener("change", () => setSpec(check, check.checked));
    }});
    document.getElementById("show-all-spec").addEventListener("click", async () => {{
      for (const check of document.querySelectorAll(".spec-check")) {{
        await setSpec(check, true);
      }}
    }});
    document.getElementById("hide-all-spec").addEventListener("click", () => {{
      document.querySelectorAll(".spec-check").forEach((check) => setSpec(check, false));
    }});
  </script>
</body>
</html>
"""


def main() -> None:
    dream_csv = PATHS["dream"] / "_dnsmos.csv"
    sense_csv = PATHS["sense"] / "_dnsmos.csv"
    any_csv = PATHS["any"] / "_dnsmos.csv"
    merged = (
        load_dnsmos(dream_csv, "dream")
        .merge(load_dnsmos(sense_csv, "sense"), on="id")
        .merge(load_dnsmos(any_csv, "any"), on="id")
    )
    means = {
        "dream": float(merged["dream_ovrl"].mean()),
        "sense": float(merged["sense_ovrl"].mean()),
        "any": float(merged["any_ovrl"].mean()),
    }

    rng = np.random.default_rng(RNG_SEED)
    selected_ids = list(rng.choice(merged["id"].to_numpy(), size=N_SAMPLES, replace=False))
    selected_ids.sort(key=lambda x: float(merged.loc[merged["id"] == x, "dream_len"].iloc[0]))
    print("selected:", selected_ids)

    rows = []
    for sample_id in selected_ids:
        rec = merged.loc[merged["id"] == sample_id].iloc[0]
        b64 = {}
        for key in PATHS:
            path = PATHS[key] / f"{sample_id}{EXTS[key]}"
            if not path.exists():
                raise FileNotFoundError(path)
            audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
            audio = peak_normalize(resample_to_24k(audio, sr))
            b64[key] = wav_base64(audio)
            print(f"encoded {sample_id} {key}: {path.name} sr={sr} -> 24k n={len(audio)}")
        rows.append(
            {
                "id": sample_id,
                "duration": float(rec["dream_len"]),
                "any_ovrl": float(rec["any_ovrl"]),
                "sense_ovrl": float(rec["sense_ovrl"]),
                "dream_ovrl": float(rec["dream_ovrl"]),
                "b64": b64,
            }
        )

    out_dir = ROOT / "demos"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "urgent2026_track1_nonblind.html"
    html_text = build_html(rows, means, selected_ids)
    out_path.write_text(html_text, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
