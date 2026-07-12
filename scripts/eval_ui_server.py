#!/usr/bin/env python3
from __future__ import annotations

# Dream-GSR Eval UI quick commands
#
# Start UI on AutoDL public-mapped port 6006:
#   cd /root/Dream_GSR
"""   /root/miniconda3/envs/train_dream/bin/python scripts/eval_ui_server.py \
     --eval-dir /root/autodl-fs/1_WORK/Dream_GSR/evals/30k_step64_20items \
     --host 0.0.0.0 \
     --port 6006
     """
#
# If 6006 is busy, use the other mapped port 6008:
#   /root/miniconda3/envs/train_dream/bin/python scripts/eval_ui_server.py \
#     --eval-dir /root/autodl-fs/1_WORK/Dream_GSR/evals/40k_step64_20items \
#     --host 0.0.0.0 \
#     --port 6008
#
# Open through AutoDL public URL:
#   6006 -> https://u366337-7811905dfb3e.bjb2.seetacloud.com:8443/
#   6008 -> https://uu366337-7811905dfb3e.bjb2.seetacloud.com:8443/
#
# Stop UI:
#   Press Ctrl-C in the terminal where the server is running.
#   If it is running in the background, find and kill it with:
#     ps -ef | grep eval_ui_server.py | grep -v grep
#     kill <PID>
#
# Check whether it is alive locally:
#   curl http://127.0.0.1:6006/api/index

import argparse
import csv
import hashlib
import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal

DEFAULT_EVAL_DIR = Path('/root/autodl-fs/1_WORK/Dream_GSR/evals/mel_wavlm_lora_48k_b4_ga4_5090_fast_40k')
PLOT_LOCK = threading.Lock()

HTML = """<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>Dream-GSR Eval Lab</title><style>
:root{color-scheme:dark;--bg:#0c0f14;--panel:#151a22;--panel2:#1d2430;--line:#30394a;--text:#edf2fa;--muted:#9ba8ba;--accent:#68d8b8;--warn:#f0b76d}*{box-sizing:border-box}body{margin:0;background:#0c0f14;color:var(--text);font-family:Inter,ui-sans-serif,system-ui,-apple-system,sans-serif}header{position:sticky;top:0;z-index:5;padding:18px clamp(16px,4vw,48px);background:rgb(12 15 20/.92);border-bottom:1px solid var(--line);backdrop-filter:blur(16px)}h1{margin:0 0 4px;font-size:clamp(22px,3vw,32px)}.sub{color:var(--muted);font-size:13px}.controls{display:grid;grid-template-columns:minmax(200px,1fr) minmax(220px,1.2fr) auto auto;gap:10px;margin-top:14px}select,button{min-height:40px;border:1px solid var(--line);border-radius:8px;background:var(--panel2);color:var(--text);padding:0 12px;font:inherit}button{cursor:pointer;font-weight:650}button.primary{background:var(--accent);color:#07130f;border:0}main{padding:18px clamp(16px,4vw,48px) 60px}.status{min-height:22px;color:var(--muted);margin-bottom:14px}.top{display:grid;grid-template-columns:1.1fr .9fr;gap:14px;margin-bottom:14px}.box{border:1px solid var(--line);border-radius:8px;background:var(--panel);padding:14px;overflow:auto}.box h2{font-size:15px;margin:0 0 10px}.prompt{white-space:pre-wrap;color:#dce6f5;line-height:1.45}.cards{display:grid;grid-template-columns:repeat(3,minmax(260px,1fr));gap:14px}.card{border:1px solid var(--line);border-radius:8px;background:var(--panel);overflow:hidden}.card h2{font-size:16px;margin:0}.head{padding:14px}.tag{font-size:12px;color:var(--muted)}audio{width:100%;height:42px;margin-top:10px}.metrics{display:flex;flex-wrap:wrap;gap:7px;margin-top:10px}.metric{padding:5px 7px;border-radius:6px;background:#222a37;color:#cbd5e5;font-size:11px}.metric b{color:var(--warn);font-size:12px}.visual{display:block;width:100%;min-height:180px;background:#10141c;border-top:1px solid var(--line);object-fit:contain}.json{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;white-space:pre-wrap;color:#c8d2e2}@media(max-width:980px){.controls{grid-template-columns:1fr 1fr}.controls select{grid-column:span 2}.top,.cards{grid-template-columns:1fr}}</style></head><body><header><h1>Dream-GSR Eval Lab</h1><div class=\"sub\">clean / degraded / restored 听音、频谱、metrics、prompt 和退化参数</div><div class=\"controls\"><select id=\"subset\"></select><select id=\"item\"></select><button class=\"primary\" id=\"load\">加载</button><button id=\"stop\">停止全部</button></div></header><main><div id=\"status\" class=\"status\">读取评测索引...</div><section class=\"top\"><div class=\"box\"><h2>Prompt</h2><div id=\"prompt\" class=\"prompt\"></div></div><div class=\"box\"><h2>参数</h2><div id=\"params\" class=\"json\"></div></div></section><section id=\"cards\" class=\"cards\"></section></main><script>
const state={index:null,item:null};const subset=document.querySelector('#subset'),item=document.querySelector('#item'),cards=document.querySelector('#cards'),statusEl=document.querySelector('#status'),promptEl=document.querySelector('#prompt'),paramsEl=document.querySelector('#params');
function api(path,params={}){const q=new URLSearchParams(params);return fetch(path+'?'+q).then(async r=>{if(!r.ok)throw new Error((await r.json()).error||r.statusText);return r.json()})}function asset(path,params){return path+'?'+new URLSearchParams(params)}function stopAll(){document.querySelectorAll('audio').forEach(a=>{a.pause();a.currentTime=0})}function metricHtml(m){const names=['pesq_wb_16khz','stoi_16khz','estoi_16khz','si_sdr_db','snr_db','lsd_fullband','lsd_12_24khz','mrstft_log_magnitude'];return names.filter(k=>m&&m[k]!==undefined&&m[k]!==''&&!Number.isNaN(Number(m[k]))).map(k=>`<span class=\"metric\">${k} <b>${Number(m[k]).toFixed(3)}</b></span>`).join('')}
function render(){stopAll();const row=state.item;promptEl.textContent=row.prompt||'';paramsEl.textContent=JSON.stringify({subset:row.subset,filename:row.filename,steps:row.steps,temperature:row.temperature,degrade_info:row.degrade_info,prompt_metadata:row.prompt_metadata},null,2);const roles=[['clean','Clean reference'],['degraded','Degraded input'],['restored','Dream-GSR restored']];cards.innerHTML=roles.map(([role,title])=>{const m=(row.metrics||{})[role]||{};return `<article class=\"card\"><div class=\"head\"><h2>${title}</h2><div class=\"tag\">${role}</div><audio controls preload=\"metadata\" src=\"${asset('/audio',{key:row.key,role})}\"></audio><div class=\"metrics\">${metricHtml(m)}</div></div><img class=\"visual\" loading=\"lazy\" src=\"${asset('/visual',{key:row.key,role})}\" alt=\"${title} waveform and spectrogram\"></article>`}).join('');statusEl.textContent=`${row.key}`}
async function loadItem(){try{state.item=await api('/api/item',{key:item.value});render();history.replaceState(null,'','?key='+encodeURIComponent(item.value))}catch(e){statusEl.textContent=e.message}}
function refillItems(){const files=state.index.by_subset[subset.value]||[];item.innerHTML=files.map(k=>`<option value=\"${k}\">${k.split('/').slice(1).join('/')}</option>`).join('');loadItem()}
async function init(){try{state.index=await api('/api/index');subset.innerHTML=state.index.subsets.map(s=>`<option value=\"${s}\">${s}</option>`).join('');const requested=new URLSearchParams(location.search).get('key');if(requested){const sub=requested.split('/')[0];if(state.index.subsets.includes(sub))subset.value=sub}refillItems();if(requested&&[...item.options].some(o=>o.value===requested)){item.value=requested;await loadItem()}}catch(e){statusEl.textContent=e.message}}
document.querySelector('#load').onclick=loadItem;document.querySelector('#stop').onclick=stopAll;subset.onchange=refillItems;item.onchange=loadItem;document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true);init();
</script></body></html>"""


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def read_metrics(path: Path) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    if not path.exists():
        return out
    with path.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            out.setdefault(row['key'], {})[row['source']] = row
    return out


class Catalog:
    def __init__(self, eval_dir: Path) -> None:
        self.eval_dir = eval_dir
        self.cache_dir = eval_dir / 'ui_cache'
        self.rows = read_jsonl(eval_dir / 'manifest.jsonl')
        self.metrics = read_metrics(eval_dir / 'metrics.csv')
        self.by_key = {row['key']: row for row in self.rows}
        for key, row in self.by_key.items():
            row['metrics'] = self.metrics.get(key, {})
        self.subsets = sorted({row['subset'] for row in self.rows})
        self.by_subset = {subset: sorted(row['key'] for row in self.rows if row['subset'] == subset) for subset in self.subsets}

    def path_for(self, key: str, role: str) -> Path | None:
        row = self.by_key.get(key)
        if row is None or role not in {'clean', 'degraded', 'restored'}:
            return None
        path = Path(row.get(f'{role}_path') or '')
        if path.is_file():
            return path

        # Some eval directories are copied/renamed after generation. In that
        # case manifest paths may still point at the old eval root; recover by
        # resolving the standard audio/<subset>/<name> file inside eval_dir.
        filename = Path(str(row.get('filename') or key.split('/')[-1])).stem
        subset = str(row.get('subset') or key.split('/')[0])
        fallback = self.eval_dir / 'audio' / subset / f'{filename}_{role}.wav'
        return fallback if fallback.is_file() else None


def render_visual(audio_path: Path, output_path: Path, title: str) -> None:
    waveform, sample_rate = sf.read(audio_path, dtype='float32', always_2d=True)
    mono = waveform.mean(axis=1)
    duration = len(mono) / sample_rate if sample_rate else 0
    stride = max(1, len(mono) // 12000)
    wave = mono[::stride]
    wave_time = np.arange(len(wave)) * stride / sample_rate
    nperseg = min(2048, max(16, len(mono)))
    noverlap = min(1536, max(0, nperseg - 1))
    frequencies, times, spectrum = signal.spectrogram(mono, fs=sample_rate, window='hann', nperseg=nperseg, noverlap=noverlap, mode='magnitude')
    spectrum_db = 20 * np.log10(np.maximum(spectrum, 1e-7))
    peak = float(np.max(spectrum_db)) if spectrum_db.size else 0.0
    with PLOT_LOCK:
        fig, axes = plt.subplots(2, 1, figsize=(10, 4.5), gridspec_kw={'height_ratios': [1, 2.2]}, constrained_layout=True)
        fig.patch.set_facecolor('#10141c')
        for axis in axes:
            axis.set_facecolor('#10141c')
            axis.tick_params(colors='#aeb8ca', labelsize=8)
            axis.xaxis.label.set_color('#aeb8ca')
            axis.yaxis.label.set_color('#aeb8ca')
            for spine in axis.spines.values():
                spine.set_color('#30394a')
        axes[0].plot(wave_time, wave, color='#68d8b8', linewidth=0.65)
        axes[0].set(xlim=(0, max(duration, .01)), ylim=(-1, 1), ylabel='Amplitude')
        axes[0].set_title(title, color='#f3f6fb', fontsize=10, loc='left')
        image = axes[1].pcolormesh(times, frequencies / 1000, spectrum_db, shading='auto', cmap='magma', vmin=peak - 80, vmax=peak)
        axes[1].set(xlim=(0, max(duration, .01)), ylim=(0, min(24000, sample_rate / 2) / 1000), xlabel='Time (s)', ylabel='Frequency (kHz)')
        colorbar = fig.colorbar(image, ax=axes[1], pad=.01)
        colorbar.set_label('dB', color='#aeb8ca')
        colorbar.ax.tick_params(colors='#aeb8ca', labelsize=7)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix('.tmp.png')
        fig.savefig(tmp, dpi=130, facecolor=fig.get_facecolor())
        plt.close(fig)
        tmp.replace(output_path)


class Handler(BaseHTTPRequestHandler):
    server_version = 'DreamGSREvalUI/1.0'

    @property
    def app(self) -> 'Server':
        return self.server  # type: ignore[return-value]

    def send_json(self, value: object, status: int = 200) -> None:
        payload = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(payload)

    def serve_file(self, path: Path, content_type: str | None = None) -> None:
        size = path.stat().st_size
        start, end, status = 0, size - 1, HTTPStatus.OK
        header = self.headers.get('Range')
        if header and header.startswith('bytes='):
            parts = header.removeprefix('bytes=').split('-', 1)
            if parts[0]:
                start = int(parts[0])
            if len(parts) > 1 and parts[1]:
                end = min(int(parts[1]), size - 1)
            status = HTTPStatus.PARTIAL_CONTENT
        if start > end or start >= size:
            self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            return
        self.send_response(status)
        self.send_header('Content-Type', content_type or mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        with path.open('rb') as handle:
            handle.seek(start)
            self.wfile.write(handle.read(end - start + 1))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == '/favicon.ico':
            self.send_response(204)
            self.end_headers()
            return
        if parsed.path in {'/', '/index.html'}:
            payload = HTML.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if parsed.path == '/api/index':
            self.send_json({'subsets': self.app.catalog.subsets, 'by_subset': self.app.catalog.by_subset})
            return
        if parsed.path == '/api/item':
            key = query.get('key', [''])[0]
            row = self.app.catalog.by_key.get(key)
            self.send_json(row if row is not None else {'error': 'unknown key'}, 200 if row is not None else 404)
            return
        if parsed.path in {'/audio', '/visual'}:
            key = query.get('key', [''])[0]
            role = query.get('role', [''])[0]
            audio_path = self.app.catalog.path_for(key, role)
            if audio_path is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            if parsed.path == '/audio':
                self.serve_file(audio_path, 'audio/wav')
                return
            digest = hashlib.sha256(f'{key}:{role}:{audio_path.stat().st_mtime_ns}'.encode()).hexdigest()[:20]
            visual_path = self.app.catalog.cache_dir / role / f'{key.replace("/", "__")}.{digest}.png'
            if not visual_path.exists():
                render_visual(audio_path, visual_path, f'{role}: {key}')
            self.serve_file(visual_path, 'image/png')
            return
        self.send_error(HTTPStatus.NOT_FOUND)


class Server(ThreadingHTTPServer):
    def __init__(self, address, handler, catalog: Catalog):
        super().__init__(address, handler)
        self.catalog = catalog


def main() -> None:
    parser = argparse.ArgumentParser(description='Serve Dream-GSR evaluation listening UI.')
    parser.add_argument('--eval-dir', default=str(DEFAULT_EVAL_DIR))
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=6012)
    args = parser.parse_args()
    catalog = Catalog(Path(args.eval_dir).expanduser())
    if not catalog.rows:
        raise SystemExit(f'No manifest rows found in {args.eval_dir}. Run scripts/eval_gsr.py first.')
    server = Server((args.host, args.port), Handler, catalog)
    print(f'Dream-GSR Eval UI: http://{args.host}:{args.port}/')
    print(f'eval_dir={Path(args.eval_dir).expanduser()} rows={len(catalog.rows)}')
    server.serve_forever()


if __name__ == '__main__':
    main()
