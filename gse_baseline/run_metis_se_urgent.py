#!/usr/bin/env python3
"""Batch Metis-SE inference using the official Amphion implementation."""
from __future__ import annotations

import argparse
import os
import sys
import json
import time
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--lora", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--maskgct-dir", type=Path, default=Path(__file__).resolve().parent/'weights_hf/maskgct')
    p.add_argument("--encoder-dir", type=Path, default=Path(__file__).resolve().parent/'weights_hf/w2v-bert-2.0')
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    # The Ascend image exports a global Python site-packages path before a
    # user-created conda environment. Put the environment first so its pinned
    # transformers/torch pair is actually used. torch-npu 2.6 imports a small
    # Triton compatibility symbol which Triton 3.8 renamed; Metis does not use
    # Inductor, so a minimal descriptor shim is safe and keeps NPU eager mode.
    env_site = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if env_site.is_dir():
        sys.path.insert(0, str(env_site))
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    try:
        import triton.backends.compiler as _tb
        import triton.compiler.compiler as _tc
        if not hasattr(_tb, "AttrsDescriptor"):
            class AttrsDescriptor:
                def __init__(self, **kwargs): self.__dict__.update(kwargs)
                @classmethod
                def from_dict(cls, value):
                    return cls(**value.get("arg_properties", value))
            _tb.AttrsDescriptor = AttrsDescriptor
            _tc.AttrsDescriptor = AttrsDescriptor
    except Exception:
        pass

    repo = Path(__file__).resolve().parent / "sources" / "Amphion"
    sys.path.insert(0, str(repo))
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    os.environ['METIS_MASKGCT_DIR'] = str(args.maskgct_dir)
    os.environ['METIS_W2V_BERT_DIR'] = str(args.encoder_dir)
    os.chdir(repo)
    import soundfile as sf
    import torch
    import numpy as np
    torch.set_num_threads(int(os.environ.get('CFM_CPU_THREADS', '4')))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    from utils.util import load_config
    from models.tts.metis.metis import Metis

    files = sorted(args.input_dir.glob("fileid_*.flac"))
    if args.limit:
        files = files[: args.limit]
    if not 0 <= args.shard_index < args.num_shards:
        p.error("Require 0 <= shard-index < num-shards")
    files = files[args.shard_index::args.num_shards]
    if not files:
        raise SystemExit(f"No fileid_*.flac files in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(repo / "models/tts/metis/config/se.json"))
    model = Metis(
        base_ckpt_path=str(args.base), lora_ckpt_path=str(args.lora),
        adapter_ckpt_path=str(args.adapter), cfg=cfg,
        device='cpu', model_type="se"
    )
    # Deserialize safetensors and merge LoRA on CPU, then put every neural
    # branch on the selected inference device. Audio feature extraction stays
    # in the official numpy frontend; no encoder runs on CPU for NPU inference.
    if args.device.startswith('npu'):
        import torch_npu
        torch.npu.set_device(args.device)
    model.device = args.device
    model.audio_tokenizer.device = args.device
    for attr in ('metis_stage1', 's2a_model_1layer', 's2a_model_full'):
        getattr(model, attr).to(args.device)
    for attr in ('semantic_model', 'semantic_codec', 'codec_encoder', 'codec_decoder'):
        getattr(model.audio_tokenizer, attr).to(args.device)
    for attr in ('semantic_mean', 'semantic_std'):
        setattr(model.audio_tokenizer, attr, getattr(model.audio_tokenizer, attr).to(args.device))
    record = dict(project='dream-gsr', name=args.output_dir.name,
                  config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  learning_rate=None, warmup_steps=None, cond_drop_prob=None,
                  cfg_strength=0.0, s2a_cfg_strength=[0.0,2.5],
                  s2a_steps=[[40],[40,16,1,1,1,1,1,1,1,1,1,1]],
                  expected=len(files), status='running', started_at=time.time(), rows=[])
    record_path = args.output_dir/'wandb_inference_metrics.json'
    record_path.write_text(json.dumps(record,indent=2)+'\n')
    for i, src in enumerate(files, 1):
        dst = args.output_dir / f"{src.stem}.wav"
        if dst.is_file() and dst.stat().st_size > 44:
            print(f"[{i}/{len(files)}] skip existing {dst.name}", flush=True)
            continue
        start = time.perf_counter()
        speech = model(source_speech_path=str(src), cfg=0.0,
                       n_timesteps=args.steps, model_type="se")
        if torch.is_tensor(speech):
            speech = speech.detach().cpu().numpy()
        speech = np.asarray(speech).squeeze()
        if speech.ndim != 1 or not np.isfinite(speech).all():
            raise ValueError(f'Invalid output for {src}')
        sf.write(dst, speech, 24000)
        record['rows'].append(dict(file=src.name, seconds=time.perf_counter()-start,
                                   output_samples=len(speech)))
        record_path.write_text(json.dumps(record,indent=2)+'\n')
        print(f"[{i}/{len(files)}] {src.name} -> {dst}", flush=True)
    record.update(status='complete', elapsed_seconds=time.time()-record['started_at'])
    record_path.write_text(json.dumps(record,indent=2)+'\n')


if __name__ == "__main__":
    main()
