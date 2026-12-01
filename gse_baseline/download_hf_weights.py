#!/usr/bin/env python3
"""Download official GSE weights through a Hugging Face mirror.

The script never substitutes another model.  If the mirror's Xet data endpoint
is unavailable it exits with the affected file names and leaves resumable
partial files in the requested directory.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

FILES = {
    "gap-urgenet": (
        "Xiaobin-Rong/gap-urgenet",
        ["DeWavLM-Omni.pt", "Adapter.pt", "Vocoder.pt", "Predictor.pt", "PostNet.pt"],
    ),
    "metis-se": (
        "Amphion/Metis",
        ["metis_base/model.safetensors", "metis_se/metis_se_lora_32.safetensors",
         "metis_se/metis_se_lora_32_adapter.safetensors"],
    ),
    "bsrnn-flow": (
        "lichenda/icassp_2026_urgent_baseline", ["flow_bsrnn.ckpt"],
    ),
    "metis-codecs": (
        "amphion/MaskGCT",
        ["semantic_codec/model.safetensors", "acoustic_codec/model.safetensors",
         "acoustic_codec/model_1.safetensors",
         "s2a_model/s2a_model_1layer/model.safetensors",
         "s2a_model/s2a_model_full/model.safetensors"],
    ),
    "metis-encoder": (
        "facebook/w2v-bert-2.0",
        ["config.json", "preprocessor_config.json", "model.safetensors"],
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(FILES), required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--endpoint", default="https://hf-mirror.com")
    ap.add_argument("--proxy", default=None)
    ap.add_argument("--official-fallback", action="store_true")
    args = ap.parse_args()
    os.environ["HF_ENDPOINT"] = args.endpoint
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    if args.proxy:
        os.environ["HTTPS_PROXY"] = args.proxy
        os.environ["HTTP_PROXY"] = args.proxy
    # Import after setting the endpoint: huggingface_hub caches it at import.
    from huggingface_hub import HfApi, hf_hub_download
    import json
    repo, names = FILES[args.model]
    failures = []
    manifest = []
    endpoints = [args.endpoint]
    if args.official_fallback and args.endpoint != "https://huggingface.co":
        endpoints.append("https://huggingface.co")
    for name in names:
        for endpoint in endpoints:
            try:
                info = HfApi(endpoint=endpoint).model_info(repo, files_metadata=True)
                entry = next(f for f in info.siblings if f.rfilename == name)
                path = Path(hf_hub_download(repo, name, local_dir=args.output,
                                            endpoint=endpoint, revision=info.sha))
                digest = sha256(path)
                expected = entry.lfs.sha256 if entry.lfs else None
                if path.stat().st_size != entry.size or (expected and digest != expected):
                    raise ValueError(f"Integrity check failed for {path}")
                manifest.append(dict(file=name, path=str(path.resolve()), repo=repo,
                                     revision=info.sha, endpoint=endpoint,
                                     bytes=path.stat().st_size, sha256=digest))
                print(f"OK {path} {path.stat().st_size} sha256={digest}", flush=True)
                break
            except Exception as exc:
                print(f"FAILED {endpoint} {name}: {exc}", flush=True)
        else:
            failures.append(name)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "download_manifest.json").write_text(json.dumps(
        {"files": manifest, "failures": failures}, indent=2) + "\n")
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
