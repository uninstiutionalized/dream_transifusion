"""Compare CPU outputs against saved NPU RT-SEMamba PCM16 waveforms."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ["SEMAMBA_MAMBA_COMPAT"] = "1"
os.environ["MAMBA_COMPAT_MODE"] = "scan"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "rt-semamba"))
import numpy as np
import soundfile as sf
import torch
from local_inference import SEMamba, enhance_one, load_config


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--ids", nargs="+", type=int, default=[1, 7])
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    torch.set_num_threads(4)
    for model in plan["models"]:
        if not model["key"].startswith("rt_"):
            continue
        cfg = load_config(model["inference_parameters"]["config"])
        net = SEMamba(cfg).eval()
        net.load_state_dict(torch.load(model["checkpoints"][0], map_location="cpu")["generator"], strict=True)
        def finite_hook(module, inputs, outputs):
            for value in outputs:
                if not torch.isfinite(value).all():
                    raise ValueError("Nonfinite CPU model output before waveform sanitation")
        net.register_forward_hook(finite_hook)
        results = []
        for index in args.ids:
            uid = f"fileid_{index}"
            noisy, sr = sf.read(Path(plan["input"]) / (uid + ".flac"), dtype="float32")
            saved, saved_sr = sf.read(Path(model["audio_dir"]) / (uid + ".wav"), dtype="float32")
            if noisy.ndim > 1:
                noisy = noisy.mean(axis=1)
            start = time.perf_counter()
            cpu = enhance_one(net, noisy, sr, cfg, torch.device("cpu"), 2.0)
            # Match soundfile's PCM_16 conversion, including saturation.
            pcm = np.floor(np.clip(cpu, -1.0, 1.0 - 1 / 32768) * 32768) / 32768
            if saved.shape != pcm.shape or saved_sr != 16000:
                raise ValueError(f"Shape/rate mismatch for {uid}")
            delta = pcm.astype(np.float64) - saved
            record = dict(file=uid, samples=len(cpu), sample_rate=saved_sr,
                seconds=time.perf_counter() - start, max_abs=float(np.abs(delta).max()),
                rmse=float(np.sqrt(np.mean(delta**2))), correlation=float(np.corrcoef(pcm, saved)[0, 1]),
                cpu_peak_before_pcm=float(np.abs(cpu).max()), cpu_model_outputs_finite=True)
            print(model["name"], json.dumps(record), flush=True)
            results.append(record)
        output = Path(model["output"]) / "cpu_saved_npu_parity.json"
        output.write_text(json.dumps(dict(checkpoint=model["checkpoints"], chunk_seconds=2.0,
            note="Checks the local 2-second chunked wrapper; not an upstream streaming equivalence test.",
            results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
