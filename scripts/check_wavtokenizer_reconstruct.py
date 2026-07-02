import argparse
import sys
from pathlib import Path

import torch
import torchaudio

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wavtokenizer_root", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    sys.path.insert(0, args.wavtokenizer_root)

    from encoder.utils import convert_audio
    from decoder.pretrained import WavTokenizer

    device = torch.device(args.device)

    model = WavTokenizer.from_pretrained0802(args.config, args.ckpt)
    model = model.to(device).eval()

    wav, sr = torchaudio.load(args.input)
    wav = convert_audio(wav, sr, 24000, 1).to(device)

    bandwidth_id = torch.tensor([0], device=device)

    with torch.no_grad():
        features, discrete_code = model.encode_infer(wav, bandwidth_id=bandwidth_id)
        rec = model.decode(features, bandwidth_id=bandwidth_id)

    print("input wav:", wav.shape)
    print("discrete_code:", discrete_code.shape, discrete_code.dtype)
    print("code min/max:", discrete_code.min().item(), discrete_code.max().item())

    torchaudio.save(
        args.output,
        rec.detach().cpu(),
        sample_rate=24000,
        encoding="PCM_S",
        bits_per_sample=16,
    )

if __name__ == "__main__":
    main()