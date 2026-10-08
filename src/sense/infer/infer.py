import argparse
import os
from datetime import datetime
from importlib.resources import files
from pathlib import Path

import torchaudio
import tomli
from hydra.utils import get_class
from omegaconf import OmegaConf

import s3tokenizer

from sense.infer.chunked_enhancement import enhance_waveform_chunked
from sense.inference_defaults import CFG_STRENGTH, NFE_STEPS, ODE_METHOD, SEED, SWAY_SAMPLING_COEF
from sense.infer.utils_infer import (
    device,
    load_fm_model,
    load_llm_model,
    load_vocoder,
)
from sense.model.modules import MelSpec


parser = argparse.ArgumentParser(
    prog="python3 infer.py",
    description="Commandline interface for SenSE with Advanced Batch Processing.",
    epilog="Specify options above to override one or more settings from config.",
)
parser.add_argument(
    "-c",
    "--config",
    type=str,
    default=os.path.join(files("sense").joinpath("infer/examples/enhancement"), "basic.toml"),
    help="The configuration file, default see infer/examples/basic/basic.toml",
)


# Note. Not to provide default value here in order to read default from config file
parser.add_argument("-llm", "--llm_model", type=str, help="The llm model name: SenSE_LLM_Base | SenSE_LLM_Small | etc.")
parser.add_argument("-llm_ckpt", "--llm_ckpt_file", type=str, help="The path to model checkpoint .pt, leave blank to use default")
parser.add_argument("-fm", "--fm_model", type=str, help="The llm model name: SenSE_LLM_Base | SenSE_LLM_Small | etc.")
parser.add_argument("-fm_ckpt", "--fm_ckpt_file", type=str, help="The path to model checkpoint .pt, leave blank to use default")
parser.add_argument("-r", "--ref_audio", type=str, help="The reference audio file.")
parser.add_argument("-na", "--noisy_audio", type=str, help="The noisy reference audio file.")
parser.add_argument("-o", "--output_dir", type=str, help="The path to output folder")
parser.add_argument("-w", "--output_file", type=str, help="The name of output file")
parser.add_argument("--save_sample_rate", type=int, default=24000, help="The sample rate of output audio, default 24000")
parser.add_argument("--load_vocoder_from_local", action="store_true", help="To load vocoder from local dir, default to ../checkpoints/vocos-mel-24khz")
parser.add_argument("--vocoder_name", type=str, choices=["vocos", "bigvgan"], help="Used vocoder name: vocos | bigvgan")
parser.add_argument("--nfestep", default=NFE_STEPS, type=int, help="ODE integration steps (default: 8)")
parser.add_argument("--odemethod", default=ODE_METHOD)
parser.add_argument("--cfg_strength", default=CFG_STRENGTH, type=float, help="CFG strength (default: 0.5; 0 disables CFG)")
parser.add_argument("--swaysampling", default=SWAY_SAMPLING_COEF, type=float)
parser.add_argument("--no_ref_audio", action="store_true", help="To denoise without reference audio, default to False")
parser.add_argument("--no_noisy_audio", action="store_true", help="To use TTS mode, default to False")
parser.add_argument("--no_token", action="store_true", help="To ignore the token prompt, default to False")
parser.add_argument("--seed", default=None, type=int)
parser.add_argument("--device", type=str, help="Specify the device to run on")
parser.add_argument("--window_seconds", default=None, type=float, help="Maximum inference window, default 10 seconds")
parser.add_argument("--hop_seconds", default=None, type=float, help="Window hop, default 9 seconds")
parser.add_argument("--disable_chunking", action="store_true", help="Run the complete utterance as one window")
args = parser.parse_args()


# config file
config = tomli.load(open(args.config, "rb"))

# command-line interface parameters

llm_model = args.llm_model or config.get("llm_model", "SenSE_LLM_Base")
llm_ckpt_file = args.llm_ckpt_file or config.get("llm_ckpt_file", "")
fm_model = args.fm_model or config.get("fm_model", "SenSE_CFM_Base")
fm_ckpt_file = args.fm_ckpt_file or config.get("fm_ckpt_file", "")

ref_audio = args.ref_audio or config.get("ref_audio", "infer/examples/enhancement/clean_ref.wav")
noisy_audio = args.noisy_audio or config.get("noisy_audio", "infer/examples/enhancement/noisy.wav")

output_dir = args.output_dir or config.get("output_dir", "tests")
output_file = args.output_file or config.get(
    "output_file", f"infer_{datetime.now().strftime(r'%Y%m%d_%H%M%S')}.wav"
)

load_vocoder_from_local = args.load_vocoder_from_local or config.get("load_vocoder_from_local", False)
vocoder_name = args.vocoder_name or config.get("vocoder_name", "bigvgan")

seed = args.seed if args.seed is not None else config.get("seed", SEED)
no_ref_audio = args.no_ref_audio or config.get("no_ref_audio", False)
no_noisy_audio = args.no_noisy_audio or config.get("no_noisy_audio", False)
no_token = args.no_token or config.get("no_token", False)
window_seconds = args.window_seconds or config.get("window_seconds", 10.0)
hop_seconds = args.hop_seconds or config.get("hop_seconds", 9.0)
disable_chunking = args.disable_chunking or config.get("disable_chunking", False)

device = args.device or config.get("device", device)

llm_model_cfg = OmegaConf.load(str(files("sense").joinpath(f"configs/{llm_model}.yaml")))
llm_model_cls = get_class(f"sense.model.{llm_model_cfg.model.backbone}")
llm_model_arc = llm_model_cfg.model.arch
llm_mel_spec_cfg = llm_model_cfg.model.mel_spec

fm_model_cfg = OmegaConf.load(str(files("sense").joinpath(f"configs/{fm_model}.yaml")))
fm_model_cls = get_class(f"sense.model.{fm_model_cfg.model.backbone}")
fm_model_arc = fm_model_cfg.model.arch
fm_mel_spec_cfg = fm_model_cfg.model.mel_spec

# patches for pip pkg user
if "infer/examples/" in ref_audio:
    ref_audio = str(files("sense").joinpath(f"{ref_audio}"))
if "infer/examples/" in noisy_audio:
    noisy_audio = str(files("sense").joinpath(f"{noisy_audio}"))

# print(f"Using {llm_model} and {fm_model} ...")
print(f'Loading LLM model {llm_model} from {llm_ckpt_file} ...')
llm_model = load_llm_model(
    llm_model_cls, llm_model_arc, llm_ckpt_file, device=device
)
print(f'Loading FM model {fm_model} from {fm_ckpt_file} ...')
fm_model = load_fm_model(
    fm_model_cls, fm_model_arc, fm_mel_spec_cfg, fm_ckpt_file, device=device, ode_method=args.odemethod
)

# load vocoder

if vocoder_name == "vocos":
    vocoder_local_path = "src/sense/checkpoints/vocos-mel-24khz"
elif vocoder_name == "bigvgan":
    vocoder_local_path = "src/sense/checkpoints/bigvgan_v2_24khz_100band_256x"

vocoder = load_vocoder(
    vocoder_name=vocoder_name, is_local=load_vocoder_from_local, local_path=vocoder_local_path, device=device
)

nfe_step = args.nfestep
odemethod = args.odemethod
cfg_strength = args.cfg_strength
sway_sampling_coef = args.swaysampling

# output path
wave_path = Path(output_dir) / output_file

def main():
    wav_to_llm_mel = MelSpec(
        n_fft=llm_mel_spec_cfg.n_fft,
        hop_length=llm_mel_spec_cfg.hop_length,
        win_length=llm_mel_spec_cfg.win_length,
        n_mel_channels=llm_mel_spec_cfg.n_mel_channels,
        target_sample_rate=llm_mel_spec_cfg.target_sample_rate,
        mel_spec_type=llm_mel_spec_cfg.mel_spec_type,
    ).to(device)
    wav_to_fm_mel = MelSpec(
        n_fft=fm_mel_spec_cfg.n_fft,
        hop_length=fm_mel_spec_cfg.hop_length,
        win_length=fm_mel_spec_cfg.win_length,
        n_mel_channels=fm_mel_spec_cfg.n_mel_channels,
        target_sample_rate=fm_mel_spec_cfg.target_sample_rate,
        mel_spec_type=fm_mel_spec_cfg.mel_spec_type,
    ).to(device)
    noisy_waveform, noisy_sr = torchaudio.load(noisy_audio)
    reference_waveform = None
    reference_sr = None
    if not no_ref_audio:
        reference_waveform, reference_sr = torchaudio.load(ref_audio)
    effective_window = float(window_seconds)
    effective_hop = float(hop_seconds)
    if disable_chunking:
        effective_window = max(effective_window, noisy_waveform.shape[-1] / noisy_sr + 1e-3)
        effective_hop = effective_window
    tokenizer = None
    if not no_ref_audio:
        tokenizer = s3tokenizer.load_model(
            "speech_tokenizer_v1", download_root="src/S3Tokenizer/s3tokenizer/ckpts"
        ).to(device)
    output_sample_rate = int(getattr(fm_mel_spec_cfg, "output_sample_rate", fm_mel_spec_cfg.target_sample_rate))
    generated_wave, info = enhance_waveform_chunked(
        noisy_waveform,
        noisy_sr,
        llm_model=llm_model,
        fm_model=fm_model,
        vocoder=vocoder,
        llm_mel_spec=wav_to_llm_mel,
        fm_mel_spec=wav_to_fm_mel,
        llm_sample_rate=int(llm_mel_spec_cfg.target_sample_rate),
        fm_sample_rate=int(fm_mel_spec_cfg.target_sample_rate),
        output_sample_rate=output_sample_rate,
        fm_mel_spec_type=str(fm_mel_spec_cfg.mel_spec_type),
        window_seconds=effective_window,
        hop_seconds=effective_hop,
        reference_waveform=reference_waveform,
        reference_sample_rate=reference_sr,
        s3_tokenizer=tokenizer,
        no_ref_audio=no_ref_audio,
        no_noisy_audio=no_noisy_audio,
        no_token=no_token,
        nfe_steps=nfe_step,
        cfg_strength=cfg_strength,
        sway_sampling_coef=sway_sampling_coef,
        seed=seed,
        device=device,
    )
    if output_sample_rate != args.save_sample_rate:
        generated_wave = torchaudio.functional.resample(
            generated_wave, output_sample_rate, args.save_sample_rate
        )
    wave_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(wave_path, generated_wave.cpu(), args.save_sample_rate)
    print(f"Saved {wave_path} | windows={info['num_windows']} hop={info['hop_seconds']:.3f}s")

if __name__ == "__main__":
    main()
