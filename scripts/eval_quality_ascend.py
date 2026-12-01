"""Run the project quality metrics in the Ascend evaluation image.

DNSMOS uses the fixed-shape FP32 OM files produced by ATC; NISQA and UTMOS
use their native torch_npu paths.  All paths are explicit so a VC task can
mount the user's home directory once and write results back to the host.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


DEFAULT_URGENT_DATA = Path(
    "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/"
    "urgent2026_test/track1/nonblind_with_label/data/non_blind"
)
DEFAULT_OWSM_MODEL = Path(
    "/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf"
)


def _write_enhanced_scp(wav_dir: Path, data_dir: Path, destination: Path) -> None:
    """Create an enhanced SCP in the order of the official URGENT manifest."""

    wav_manifest = data_dir / "wav.scp"
    if not wav_manifest.is_file():
        raise FileNotFoundError(f"URGENT wav.scp not found: {wav_manifest}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    missing: list[str] = []
    with wav_manifest.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.strip().split()
            if len(fields) < 1:
                continue
            utt_id = fields[0]
            candidate = None
            for suffix in (".wav", ".flac", ".mp3"):
                path = wav_dir / f"{utt_id}{suffix}"
                if path.is_file():
                    candidate = path
                    break
            if candidate is None:
                missing.append(utt_id)
            else:
                rows.append(f"{utt_id} {candidate.resolve()}\n")
    if missing:
        sample = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} enhanced URGENT files are missing in {wav_dir}; "
            f"first IDs: {sample}"
        )
    if not rows:
        raise ValueError(f"No enhanced audio found in {wav_dir}")
    destination.write_text("".join(rows), encoding="utf-8")


def _run_urgent_asr(args: argparse.Namespace) -> dict[str, object]:
    """Run OWSM transcript generation and CAcc scoring.

    The ASR image contains ESPnet and is the supported runtime for this stage.
    A single invocation can process one split; ``--asr-num-splits`` and
    ``--asr-job`` allow four local NPU processes to run the splits concurrently.
    """

    from evaluation.urgent2026 import _transcribe  # type: ignore
    from evaluation.urgent2026_score import score_transcript_caches

    data_dir = Path(args.urgent_data_dir).expanduser().resolve()
    wav_dir = args.wav.expanduser().resolve()
    asr_dir = args.asr_output_dir or (args.eval_dir / "urgent2026")
    asr_dir = Path(asr_dir).expanduser().resolve()
    asr_dir.mkdir(parents=True, exist_ok=True)
    enhanced_scp = Path(args.enhanced_scp).expanduser().resolve() if args.enhanced_scp else asr_dir / "enhanced.scp"
    if not enhanced_scp.is_file():
        _write_enhanced_scp(wav_dir, data_dir, enhanced_scp)

    text = Path(args.text).expanduser().resolve() if args.text else data_dir / "text"
    utt2lang = Path(args.utt2lang).expanduser().resolve() if args.utt2lang else data_dir / "utt2lang"
    for path, label in ((text, "text"), (utt2lang, "utt2lang")):
        if not path.is_file():
            raise FileNotFoundError(f"URGENT {label} not found: {path}")

    cache = Path(args.asr_cache).expanduser().resolve() if args.asr_cache else asr_dir / "transcripts.jsonl"
    # Reuse the existing CLI implementation so cache validation and official
    # split semantics remain identical to direct ``python -m evaluation.urgent2026``.
    transcribe_args = argparse.Namespace(
        enhanced_scp=str(enhanced_scp),
        text=str(text),
        utt2lang=str(utt2lang),
        device=args.asr_device,
        model_tag=args.asr_model_tag,
        beam_size=args.asr_beam_size,
        resume=args.resume,
        cache=str(cache),
        num_splits=args.asr_num_splits,
        job=args.asr_job,
    )
    cache = _transcribe(transcribe_args)
    # A split worker only transcribes.  The parent should score all split
    # caches once they have completed.
    if args.asr_num_splits > 1:
        return {"cache": str(cache), "split": args.asr_job, "num_splits": args.asr_num_splits}
    summary = score_transcript_caches([cache], asr_dir)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--wav", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--dnsmos-dir", type=Path, required=True)
    p.add_argument("--sig-om", type=Path, default=None)
    p.add_argument("--p808-om", type=Path, default=None)
    p.add_argument(
        "--dnsmos-backend", choices=("auto", "om", "onnx"), default="auto",
        help="DNSMOS backend. auto uses OM only when both OM files exist.",
    )
    p.add_argument("--utmos-cache", type=Path, required=True)
    p.add_argument("--nisqa-repo", type=Path, default=None)
    p.add_argument("--nisqa-weights", type=Path, default=None)
    p.add_argument("--nisqa-batch-size", type=int, default=8)
    p.add_argument(
        "--asr", action=argparse.BooleanOptionalAction, default=True,
        help="Also run URGENT OWSM WER/CER/CAcc (default: enabled)",
    )
    p.add_argument("--urgent-data-dir", type=Path, default=DEFAULT_URGENT_DATA)
    p.add_argument("--enhanced-scp", type=Path, default=None)
    p.add_argument("--text", type=Path, default=None)
    p.add_argument("--utt2lang", type=Path, default=None)
    p.add_argument("--asr-model-tag", default=str(DEFAULT_OWSM_MODEL))
    p.add_argument("--asr-device", default="auto")
    p.add_argument("--asr-beam-size", type=int, default=5)
    p.add_argument("--asr-cache", type=Path, default=None)
    p.add_argument("--asr-output-dir", type=Path, default=None)
    p.add_argument("--asr-num-splits", type=int, default=1)
    p.add_argument("--asr-job", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.eval_dir.mkdir(parents=True, exist_ok=True)

    from evaluation.nisqa import calculate_nisqa_score
    from evaluation.utmos import calculate_utmos_score

    print("[DNSMOS] quality backend selection", flush=True)
    # ACL is process-global.  The ACL OM runner finalizes it when its Python
    # objects are destroyed, which can poison a subsequent torch_npu init in
    # the same process.  Run DNSMOS in a short-lived child so its ACL state is
    # isolated from UTMOS/NISQA.
    dnsmos_env = os.environ.copy()
    use_om = (
        args.dnsmos_backend == "om"
        or (
            args.dnsmos_backend == "auto"
            and args.sig_om is not None
            and args.p808_om is not None
            and args.sig_om.is_file()
            and args.p808_om.is_file()
        )
    )
    if use_om:
        if args.sig_om is None or args.p808_om is None:
            raise ValueError("DNSMOS OM backend requires --sig-om and --p808-om")
        dnsmos_env.update(
            DNSMOS_BACKEND="om",
            DNSMOS_SIG_OM=str(args.sig_om),
            DNSMOS_P808_OM=str(args.p808_om),
        )
        print(f"[DNSMOS] backend=om sig={args.sig_om} p808={args.p808_om}", flush=True)
    else:
        dnsmos_env["DNSMOS_BACKEND"] = "onnx"
        # CANNExecutionProvider in the current eval image aborts with
        # ``free(): invalid pointer`` on the DNSMOS graph.  The ONNX models
        # are small and the CPU provider is stable; keep the other metrics on
        # NPU and only force DNSMOS onto CPU in this fallback.
        dnsmos_env["DNSMOS_FORCE_CPU"] = "1"
        print("[DNSMOS] backend=onnx (OM files unavailable)", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.dnsmos",
            "--testset_dir",
            str(args.wav),
            "--csv_path",
            str(args.eval_dir / "_dnsmos.csv"),
            "--dnsmos_path",
            str(args.dnsmos_dir),
            "--workers",
            os.environ.get("DNSMOS_WORKERS", "4"),
        ],
        env=dnsmos_env,
        check=True,
    )

    # NISQA's official torch_npu wrapper may finalize ACL during teardown.
    # Run UTMOS first so that it can initialize its own NPU model before that
    # process-global finalization.  Keeping NISQA last avoids the 100000
    # ``aclInit`` failure that otherwise occurs when UTMOS is initialized
    # after NISQA in the same Python process.
    print("[UTMOS] torch_npu", flush=True)
    calculate_utmos_score(
        args.wav,
        csv_path=args.eval_dir / "_utmos.csv",
        json_path=args.eval_dir / "_utmos.json",
        device="npu",
        cache_dir=args.utmos_cache,
    )

    print("[NISQA] torch_npu", flush=True)
    nisqa_repo = args.nisqa_repo or Path(__file__).resolve().parents[1] / "evaluation" / "NISQA"
    calculate_nisqa_score(
        args.wav,
        nisqa_path=nisqa_repo,
        model_path=args.nisqa_weights,
        csv_path=args.eval_dir / "_nisqa.csv",
        json_path=args.eval_dir / "_nisqa.json",
        device="npu",
        batch_size=args.nisqa_batch_size,
        num_workers=0,
    )
    if args.asr:
        print("[ASR] OWSM WER/CER/CAcc", flush=True)
        summary = _run_urgent_asr(args)
        print("[ASR DONE]", summary, flush=True)
    print("[DONE]", args.eval_dir, flush=True)


if __name__ == "__main__":
    main()
