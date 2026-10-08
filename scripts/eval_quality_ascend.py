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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--wav", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--dnsmos-dir", type=Path, required=True)
    p.add_argument("--sig-om", type=Path, required=True)
    p.add_argument("--p808-om", type=Path, required=True)
    p.add_argument("--utmos-cache", type=Path, required=True)
    p.add_argument("--nisqa-repo", type=Path, default=None)
    p.add_argument("--nisqa-weights", type=Path, default=None)
    p.add_argument("--nisqa-batch-size", type=int, default=8)
    args = p.parse_args()
    args.eval_dir.mkdir(parents=True, exist_ok=True)

    from evaluation.nisqa import calculate_nisqa_score
    from evaluation.utmos import calculate_utmos_score

    print("[DNSMOS] Ascend ACL OM", flush=True)
    # ACL is process-global.  The ACL OM runner finalizes it when its Python
    # objects are destroyed, which can poison a subsequent torch_npu init in
    # the same process.  Run DNSMOS in a short-lived child so its ACL state is
    # isolated from UTMOS/NISQA.
    dnsmos_env = os.environ.copy()
    dnsmos_env.update(
        DNSMOS_BACKEND="om",
        DNSMOS_SIG_OM=str(args.sig_om),
        DNSMOS_P808_OM=str(args.p808_om),
    )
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
            "1",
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
    print("[DONE]", args.eval_dir, flush=True)


if __name__ == "__main__":
    main()
