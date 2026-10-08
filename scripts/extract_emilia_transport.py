#!/usr/bin/env python3
"""Extract Emilia transport archives with SHA256 verification and resumable receipts.

Archives are streamed once through SHA256 and GNU tar/zstd. Each successful
receipt records the checksum and the actual member count; interrupted archives
are extracted again. Original transport files are never modified.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import time
from pathlib import Path


def extract_archive(source: Path, destination: Path, name: str, expected: str, count: int | None):
    audit = destination / "_prepare" / "archives"
    audit.mkdir(parents=True, exist_ok=True)
    receipt = audit / f"{name}.json"
    members = audit / f"{name}.members.txt"
    if receipt.exists() and members.exists():
        old = json.loads(receipt.read_text())
        if old.get("sha256") == expected and old.get("status") == "ok":
            print(f"RESUME {name}: previously verified", flush=True)
            return old
    started = time.monotonic()
    digest = hashlib.sha256()
    print(f"START {name}", flush=True)
    with (
        (source / name).open("rb") as stream,
        members.open("w") as listing,
        (audit / f"{name}.stderr.txt").open("w") as errors,
    ):
        process = subprocess.Popen(
            [
                "tar",
                "--zstd",
                "--extract",
                "--verbose",
                "--file=-",
                f"--directory={destination}",
                "--no-same-owner",
                "--no-same-permissions",
            ],
            stdin=subprocess.PIPE,
            stdout=listing,
            stderr=errors,
        )
        copied = 0
        last_report = started
        try:
            while chunk := stream.read(8 * 1024 * 1024):
                digest.update(chunk)
                process.stdin.write(chunk)
                copied += len(chunk)
                now = time.monotonic()
                if now - last_report >= 60:
                    print(
                        f"PROGRESS {name}: {copied / (1024**3):.2f} GiB / {(source / name).stat().st_size / (1024**3):.2f} GiB",
                        flush=True,
                    )
                    last_report = now
            process.stdin.close()
            returncode = process.wait()
        except BaseException:
            process.stdin.close()
            process.terminate()
            process.wait()
            raise
    if returncode:
        raise RuntimeError(f"tar failed for {name}: exit {returncode}; see {audit}")
    if digest.hexdigest() != expected:
        raise RuntimeError(f"SHA256 mismatch for {name}; extracted data must not be used")
    with members.open() as handle:
        audio_count = sum(line.rstrip().endswith(".mp3") for line in handle)
    if count is not None and audio_count != count:
        raise RuntimeError(f"File count mismatch for {name}: {audio_count} != {count}")
    result = {
        "archive": name,
        "sha256": expected,
        "status": "ok",
        "audio_files": audio_count,
        "compressed_bytes": copied,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    temporary = receipt.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(receipt)
    print(f"DONE {name}: SHA256 OK, {audio_count:,} audio files, {result['elapsed_seconds']} s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    source, destination = args.transport.resolve(), args.destination.resolve()
    if source == destination:
        parser.error("Use a separate extraction destination")
    destination.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for line in (source / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = str(Path(name.lstrip("*")))
        if Path(name).name != name:
            raise ValueError(f"Expected an archive basename, got {name!r}")
        checksums[name] = digest
    counts = {
        name: int(count)
        for name, count in (line.split() for line in (source / "archive_file_counts.tsv").read_text().splitlines())
    }
    for name in ["metadata.tar.zst", *counts]:
        if name not in checksums or not (source / name).is_file():
            raise FileNotFoundError(f"Missing archive/checksum: {name}")
    results = [extract_archive(source, destination, "metadata.tar.zst", checksums["metadata.tar.zst"], None)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(extract_archive, source, destination, name, checksums[name], count)
            for name, count in counts.items()
        ]
        for job in concurrent.futures.as_completed(jobs):
            results.append(job.result())
    summary = {
        "status": "ok",
        "archives": len(results),
        "audio_files": sum(x["audio_files"] for x in results),
        "results": sorted(results, key=lambda x: x["archive"]),
    }
    (destination / "_prepare" / "extraction.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"ALL DONE: {summary['archives']} archives, {summary['audio_files']:,} audio files", flush=True)


if __name__ == "__main__":
    main()
