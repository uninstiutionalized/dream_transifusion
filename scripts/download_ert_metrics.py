#!/usr/bin/env python3
"""Reliably download the large Emilia ERT metrics.scp through hf-mirror.

The file is downloaded in HTTP range chunks and each response is checked before
being written.  The existing metrics.scp is never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests


DEFAULT_URL = (
    "https://hf-mirror.com/datasets/AudioCC-Lab/Emilia_ERT/resolve/main/metrics.scp"
)
DEFAULT_SIZE = 6_134_693_898
RANGE_RE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


def resolve_url(source_url: str) -> tuple[str, int]:
    response = requests.get(
        source_url,
        headers={"Range": "bytes=0-0"},
        allow_redirects=True,
        stream=True,
        timeout=(60, 120),
    )
    response.raise_for_status()
    content_range = response.headers.get("Content-Range", "")
    match = RANGE_RE.fullmatch(content_range)
    if response.status_code != 206 or not match:
        raise RuntimeError(
            f"expected a ranged response, got status={response.status_code} "
            f"content-range={content_range!r}"
        )
    response.close()
    return response.url, int(match.group(3))


def download_chunk(url: str, start: int, end: int, output_fd: int) -> int:
    expected = end - start + 1
    last_error: Exception | None = None
    for attempt in range(1, 7):
        try:
            response = requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(60, 300),
            )
            if response.status_code != 206:
                raise RuntimeError(f"HTTP status {response.status_code}")
            content_range = response.headers.get("Content-Range", "")
            match = RANGE_RE.fullmatch(content_range)
            if not match or tuple(map(int, match.groups())) != (start, end, DEFAULT_SIZE):
                raise RuntimeError(f"bad Content-Range {content_range!r}")
            data = response.content
            response.close()
            if len(data) != expected:
                raise RuntimeError(f"expected {expected} bytes, got {len(data)}")
            os.pwrite(output_fd, data, start)
            return len(data)
        except Exception as exc:  # pragma: no cover - network-dependent
            last_error = exc
            if attempt < 6:
                continue
    raise RuntimeError(f"range {start}-{end} failed: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument(
        "--output",
        default=(
            "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/"
            "Emilia_ERT/metrics.scp.redownload"
        ),
    )
    parser.add_argument("--chunk-size", type=int, default=32 * 1024 * 1024)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    signed_url, total_size = resolve_url(args.url)
    if total_size != DEFAULT_SIZE:
        print(f"warning: remote size is {total_size}, expected {DEFAULT_SIZE}", flush=True)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    existing_size = os.path.getsize(args.output) if os.path.exists(args.output) else 0
    flags = os.O_CREAT | os.O_RDWR
    if not args.resume or existing_size != total_size:
        flags |= os.O_TRUNC
    output_fd = os.open(args.output, flags, 0o644)
    try:
        os.ftruncate(output_fd, total_size)
        ranges = [
            (start, min(start + args.chunk_size, total_size) - 1)
            for start in range(0, total_size, args.chunk_size)
        ]
        print(
            f"ERT_METRICS_DOWNLOAD total={total_size} chunks={len(ranges)} "
            f"workers={args.workers} output={args.output}",
            flush=True,
        )
        # A completed chunk is written atomically with pwrite after its response
        # has been validated.  Metrics are textual and never contain NUL bytes,
        # so checking the first and last 4 KiB is sufficient for resume.
        pending = []
        done = 0
        for start, end in ranges:
            if args.resume and existing_size == total_size:
                size = end - start + 1
                first = os.pread(output_fd, min(4096, size), start)
                last = os.pread(output_fd, min(4096, size), end - min(4096, size) + 1)
                if first and last and b"\0" not in first and b"\0" not in last:
                    done += size
                    continue
            pending.append((start, end))
        print(f"ERT_METRICS_RESUME already_complete={done} pending={len(pending)}", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(download_chunk, signed_url, start, end, output_fd): (start, end)
                for start, end in pending
            }
            for future in as_completed(futures):
                start, end = futures[future]
                done += future.result()
                print(
                    f"ERT_METRICS_PROGRESS bytes={done}/{total_size} "
                    f"last={start}-{end}",
                    flush=True,
                )
    finally:
        os.close(output_fd)

    digest = hashlib.sha256()
    with open(args.output, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    print(f"ERT_METRICS_SHA256 {digest.hexdigest()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
