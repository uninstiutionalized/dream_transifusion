#!/usr/bin/env python3
"""Finish the two noise downloads and publish inventories only after verification.

Waits for existing downloaders before resuming any failed transfer. This does not
modify training configurations or running jobs.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from download_sound_of_traffic import verify_file


REPO = Path(__file__).resolve().parents[1]
DATA = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset')
STATUS = DATA / 'noise_full_20261015'


def run(script: str, *args: str) -> None:
    subprocess.run([sys.executable, '-u', str(REPO / 'scripts' / script), *args], check=True)


def wait_for_existing(root: Path) -> None:
    with (root / '.download.lock').open('a') as lock:
        print('WAIT_EXISTING_DOWNLOAD', root, flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)


def finish_download(root: Path, script: str, manifest_name: str, raw_name: str,
                    receipt_name: str) -> None:
    root.mkdir(exist_ok=True)
    wait_for_existing(root)
    receipt = root / receipt_name
    if receipt.exists() and json.loads(receipt.read_text()).get('verified'):
        return  # Extraction below verifies the actual archive contents again.
    for attempt in range(1, 4):
        print('DOWNLOAD_ATTEMPT', root.name, attempt, flush=True)
        with (root / 'download_retry.log').open('a') as log:
            result = subprocess.run([sys.executable, '-u', str(REPO / 'scripts' / script)],
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode == 0 and receipt.exists():
            return
        # aria2 exit 32 means checksum mismatch. Preserve the bad transfer and
        # its control file, then allow a clean retry at the original filename.
        if result.returncode == 32:
            manifest = json.loads((root / manifest_name).read_text())
            with (root / '.download.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                for row in manifest['files']:
                    path = root / raw_name / row['key']
                    if path.is_file() and path.stat().st_size == row['size'] and not verify_file(path, row):
                        suffix = '.checksum_failed.' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                        path.rename(path.with_name(path.name + suffix))
                        control = path.with_name(path.name + '.aria2')
                        if control.exists():
                            control.rename(control.with_name(control.name + suffix))
                        print('QUARANTINED_CORRUPT_TRANSFER', path, suffix, flush=True)
        print('DOWNLOAD_RETRY_NEEDED', root.name, result.returncode, flush=True)
        time.sleep(30)
    raise RuntimeError(f'{root.name}: download did not finish; inspect {root / "download_retry.log"}')


def traffic() -> Path:
    root = DATA / 'Sound_of_Traffic'
    finish_download(root, 'download_sound_of_traffic.py',
                    'zenodo_10700792_development_manifest.json', 'zenodo_10700792_raw',
                    'zenodo_10700792_verified.json')
    run('extract_sound_of_traffic.py')
    run('build_sound_of_traffic_manifest.py')
    return root / 'sound_of_traffic_field.json'


def esc() -> Path:
    root = DATA / 'ESC-US'
    finish_download(root, 'download_esc_us.py', 'source_manifest.json', 'raw', 'download_verified.json')
    run('prepare_esc_us.py')
    run('build_esc50_full_manifest.py')
    # The raw/full inventory remains available as ``esc_us_full.json``.  The
    # final noise pool uses the narrow metadata-only speech filter requested
    # for ESC-US; ESC-50 remains the complete 50-category release.
    parts = [root / 'esc_us_no_speech.json', DATA / 'ESC-50' / 'esc50_full.json']
    files = []
    rows = []
    hours = 0.0
    for path in parts:
        manifest = json.loads(path.read_text())
        source_root = Path(manifest['root'])
        files.extend((source_root / rel).relative_to(DATA).as_posix() for rel in manifest['files'])
        hours += manifest['duration_hours']
        rows.append({'manifest': str(path), 'num_files': len(manifest['files']),
                     'duration_hours': manifest['duration_hours']})
    expected_files = sum(row['num_files'] for row in rows)
    if (len(files) != expected_files or len(set(files)) != len(files)
            or rows[1]['num_files'] != 2000
            or not 0 < rows[0]['num_files'] < 250000):
        raise RuntimeError('ESC filtered manifest is incomplete or has duplicate paths')
    output = STATUS / 'esc_full.json'
    output.write_text(json.dumps({'name': 'esc_full', 'root': str(DATA), 'files': files,
                                 'num_files': len(files), 'duration_hours': hours,
                                 'duration_hours_source': 'soundfile headers', 'sources': rows,
                                 'selection': ('ESC-US with explicit speech metadata removed + '
                                               'all ESC-50; ESC-10 is a subset, not added twice')},
                                indent=2) + '\n')
    return output


def main() -> None:
    STATUS.mkdir(exist_ok=True)
    with (STATUS / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        results = {}
        errors = {}
        (STATUS / 'status.json').write_text(json.dumps(
            {'ready': {}, 'errors': {}, 'complete': False,
             'stage': 'waiting for active downloads, then verify/extract/inventory'}, indent=2) + '\n')
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = {pool.submit(esc): 'esc_full', pool.submit(traffic): 'sound_of_traffic'}
            for future in as_completed(tasks):
                name = tasks[future]
                try:
                    path = future.result()
                    manifest = json.loads(path.read_text())
                    results[name] = {'filelist': str(path), 'num_files': manifest['num_files'],
                                     'duration_hours': manifest['duration_hours']}
                    print('FULL_SOURCE_READY', name, results[name], flush=True)
                except Exception as exc:
                    errors[name] = str(exc)
                    print('FULL_SOURCE_FAILED', name, repr(exc), flush=True)
                temporary = STATUS / 'status.partial.json'
                temporary.write_text(json.dumps({'ready': results, 'errors': errors,
                                                  'complete': len(results) == 2 and not errors},
                                                 indent=2) + '\n')
                temporary.replace(STATUS / 'status.json')
        if errors:
            raise RuntimeError(errors)
        print('ALL_FULL_NOISE_DATA_READY', STATUS / 'status.json', flush=True)


if __name__ == '__main__':
    main()
