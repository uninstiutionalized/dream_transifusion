#!/usr/bin/env python3
"""Verify and unpack ESC-US, then inventory every audio file in the full corpus."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile

import soundfile as sf

from download_esc_us import DEFAULT_ROOT, source_manifest
from download_sound_of_traffic import verify_file


# This is deliberately a narrow metadata filter.  Scene words such as
# ``people``/``human``/``crowd`` are retained because they do not prove that a
# foreground speech signal is present in a five-second segment.
EXPLICIT_SPEECH_RE = re.compile(
    r"\b(?:speech|speeches|voice|voices|talking|conversation|conversations|"
    r"spoken|announcement|announcements)\b",
    re.IGNORECASE,
)


def explicit_speech_source_ids(raw: Path) -> tuple[set[str], dict[str, list[str]]]:
    """Return source IDs whose ESC-US metadata explicitly mentions speech."""
    metadata_archive = raw / 'ESC-US-00.tar.gz'
    with tarfile.open(metadata_archive, 'r:gz') as source:
        member = source.extractfile('ESC-US.csv')
        if member is None:
            raise RuntimeError(f'missing ESC-US.csv in {metadata_archive}')
        rows = csv.DictReader(io.TextIOWrapper(member, encoding='utf-8'), delimiter=';')
        excluded: set[str] = set()
        matched_terms: dict[str, list[str]] = {}
        for row in rows:
            source_id = str(row['ID'])
            fields = {
                'tags': row.get('Tags', ''),
                'description': row.get('Description', ''),
            }
            terms = sorted({match.group(0).lower()
                            for value in fields.values()
                            for match in EXPLICIT_SPEECH_RE.finditer(value)})
            if terms:
                excluded.add(source_id)
                matched_terms[source_id] = terms
    return excluded, matched_terms


def source_id_from_audio_path(path: str) -> str:
    """Extract the numeric Freesound source ID from ``...-source-start-end.ogg``."""
    name = PurePosixPath(path).name
    fields = name[:-4].split('-') if name.endswith('.ogg') else []
    if len(fields) < 4 or not fields[1].isdigit():
        raise RuntimeError(f'unrecognised ESC-US segment filename: {path}')
    return fields[1]


def prepare(root: Path) -> None:
    manifest = source_manifest(root)
    extracted = root / 'extracted'
    extracted.mkdir(exist_ok=True)
    excluded_source_ids, matched_terms = explicit_speech_source_ids(root / 'raw')
    rows = []
    for archive in manifest['files']:
        path = root / 'raw' / archive['key']
        if path.with_name(path.name + '.aria2').exists() or not verify_file(path, archive):
            raise RuntimeError(f'incomplete/unverified archive: {path}')
        marker = extracted / ('.' + archive['key'] + '.json')
        receipt = json.loads(marker.read_text()) if marker.exists() else {}
        invalid_audio = receipt.get('invalid_audio', [])
        if receipt.get('archive') == archive and all((extracted / row['path']).is_file()
                                                    for row in receipt.get('records', [])):
            records = receipt['records']
        else:
            records = []
            invalid_audio = []
            with tarfile.open(path, 'r:gz') as source:
                for member in source:
                    rel = PurePosixPath(member.name)
                    if rel.is_absolute() or '..' in rel.parts or not (member.isfile() or member.isdir()):
                        raise ValueError(f'unsafe tar member: {member.name}')
                    target = extracted.joinpath(*rel.parts)
                    if not target.resolve().is_relative_to(extracted.resolve()):
                        raise ValueError(f'unsafe extraction destination: {target}')
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    if member.isfile() and member.name.lower().endswith('.ogg') and member.size == 0:
                        invalid_audio.append({
                            'path': member.name,
                            'reason': 'zero_byte_audio_member_in_source_archive',
                        })
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_name(target.name + '.partial')
                    with source.extractfile(member) as src, temporary.open('wb') as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                    if temporary.stat().st_size != member.size:
                        raise RuntimeError(f'truncated tar member: {member.name}')
                    temporary.replace(target)
                    if target.suffix.lower() == '.ogg':
                        try:
                            info = sf.info(str(target))
                        except sf.LibsndfileError as error:
                            invalid_audio.append({
                                'path': member.name,
                                'reason': 'soundfile_rejected_audio_member',
                                'error': str(error),
                            })
                            target.unlink()
                            continue
                        if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
                            raise ValueError(f'invalid audio: {target}')
                        records.append({'path': target.relative_to(extracted).as_posix(),
                                        'frames': info.frames, 'sample_rate': info.samplerate,
                                        'channels': info.channels,
                                        'duration_seconds': info.frames / info.samplerate})
            expected = 0 if archive['key'] == 'ESC-US-00.tar.gz' else 10000
            if len(records) + len(invalid_audio) != expected:
                raise RuntimeError(
                    f'{path.name}: expected {expected} audio members, found '
                    f'{len(records)} valid + {len(invalid_audio)} invalid'
                )
            marker.write_text(json.dumps({'archive': archive, 'records': records,
                                          'invalid_audio': invalid_audio,
                                          'integrity': 'source MD5 + tar member sizes + audio headers'},
                                         indent=2) + '\n')
        rows.extend(records)
        print('ESC_US_EXTRACTED', path.name, len(records),
              'invalid_audio', len(invalid_audio), flush=True)
    source_audio_members = sum(
        0 if archive['key'] == 'ESC-US-00.tar.gz' else 10000
        for archive in manifest['files']
    )
    invalid_audio_members = sum(
        len(json.loads((extracted / ('.' + archive['key'] + '.json')).read_text())
            .get('invalid_audio', []))
        for archive in manifest['files']
    )
    if (len(rows) + invalid_audio_members != source_audio_members
            or len({row['path'] for row in rows}) != len(rows)):
        raise RuntimeError(
            f'incomplete or duplicate ESC-US audio: {len(rows)} valid + '
            f'{invalid_audio_members} invalid, expected {source_audio_members}'
        )
    rows.sort(key=lambda row: row['path'])
    filtered_rows = [row for row in rows
                     if source_id_from_audio_path(row['path']) not in excluded_source_ids]
    payload = {'name': 'esc_us_full', 'root': str(extracted), 'num_files': len(rows),
               'source_audio_members': source_audio_members,
               'invalid_audio_members': invalid_audio_members,
               'duration_hours': sum(row['duration_seconds'] for row in rows) / 3600,
               'duration_hours_source': 'soundfile headers', 'source': manifest['source'],
               'selection': 'all valid ESC-US clips; no content filtering',
               'license': 'CC BY-NC 3.0, per official README.txt',
               'sample_rates': dict(Counter(row['sample_rate'] for row in rows)),
               'channels': dict(Counter(row['channels'] for row in rows)),
               'files': [row['path'] for row in rows], 'records': rows}
    output = root / 'esc_us_full.json'
    temporary = output.with_suffix('.partial.json')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(output)
    print('ESC_US_READY', output, payload['num_files'], payload['duration_hours'], flush=True)

    filtered_seconds = sum(row['duration_seconds'] for row in filtered_rows)
    filtered_payload = {
        'name': 'esc_us_no_speech',
        'root': str(extracted),
        'num_files': len(filtered_rows),
        'source_audio_members': source_audio_members,
        'invalid_audio_members': invalid_audio_members,
        'duration_hours': filtered_seconds / 3600,
        'duration_hours_source': 'soundfile headers',
        'source': manifest['source'],
        'selection': (
            'ESC-US clips excluding source recordings whose Tags or Description '
            'explicitly contain speech, voice, talking, conversation, spoken, '
            'or announcement (case-insensitive)'
        ),
        'content_filter': {
            'scope': 'source metadata only; no VAD or acoustic filtering',
            'terms': sorted({term for terms in matched_terms.values() for term in terms}),
            'excluded_source_count': len(excluded_source_ids),
            'excluded_clip_count': len(rows) - len(filtered_rows),
            'excluded_source_ids': sorted(excluded_source_ids, key=lambda value: int(value)),
            'matched_terms_by_source': matched_terms,
        },
        'license': payload['license'],
        'sample_rates': dict(Counter(row['sample_rate'] for row in filtered_rows)),
        'channels': dict(Counter(row['channels'] for row in filtered_rows)),
        'files': [row['path'] for row in filtered_rows],
        'records': filtered_rows,
    }
    filtered_output = root / 'esc_us_no_speech.json'
    filtered_temporary = filtered_output.with_suffix('.partial.json')
    filtered_temporary.write_text(json.dumps(filtered_payload, indent=2) + '\n')
    filtered_temporary.replace(filtered_output)
    print('ESC_US_NO_EXPLICIT_SPEECH_READY', filtered_output,
          filtered_payload['num_files'], filtered_payload['duration_hours'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    prepare(parser.parse_args().root)
