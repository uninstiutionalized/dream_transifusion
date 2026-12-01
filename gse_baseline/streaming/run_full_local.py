"""Run the four validated streaming adapters on local devices 0,1,2,3.

This supervisor does not alter model/DSP code. It preserves partial outputs,
records process state, and checks full manifest coverage after each child exits.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import subprocess
import time


MODELS = ('streamfm', 'realtime_reuse', 'rt_semamba_kd1', 'rt_semamba_kd8')


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def verify_output(directory, manifest):
    import numpy as np
    import soundfile as sf

    expected = {Path(row['path']).stem: row for row in manifest['files']}
    summary = json.loads((directory / 'summary.json').read_text())
    rows = summary['files']
    config = summary['config']
    assert summary['status'] == 'complete'
    assert len(rows) == summary['num_files'] == len(expected)
    assert len({row['file'] for row in rows}) == len(expected)
    assert {row['file'] for row in rows} == set(expected)
    assert {p.stem for p in directory.glob('*.wav')} == set(expected)
    assert config['chunk_ms'] == 100 and config['spectral_device'] == 'cpu'
    assert config['precision'] == 'fp32' and config['batch_size'] == 1
    assert config['network_devices'] == [config['device']]
    assert config['device'].startswith('npu:')
    assert (directory / 'wandb_metrics.json').is_file()
    packet_ms = []
    for row in rows:
        source = expected[row['file']]
        info = sf.info(str(directory / (row['file'] + '.wav')))
        target_samples = round(source['input_samples'] * info.samplerate / source['sample_rate'])
        assert info.samplerate == row['output_sr'] == config['sample_rate']
        assert info.channels == 1 and info.subtype == 'FLOAT'
        assert info.frames == row['output_samples']
        assert abs(info.frames - target_samples) <= 1
        for block in sf.blocks(str(directory / (row['file'] + '.wav')), blocksize=65536, dtype='float32'):
            assert np.isfinite(block).all(), row['file']
        events = json.loads((directory / (row['file'] + '.timing.json')).read_text())
        assert events[-1]['input_samples'] == source['input_samples']
        packet_ms.extend(event['process_ms'] for event in events)
    duration = sum(row['duration_s'] for row in rows)
    packet_ms = np.array(packet_ms)
    result = dict(status='complete', verified_at=now(), files=len(rows),
                  audio_duration_s=duration, output_sample_rate=config['sample_rate'],
                  rtf=sum(row['rtf'] * row['duration_s'] for row in rows) / duration,
                  packet_p50_ms=float(np.percentile(packet_ms, 50)),
                  packet_p95_ms=float(np.percentile(packet_ms, 95)),
                  packet_p99_ms=float(np.percentile(packet_ms, 99)),
                  deadline_miss_rate=float((packet_ms > 100).mean()),
                  max_peak=max(row['peak'] for row in rows),
                  checkpoint_paths=[item['path'] for item in config['checkpoints']],
                  quality_and_asr_status='not_evaluated_in_this_inference_run')
    save_json(directory / 'completion_check.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--container-id', required=True)
    parser.add_argument('--image', required=True)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    assert len(manifest['files']) == 1023
    assert len({Path(row['path']).stem for row in manifest['files']}) == 1023
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to reuse an existing full-run directory: {output}')
    output.mkdir(parents=True)
    (output / 'logs').mkdir()
    project = Path(__file__).resolve().parents[2]
    launch = project / 'gse_baseline/streaming/launch_local.sh'
    state = dict(status='running', started_at=now(), node=socket.gethostname(),
                 container_id=args.container_id, image=args.image,
                 manifest=str(manifest_path), expected_files_per_model=1023,
                 chunk_ms=100, paced=False, cpu_threads_per_model=4, models={})
    children = {}
    logs = []
    for device, model in enumerate(MODELS):
        command = ['bash', str(launch), model, '--device', f'npu:{device}',
                   '--manifest', str(manifest_path), '--output', str(output / model),
                   '--chunk-ms', '100', '--cpu-threads', '4']
        log_path = output / 'logs' / (model + '.log')
        log = log_path.open('x')
        logs.append(log)
        child = subprocess.Popen(command, cwd=project, stdout=log, stderr=subprocess.STDOUT)
        children[model] = child
        state['models'][model] = dict(status='running', pid=child.pid, device=f'npu:{device}',
                                      command=command, log=str(log_path), files=0,
                                      started_at=now(), output=str(output / model))
        save_json(output / 'status.json', state)
        print(f'Started {model} pid={child.pid} device=npu:{device}', flush=True)
    while children:
        for model, child in list(children.items()):
            item = state['models'][model]
            progress = output / model / 'progress.json'
            if progress.exists():
                try:
                    item['files'] = len(json.loads(progress.read_text()))
                except json.JSONDecodeError:
                    pass  # run.py may currently be writing its per-file progress.
            code = child.poll()
            if code is None:
                continue
            item.update(exit_code=code, finished_at=now())
            if code:
                item['status'] = 'failed'
            else:
                try:
                    item['completion'] = verify_output(output / model, manifest)
                    item['status'] = 'complete'
                    item['files'] = 1023
                except Exception as error:
                    item.update(status='verification_failed', error=repr(error))
            print(f'{model}: {item["status"]} exit={code} files={item["files"]}', flush=True)
            del children[model]
        state['updated_at'] = now()
        save_json(output / 'status.json', state)
        if children:
            time.sleep(30)
    state['status'] = 'complete' if all(item['status'] == 'complete' for item in state['models'].values()) else 'incomplete'
    state['finished_at'] = now()
    save_json(output / 'status.json', state)
    save_json(output / 'suite_summary.json', state)
    for log in logs:
        log.close()
    print(json.dumps(state), flush=True)
    if state['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
