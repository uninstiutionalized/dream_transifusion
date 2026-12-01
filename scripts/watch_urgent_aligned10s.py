#!/usr/bin/env python3
"""Submit evaluation only after corrected URGENT inference actually finishes."""
import json
import subprocess
import time
from pathlib import Path
from scripts.score_urgent_aligned_tokens import score

ROOT = Path(__file__).resolve().parents[1]
HOME = '/aistor/sjtu/hpc_stor01/home/chenguanyu'
REGISTRY = ROOT / 'experiment_docs/URGENT_ALIGNED10S_20261115_jobs.json'
STATE = ROOT / 'experiment_docs/URGENT_ALIGNED10S_20261115_eval_jobs.json'


def main():
    records = json.loads(REGISTRY.read_text())
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    deadline = time.monotonic() + 8 * 3600
    while time.monotonic() < deadline:
        for r in records:
            label = r['label']
            out = Path(r['output'])
            entry = state.setdefault(label, {})
            if entry.get('inference_error'):
                continue
            meta = out / ('inference_meta.json' if label.startswith('dream') else 'summary.json')
            if not meta.exists():
                continue
            try:
                data = json.loads(meta.read_text())
            except json.JSONDecodeError:
                continue
            if data.get('status') == 'error':
                entry['inference_error'] = data.get('error', 'error')
                continue
            if data.get('processed') != 1023 or len(list(out.glob('fileid_*.wav'))) != 1023:
                continue
            for kind, image, npu, cpu, mem, script in [
                ('quality', 'eval-ascend-cann8.2-v2', 1, 16, '96G', 'run_urgent_quality_single_npu.sh'),
                ('asr', 'ascend-espnet-cann8.2', 4, 32, '192G', 'run_urgent_asr_4npu.sh'),
            ]:
                if kind in entry:
                    continue
                command = f'source /usr/local/Ascend/ascend-toolkit/set_env.sh && cd {ROOT} && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 && bash scripts/{script} {out}'
                argv = ['vc', 'submit', '--image', 'hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:' + image,
                        '--partition', 'pdgpu-sjtu-ai', '--job', f'urgent-aligned-{label}-{kind}',
                        '--num-task', '1', '--cpu-per-task', str(cpu), '--mem-per-task', mem,
                        '--gpu-per-task', str(npu), '--volume', HOME+':'+HOME, '--cmd', command]
                result = subprocess.run(argv, text=True, capture_output=True)
                if result.returncode != 0:
                    raise RuntimeError(result.stderr + result.stdout)
                entry[kind] = dict(job=result.stdout.strip(), command=argv,
                                   parent_inference_job=r['submission'].strip())
                STATE.write_text(json.dumps(state, indent=2))
                print(label, kind, result.stdout.strip(), flush=True)
        for backend in ['s3', 'longcat']:
            dream = next(Path(r['output']) for r in records if r['label'] == 'dream_'+backend)
            gt = next(Path(r['output']) for r in records if r['label'] == 'gt_'+backend)
            output = dream / 'token_accuracy_aligned.json'
            if output.exists():
                continue
            if all(len(list(p.glob('shard*/fileid_*.tokens.json'))) == 1023 for p in [dream, gt]):
                output.write_text(json.dumps(score(dream, gt), indent=2))
                print('TOKEN_ACCURACY_COMPLETE', backend, flush=True)
        STATE.write_text(json.dumps(state, indent=2))
        if all('asr' in state[r['label']] and 'quality' in state[r['label']] for r in records):
            return
        time.sleep(30)
    raise TimeoutError('Inference did not complete within eight hours; inspect job logs')


if __name__ == '__main__':
    main()
