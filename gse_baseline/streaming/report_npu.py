"""Summarize a local streaming suite, including incomplete/failed comparisons."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from .metrics import error


REFERENCES = dict(streamfm='streamfm_cpu_parallel', realtime_reuse='realtime_reuse_cpu',
                  rt_semamba_kd1='rt_semamba_kd1_cpu', rt_semamba_kd8='rt_semamba_kd8_cpu_parallel')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('suite', type=Path)
    a = p.parse_args()
    reference_root = a.suite.parent
    result = dict(suite=str(a.suite.resolve()), models={})
    for model, ref_name in REFERENCES.items():
        job = a.suite/model
        if not job.exists(): continue
        info = dict(status=(job/'status.txt').read_text().strip(), stages={})
        for stage in ('urgent10', 'edges'):
            directory = job/stage
            progress = directory/'progress.json'
            if not progress.exists(): continue
            rows = json.loads(progress.read_text())
            events = []
            comparisons = []
            ref = reference_root/(ref_name if stage=='urgent10' else model+'_edges_cpu')
            for row in rows:
                events.extend(json.loads((directory/(row['file']+'.timing.json')).read_text()))
                filename = row['file']+'.wav'
                cpu_path = ref/filename
                if not cpu_path.exists():
                    shards = list(ref.glob('shard*/'+filename))
                    if not shards: continue
                    cpu_path = shards[0]
                cpu, sr = sf.read(cpu_path)
                npu, sr2 = sf.read(directory/filename)
                if sr!=sr2: raise ValueError('Sample rate mismatch')
                e = error(cpu, npu)
                e.update(file=filename, passed=e['nrmse']<=1e-3 and e['rmse']<=1e-4 and e['max_abs']<=1e-2)
                comparisons.append(e)
            ms = np.asarray([e['process_ms'] for e in events])
            durations = sum(r['duration_s'] for r in rows)
            data = dict(files=len(rows), complete=(directory/'summary.json').exists(),
                        audio_seconds=durations, weighted_rtf=sum(r['rtf']*r['duration_s'] for r in rows)/durations,
                        packet_p50_ms=float(np.percentile(ms, 50)), packet_p95_ms=float(np.percentile(ms, 95)),
                        packet_p99_ms=float(np.percentile(ms, 99)), over_100ms_fraction=float((ms>100).mean()),
                        cpu_npu_compared=len(comparisons), cpu_npu_passed=sum(r['passed'] for r in comparisons),
                        comparisons=comparisons)
            info['stages'][stage] = data
        for name in ('invariants', 'cpu_npu_parity', 'edges_cpu_npu_parity'):
            path = job/(name+'.json')
            if path.exists(): info[name+'_passed'] = json.loads(path.read_text())['passed']
        logs = []
        for log in job.glob('*.log'):
            for line in log.read_text().splitlines():
                if any(s in line.lower() for s in ('fallback', 'not supported', 'not support', 'cpu kernel')):
                    logs.append(dict(log=log.name, message=line))
        info['fallback_log_matches'] = logs
        result['models'][model] = info
    (a.suite/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    for name, info in result['models'].items():
        data = info['stages'].get('urgent10', {})
        print(name, info['status'], {k:v for k,v in data.items() if k!='comparisons'}, flush=True)


if __name__ == '__main__':
    main()
