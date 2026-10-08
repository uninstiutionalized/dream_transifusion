"""Prepare real-audio fixtures or check persisted Transfusion integration outputs."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare-fixtures')
    p.add_argument('--config', default='configs/transfusion/smoke.yaml')
    p.add_argument('--training-dir')
    p.add_argument('--expected-update', type=int)
    p.add_argument('--inference-dir')
    args = p.parse_args()
    import soundfile as sf
    import numpy as np
    if args.prepare_fixtures:
        from enhance_transfusion.config import load_config
        from enhance_transfusion.data import fixture_batches
        cfg = load_config(args.config)
        out = Path(args.prepare_fixtures)
        out.mkdir(parents=True, exist_ok=True)
        metadata = []
        for name, raw in zip(('short', 'boundary'), fixture_batches(cfg, durations=(2, 10.05), count=1)):
            target = out / (name + '.wav')
            if target.exists():
                raise FileExistsError(target)
            sf.write(target, raw['degraded'][0].numpy(), 24000, subtype='FLOAT')
            metadata.append({'output': str(target), 'sources': raw['sources'],
                             'degradation': raw['degradation'], 'samples': int(raw['valid_lengths'][0])})
        (out / 'sources.json').write_text(json.dumps(metadata, indent=2) + '\n')
    if args.training_dir:
        out = Path(args.training_dir)
        runtime = json.loads((out / 'runtime.json').read_text())
        latest = json.loads((out / 'latest.json').read_text())
        assert latest['update'] == args.expected_update, latest
        assert (out / latest['checkpoint']).stat().st_size > 0
        for rank in range(runtime['world_size']):
            records = [json.loads(line) for line in (out / f'train_rank{rank}.jsonl').read_text().splitlines()]
            assert records[-1]['update'] == args.expected_update
            assert all(np.isfinite(row['loss']) and row['lr_acoustic'] == 2 * row['lr_semantic'] for row in records)
            audit = json.loads((out / f'devices_rank{rank}.json').read_text())
            assert all(audit[name]['device'].startswith('npu') for name in ('semantic', 'acoustic', 'condition_encoder'))
        print('TF_ACCEPT_TRAIN ' + json.dumps({'path': str(out), 'update': latest['update'], 'ranks': runtime['world_size']}))
    if args.inference_dir:
        out = Path(args.inference_dir)
        summary = json.loads((out / 'summary.json').read_text())
        assert summary['vocoder_device'].startswith('npu')
        assert all(x['device'].startswith('npu') for x in summary['actual_inputs'].values())
        records = [json.loads(x) for x in (out / 'manifest.jsonl').read_text().splitlines()]
        assert len(records) == 2 and sorted(len(x['chunks']) for x in records) == [1, 2]
        for row in records:
            audio, sr = sf.read(row['output'])
            info = sf.info(row['input'])
            assert sr == 24000 and len(audio) == round(info.frames / info.samplerate * 24000)
            assert np.isfinite(audio).all()
        print('TF_ACCEPT_INFER ' + json.dumps({'path': str(out), 'files': len(records), 'chunks': 3}))


if __name__ == '__main__':
    main()
