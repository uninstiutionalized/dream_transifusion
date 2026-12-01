"""CPU reference quality scores for the paired amplitude diagnostic."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from evaluation.nisqa import NISQAPredictor
from evaluation.utmos import UTMOS22Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, help='Optional output/ids/groups JSON for a paired diagnostic.')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    out = ROOT / 'gse_baseline/runs/gse_baseline_urgent/timuse_paper_gt_audit_20261129'
    completed = ROOT / 'gse_baseline/runs/gse_baseline_urgent/timuse_paper_ft9k_clean_s3_20261129'
    historical = ROOT / 'runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s2_cfg_token_only/wav'
    if args.plan:
        plan = json.loads(args.plan.read_text())
        out = Path(plan['output'])
        ids = plan['ids']
        groups = [(mode, Path(directory)) for mode, directory in plan['groups'].items()]
    else:
        ids = json.loads((out / 'probe_selection.json').read_text())['ids']
        groups = [('completed_gt', completed), ('normalized', out / 'normalized'),
                  ('original_gain', out / 'original_gain'), ('historical_dream', historical)]
        plan = dict(output=str(out), ids=ids, groups={k: str(v) for k,v in groups})
    if (out / 'quality_cpu_probe_summary.json').exists():
        raise FileExistsError('Scored diagnostic already exists')
    tracking = dict(project='dream-gsr', name=out.name+'-quality-cpu', status='running', config=plan)
    (out / 'wandb_quality_probe.json').write_text(json.dumps(tracking, indent=2))
    paths, keys = [], []
    for mode, directory in groups:
        for key in ids:
            path = directory / (key + '.wav')
            assert path.is_file(), path
            paths.append(path)
            keys.append((mode, key))
    predictor = NISQAPredictor(device='cpu', batch_size=8)
    frame = predictor.score_files(paths)
    rows = []
    for (mode, key), record in zip(keys, frame.to_dict('records')):
        rows.append(dict(mode=mode, id=key, **record))
    (out / 'nisqa_cpu_probe.json').write_text(json.dumps(rows, indent=2))
    print('NISQA_COMPLETE', flush=True)
    utmos = UTMOS22Predictor(device='cpu', cache_dir=ROOT / 'evaluation/UTMOS_CACHE')
    for row, path in zip(rows, paths):
        row['UTMOS'] = utmos(path)
        (out / 'quality_cpu_probe.json').write_text(json.dumps(rows, indent=2))
        print(row['mode'], row['id'], row['NISQA_MOS'], row['UTMOS'], flush=True)
    summary = {mode: {metric: sum(r[metric] for r in rows if r['mode'] == mode) / len(ids)
                      for metric in ('NISQA_MOS', 'UTMOS')}
               for mode in dict(keys)}
    (out / 'quality_cpu_probe_summary.json').write_text(json.dumps(summary, indent=2))
    tracking.update(status='complete', summary=summary)
    (out / 'wandb_quality_probe.json').write_text(json.dumps(tracking, indent=2))
    print('PROBE_COMPLETE', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
