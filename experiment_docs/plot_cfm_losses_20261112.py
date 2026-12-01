"""Snapshot three running CFM logs; plot loss by updates and audio exposure."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/cfm_loss_comparison_20261112'
OUT.mkdir(exist_ok=True)
runs = [
    ('S3 clean, 8 NPU', 'cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111'),
    ('LongCat clean, 8 NPU', 'cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111'),
    ('LongCat clean, 4 NPU (NOT noisy)', 'cfm_emilia_longcat_official_22x1024_10s_40k80k_4npu_20261111'),
]
fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
summary = []
for label, name in runs:
    rows = []
    for line in (ROOT / 'runs' / name / 'metrics.jsonl').read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    summary.append(dict(name=label, update=rows[-1]['update'],
                        audio_hours=rows[-1]['audio_hours'],
                        total_loss_last1000=float(np.mean([r['loss'] for r in rows[-1000:]])),
                        conditional_loss_last1000=float(np.mean([r['fm_loss_conditional'] for r in rows[-1000:] if 'fm_loss_conditional' in r]))))
    for i, key in enumerate(['loss', 'fm_loss_conditional']):
        selected = [r for r in rows if key in r]
        # Nonoverlapping 500-update bins; conditional mean uses only recorded conditional steps.
        bins = {}
        for r in selected:
            bins.setdefault((r['update'] - 1) // 500, []).append(r)
        groups = list(bins.values())
        for j, xkey in enumerate(['update', 'audio_hours']):
            x = [np.mean([r[xkey] for r in g]) for g in groups]
            y = [np.mean([r[key] for r in g]) for g in groups]
            axes[i, j].plot(x, y, label=label, linewidth=1.8)
for i in range(2):
    for j in range(2):
        ax = axes[i, j]
        ax.set_title(['Total FM loss', 'Conditional FM loss'][i])
        ax.set_xlabel(['Optimizer update', 'Cumulative audio exposure (hours)'][j])
        ax.set_ylabel('Loss (500-update bin mean)')
        ax.set_ylim(0.3, 1.2)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
fig.suptitle('CFM training loss snapshot | All three runs currently use CLEAN semantic tokens', fontsize=13)
fig.savefig(OUT / 'loss_curves.png', dpi=160)
fig.savefig(OUT / 'loss_curves.pdf')
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
