"""Build one W&B comparison run and a standalone view from retained runs.

Reads training logs only; never loads checkpoints or changes training jobs.
The W&B run contains overlay charts, source provenance and existing URGENT
metrics. All curves are snapshots, with stages and restart overlaps resolved.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import statistics
import struct


ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    dict(key="s3", label="S3 clean / 8 NPU", directory="cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111", frames_per_rank=76800, npu="8", depth=22, initialization="scratch", reduction="valid-frame mean", semantic_loss=False),
    dict(key="longcat", label="LongCat official / 8 NPU", directory="cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111", frames_per_rank=76800, npu="8", depth=22, initialization="scratch", reduction="valid-frame mean", semantic_loss=False),
    dict(key="dream", label="Dream-7B joint / warm start", directory="transfusion_dream7b_joint_from90k_20k40k_20261106", frames_per_rank=19200, npu="8 then 6", depth=28, initialization="90k acoustic checkpoint + pretrained Dream", reduction="utterance mean", semantic_loss=True),
    dict(key="native", label="Native DLM + original CFM", directory="native_latent_cfm_joint_20k40k", frames_per_rank=38400, npu="8", depth=22, initialization="scratch", reduction="utterance mean", semantic_loss=True),
    dict(key="ctc", label="Frozen OmniASR CTC + CFM", directory="ctc_latent_cfm_20k40k_restart_20261124", frames_per_rank=38400, npu="8", depth=22, initialization="pretrained frozen CTC; scratch CFM", reduction="utterance mean", semantic_loss=False),
]
EVALUATIONS = [
    ("s3", "clean GT", "inference_urgent26_aligned10s_gt_s3_60k_20261115"),
    ("s3", "Dream 2 steps", "inference_urgent26_aligned10s_dream_s3_60k_20261115"),
    ("longcat", "clean GT", "inference_urgent26_normpeak10s_gt_longcat_60k_20261115"),
    ("longcat", "Dream 2 steps", "inference_urgent26_normpeak10s_dream_longcat_60k_20261115"),
    ("dream", "joint Dream 2 steps", "inference_urgent26_nonblind_transfusion_dream7b_60k_20261114"),
]
NOTES = [
    "20k + 40k 表示累计 60k；20k 后退化课程和学习率改变，loss 上跳不等于训练变差。",
    "主图只比较 CFM loss；Native/Dream 的总 loss 另含语义 CE，不能和纯 CFM 总 loss 排名。",
    "S3/LongCat 旧训练按有效帧平均，新联合模型按样本平均；跨实现的 loss 绝对值只作诊断参考。",
    "单卡帧预算、卡数不同，同时查看累计音频时长。Dream 从已有 90k 声学权重热启动，该预训练量未计入本次横轴。",
    "S3/LongCat 和新版 Native/CTC 的 CFG 同时丢语义和 noisy Mel；dropped − conditioned 不能单独证明语义有效。旧 Dream 完成于 noisy-Mel drop 修复之前，保留 noisy Mel，不能横比其 dropped 曲线。",
    "语义准确率是训练 masking 下的 token accuracy，不是完整两步生成准确率；CTC 无此监督，不画其占位零值。",
    "已有 valid/* 来自训练语料中固定的 2 秒样本加合成噪声，不是独立验证集，更不是 URGENT WER。",
    "曲线每 100 updates 聚合，按实际 stage 分开；重启产生的重复 update 保留日志中最后一次记录。",
    "本页为日志快照。训练曲线可以发现不收敛和异常，不能代替相同推理协议下的保留集质量与 ASR 评测。",
]


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def read_training(spec):
    root = ROOT / "runs" / spec["directory"]
    paths = [root / "metrics.jsonl", root / "stage1/train_rank0.jsonl", root / "stage2/train_rank0.jsonl"]
    records, sources = {}, []
    duplicates = 0
    for path in paths:
        if not path.exists():
            continue
        # Bound live logs at a fixed byte count, ignoring only a partial last line.
        size = path.stat().st_size
        with path.open("rb") as stream:
            data = stream.read(size)
        lines = data.splitlines(keepends=True)
        partial = bool(lines and not lines[-1].endswith(b"\n"))
        if partial:
            lines.pop()
        sources.append(dict(path=str(path), bytes_read=len(data), sha256=hashlib.sha256(data).hexdigest(), partial_tail_ignored=partial))
        for line in lines:
            row = json.loads(line)
            update = int(row["update"])
            duplicates += update in records
            records[update] = row
    if not records:
        raise RuntimeError(f"No training records: {root}")
    rows = []
    for update, record in sorted(records.items()):
        row = dict(update=update, stage=int(record["stage"]),
                   audio_hours=record.get("audio_hours", record.get("consumed_audio_hours")))
        mapping = {
            "fm_loss": ("fm_loss", "loss"),
            "fm_conditioned": ("fm_loss_conditional", "fm_gt"),
            "fm_dropped": ("fm_loss_unconditional", "fm_drop"),
            "lr_acoustic": ("lr_acoustic", "lr"),
            "step_seconds": ("step_s", "seconds"),
            "grad_norm": ("grad_norm",),
        }
        if spec["semantic_loss"]:
            mapping.update(semantic_ce=("semantic_loss",), token_accuracy=("token_accuracy",), lr_semantic=("lr_semantic",))
        for dest, keys in mapping.items():
            for key in keys:
                if key in record and numeric(record[key]):
                    row[dest] = record[key]
                    break
        if not numeric(row["audio_hours"]) or "fm_loss" not in row:
            raise ValueError(f"Missing/nonfinite essential metrics: {root}, update {update}")
        rows.append(row)
    assert len(rows) == rows[-1]["update"], f"Missing updates in {root}"
    assert all(a["audio_hours"] < b["audio_hours"] for a, b in zip(rows, rows[1:])), f"Nonmonotonic audio counter: {root}"
    return rows, dict(sources=sources, duplicate_updates_replaced=duplicates)


def aggregate(rows, width=100):
    groups = {}
    for row in rows:
        groups.setdefault((row["stage"], (row["update"] - 1) // width), []).append(row)
    output = []
    for group in groups.values():
        last = group[-1]
        value = {key: last[key] for key in ("update", "stage", "audio_hours")}
        value["updates_in_bin"] = len(group)
        for key in sorted(set().union(*(row.keys() for row in group)) - set(value)):
            numbers = [row[key] for row in group if key in row and numeric(row[key])]
            if numbers:
                value[key] = statistics.fmean(numbers)
        if "fm_conditioned" in value and "fm_dropped" in value:
            value["condition_gap"] = value["fm_dropped"] - value["fm_conditioned"]
        output.append(value)
    return output


def read_fixture_metrics(spec, training):
    """Recover validation separately from TensorBoard; no held-out claim."""
    from tensorboard.compat.proto import event_pb2
    from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c
    from tensorboard.util import tensor_util

    by_step = {}
    allowed = {"valid/gt_fm": "fixture_conditioned", "valid/drop_fm": "fixture_dropped"}
    root = ROOT / "runs" / spec["directory"]
    sources = sorted(root.glob("stage*/tensorboard/events.out.tfevents.*"))
    for path in sources:
        # There are millions of unrelated scalar records. Scan TFRecord
        # framing once and verify CRCs on every validation record consumed.
        # A partial live tail is ignored, exactly as with JSONL snapshots.
        size = path.stat().st_size
        with path.open("rb") as stream:
            data = stream.read(size)
        offset = 0
        while offset + 12 <= len(data):
            start = offset
            length = struct.unpack_from("<Q", data, start)[0]
            end = start + 12 + length + 4
            if end > len(data):
                break
            raw = data[start + 12:end - 4]
            offset = end
            if b"valid/" not in raw:
                continue
            assert masked_crc32c(data[start:start + 8]) == struct.unpack_from("<I", data, start + 8)[0], str(path)
            assert masked_crc32c(raw) == struct.unpack_from("<I", data, end - 4)[0], str(path)
            event = event_pb2.Event.FromString(raw)
            for value in event.summary.value:
                if value.tag not in allowed:
                    continue
                scalar = float(tensor_util.make_ndarray(value.tensor)) if value.HasField("tensor") else value.simple_value
                if numeric(scalar):
                    by_step.setdefault(event.step, {"update": event.step})[allowed[value.tag]] = scalar
    train_index = {row["update"]: row for row in training}
    output = []
    for step, row in sorted(by_step.items()):
        if step in train_index:
            output.append(dict(row, audio_hours=train_index[step]["audio_hours"], stage=train_index[step]["stage"]))
    return output


def read_evaluations():
    rows = []
    for key, condition, directory in EVALUATIONS:
        folder = ROOT / "runs" / directory / "eval_ascend"
        row = dict(model=key, condition=condition, checkpoint_update=60000, cfm_steps=8, cfg_strength=0.5, source=str(folder))
        for filename in ("_dnsmos.json", "_utmos.json", "_nisqa.json", "urgent2026/urgent2026_metrics.json"):
            values = json.loads((folder / filename).read_text())
            row.update({k: v for k, v in values.items() if numeric(v)})
        assert row["num_utterances"] == 1023
        rows.append(row)
    return rows


def table_html(rows, columns):
    def fmt(value):
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value) if value is not None else "—"
    return '<table><thead><tr>' + ''.join(f'<th>{html.escape(c)}</th>' for c in columns) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{html.escape(fmt(row.get(c)))}</td>' for c in columns) + '</tr>' for row in rows) + '</tbody></table>'


def write_html(out, bundle):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    panels = [
        ("fm_conditioned", "Conditioned CFM loss", "log"),
        ("fm_loss", "CFM loss (without semantic CE)", "log"),
        ("fm_dropped", "CFG dropped CFM loss", "log"),
        ("condition_gap", "Dropped minus conditioned (Dream uses legacy dropout)", "linear"),
        ("token_accuracy", "Training masked-token accuracy", "linear"),
        ("semantic_ce", "Semantic CE", "log"),
        ("fixture_conditioned", "Fixed TRAINING fixture FM loss", "log"),
        ("lr_acoustic", "Acoustic learning rate", "linear"),
    ]
    fig = make_subplots(rows=4, cols=2, subplot_titles=[p[1] for p in panels], vertical_spacing=0.07)
    colors = ["#2563eb", "#d97706", "#16a34a", "#dc2626", "#9333ea", "#0891b2"]
    x_updates, x_hours = [], []
    for index, (metric, title, scale) in enumerate(panels):
        for model_index, spec in enumerate(RUNS):
            data = bundle["models"][spec["key"]]
            records = data["fixtures"] if metric.startswith("fixture_") else data["curve"]
            records = [r for r in records if metric in r]
            if not records:
                continue
            x_updates.append([r["update"] for r in records])
            x_hours.append([r["audio_hours"] for r in records])
            fig.add_trace(go.Scatter(x=x_updates[-1], y=[r[metric] for r in records],
                name=spec["label"], legendgroup=spec["key"], showlegend=index == 0,
                line=dict(color=colors[model_index], width=1.8),
                mode="lines+markers" if metric.startswith("fixture_") else "lines",
                customdata=[[r["update"], r["audio_hours"], r["stage"]] for r in records],
                hovertemplate="%{fullData.name}<br>Value: %{y:.5f}<br>Update: %{customdata[0]}<br>Audio h: %{customdata[1]:.1f}<br>Stage: %{customdata[2]}<extra></extra>"), row=index//2+1, col=index%2+1)
        fig.update_yaxes(type=scale, row=index//2+1, col=index%2+1)
        fig.update_xaxes(title_text="Optimizer update", row=index//2+1, col=index%2+1)

    def layout_axes(label, limit=None):
        result = {}
        for i in range(1, 9):
            axis = "xaxis" + (str(i) if i > 1 else "")
            result[axis + ".title.text"] = label
            result[axis + ".autorange"] = limit is None
            if limit is not None:
                result[axis + ".range"] = [0, limit]
        return result

    fig.update_layout(height=1550, template="plotly_white", hovermode="closest",
        margin=dict(t=135), legend=dict(orientation="h", y=1.08, x=0),
        updatemenus=[dict(type="buttons", direction="right", x=0, y=1.14, buttons=[
            dict(label="全部 updates", method="update", args=[{"x": x_updates}, layout_axes("Optimizer update")]),
            dict(label="前 10k updates", method="update", args=[{"x": x_updates}, layout_axes("Optimizer update", 10000)]),
            dict(label="累计音频小时", method="update", args=[{"x": x_hours}, layout_axes("Cumulative audio exposure (hours)")]),
        ])])
    fragment = fig.to_html(full_html=False, include_plotlyjs=True)
    summary_rows = [dict(model=v["spec"]["label"], **v["summary"]) for v in bundle["models"].values()]
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>20k+40k 训练曲线对比</title><style>body{max-width:1500px;margin:28px auto;padding:0 20px;font:15px system-ui;color:#172033}h1{font-size:26px}li{margin:7px 0}table{border-collapse:collapse;width:100%;margin:20px 0;font-size:13px}th,td{padding:9px;border-bottom:1px solid #dbe1eb;text-align:left}th{background:#f2f5fa}.scroll{overflow:auto}p{line-height:1.6}</style>'
    page += '<h1>剩余 6 套 20k＋40k 模型：训练曲线</h1>'
    page += '<p>日志快照：' + html.escape(bundle["snapshot_utc"]) + '。点击图例隐藏模型；双击图例只看单个模型。曲线为每100步均值，未跨阶段平滑。</p>'
    page += '<ul>' + ''.join('<li>'+html.escape(n)+'</li>' for n in NOTES) + '</ul>'
    page += '<div class="scroll">'+table_html(summary_rows, ["model", "last_update", "audio_hours", "last500_fm_conditioned", "last500_fm_loss", "last500_token_accuracy"])+ '</div>'
    page += fragment
    page += '<h2>已有 URGENT 1023条评测（60k，CFM 8步，CFG 0.5）</h2><p>Clean GT 与 Dream 预测条件分别比较；不同前端、卡数及训练量并非严格单变量消融。</p>'
    page += '<div class="scroll">'+table_html(bundle["evaluations"], ["model", "condition", "SIG", "BAK", "OVRL", "P808", "UTMOS", "NISQA_MOS", "CAcc", "WER", "CER"])+ '</div></html>'
    (out / "comparison.html").write_text(page)


def write_png(out, bundle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for spec in RUNS:
        rows = bundle["models"][spec["key"]]["curve"]
        for ax, xkey, xmax in [(axes[0, 0], "update", 60000), (axes[0, 1], "update", 10000), (axes[1, 0], "audio_hours", None)]:
            selected = [r for r in rows if "fm_conditioned" in r and (xmax is None or r[xkey] <= xmax)]
            ax.plot([r[xkey] for r in selected], [r["fm_conditioned"] for r in selected], label=spec["label"], lw=1.6)
            ax.set_yscale("log")
            ax.set_xlabel("Update" if xkey == "update" else "Cumulative audio hours")
            ax.set_ylabel("Conditioned FM loss (100-update mean)")
        selected = [r for r in rows if "condition_gap" in r]
        axes[1, 1].plot([r["update"] for r in selected], [r["condition_gap"] for r in selected], label=spec["label"], lw=1.6)
    axes[0, 0].set_title("Full training (stage 2 starts after 20k)")
    axes[0, 0].axvline(20000, color="gray", linestyle="--", lw=1)
    axes[0, 1].set_title("First 10k updates")
    axes[1, 0].set_title("Exposure-aligned view (warm-start pretraining excluded)")
    axes[1, 1].set_title("CFG gap (Dream uses a different, legacy drop policy)")
    axes[1, 1].set_ylabel("Dropped FM minus conditioned FM")
    axes[1, 1].set_xlabel("Update")
    axes[1, 1].axhline(0, color="gray", lw=0.8)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("20k + 40k comparison | FM loss is not an ASR/perceptual quality score", fontsize=15)
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)


def log_wandb(out, bundle, args):
    import wandb

    run = wandb.init(project=args.project, entity=args.entity, mode=args.wandb_mode,
        dir=str(out), name="20k40k-six-model-comparison-" + bundle["snapshot_utc"].replace(":", ""),
        job_type="historical-training-comparison", tags=["20k40k", "comparison", "snapshot"],
        config={"notes": NOTES, "source_runs": RUNS, "snapshot_utc": bundle["snapshot_utc"], "aggregation_updates":100,
                "scope":"existing log aggregation only; no training or new evaluation", "source_provenance":{k:v["provenance"] for k,v in bundle["models"].items()}},
        settings=wandb.Settings(init_timeout=30))
    panels = {}
    for metric in ("fm_loss", "fm_conditioned", "fm_dropped", "condition_gap", "token_accuracy", "semantic_ce", "lr_acoustic", "fixture_conditioned", "fixture_dropped"):
        for axis in ("update", "audio_hours"):
            xs, ys, labels = [], [], []
            for model in bundle["models"].values():
                source = model["fixtures"] if metric.startswith("fixture_") else model["curve"]
                rows = [r for r in source if metric in r]
                if rows:
                    xs.append([r[axis] for r in rows]);ys.append([r[metric] for r in rows]);labels.append(model["spec"]["label"])
            if xs:
                panels[f"{axis}/{metric}"] = wandb.plot.line_series(xs=xs, ys=ys, keys=labels,
                    title=f"{metric} by {axis}" + (" (training fixtures, not held-out)" if metric.startswith("fixture_") else ""), xname=axis)
    summary_columns = ["model", "last_update", "audio_hours", "last500_fm_loss", "last500_fm_conditioned", "last500_token_accuracy"]
    summary_rows = [dict(model=m["spec"]["label"], **m["summary"]) for m in bundle["models"].values()]
    panels["training_summary"] = wandb.Table(columns=summary_columns, data=[[r.get(k) for k in summary_columns] for r in summary_rows])
    eval_columns = ["model", "condition", "checkpoint_update", "SIG", "BAK", "OVRL", "P808", "UTMOS", "NISQA_MOS", "CAcc", "WER", "CER", "source"]
    panels["urgent_1023_existing_metrics"] = wandb.Table(columns=eval_columns, data=[[r.get(k) for k in eval_columns] for r in bundle["evaluations"]])
    panels["overview"] = wandb.Image(str(out / "comparison.png"))
    run.log(panels)
    for key, model in bundle["models"].items():
        for name, value in model["summary"].items():
            run.summary[f"{key}/{name}"] = value
    # Save only small generated comparison artifacts, never audio/checkpoints.
    run.save(str(out / "comparison.json"), base_path=str(out), policy="now")
    run.save(str(out / "curves.csv"), base_path=str(out), policy="now")
    info = dict(id=run.id, project=run.project, entity=run.entity, url=run.url,
                mode=args.wandb_mode, directory=str(Path(run.dir).parent))
    run.finish()
    (out / "wandb_run.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/training_comparison_20k40k_20261124")
    parser.add_argument("--project", default="dream-gsr")
    parser.add_argument("--entity")
    parser.add_argument("--wandb-mode", choices=["offline", "online"], default="offline")
    args = parser.parse_args()
    out = args.output.resolve();out.mkdir(parents=True, exist_ok=True)
    bundle = dict(snapshot_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), notes=NOTES, models={}, evaluations=read_evaluations())
    csv_rows = []
    for spec in RUNS:
        rows, provenance = read_training(spec)
        curve = aggregate(rows)
        latest = rows[-1]["update"]
        window = [r for r in rows if r["update"] > latest - 500]
        summary = dict(last_update=latest, audio_hours=rows[-1]["audio_hours"], stage=rows[-1]["stage"])
        for metric in ("fm_loss", "fm_conditioned", "fm_dropped", "semantic_ce", "token_accuracy"):
            values = [r[metric] for r in window if metric in r]
            if values:summary["last500_" + metric] = statistics.fmean(values)
        milestones = {}
        for step in (2000, 5000, 10000, 20000, 60000):
            if latest >= step:
                selected = [r for r in rows if step-500 < r["update"] <= step]
                milestones[str(step)] = {metric:statistics.fmean(r[metric] for r in selected if metric in r)
                    for metric in ("fm_loss", "fm_conditioned", "fm_dropped") if any(metric in r for r in selected)}
        fixtures = read_fixture_metrics(spec, rows)
        bundle["models"][spec["key"]] = dict(spec=spec, provenance=provenance, summary=summary, milestones=milestones, curve=curve, fixtures=fixtures)
        csv_rows.extend(dict(model=spec["key"], **row) for row in curve)
        print(json.dumps(dict(model=spec["key"], **summary, fixtures=len(fixtures), duplicates=provenance["duplicate_updates_replaced"])), flush=True)
    (out / "comparison.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n")
    with (out / "curves.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(r.keys() for r in csv_rows))))
        writer.writeheader();writer.writerows(csv_rows)
    write_html(out, bundle)
    write_png(out, bundle)
    info = log_wandb(out, bundle, args)
    print(json.dumps(dict(output=str(out), wandb=info), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
