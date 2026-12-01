"""Verify imported scalar histories and publish an interactive comparison report."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    import wandb
    import wandb_workspaces.reports.v2 as wr

    manifest = json.loads(args.manifest.read_text())
    assert len(manifest["runs"]) == 6
    assert all(entry["status"] == "finished" for entry in manifest["runs"])
    api = wandb.Api(timeout=60)
    project = f"{manifest['entity']}/{manifest['project']}"
    actual_ids = {r.id for r in api.runs(project, filters={"group": manifest["group"]})}
    assert actual_ids == {entry["id"] for entry in manifest["runs"]}, actual_ids
    checks = []
    for entry in manifest["runs"]:
        run = api.run(f"{project}/{entry['id']}")
        assert run.state == "finished", (entry["model"], run.state)
        assert run.config["aggregation_updates"] == 1
        assert run.summary["import/source_rows"] == entry["history_rows"]
        expected = {v["train/update"]: v for v in entry["verification_samples"]}
        count, verified_samples = 0, []
        # scan_history reads unsampled raw rows, unlike the sampled history() API.
        for row in run.scan_history(keys=["_step", "train/update", "train/fm_loss"], page_size=10000):
            count += 1
            assert row["_step"] == row["train/update"] == count, (entry["model"], count, row)
            assert math.isfinite(row["train/fm_loss"])
            if count in expected:
                assert math.isclose(row["train/fm_loss"], expected[count]["train/fm_loss"], rel_tol=1e-9, abs_tol=1e-10)
                verified_samples.append(count)
        assert count == entry["history_rows"], (entry["model"], count, entry["history_rows"])
        assert verified_samples == sorted(expected), (verified_samples, sorted(expected))
        checks.append(dict(model=entry["model"], id=entry["id"], rows=count,
                           continuous_updates=True, source_loss_checked_at=verified_samples))
        print(f"VERIFIED {entry['model']} rows={count} source_samples={verified_samples}", flush=True)

    colors = ["#2563eb", "#d97706", "#16a34a", "#dc2626", "#9333ea", "#0891b2"]
    filters = f"Config('snapshot_utc') == '{manifest['snapshot_utc']}' and Config('aggregation_updates') == 1"

    def runset():
        return wr.Runset(
            entity=manifest["entity"], project=manifest["project"], name="Six models / original per-step values",
            filters=filters,
            run_settings={entry["id"]: wr.RunSettings(color=color) for entry, color in zip(manifest["runs"], colors)},
        )

    def panels(specs, x="train/update", range_x=(None, None)):
        return [wr.LinePlot(
            title=title, x=x, y=["train/" + metric], range_x=range_x,
            log_y=log_y, smoothing_type="none", smoothing_factor=0,
            smoothing_show_original=True, aggregate=False, max_runs_to_show=6,
            point_visualization_method="bucketing-gorilla",
            legend_position="south", title_x="Optimizer update" if x == "train/update" else "Consumed audio hours",
            layout=wr.Layout(x=(i % 2) * 12, y=(i // 2) * 8, w=12, h=8),
        ) for i, (metric, title, log_y) in enumerate(specs)]

    main_metrics = [
        ("fm_conditioned", "Conditioned CFM loss / raw per-step", True),
        ("fm_loss", "CFM loss / raw per-step (excludes semantic CE)", True),
        ("fm_dropped", "CFG dropped CFM loss (Dream uses legacy dropout)", True),
        ("condition_gap", "Dropped minus conditioned (not semantic-only contribution)", False),
        ("semantic_ce", "Semantic CE / supervised models only", True),
        ("token_accuracy", "Training masked-token accuracy / supervised models only", False),
        ("lr_acoustic", "Acoustic learning rate", False),
        ("step_seconds", "Training seconds per update", False),
    ]
    report = wr.Report(
        entity=manifest["entity"], project=manifest["project"],
        title="20k40k six models - original per-step training curves",
        description="六模型原始逐步 loss；原生 W&B 标量面板，可缩放、悬停和调整平滑。",
        width="fluid",
        blocks=[
            wr.P("每个点对应一个 optimizer update，没有预先按100步求平均。默认平滑为0；可框选放大、悬停查看、在图表设置调整平滑。全局视图由 W&B 按屏幕范围分档展示，原始逐步记录已完整保存。"),
            wr.P(f"日志快照：{manifest['snapshot_utc']}。四组已完成模型各60000步；Native/CTC见下方运行记录。当前页面不自动追踪新增训练日志。"),
            wr.H2("完整训练过程"),
            wr.PanelGrid(runsets=[runset()], panels=panels(main_metrics)),
            wr.H2("前10000步"),
            wr.PanelGrid(runsets=[runset()], panels=panels(main_metrics[:2], range_x=(0, 10000))),
            wr.H2("按累计音频时长比较"),
            wr.PanelGrid(runsets=[runset()], panels=panels(main_metrics[:2], x="train/audio_hours")),
            wr.P("可比性：旧S3/LongCat按有效帧平均，新联合模型按样本平均；Dream从90k权重热启动，其旧CFG保留noisy Mel。20k后切换退化课程。训练token accuracy不是两步生成准确率；训练loss不等价于最终WER。"),
        ],
    )
    metadata_path = args.manifest.parent / "report.json"
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        report.id = wr.Report.from_url(previous["url"]).id
    report.save()
    # Read the saved report back to verify actual panel type and source selection.
    restored = wr.Report.from_url(report.url)
    grids = [block for block in restored.blocks if isinstance(block, wr.PanelGrid)]
    assert len(grids) == 3
    assert sum(len(grid.panels) for grid in grids) == 12
    assert all(isinstance(panel, wr.LinePlot) for grid in grids for panel in grid.panels)
    assert all(panel.smoothing_factor == 0 for grid in grids for panel in grid.panels)
    assert all(manifest["snapshot_utc"] in grid.runsets[0].filters for grid in grids)
    metadata = dict(url=report.url, group=manifest["group"], snapshot_utc=manifest["snapshot_utc"],
                    verified_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    native_line_panels=12, default_smoothing=0, history_checks=checks)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
