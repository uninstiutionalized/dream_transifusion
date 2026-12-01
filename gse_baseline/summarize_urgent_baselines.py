"""Export the verified URGENT baseline metrics, keeping missing scores blank."""
import csv
import io
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent / "runs/gse_baseline_urgent"
MODELS = [
    ("GAP-URGENet", "gap_urgenet_urgent2026/full_npu1", "eval_ascend"),
    ("BSRNN-Flow", "bsrnn_flow_urgent2026/corrected_full_npu7", "eval_ascend"),
    ("Metis-SE", "metis_se_urgent2026/full_npu0", "eval_ascend"),
    ("Real-time RE-USE", "realtime_reuse", "eval_ascend"),
    ("SEMamba", "semamba", "eval_ascend_npu2_generic"),
    ("NVIDIA RE-USE", "reuse_full_8k_b4_20261126", "eval_ascend"),
    ("RT-SEMamba KD1 (2 s chunks)", "rt_semamba_kd1_urgent2026", "eval_ascend"),
    ("RT-SEMamba KD8 (2 s chunks)", "rt_semamba_kd8_urgent2026", "eval_ascend"),
    ("TIMUSE paper CFM FT9k + Clean GT S3 (oracle, corrected gain)", "timuse_paper_ft9k_clean_s3_raw_gain_20261129", "eval_ascend"),
]
KEYS = ["SIG", "BAK", "OVRL", "P808", "UTMOS", "NISQA_MOS", "CAcc", "WER", "CER"]


def summarize():
    expected = {f"fileid_{i}" for i in range(1, 1024)}
    results = []
    for name, rel, asr_dir in MODELS:
        output = BASE / rel
        scores, sources = {}, []
        for metric in ("_dnsmos", "_utmos", "_nisqa"):
            path = output / "eval_ascend" / (metric + ".json")
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            with path.with_suffix(".csv").open() as handle:
                rows = [r for r in csv.DictReader(handle) if r["filename"] != "Average"]
            if len(rows) != 1023 or {Path(r["filename"]).stem for r in rows} != expected:
                raise ValueError(f"Incomplete quality results: {path}")
            if not all(math.isfinite(float(v)) for r in rows for k,v in r.items() if k != "filename"):
                raise ValueError(f"Nonfinite results: {path}")
            scores.update(data)
            sources.append(str(path))
        path = output / asr_dir / "urgent2026/urgent2026_metrics.json"
        if path.exists():
            try:
                data = json.loads(path.read_text())
            except json.JSONDecodeError:
                data = {}
            if data:
                if data["num_utterances"] != 1023:
                    raise ValueError(f"Incomplete ASR results: {path}")
                scores.update({k:data[k] for k in ("CAcc", "WER", "CER")})
                sources.append(str(path))
        done = all(k in scores for k in KEYS)
        results.append(dict(model=name, status="complete" if done else "pending", scores=scores,
                            metric_files=sources, output=str(output)))
    value = dict(dataset="URGENT2026 track1 nonblind", expected=1023, results=results,
                 definition="DNSMOS/UTMOS/NISQA means; OWSM v3.1 EBF beam=5; CAcc=1-CER")
    target = BASE / "all_baseline_metrics.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(target)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["model", "status"] + KEYS)
    writer.writeheader()
    for result in results:
        writer.writerow({"model":result["model"], "status":result["status"], **{k:result["scores"].get(k, "") for k in KEYS}})
    (BASE / "all_baseline_metrics.csv").write_text(buffer.getvalue())
    lines = ["# URGENT2026 baseline metrics", "", "每个已填指标均验证了 1023 条；空白指标尚未完成。CAcc=1−CER。", "",
             "| Model | Status | " + " | ".join(KEYS) + " |", "|" + "---|" * (len(KEYS) + 2)]
    for result in results:
        values = [format(result["scores"][k], ".4f" if k in ("CAcc", "WER", "CER") else ".3f") if k in result["scores"] else "待完成" for k in KEYS]
        lines.append("| " + " | ".join([result["model"], result["status"]] + values) + " |")
    lines += ["", "RT-SEMamba 本次使用 2 秒独立切块、200 samples 重叠、16 kHz 输出；不是上游 stateful streaming。",
              "TIMUSE FT9k + Clean GT S3 使用干净参考提供 oracle token；应与仅输入 noisy 的系统区分。",
              "Clean GT 主结果改用保留 noisy 原始幅度的修复版；旧 peak-normalized 结果保留在 timuse_paper_ft9k_clean_s3_20261129，不能作为修复后的指标。",
              "每项指标的绝对路径见同目录 all_baseline_metrics.json；逐条质量与 ASR 结果保留在各输出目录。", ""]
    (BASE / "all_baseline_metrics.md").write_text("\n".join(lines))
    return value


if __name__ == "__main__":
    summarize()
