# TensorBoard recent 20k＋40k comparison

本次重启后的 TensorBoard 展示六组训练曲线：S3、LongCat official、LongCat rate-matched、Dream7B joint，以及当前 Native Audio DLM＋CFM、冻结 OmniASR CTC＋CFM。为了保持页面轻量，展示目录按每 100 个 optimizer update 保留一个真实 step；原始 event 和 JSONL 没有改动。

- 展示目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/tensorboard_recent_20261129/tensorboard_compact_100_v2`
- 6006：`http://127.0.0.1:6006/#scalars`，`scalars=2000`
- 6007：`http://127.0.0.1:6007/#scalars`，`scalars=100000`
- 服务 PID：6006 为 `3698621`，6007 为 `3698775`
- `reload_interval=30`；当前曲线是重启时的轻量快照，不会自动把正在增长的 JSONL 重新导出。当前快照末步：Native `51421`，CTC `55294`；四个已完成基线均为 `60000`。

进入 Scalars 后选择 `Step` 横轴，平滑设为 0。优先查看 `train/fm_conditioned`、`train/fm_loss`、`train/fm_dropped`、`train/lr_acoustic` 和 `train/step_seconds`；Native 另外有 `train/semantic_ce`、`train/token_accuracy`，CTC 不填语义占位指标。CTC 二阶段缺少原生 event，展示曲线由 `stage2/train_rank0.jsonl` 导出，来源记录在 `runs/tensorboard_recent_20261129/ctc_stage2_export.json`。
