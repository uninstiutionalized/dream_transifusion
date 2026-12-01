# Smoke/debug 临时产物清理（2026-11-06）

按用户本次明确要求，清理已经结束的 smoke、迁移启动测试、推理 debug、性能短测和
profiler 临时输出。执行时间 2026-11-06 13:43–13:46，Asia/Shanghai。

计划清理 47 个目录、13 个零散文件；实际完成 **46 个目录、13 个零散文件**，
移除文件的去重磁盘块约 **37.31 GiB**（40,062,009,344 bytes，不重复计算 hardlink）。
其中包含 smoke checkpoint、测试 WAV、日志、TensorBoard/W&B 临时记录和 profiler trace。
未提交新训练或评测，也未停止现有任务。

## 清理范围

| 类型 | 已完成的范围 |
| --- | --- |
| 单卡/DDP 迁移训练 smoke | `tmp/ascend-training-*` 共 14 个目录，配置仅 1–2 updates；包括真实清单启动测试，不是正式长训 |
| CFM 短测 | LongCat 单步 smoke、6-update 两阶段速度测试、关闭 activation checkpointing 的失败 A/B，以及旧 `cfm_timing_*` / S3 量化计时目录 |
| Dream 性能调试 | 独立 `fast10s_audit*`、`fast10s_current*`、`dynamic10s_bench*` 目录及 trace |
| 推理/指标 smoke | 旧 `debug_infer_*`、SenSE 87.5k 单条 smoke、S3/WavTokenizer 评测 smoke、说话人相似度 smoke |
| 其他临时产物 | 项目根和两份旧路径备份内的 `_smoke_aatc_delta_cacc`，启动检查日志、前端 benchmark JSON；无 checkpoint 的旧 Dream 失败初始化目录与空的 frameequiv 输出目录 |

完整逐路径清单、删除状态、删除前文件数及必要的小型 JSON 汇总见
[机器可读清单](SMOKE_CLEANUP_20261106.json)。其中 `retained_summaries` 保存历史结果内容，
内部 checkpoint/output 路径是删除前的溯源信息，不代表文件当前仍存在。
此前 Qwen3-0.6B 的约 11 GB 清理另记于[近期实验总览](RECENT_EXPERIMENTS_OVERVIEW_20261106.md)，
不计入本页的 37.31 GiB。

## 尚未删除的一个目录

`runs/debug_dlm_latent_frameequiv_19200_20261020/` 仍包含：

- `launch.sh`
- `launch.log`

两文件逻辑大小合计 12,579 bytes，分配文件块约 16 KiB。目录所有者为 `guxiaoyu`
（UID 10765）；当前账号 `chenguanyu`（UID 10766）。`getfacl` 显示其 group 条目为
`r-x`，当前账号不能在目录内 unlink。实际删除返回 `PermissionError: [Errno 13]`。
免密 sudo 不可用；Docker exec 使用当前账号身份，未取得该目录写权限。
需要目录所有者或管理员处理，本次没有移动或隐藏该目录，也未把它记作删除成功。

## 依赖与保留项核对

- 删除前核对了本地项目进程的命令、工作目录及文件描述符；未发现清理目标被使用。
  同时检查了 `runs/`、`tmp/`、`outputs/` 的浅层软链接，没有发现外部链接指向本批目标。
- VC 查询确认正式 LongCat job `job-179380328996308815712-chenguanyu` 为 Running，
  节点 `szaic-mlops-npu-0008`、单 task 8 NPU；其独立 smoke job
  `job-179380309160661291349-chenguanyu` 为 Completed。
- 保留本地 Dream 联合训练输出、90k 初始化 checkpoint、LongCat 正式输出和模型发布权重。
  保留 CFM/SenSE 正式训练、完整 URGENT 推理/指标、历史语义模型训练、CodeSwitch 音频与试听样例。
- 保留 `bigvgan_codeswitch_compare_20261104`、`bigvgan_npu_padding_diag_20261104`，
  以及正式联合训练内部的 `initialization_audit`，作为正确性证据。
- 保留源代码、配置、测试脚本、数据清单、duration index、packed 音频路径索引和路径迁移备份主体。
  旧的 `_38400f` Dream 运行曾进行数千步训练，也保留，不当作 smoke 删除。

清理后确认所有清单内标记为 deleted 的路径已不存在，保护路径仍存在；Dream 联合训练
和 LongCat 的逐步日志继续更新，分别观察到 update 554 和 34,097。
旧测速文档中的统计结论继续保留，其原始临时路径应按本清理记录理解。
