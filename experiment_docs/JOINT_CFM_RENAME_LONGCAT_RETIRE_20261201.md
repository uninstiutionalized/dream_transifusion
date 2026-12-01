# 共享CFM包改名与LongCat rate-matched退役

用户在2026-12-01明确要求改掉`enhance_transfusion/`的误导性名称，并删除LongCat rate-matched实验。

## 代码调整

- 14个Python模块迁至`enhance_joint_cfm/`；训练、推理、模型导入、测试、源码快照脚本和文档引用同步更新。
- 旧`enhance_transfusion`为相对符号链接，指向同一套实现，以兼容正在运行的消费者、历史命令及pickle引用。
- 模型计算、参数键、checkpoint格式和既有配置继承保持原样；Native/CTC配置仍位于`configs/transfusion/`。
- 当前目录入口见[CODE_LAYOUT.md](../docs/CODE_LAYOUT.md)。

## 删除范围

以下路径均相对项目根目录`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr`：

- 专属配置：`configs/sense_cfm_ascend/emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu.yaml`。
- 训练目录及checkpoint：`runs/cfm_emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu_20261119`，含其URGENT200补测产物。
- Dream token推理：`runs/inference_urgent26_nonblind_cfm_longcat_rate_matched_22layer_10s_60k_20261123`。
- clean GT token推理：`runs/inference_urgent26_nonblind_gt_longcat_rate_matched_22layer_10s_60k_20261123`。
- `runs/tensorboard_recent_20261129/{tensorboard_compact_100,tensorboard_compact_100_v2,tensorboard_per_step}/LongCat_rate_matched_4NPU`及`runs/urgent200_validation/tensorboard/`中的对应曲线。
- 活动补测、比较和TensorBoard导出脚本中的该实验条目。

训练目录删除前约31GiB，两组推理分别379MiB和750MiB。保留两篇已标记退役的历史指标文档，以及小型删除清单`runs/urgent200_validation/rate_matched_retirement.json`；清单内保存先前完成的10k/20k/30k补测汇总及取消记录。共享数据、LongCat tokenizer、其余模型和通用对齐算子保留。

## 任务处理

- 该实验原本使用4卡按20k＋40k训练（累计60k）；补测采用单卡batch1、CFM8、CFG0.5。已终止本地6号卡上该实验40k补测容器`a2be21e2c1db`，6个10k间隔请求全部取消。
- 取消索引保留，防止旧消费者访问缓存文件名时报错；新增worker取消检查，显式重试也不会重建已删除实验。状态脚本将取消项单列，不计为失败。
- 恢复6号卡消费者，PID由1321080替换为2134132，继续原队列的Native 50k；4/5号卡原消费者未中断。主机`szaic-hpc-debug-0003`，未提交VC任务。
- 恢复请求checkpoint：`runs/native_latent_cfm_joint_20k40k/stage2/model_50000.pt`；输出：同目录`validation_urgent200/update_00050000/`。固定URGENT200数据，单卡batch1，Native2步、CFM8步、10秒窗/1秒重叠、CFG0.5（命令行传入）；推理的学习率、warmup和随机cond_drop_prob不适用。
- 推理镜像为`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`，后续评分继续使用原请求的eval-v2及ESPnet镜像。消费者记录见`runs/urgent200_validation/workers.json`。
- 当前补测清单为5组、36个checkpoint；清理后核验19个完成、3个运行、14个排队，无失败。6007 TensorBoard API已确认不再出现rate-matched训练或验证曲线。

## 验证

语法解析202个Python文件通过，新旧包路径解析到同一份源码。CFM镜像中37项回归测试35项通过；另新增取消请求测试1项通过，共36项通过。

剩余2项失败为`test_transfusion_batching.py`中的4卡与8卡等量batch断言。`batching.py`与HEAD逐字节一致，原HEAD测试用旧导入路径也复现相同2项失败；属于已有采样实现与旧测试期望不一致。本次不修改采样行为来消除与改名无关的失败。

该整理随后纳入2026-12-01的GitHub主分支同步，代码、数据说明和验证范围见[同步记录](GITHUB_STRUCTURE_SYNC_20261201.md)。
