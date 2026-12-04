# Clean-speech OmniASR-CTC 条件 + noisy-Mel CFM

用户要求的生成能力消融：只有冻结 OmniASR 的输入从 noisy speech 换成配对
clean speech。CFM 音频条件始终为 noisy Mel，目标为 clean Mel。与 canonical
noisy-CTC 配方保持相同数据、采样种子、帧预算、结构、优化器和两阶段退化策略。
这是使用 oracle clean 语义的实验，验证结果须注明条件来源。

## 配置和预算

- 根目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr`。
- 第一阶段：[配置](../configs/transfusion/ctc_clean_latent_cfm_20k40k_stage1.yaml)，
  20,000 updates，投影层/CFM LR 都为 `1e-4`，warmup 都为 5000。
- 第二阶段：[配置](../configs/transfusion/ctc_clean_latent_cfm_20k40k_stage2.yaml)，
  新增 40,000 updates，累计 60,000；两个 LR 都为 `1.5e-5`，warmup 0。
- 单节点 8 NPU，每卡 76,800 Mel frames/update，全局 614,400；动态分桶、
  最大 10 秒、单卡最多 128 条、一次 forward/backward，不做内部 microbatch 拆分。
- `cond_drop_prob=0.2`，同时置零 latent 和 noisy Mel；无 semantic CE；仅 FM loss。
- CTC 初始化：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/omniASR-CTC-300M-v2`，
  FP32、冻结、eval；最后层 1024 维 → 可训练 768 → 512 投影 → 22×1024 SenSE DiT。
  投影层和 CFM 随机初始化。Stage 2 继承 Stage 1 的模型和优化器状态。
- 数据：[Emilia OVRL>3.4 与合并噪声](../configs/data/emilia_ovrl340_noise_full.yaml)。
  退化策略为 `configs/degradation/v2_stage1_balanced.yaml` 和
  `configs/degradation/v2_stage2_hard.yaml`，seed 666。
- 当前输出：`runs/ctc_clean_latent_cfm_20k40k_8npu_20261202_tb100/stage{1,2}/`。
- 启动脚本：[train_ctc_clean_20k40k_8npu_20261202.sh](../scripts/train_ctc_clean_20k40k_8npu_20261202.sh)。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
  VC 单 task / 8 NPU / 32 CPU / 384G，自动分配节点。

## 验证与日志

- 每 10,000 累计 updates 发布固定 URGENT200 完整生成请求。
  使用 `configs/evaluation/urgent200_manifest.json` 中配对 clean/noisy 路径；
  noisy 主输入为 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
- 推理必须传 `--clean-input`，clean/noisy 使用同一时间窗口和切分位置。
  缺少 clean 或长度不匹配直接报错，不回退为 noisy CTC。
- 训练 `cfg_strength` 不适用；生成验证 `cfg_strength=0.5`、CFM 8 步、
  uniform Euler、model 权重、10 秒窗口/1 秒重叠、无输出 RMS 匹配，沿用 canonical CTC。
- 输出与指标：`stage*/validation_urgent200/update_XXXXXXXX/`，
  `metrics_summary.json` 为评分完成后的汇总；排队不表示完成。
- 按用户 2026-12-02 最新要求，本实验改为 TensorBoard 每 100 updates 记录窗口均值，
  首步和阶段末步也记录；两组 LR 和累计计数使用窗口末端实际值，第二阶段横轴接续。
  logdir 为 `stage*/tensorboard/`，不为冻结 CTC 填充 semantic CE/token accuracy。
  每步原始记录保留在 `train_rank*.jsonl`，便于排查和 URGENT200 训练窗口统计。
- 用户明确要求暂时关闭 W&B，覆盖本实验的默认日志约定；两阶段均为
  `wandb.enabled=false`、`--report-to none`。自动连续条件推理同样遵循此开关。
- 复用已验证的 TensorBoard 依赖，复制到本实验 `logging_dependencies/`；启动前
  强制检查 `SummaryWriter` 导入，缺依赖时禁止继续训练。
- 本次针对性检查：13 tests passed（clean/noisy 路由、缺失配对拒绝、分块对齐、
  帧预算/阶段衔接、验证请求及指标完整性）。计算算子沿用 canonical CTC 实现。

## 原任务（已停止）

- Parent job：`job-179622365050289902163-chenguanyu`。
- Task：`job-179622365050289902163-chenguanyu-master-0`。
- 节点：`szaic-mlops-npu-0009`，单 task 8 NPU；用户要求改日志并重跑后已删除 VC job。
  最后观察到 update 47，原输出 `runs/ctc_clean_latent_cfm_20k40k_8npu_20261202/` 保留。
- 已确认 8 个 rank 的 `TF_SETUP` 在同一 hostname：clean CTC 条件、
  每卡 76800/global 614400 帧，canonical exposure ratio=1.0。
- 首次核验已到 Stage 1 update 12。原始日志确认正常 forward/backward；
  同形状热身后约 5.2 秒/步，新形状首次出现会编译，暂不作为稳态平均速度。
- 八个 `devices_rank*.json` 均存在：CTC trainable=0，投影层 1,182,976 参数，
  acoustic 331,666,532 可训练参数，所有分支与实际输入均在各自 NPU。
- TensorBoard 已回读到 update 11，共 11 个原始 loss/FM loss/两组 LR 点；
  没有占位的 semantic CE 曲线。核验数据在 `stage1/tensorboard_verified.json`。
- Stage 1 W&B run ID `xwvfo25w`，offline/project `dream-gsr`；
  run name `ctc_clean_latent_cfm_20k40k_8npu_20261202-stage1`。
- 每阶段原始 TensorBoard logdir 为上文输出目录下的 `tensorboard/`；可通过
  [TensorBoard 展示方式](../docs/TENSORBOARD.md) 以实时正数刷新间隔查看。
  现有展示服务未重启或改动。
- 任务元信息：输出根目录 `job.json`；启动时解析的配置为
  `resolved_stage_configs.json`；源码和小型配置快照 `source_snapshot.tar.gz`。

## 稀疏日志重跑

- 从零开始，初始化、数据和训练量均沿用上文配方，不续接旧任务的 47 步。
- 已通过 clean/noisy 路由及验证检查（13 tests），两阶段 dry-run 确认
  `--report-to none`；窗口回放确认 1、100、200、末步记录及对应算术均值正确。
- 新输出根目录内保留解析配置、源码快照和日志依赖。
- Parent job：`job-179622452205508082466-chenguanyu`；task 为该 ID 加 `-master-0`。
  `szaic-mlops-npu-0009` 单 task 8 NPU，VC 状态 Running，已核验到 update 11。
  preflight 确认可见 8 NPU、TensorBoard 2.21.0、CTC clean/noisy Mel、
  `tensorboard_every=100` 和 `wandb_enabled=false`。
- 八个 rank 同一 hostname、8 份设备检查文件齐全，canonical exposure ratio=1。
  update 11 的 loss=43.31016，step=5.17 秒；这只是启动观察，不是长期速度统计。
- TensorBoard 回读确认 loss/FM 条件分项/两组 LR 均只有首步点，
  逐步 JSONL 已推进到 11，说明未继续逐步写 event；下一窗口点为 update 100。
  窗口均值通过前述回放检查，正式 100 步窗口尚未到达。
  没有生成 W&B run/目录，核验写于 `stage1/tensorboard_verified.json`。
- 当前 TensorBoard logdir：
  `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/ctc_clean_latent_cfm_20k40k_8npu_20261202_tb100/stage1/tensorboard`；
  Stage 2 使用同根目录下的 `stage2/tensorboard`。现有展示服务保持运行。
