# TensorBoard 记录与查看

2026-12-04已将[可下载的精简快照](../experiment_docs/tensorboard_snapshot_20261204/README.md)
纳入Git仓库：7组模型的每100步训练loss原始值，以及38个完成的URGENT200验证点
（CAcc/WER/CER、DNSMOS、NISQA），合计约1.17 MB。该目录可直接作为TensorBoard logdir，
不需要本地训练权重或原始runs；具体启动命令、截止步数和数据量差异见快照说明。

2026-12-02 用户要求本次 clean-CTC + noisy-Mel CFM 重跑采用稀疏记录并暂时关闭 W&B：
`runtime.tensorboard_every=100`，loss 每 100 个 updates 写窗口算术均值，
另保留首步和末步；学习率与累计计数写窗口末端值，每步原始 JSONL 继续保留。
该实验不适用下文旧的逐步 event/W&B 默认要求，详见
[实验记录](../experiment_docs/CTC_CLEAN_LATENT_CFM_20261202.md)。

2026-12-01起新增[固定URGENT200真实生成验证](URGENT200_VALIDATION.md)。每10000个累计update的DNSMOS、NISQA、CAcc/WER/CER写入`valid_urgent200/*`；当前五组补测的统一实时event目录为`runs/urgent200_validation/tensorboard/`，不是旧loss快照。LongCat rate-matched已按用户要求移除。横轴选Step，刷新间隔设30秒。

2026-11-24 用户确认以下方式可以访问，后续训练曲线优先按此方式展示：
**原生 TensorBoard，服务器监听 `127.0.0.1:6006`，客户端通过 VS Code/SSH 转发端口。**
所有新训练和续训必须生成 TensorBoard event 文件，同时保留 W&B；项目约束见
[AGENTS.md](../AGENTS.md)。

## 必须保留的训练记录

- 日志写入 `<训练输出目录>/tensorboard/`，分阶段训练可分别写入 `stage*/tensorboard/`。
- 每次 optimizer update 记录原始 loss 和各参数组学习率；CFM、semantic CE、token accuracy 等按实际分支记录，条件保留/丢弃 loss 在适用时分别记录。冻结分支或不存在的损失不填占位零值。
- `global_step` 使用实际累计 update：20k＋40k 对应累计 1–60000，续训接续原步数。由主进程写入并定期 flush，保留原始 event 和 JSONL。
- 正式启动前验证 `from torch.utils.tensorboard import SummaryWriter` 能成功导入；缺少依赖时安装兼容版本，不允许静默关闭记录。启动后读取 event，确认 loss、学习率非空且步数推进。
- 在实验文档登记日志绝对路径、查看方式、核验步数，说明展示的是实时日志还是快照。跨模型统一 tag 时另建展示目录，不覆盖原始日志；页面平滑不能替代逐步原始记录。

## 已确认可访问的方式

服务位于调试节点 `szaic-hpc-debug-0003`。在连接该节点的 VS Code 中打开“端口 / Ports”，
转发远端端口 **6006**，浏览器打开 <http://127.0.0.1:6006/#scalars>。
如果 VS Code 分配了其他本地端口，使用其显示的转发地址。

日常使用 **6006**：每条曲线最多返回 **2000 个采样点**，保留采样位置的真实 step 和原始值。
需要逐步查值时，另转发 **6007**，打开 <http://127.0.0.1:6007/#scalars>，
该入口保留完整曲线。缩放 6006 的采样曲线不会自动补齐未返回的步骤；完整入口仍可能较慢。
两者读取同一份完整 event 文件，页面采样不改动原始训练记录。

2026-11-24 六组加载完毕后的服务器本机复测：采样视图单条 loss 曲线约 **0.10 秒**，
完整 60000 步曲线约 **3 秒**；S3 曲线未压缩响应从约 **2.9 MB** 降至 **97 KB**。
六组各 2000 个采样点均已与完整入口的对应原始值核对。此耗时为绕过代理的服务端 HTTP 测量，
不包含客户端端口转发和浏览器绘图时间。详细结果见
[实验记录](../experiment_docs/TRAINING_COMPARISON_20K40K_20261124.md)。

也可以在自己的电脑执行：

```bash
ssh -N -L 6006:127.0.0.1:6006 -L 6007:127.0.0.1:6007 YOUR_SSH_HOST
```

`YOUR_SSH_HOST` 替换为连接上述调试节点的 SSH 别名；保持 SSH 连接运行，再打开同一浏览器地址。
本次采用端口转发访问，不依赖客户端能直接访问节点内网 IP。

在 **Scalars** 页左侧选择实验，横轴选择 **Step**；本次对比优先看
`train/fm_conditioned` 和 `train/fm_loss`。**Smoothing = 0** 显示返回点的原始值，
之后可拖动平滑滑块、缩放曲线并悬停查看具体步骤。

## 服务启动命令

本次可用环境为已有 Docker 容器 `083cf2898af1`，使用 host 网络、TensorBoard 2.21.0。
容器中用 `python -m tensorboard.main` 启动；宿主机曾出现 protobuf 依赖导入错误，
因此复用这个已验证环境。以下是当前服务的启动命令，服务运行时无需重复执行：

```bash
docker exec 083cf2898af1 python -m tensorboard.main \
  --logdir /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/training_comparison_20k40k_20261124/tensorboard_per_step \
  --host 127.0.0.1 \
  --port 6006 \
  --samples_per_plugin scalars=2000 \
  --load_fast=false \
  --reload_interval 0
```

完整逐步服务使用同一命令，将 `--port` 改为 `6007`、`--samples_per_plugin` 改为
`scalars=100000`。本次两项服务均已启动，参数和 PID 分别保存在比较目录的
`tensorboard_server.json`、`tensorboard_full_server.json`。

后续实验将 `--logdir` 换成对应 event 目录或多个实验的共同日志父目录；容器重建后核实容器 ID、
共享路径及网络配置。上面的 `--reload_interval 0` 仅适用于不再变化的快照，只加载一次；
实时查看须直接指向训练持续写入的原始 event 目录，并设为正数刷新间隔，例如 `15`。
已有 `16006` 端口服务展示旧 CFM/Bridge，不是这次六模型对比。

**TensorBoard 2.21 的 Scalars 插件中，`scalars=0` 会返回零个点，不能表示“不采样”。**
默认采样视图使用 `2000`；完整入口使用 `100000`，足以覆盖各模型最多 60000 步，
更长训练需相应提高完整入口的正数上限。
首次载入全部 event 可能需要数分钟。若页面为空，检查 event 是否包含标量、服务日志、
采样上限及端口转发，不把“页面能打开”当作曲线已成功读取。

## 本次六模型展示是快照

目录为上述 `tensorboard_per_step`，导出时刻 **2026-11-24 13:49:37 UTC**。
六模型共 **253905** 条逐步记录，已逐条回读验证，并确认页面 Scalars 接口返回完整步数。
原始训练已有 TensorBoard；此次额外导出是为了统一不同实现的指标名。

这是导出快照，不自动追加后续训练；本次已关闭重复扫描，即使开启刷新也不会自动更新快照内容。
event 的 Wall time 是导出时间，比较训练进度应使用 **Step**。
具体模型、原始日志来源、服务元数据和核验结果见
[六模型训练曲线记录](../experiment_docs/TRAINING_COMPARISON_20K40K_20261124.md)。

需要更新六模型快照时，运行已有导出脚本并指定一个新的输出目录：

```bash
docker exec -w /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr \
  083cf2898af1 python scripts/export_20k40k_tensorboard.py \
  --output runs/NEW_UNIQUE_COMPARISON/tensorboard_per_step
```

将 `NEW_UNIQUE_COMPARISON` 替换为本次唯一目录名。脚本要求输出目录为空，先在节点本地磁盘
生成并验证 event，再复制到共享目录；随后将展示服务指向新目录，并更新实验文档的快照时间。
