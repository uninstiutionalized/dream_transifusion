# 六套 20k＋40k 模型的统一训练曲线

本次只汇总已有日志和已有 URGENT 指标，不启动训练、推理或新评测，不修改正在运行的任务。
输出：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/training_comparison_20k40k_20261124/`。

- [交互页面](../runs/training_comparison_20k40k_20261124/comparison.html)：六模型叠加，可切换全部步数、前 10k 步和累计音频小时。
- [曲线图](../runs/training_comparison_20k40k_20261124/comparison.png)。
- [结构化曲线、来源和评测](../runs/training_comparison_20k40k_20261124/comparison.json)、[CSV](../runs/training_comparison_20k40k_20261124/curves.csv)。
- 生成脚本：[`scripts/compare_20k40k_training.py`](../scripts/compare_20k40k_training.py)。
- **TensorBoard：转发服务器6006端口后访问 <http://127.0.0.1:6006/#scalars>**，日志见下方TensorBoard章节。
- [W&B逐步交互曲线](https://wandb.ai/cgy123456kl-nvidia/dream-gsr/reports/20k40k-six-models---original-per-step-training-curves--VmlldzoxODM1ODQ2OA==)：六模型原生 W&B LinePlot。
- [W&B 100步均值概览（旧）](https://wandb.ai/cgy123456kl-nvidia/dream-gsr/runs/31vxfr14)：自定义表格曲线，不包含原始逐步 history。
- 快照时间：2026-11-24 11:48:56 UTC。运行中日志逐文件截取，因此各模型读取时刻略有不同。

## TensorBoard 查看

用户已确认端口转发后的原生 TensorBoard 可以访问。后续统一按
[TensorBoard 使用说明](../docs/TENSORBOARD.md)记录和展示；新训练及续训必须保留逐步 event。

六组原始训练均已写TensorBoard event文件：三组独立CFM位于训练目录的`tensorboard/`，
Dream/Native/CTC位于`stage*/tensorboard/`。由于旧CFM与联合模型的tag不同，另外导出
统一tag的六模型逐步曲线；原始日志及训练任务保持不变。

统一日志目录：
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/training_comparison_20k40k_20261124/tensorboard_per_step`。

本地TensorBoard已使用容器`083cf2898af1`启动：**服务器的`127.0.0.1:6006`为2000点采样视图，
`127.0.0.1:6007`为完整逐步视图**。
客户端需要在连接该调试节点的VS Code“端口”面板转发远端`6006`，随后打开
<http://127.0.0.1:6006/>。也可以在自己的电脑执行：

```bash
ssh -N -L 6006:127.0.0.1:6006 -L 6007:127.0.0.1:6007 YOUR_SSH_HOST
```

`YOUR_SSH_HOST`替换为平时连接`szaic-hpc-debug-0003`使用的SSH别名。
节点已有的`16006`为旧CFM/Bridge对比服务，未修改；本次六模型默认使用`6006`。
服务命令、PID和日志分别记录在
[`tensorboard_server.json`](../runs/training_comparison_20k40k_20261124/tensorboard_server.json)、
[`tensorboard_server.log`](../runs/training_comparison_20k40k_20261124/tensorboard_server.log)。
完整入口的命令和日志分别为
[`tensorboard_full_server.json`](../runs/training_comparison_20k40k_20261124/tensorboard_full_server.json)、
[`tensorboard_full_server.log`](../runs/training_comparison_20k40k_20261124/tensorboard_full_server.log)。

在**Scalars**中选择`train/fm_conditioned`或`train/fm_loss`，横轴选**Step**，左侧勾选模型；
平滑由TensorBoard的Smoothing滑块调整，0表示返回点的原始值。默认服务使用
`--samples_per_plugin scalars=2000`；完整入口使用`scalars=100000`覆盖每组最多60000步，
无100步预聚合。页面采样不修改event；采样页缩放不会自动补齐全部步骤，逐步查值需使用6007。
快照服务均使用`--reload_interval 0`，只加载一次。注意TensorBoard2.21的Scalars插件将采样参数为0解释为
返回零个点，不能用0表达“不采样”。语义CE/accuracy只显示有对应监督的模型。

导出脚本：[`export_20k40k_tensorboard.py`](../scripts/export_20k40k_tensorboard.py)。
从JSONL按实际update去重、统一指标名，再逐条回读event验证所有tag和数值（TensorBoard
simple_value为float32，容差1e-6）。先在节点本地磁盘生成，再复制完整文件到共享目录，
避免纯Python GFile每条append重开NFS文件。原始event文件未覆盖。
这是导出时的快照，不会自动汇入后续训练；event的Wall时间为导出时间，应使用Step横轴。
本次导出快照为2026-11-24 13:49:37 UTC：四组完成模型各60000步，Native8235步、CTC5670步，
共253905条逐步记录，所有导出event均已逐条回读核验。
TensorBoard HTTP首页和Scalars接口已验证，六组页面返回完整逐步loss；首次解析全部event
约需数分钟。接口核验记录：
[`tensorboard_verified.json`](../runs/training_comparison_20k40k_20261124/tensorboard_verified.json)。
精确快照时间、来源和每组末步见
[`tensorboard_per_step/manifest.json`](../runs/training_comparison_20k40k_20261124/tensorboard_per_step/manifest.json)。

### 采样视图响应速度核验（2026-11-24）

用户同意日常页面改为每曲线最多2000点，完整逐步查看另保留入口。两项服务均在上述容器内
通过CPU运行，无新训练/推理任务；读取同一份13:49:37 UTC快照，采样不改写event。
6006为采样入口，6007为完整入口；静态快照均使用`--reload_interval 0`，只加载一次。

15:05:33 UTC核验完成：六组完整FM曲线仍有253905步，步号连续；采样入口每组2000点，
共12000个点的step、wall time及loss逐条与完整入口相等，各组末步均保留。
以下为两项服务全部加载完毕后、同次服务器loopback HTTP测量，显式绕过代理：

| 请求 | 6006采样视图 | 6007完整视图 |
|---|---:|---:|
| 六组曲线列表 | 0.098秒 | 2.101秒 |
| S3 FM曲线 | 0.105秒 / 2000点 | 3.185秒 / 60000点 |
| 四组60000步模型的单条FM曲线范围 | 0.095–0.105秒 | 2.998–3.189秒 |
| S3响应大小，未压缩 | 96892字节 | 2908387字节 |

采样列表和S3曲线各重复三次，耗时均在0.096–0.106秒。实际浏览器体验还取决于客户端
转发和绘图；这里不把服务端耗时当作完整页面加载时间。启动时仍需解析完整event，
因此首次加载需数分钟；之后列表和曲线读取明显减轻。
此前卡顿诊断测到列表35秒、部分曲线最高28秒，包含当时排队/负载影响，不用于计算严格加速比。

原始测量：
[`tensorboard_latency_before.json`](../runs/training_comparison_20k40k_20261124/tensorboard_latency_before.json)、
[`tensorboard_latency_after.json`](../runs/training_comparison_20k40k_20261124/tensorboard_latency_after.json)。

## 原始逐步 W&B 曲线

用户需要像 TensorBoard 一样缩放查看每一步 loss。原先 `31vxfr14` 每100步聚合为一个
表格点，再用自定义图表显示，不适合此用途。新增六个原生 scalar-history run，按实际
optimizer update 写入，不预先求均值。每个模型使用相同的 `train/*` 指标名，
`train/update` 为横轴；平滑由页面控制。原始训练进程及其日志没有修改。

本次逐步快照时间：**2026-11-24 12:51:17 UTC**，与旧汇总图快照分开记录。
Group：`20k40k-per-step-2026-11-24T125117+0000`。
元数据：[`per_step/import_manifest.json`](../runs/training_comparison_20k40k_20261124/per_step/import_manifest.json)。
报告：[六模型原始逐步训练曲线](https://wandb.ai/cgy123456kl-nvidia/dream-gsr/reports/20k40k-six-models---original-per-step-training-curves--VmlldzoxODM1ODQ2OA==)。
共12个原生LinePlot面板，包含全程、前10k放大和累计音频时长横轴；默认平滑0。

| 模型 | 原始记录步数 | W&B run |
|---|---:|---|
| S3 clean | 60000 | [86ab71e6](https://wandb.ai/cgy123456kl-nvidia/dream-gsr/runs/86ab71e6) |
| LongCat official | 60000 | [28ecdda0](https://wandb.ai/cgy123456kl-nvidia/dream-gsr/runs/28ecdda0) |
| LongCat rate-matched | 60000 | [b23ae474](https://wandb.ai/cgy123456kl-nvidia/dream-gsr/runs/b23ae474) |
| Dream-7B joint | 60000 | [93c58e1e](https://wandb.ai/cgy123456kl-nvidia/dream-gsr/runs/93c58e1e) |
| Native DLM＋原始 CFM | 7845 | [f1f66ba4](https://wandb.ai/cgy123456kl-nvidia/dream-gsr/runs/f1f66ba4) |
| 冻结 CTC＋CFM | 4662 | [423ae84b](https://wandb.ai/cgy123456kl-nvidia/dream-gsr/runs/423ae84b) |

共252507条原始训练记录；Dream重复update仍按最后一次日志去重。CFM loss不混入语义CE，
CTC不记录占位的零CE/零token accuracy。保留最终已有评测在各run的`existing_eval/*` summary。
W&B全范围视图仍会按屏幕范围分档显示，但后台保留逐步数据，局部查看不再受100步聚合限制。
这仍是快照，不自动上传后续新增步骤。

云端核验于2026-11-24 12:58:16 UTC完成：使用未采样的`scan_history`读取全部252507条，
逐条确认`_step == train/update`且从1连续到快照末步、loss为有限值；另将1、1000、10000、
20000、20001、末步（存在时）的原始loss与本地对应值逐一核对。回读已保存报告，确认12个
面板均为原生LinePlot、平滑0且runset筛选为本次六模型快照。
核验记录：[`per_step/report.json`](../runs/training_comparison_20k40k_20261124/per_step/report.json)。

脚本：[`import_20k40k_wandb_scalars.py`](../scripts/import_20k40k_wandb_scalars.py)
负责原始日志导入；[`publish_20k40k_wandb_report.py`](../scripts/publish_20k40k_wandb_report.py)
负责云端逐步核验和原生图表创建。报告依赖`wandb-workspaces 0.4.13`仅安装在容器
`/tmp/dream-gsr-report-deps`，通过该命令的`PYTHONPATH`使用，不修改训练环境。

## 本地展示服务

按用户要求在 `szaic-hpc-debug-0003` 启动本地交互页面：
**<http://10.212.9.84:16007/>**。服务监听 `0.0.0.0:16007`，PID `358992`；
服务根目录仅为上述比较结果目录，入口 `index.html` 指向 `comparison.html`。
服务状态与日志保存在该目录的 `server.json`、`server.log`。
已确认 localhost 和节点 IP 两个入口均返回 HTTP 200，包含六模型图表和交互控件。

这是本地 Plotly 交互曲线页面，未部署 W&B Server。页面支持图例筛选模型、
前10k步放大、完整步数及累计音频时长对比。启动时重新汇总最新日志；
页面、下方表格和在线 W&B `31vxfr14` 使用同一快照；`arzsa5au` 是首次离线快照。
本地服务展示静态快照，不自动刷新训练日志。若客户端无法直达节点内网，
可在 VS Code 的 Ports 面板转发远端 `16007`，再访问本机转发地址。

## W&B 状态

已上传包含六模型叠加曲线的 W&B 对比 run，entity `cgy123456kl-nvidia`，project
`dream-gsr`，run ID `31vxfr14`（首次离线快照为 `arzsa5au`）。
在线地址：<https://wandb.ai/cgy123456kl-nvidia/dream-gsr/runs/31vxfr14>。
先以 **offline** 生成，再通过代理执行 `wandb sync` 上传，云端状态为 `finished`。
18 个曲线面板分别按 update / audio_hours 展示
CFM loss、有条件/丢条件 loss、条件差值、语义 CE、训练 token accuracy、学习率和
训练固定样本诊断；另有训练汇总表、7 行已有 URGENT 评测表及总览图片。

云端核验（2026-11-24 12:15:29 UTC）：18 个自定义图表配置、20 个非空表文件、
六模型 summary 步数均一致；回下载有条件 FM 曲线表、六模型训练汇总表和7行评测表，
SHA256 与本地逐一相同。核验记录：
[`wandb_verified.json`](../runs/training_comparison_20k40k_20261124/wandb_verified.json)。
这是指定时间的日志快照，不是正在运行任务的实时 W&B 流。

离线目录：
`runs/training_comparison_20k40k_20261124/wandb/offline-run-20261124_194925-31vxfr14`。
2026-11-24 用户提供 API key 后，容器 `083cf2898af1` 中 W&B SDK 0.30.0
通过代理执行 `login(... verify=True)` 成功，已确认账号/entity。key 通过隐藏输入读取，
仅由 SDK 保存到用户 home 的 `.netrc`，没有写入项目代码、命令行参数或本文档。

宿主机和容器的匿名 GET、宿主机 GraphQL POST、带 key 的 SDK 验证均得到相同
403；HTTP/1.1 复核也是403，响应 `content-type: text/html; charset=UTF-8`、
`via: 1.1 google`。相同环境访问 `https://wandb.ai` 网页返回200。
上述403出现在**直连 API** 时；后续定位到本机已有代理，通过代理的 GraphQL POST
返回 HTTP200，SDK 鉴权及同步均成功。原阻塞点为直连网络出口，不是 key 错误。
宿主机使用 `http://127.0.0.1:7890`，容器通过 `http://10.212.9.84:7890` 访问宿主代理。
代理只设置在本次登录、上传和核验命令中，没有更改全局环境或正在运行的训练。

后续同步命令（SDK 已保存凭据，无需再次提供 key）：

```bash
docker exec \
  -e HTTP_PROXY=http://10.212.9.84:7890 \
  -e HTTPS_PROXY=http://10.212.9.84:7890 \
  -e NO_PROXY=localhost,127.0.0.1,::1 \
  083cf2898af1 wandb sync \
  --entity cgy123456kl-nvidia --project dream-gsr \
  /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/training_comparison_20k40k_20261124/wandb/offline-run-20261124_194925-31vxfr14
```

汇总在已有本地 CFM 容器 `083cf2898af1` 内使用 CPU 执行，不占 NPU；无 VC job。
Plotly 安装在容器独立目录 `/tmp/dream-gsr-curve-deps`，没有改动训练依赖。

## 来源与进度

以下目录均位于项目的 `runs/`，均为最长 10s、20k＋40k（累计60k）模型。
前三项读取 `metrics.jsonl`，后三项读取 `stage*/train_rank0.jsonl`。

| 模型 | 训练目录 | 日志 update | 累计音频小时 | 单卡帧预算 / 卡数 |
|---|---|---:|---:|---|
| S3 clean | `cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111` | 60000 | 101662.16 | 76800 / 8 |
| LongCat official clean | `cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111` | 60000 | 101662.16 | 76800 / 8 |
| LongCat rate-matched clean | `cfm_emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu_20261119` | 60000 | 51215.80 | 76800 / 4 |
| Dream-7B 联合训练 | `transfusion_dream7b_joint_from90k_20k40k_20261106` | 60000 | 24871.60 | 19200 / 先8后6 |
| Native DLM＋原始 CFM | `native_latent_cfm_joint_20k40k` | 7436 | 6576.82 | 38400 / 8 |
| 冻结 OmniASR CTC＋CFM | `ctc_latent_cfm_20k40k_restart_20261124` | 3589 | 3174.33 | 38400 / 8 |

已删除的 S3 28层/30s 模型、已废弃的 Native 模型、CFM-only 和 40k＋80k noisy
LongCat 均未加入。配置使用各训练目录保存的 `resolved_config.yaml` 或
`stage*/config.json`；已完成四项均有 `model_60000.pt`（Dream 位于 `stage2/`）。

每条源日志记录读取的字节数和 SHA256；忽略可能正在写入的不完整尾行，内部 JSON
错误直接报错。Dream 续训产生的1748条重复 update 保留最后一次记录；核验六模型
update 连续、累计音频量严格递增。曲线为每100步算术平均，不跨 stage 聚合。
固定样本诊断从 TensorBoard 读取，并核验采用的 TFRecord 校验和。

## 可比性与前期判断

- CFM 主图不含语义 CE。S3/LongCat 使用有效帧平均，新联合模型使用样本平均，
  跨实现的 loss 绝对值不能直接排名。
- Dream 从旧90k声学模型热启动，横轴仅计本次新增数据。其历史 CFG 保留 noisy Mel，
  后续 `079ae97`（2026-11-16）才加入 noisy-Mel drop；它的 dropped 曲线不能与
  S3/LongCat 和新版 Native/CTC 的 all-null 曲线直接比较。
- 对于同时丢语义和 noisy Mel 的模型，drop/conditioned 差值只能说明整体条件的作用，
  无法单独说明 semantic 条件是否有效。
- 训练 masked-token accuracy 不等于两步自由生成的 token accuracy；CTC 无语义 CE，
  日志中的占位零值没有画入语义准确率或语义 CE 面板。
- `valid/*` 是 `fixture_batches(... durations=(2,))` 从训练清单取固定样本、添加合成
  噪声的诊断，不是独立验证集，不用于判断泛化。
- 20k后更换 balanced/hard退化课程及学习率，因此阶段边界处 loss 跳变不等于退化。

### CTC exposure correction

The frozen OmniASR CTC run listed below used `38400` frames/rank on 8 NPUs,
whereas the canonical S3 20k+40k baseline used `76800` frames/rank. At update
20,000 their cumulative audio exposure was approximately `17,686` versus
`33,888` hours. The CTC run therefore saw about half as much audio and its
loss curve must not be ranked against S3 by optimizer update. A frame-matched
38400 run would require 40k Stage 1 plus 80k new Stage 2 updates, or the CTC
run must be repeated at 76800 frames/rank.

一个明确反例（10k列为9501–10000步均值）：

| 模型 | 10k有条件FM loss | 60k有条件FM loss（最后500步） | URGENT clean-GT条件 WER |
|---|---:|---:|---:|
| S3 clean，8卡 | 0.50495 | 0.48455 | 0.16838 |
| LongCat official clean，8卡 | 0.50631 | 0.50047 | 0.50162 |

两者训练量和早期 loss 相近，内容重建质量差异很大。早期 loss 可以排查不收敛、
发散等问题，但不能可靠预测最终 ASR 或听感。若要用于早停/选模型，应在5k/10k/20k等
checkpoint 上使用固定独立小验证集、固定推理步数与CFG，测 CAcc/WER/CER 和质量分数；
不要把 URGENT 测试集作为反复选模型的验证集。本次没有启动这些新评测。

## 已有评测的来源

数据为 URGENT2026 nonblind 1023条：
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
CFM 为60k、8步、CFG0.5；clean GT 和 Dream2步预测条件分行记录。
每行的推理目录、DNSMOS/UTMOS/NISQA JSON与ASR汇总均通过 `comparison.json`
的 `evaluations[].source` 定位，指标读取自已有文件，未重算。

S3 使用 aligned10s 版本，LongCat official 使用修复峰值归一化的 normpeak10s 版本，
rate-matched 使用2026-11-23版本。相关说明见
[LongCat修复评测](URGENT_LONGCAT_NORMPEAK_EVAL_20261115.md)、
[rate-matched评测](URGENT_LONGCAT_RATE_MATCHED_20261123.md)。

## 刷新快照

```bash
docker exec -e PYTHONPATH=/tmp/dream-gsr-curve-deps \
  -e MPLCONFIGDIR=/tmp/dream-gsr-curve-mpl \
  -w /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr \
  083cf2898af1 python scripts/compare_20k40k_training.py --wandb-mode offline
```

该命令刷新本地页面并生成新的 W&B 快照 run；不是后台自动更新服务。
