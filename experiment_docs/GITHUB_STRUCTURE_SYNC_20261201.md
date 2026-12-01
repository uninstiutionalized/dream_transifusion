# 2026-12-01代码结构与数据说明同步

用户要求将当前模型、数据和实验结构整理后更新至`https://github.com/uninstiutionalized/dream_transifusion`的`main`。

## 发布内容

- 当前三类声学结构、五组实验、连续条件入口与冻结关系：[CODE_LAYOUT.md](../docs/CODE_LAYOUT.md)。
- 标准Emilia、合并噪声、RIR、历史ERT/MLS、动态batch和有效音频预算：[DATA_RECIPE.md](../docs/DATA_RECIPE.md)。
- README以当前实验为入口，早期WavTokenizer说明标为历史；保留带日期的实验库存和指标来源。
- Native/CTC包更名为`enhance_joint_cfm`，`enhance_transfusion`相对链接兼容历史调用；同步正式配置、URGENT200接入、推理审计与测试代码。
- 纳入外部基线的本项目适配脚本和环境清单；下载的源码、权重、音频、W&B运行数据及临时debug配置不上传。
- Dream Transfusion专属配置与已退役Native旧配置的删除纳入同步；LongCat rate-matched已删除的本地权重/结果仅保留退役记录。

本次是文档与代码发布，没有启动新的训练、推理或评分任务。已有运行进程继续使用其原配置和输出；此处不把异步验证状态报作已完成。

核对结构时另发现Native/CTC的`acoustic.text_embed`整个模块被冻结，包含4层文本ConvNeXt，而非只冻结不用的embedding查表。已在代码结构文档标出；这是静态实现证据，本次没有修改训练语义，也没有把它断言为生成性能差的唯一原因。

## 数据与结果的可比性

标准为最长10s、每卡76800 Mel帧，8卡20k＋40k累计60k。历史Native联合模型8×38400属于半预算；noisy LongCat4卡40k＋80k名义量相等、实际有效帧约多0.76%。这些差异在新文档明确保留，没有修改旧checkpoint或将历史结果重新命名为等量实验。

URGENT200及全部URGENT1023、oracle clean token和真实noisy推理、历史论文checkpoint和自训checkpoint分别登记。生成管线的已知限制见[loss/生成审计](CFM_LOSS_GENERATION_AUDIT_20261201.md)。

## 验证边界

改名后的202个Python文件语法检查通过；新旧包路径指向同一份源码。相关回归累计36项通过，2项原有batch测试失败：它们要求4卡采样器自动组合8卡batch，但原实现按实际world size采样。相同失败在改名前HEAD源码上复现，未为通过测试而改动训练采样行为。完整说明见[改名与退役记录](JOINT_CFM_RENAME_LONGCAT_RETIRE_20261201.md)。

GitHub更新保留原`main`历史，在其上发布当前源码快照；本地运行分支无需切换。发布前检查语法、配置继承、文档相对链接、暂存区文件类型及敏感凭据，发布后核验远端SHA。

发布前补充核验：130个新增/改动Python文件AST解析、77个JSON解析、11个Shell语法检查通过；106个非backup/非debug YAML的直接继承引用可解析，Native/CTC两阶段配置实际展开后的帧预算与本文一致。两个历史`configs/backup/`副本仍引用旧目录下缺失的相对基底，不作为当前入口。新增入口文档的相对链接通过检查。

`test_inference_backend.py`与`test_relocate_paths.py`另计49项通过，运行于CFM镜像的CPU测试进程（关闭可选`torch_npu`导入以避免无设备容器触发驱动依赖），未占用训练NPU。连同改名回归共85项通过，另有前述2项已复现的历史失败。CSV保留标准CRLF，其他暂存内容通过Git空白检查。

GitHub已有的历史CFM数据链接修正继续保留。对应本地历史文档由另一用户所有、当前不可写，因此仅在发布树中保留远端版本，不修改本地权限或切换工作分支。
