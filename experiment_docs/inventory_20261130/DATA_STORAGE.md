# Emilia 与历史 MLS 训练数据体积（2026-11-30）

GB 按 10^9 字节、GiB 按 2^30 字节。文件内容大小与文件系统分配空间分开统计。

| 数据范围 | 文件数 / 音频时长 | 文件系统占用 | 核算方法 |
|---|---|---|---|
| 本地 Emilia OVRL>3.4 包，含音频、元数据、训练清单和目录 | 包内8,553,231条；训练清单8,553,229条 / 23,674.39 h | 约623 GB / 580 GiB | 音频分语言随机抽样；元数据实测；目录开销估算 |
| 历史 MLS OVRL>3.4 实际训练子集，仅音频 | 389,612条 / 1,614.29 h | 100.129 GB / 93.252 GiB | 对七语言训练清单内所有文件逐个stat，缺失0条 |

## Emilia

根目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/sense_emilia_selected_20261005`。

从六语言各无放回随机抽取4096条，共24,576条，随机种子20261130。对每条读取文件长度和分配块数，再按各语言总体条数加权：

- MP3文件内容估计576.381 GB；近似95%置信区间569.410–583.352 GB。
- MP3分配空间估计593.553 GB；近似95%置信区间586.578–600.528 GB。
- 音频以外的元数据、训练清单、根目录文件和相应目录：实测21.792 GB分配空间。
- 根据完整音频清单推导1,926,157个音频目录，按已观察到的每目录4096字节估计7.890 GB开销；没有逐个stat验证所有目录。
- 合计约623.235 GB分配空间，故对外用约620 GB。此值是估算，不能声称全目录du已完成。

全量目录扫描因小文件和目录数量庞大停止。`dataset_storage_full.json`是`complete: false`的中间快照，不能用于最终总量。其prepared目录数字不完整，以上元数据结果另经完整du复核。

历史运输压缩包575.76 GB（536.22 GiB）已于2026-10-08删除，不计入当前占用，也不是当前目录的大小。

原始统计：[抽样结果](dataset_storage_emilia_estimate.json)、[元数据及目录开销](dataset_storage_emilia_directory_overhead.json)。

## 历史 MLS

本地根目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS`。
筛选范围依据`configs/data/archive/emilia_mls_ovrl340_duration.yaml`引用的七语言清单，仅含各语言train筛选子集。

- 文件内容总计99,332,119,542字节，即99.332 GB / 92.510 GiB。
- 分配空间100,129,050,624字节，即100.129 GB / 93.252 GiB。
- 389,612条全部可访问，缺失0条。
- 不包括本地MLS目录中未参与该配方的音频、dev/test、文本和目录开销；本次未完成整个MLS目录的全量盘点。

原始逐语言结果：[MLS训练子集统计](dataset_storage_mls_selected.json)。
