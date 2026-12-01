# LongCat URGENT 坏例试听清单（2026-11-15）

以下样例全部来自修复后的 `normpeak10s` 结果。每条同时保留 noisy 输入、clean 参考、Dream 预测 LongCat 输出和 clean GT LongCat 输出，便于直接试听。

## Dream 语义预测导致明显退化

这些样例的 clean GT LongCat CFM 输出明显好于 Dream LongCat，说明两步 Dream 的语义 token 预测是主要问题。

| ID | 语言 | Dream token acc | Dream WER | GT WER | 文件 |
|---|---|---:|---:|---:|---|
| fileid_946 | zho | 0.202 | 9.000 | 1.000 | [Dream wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115/fileid_946.wav) / [GT wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115/fileid_946.wav) |
| fileid_941 | zho | 0.066 | 8.000 | 2.000 | [Dream wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115/fileid_941.wav) / [GT wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115/fileid_941.wav) |
| fileid_504 | fra | 0.186 | 4.174 | 2.348 | [Dream wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115/fileid_504.wav) / [GT wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115/fileid_504.wav) |
| fileid_274 | spa | 0.210 | 2.511 | 0.915 | [Dream wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115/fileid_274.wav) / [GT wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115/fileid_274.wav) |
| fileid_338 | eng | 0.369 | 1.000 | 0.000 | [Dream wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115/fileid_338.wav) / [GT wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115/fileid_338.wav) |

## clean GT LongCat 也失败的样例

这些样例即使绕过 Dream、直接给 CFM clean GT LongCat token，输出仍然重复或严重错误，说明问题还包括 CFM 训练/采样能力、声学恢复或评测 ASR 退化，不能全部归因于 Dream token 预测。

| ID | 语言 | Dream token acc | Dream WER | GT WER | 文件 |
|---|---|---:|---:|---:|---|
| fileid_71 | eng | 0.118 | 2.483 | 2.586 | [Dream wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115/fileid_71.wav) / [GT wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115/fileid_71.wav) |
| fileid_691 | eng | 0.636 | 2.333 | 2.333 | [Dream wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115/fileid_691.wav) / [GT wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115/fileid_691.wav) |
| fileid_785 | zho | 0.047 | 2.000 | 2.000 | [Dream wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115/fileid_785.wav) / [GT wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115/fileid_785.wav) |
| fileid_809 | zho | 0.348 | 2.000 | 2.000 | [Dream wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115/fileid_809.wav) / [GT wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115/fileid_809.wav) |
| fileid_511 | fra | 0.292 | 1.500 | 0.565 | [Dream wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115/fileid_511.wav) / [GT wav](/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115/fileid_511.wav) |

结论是：LongCat Dream 的 token 预测确实存在明显坏例，但 clean GT LongCat 组也只有 `CAcc=0.6784`，并且有重复输出和跨语言错误。因此当前低性能不能只归因于 Dream；LongCat 条件下的 CFM/声学解码链路本身也需要继续排查。

全量 1023 条的补充统计：Dream token accuracy 中位数为 0.358，10% 分位为 0.100；Dream WER 与 GT WER 的差值大于 0.5 的有 10 条，大于 1.0 的有 4 条。GT WER 不低于 1.0 的有 351 条，说明即使使用 clean GT LongCat token，CFM/声学输出仍有大量失败。
