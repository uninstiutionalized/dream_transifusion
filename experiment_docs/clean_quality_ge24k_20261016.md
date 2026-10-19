# Native >=24 kHz clean quality tagging

## Scope

**Status (2026-10-16): cancelled by request.** The UTMOS/NISQA full-inventory
tagging was stopped because its runtime was unacceptable. The partial files under
`results/` were removed; the inventory manifest and shard lists are retained for
possible future use.

- Inventory: `runs/clean_quality_ge24k_20261016/manifest.jsonl`
- Shards: `runs/clean_quality_ge24k_20261016/shards/shard_00000.jsonl` ... `shard_00019.jsonl`
- Results: removed; `runs/clean_quality_ge24k_20261016/results/` is empty
- Total inventory: 9,818,122 files, 25,719.93 hours
- Existing DNSMOS OVRL reused for all sources except Common Voice (1,069,731 files).
- Common Voice missing DNSMOS is computed with CPU ONNX; UTMOS and NISQA run on NPU.

## Resource and command

- Image: `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`
- Partition: `pdgpu-sjtu-ai`
- 20 independent VC jobs, one NPU and 8 CPU per job, 48 GiB per job.
- Learning rate, warmup step, `cond_drop_prob`, and `cfg_strength`: N/A (quality tagging, no training/inference CFG).
- DNSMOS: `DNSMOS_BACKEND=onnx`, `DNSMOS_FORCE_CPU=1`, ORT intra/inter threads 1.
- UTMOS: NPU, duration-bucketed valid-frame batches of 32.
- NISQA v2: NPU, batch size 256, four DataLoader workers.
- The NISQA loader uses ffmpeg for MP3 files to avoid the slow audioread path.

## VC jobs

| shard | parent job |
|---:|---|
| 00 | `job-179209584690859388979-chenguanyu` |
| 01 | `job-179209584689074226597-chenguanyu` |
| 02 | `job-179209584699138381582-chenguanyu` |
| 03 | `job-179209584726549950558-chenguanyu` |
| 04 | `job-179209584690271798891-chenguanyu` |
| 05 | `job-179209584725904431079-chenguanyu` |
| 06 | `job-179209584710584303359-chenguanyu` |
| 07 | `job-179209584764759199630-chenguanyu` |
| 08 | `job-179209584725733236834-chenguanyu` |
| 09 | `job-179209584710808299865-chenguanyu` |
| 10 | `job-179209584848759142942-chenguanyu` |
| 11 | `job-179209584706714879350-chenguanyu` |
| 12 | `job-179209584730704932478-chenguanyu` |
| 13 | `job-179209584712539935925-chenguanyu` |
| 14 | `job-179209584731787497036-chenguanyu` |
| 15 | `job-179209584741849258181-chenguanyu` |
| 16 | `job-179209584741872890225-chenguanyu` |
| 17 | `job-179209584771259629927-chenguanyu` |
| 18 | `job-179209584763953742082-chenguanyu` |
| 19 | `job-179209584767653227893-chenguanyu` |

## Validation

The one-NPU smoke covered WAV and Common Voice MP3 before cancellation. The
duration-bucketed UTMOS batch was compared with single-file scoring on eight Emilia
clips; the maximum absolute difference was below 0.006 MOS. Partial shard results
were deleted after cancellation.

No complete merged result was produced. Do not use this run as a quality-filtering
source.
