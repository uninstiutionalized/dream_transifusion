# LongCat codec reconstruction on clean URGENT audio

To check whether the poor noisy reconstruction came from the noisy input or
from the LongCat codec itself, the official LongCat encoder and official 24 kHz
universal decoder were run on `fileid_1` through `fileid_10` from the paired
clean URGENT set. The input was mono audio through the official codec API, with
one semantic codebook and all three acoustic codebooks. No peak normalization
was added.

- Input: `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean/0`
- Output WAVs and reconstruction measurements: `../runs/longcat_codec_reconstruction_urgent10_clean_20261123/`
- PESQ/STOI measurements: `../runs/longcat_codec_reconstruction_urgent10_clean_20261123/pesq_stoi_clean.json`
- Encoder checkpoint used: `/tmp/longcat_encoder_frontend_parity_20261123.pt`
- Decoder checkpoint used: `/tmp/longcat_decoder24k4_recon_20261123.pt`
- Runtime: local Ascend 910B4 `npu:0`, image `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`
- Script: `../runs/longcat_codec_reconstruction_urgent10_20261123/run_reconstruct.py`

All 10 clean files decoded successfully. PESQ and STOI were calculated after
resampling both reference and reconstruction to 16 kHz and trimming each pair
to the common duration. PESQ is wideband (`wb`).

| comparison | files | mean PESQ-WB | median PESQ-WB | mean STOI | median STOI |
|---|---:|---:|---:|---:|---:|
| clean original vs LongCat reconstruction | 10 | 1.9375 | 1.7448 | 0.8621 | 0.8500 |

Per-file values are in `pesq_stoi_clean.json`. For reference, on the same ten
paired utterances, comparing against the clean reference gave the noisy input
mean PESQ-WB 1.1413 and STOI 0.7378; the LongCat reconstruction of those noisy
inputs gave mean PESQ-WB 1.1193 and STOI 0.6648. Thus clean input improves the
codec reconstruction substantially, but the clean reconstruction still has
large variation across files (PESQ 1.38–2.83, STOI 0.758–0.929).
