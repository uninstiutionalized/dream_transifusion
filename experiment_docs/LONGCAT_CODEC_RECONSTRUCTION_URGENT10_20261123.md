# LongCat codec reconstruction on URGENT 10-file subset

The official LongCat encoder and the official 24 kHz universal decoder were
run on `fileid_1` through `fileid_10` from the URGENT 2026 nonblind noisy set.
The input was passed as decoded mono waveform using the official codec API;
there was no extra peak normalization. The decoder used four total codebooks:
one semantic codebook and all three acoustic codebooks.

- Input: `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`
- Output WAVs and per-file measurements: `../runs/longcat_codec_reconstruction_urgent10_20261123/`
- Encoder: `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/LongCat-Audio-Codec/ckpts/LongCatAudioCodec_encoder.pt`
- Decoder: `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/LongCat-Audio-Codec/ckpts/LongCatAudioCodec_decoder_24k_4codebooks.pt`
- Runtime: local Ascend 910B4 `npu:0`, image `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`
- Script: `../runs/longcat_codec_reconstruction_urgent10_20261123/run_reconstruct.py`

All 10 files decoded successfully. Reconstructed lengths match the input
duration after the 16 kHz encoder resampling and 24 kHz output conversion. The
first file includes one-time NPU compilation; steady encode/decode time for
the remaining files is about 0.24–0.67 s per file.

The same URGENT OWSM setup gives the following small-sample comparison:

| input | WER | CER | CAcc |
|---|---:|---:|---:|
| original noisy files | 0.1610 | 0.1619 | 0.8381 |
| LongCat 24 kHz reconstruction | 0.4658 | 0.3757 | 0.6243 |

This shows that the official codec path is executable and preserves speech in
many samples, but on this ten-file subset its reconstruction adds a clear
intelligibility loss relative to the noisy input. The waveform MSE/SDR values
in `reconstruction.json` should not be read as codec fidelity scores because a
neural codec is not expected to reproduce the noisy waveform sample by sample.
The output WAVs should be used for subjective inspection before changing the
CFM token path.
