# LongCat noisy frontend parity

The URGENT 2026 noisy set was processed with the same waveform convention used
by the LongCat CFM input path: 24 kHz resampling, full-file peak normalization,
then 16 kHz LongCat encoding with official PCM16 scaling (`32767.0`). The
current CFM frontend and the official `LongCatSemanticTarget` wrapper were
run on each file.

- Input: `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy` (1023 files)
- Per-file result: `../runs/longcat_noisy_frontend_parity_20261123/parity.json`
- Current frontend: `enhance_cfm.longcat_frontend.encode_official_longcat_semantics`
- Official wrapper: `enhance_dream.longcat_semantic_target.LongCatSemanticTarget`

Six local NPUs (0–5) processed independent shards. NPUs 6 and 7 were occupied
by existing Qwen services and were left untouched. All 1023 files produced the
same token lengths. 1020 files were exact token matches; the remaining three
files differed at one token each, for 3 differences out of 133,992 tokens
(99.99776% equal). The corresponding three files were also checked on CPU and
matched exactly, so the residual differences are Ascend numerical boundary
decisions rather than a waveform, resampling, scaling, or frame-alignment
mismatch.
