# Local dataset inventory

Data root: `/root/1_DATA/DATA_48k`

Counts are recursive audio-file counts. Re-run with:

```bash
python scripts/scan_datasets.py --write DATASETS.md
```

## clean_recommended

| path | audio files | exists |
| --- | ---: | --- |
| `train/LSR/LibriTTS_R/train-clean-100` | 33232 | yes |
| `train/LSR/LibriTTS_R/train-clean-360` | 116462 | yes |
| `train/LSR/LibriTTS_R/train-other-500` | 205035 | yes |
| `train/HSR/hifitts2_48k/wavs` | 156601 | yes |
| `train/HSR/hi_fi_tts_v0/audio` | 323978 | yes |
| `train/HSR/VCTK/wav48_silence_trimmed` | 88328 | yes |
| `train/HSR/VB-Demand/clean_trainset` | 34647 | yes |

## noise

| path | audio files | exists |
| --- | ---: | --- |
| `noisy_RIR/dns5_datasets_fullband/noise_fullband` | 63810 | yes |
| `noisy_RIR/Demand/48k` | 8928 | yes |
| `noisy_RIR/DESED/DESED-master/desed/data/soundbank/audio` | 21015 | yes |

## rir

| path | audio files | exists |
| --- | ---: | --- |
| `noisy_RIR/RIRS_NOISES/real_rirs_isotropic_noises` | 417 | yes |
| `noisy_RIR/RIRS_NOISES/simulated_rirs` | 60000 | yes |
| `noisy_RIR/gtu-rir/room-impulse-responses/gtu-rir/train` | 13681 | yes |

## not_directly_used

| path | audio files | exists |
| --- | ---: | --- |
| `noisy_RIR/rir44k/RIR_44k` | 2 | yes |
