# Local Dataset Inventory

Data root: `/home/qh/WorkPlace/qh/1_DATA`

## Recommended Clean Speech

These are the best first choices for the current 48 kHz restoration setup.

| dataset/path | audio files | note |
| --- | ---: | --- |
| `LibriTTS_R/train-clean-100` | 33232 | English clean speech at 24 kHz. The loader upsamples it to the 48 kHz condition/degradation view. |
| `LibriTTS_R/train-clean-360` | 116462 | English clean speech at 24 kHz; now included in the default training config. |
| `LibriTTS_R/train-other-500` | 205035 | Larger/noisier LibriTTS-R train split at 24 kHz; now included in the default training config. |
| `hifitts2_48k/wavs` | 156601 | Large English clean speech, already organized as 48 kHz wavs. |
| `VCTK-48kHz/wavs` | 88156 | English multi-speaker clean speech at 48 kHz. |
| `dns5_datasets_fullband/clean_fullband/vctk_wav48_silence_trimmed` | included in DNS5 clean | Also usable, but overlaps conceptually with VCTK. |

The default config uses:

```yaml
clean_audio:
  - /home/qh/WorkPlace/qh/1_DATA/LibriTTS_R/train-clean-100
  - /home/qh/WorkPlace/qh/1_DATA/LibriTTS_R/train-clean-360
  - /home/qh/WorkPlace/qh/1_DATA/LibriTTS_R/train-other-500
  - /home/qh/WorkPlace/qh/1_DATA/hifitts2_48k/wavs
  - /home/qh/WorkPlace/qh/1_DATA/VCTK-48kHz/wavs
```

## Optional Clean Speech

These are usable, but I would not make them the first default until you decide the exact training mix.

| dataset/path | audio files | note |
| --- | ---: | --- |
| `LibriTTS_R/dev-clean + dev-other + test-clean + test-other` | 20306 | Keep as validation/eval candidates rather than mixing into training. |
| `dns5_datasets_fullband/clean_fullband` | 102061 | Fullband clean pool; includes speech/vocal subsets, not all equally restoration-target-like. |
| `ears/wavs` | 17227 | Speech-like enhancement data; useful for later curriculum or validation split after inspecting license/task fit. |
| `expresso/wavs` | 11607 | Expressive speech; useful as style diversity, not the first baseline. |
| `111-talkers-testdata/wavs` | 1110 | Better as a small held-out sanity/eval set than as main training data. |

## Noise Sources

| dataset/path | audio files | note |
| --- | ---: | --- |
| `dns5_datasets_fullband/noise_fullband` | 63810 | Strong default noise source. |
| `Data_set_48k/restoration-assets/Demand/48k` | 8923 | Good 48 kHz DEMAND noise. |
| `Data_set_48k/restoration-assets/DESED` | scan with `scripts/scan_datasets.py` | Event/background noise candidate. |
| `Data_set_48k/restoration-assets/VB-Demand/noisy_trainset` | scan with `scripts/scan_datasets.py` | Already-noisy speech; use carefully because it is not pure noise. |
| `rirs_noises/RIRS_NOISES/pointsource_noises` | included in RIRS_NOISES count | Extra noise from the classic RIRS_NOISES package. |

## RIR Sources

| dataset/path | audio files | note |
| --- | ---: | --- |
| `rirs_noises/RIRS_NOISES` | 61260 | Large RIR/noise package; default config uses real and simulated RIR subdirs. The degrader now skips obvious `noise`/`ambient` files when these are passed as RIRs. |
| `Data_set_48k/restoration-assets/gtu-rir` | scan with `scripts/scan_datasets.py` | Existing project default candidate. |
| `Data_set_48k/restoration-assets/rir44k/RIR_44k` | scan with `scripts/scan_datasets.py` | 44.1 kHz RIRs; usable because the degrader resamples to the training sample rate. |

Current default RIR paths contain 75619 audio files before filtering and 75527 probable impulse responses after filtering.

## Refresh This File

```bash
cd /home/qh/WorkPlace/Dream-GSR
python scripts/scan_datasets.py --write DATASETS.md
```
