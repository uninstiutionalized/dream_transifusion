# Evaluation metrics and inference benchmark

Run all commands with `python` from
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr`.

## Inference benchmark

`scripts/benchmark_inference.py` measures the full `restore_one` path after
warm-up: input preparation, condition encoder, iterative token generation,
WavTokenizer decode, and WAV serialization.  It deliberately excludes model
loading, online degradation, and quality scoring.  CUDA is synchronized on both
sides of each measurement, so RTF is not distorted by asynchronous kernels.

```bash
python scripts/benchmark_inference.py \
  --eval-dir /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/evals/my_eval \
  --config configs/train_5090_fast.yaml \
  --checkpoint /path/to/latest.pt --steps 32 --warmup 2 --repeats 5 \
  --output-dir /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/benchmarks/my_run
```

It writes a summary (`inference_benchmark.json`) and every timing sample
(`inference_benchmark_rows.jsonl`).  Report median and p95 RTF together with
GPU model, step count, input duration, and temperature.

## Perceptual metrics

UTMOS22 and NISQA accept a single audio file or recursively scan a directory:

```bash
python -m evaluation.utmos -t /path/to/audio --device cuda -o utmos.csv
python -m evaluation.nisqa -t /path/to/audio --device cuda -o nisqa.csv
```

URGENT 2026 ASR-based WER/CER/CAcc runs in the dedicated
`docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:espnet` image. Its
OWSM hypotheses are stored as JSONL so scoring can be repeated without ASR:

```bash
python -m evaluation.urgent2026 run \
  --enhanced-scp /path/to/enhanced.scp \
  --text /path/to/text \
  --utt2lang /path/to/utt2lang \
  --model-tag evaluation/espnet/owsm_v3.1_ebf \
  --cache /path/to/transcripts.jsonl \
  --output-dir /path/to/urgent2026-results
```

RawNet3 speaker similarity uses paired clean/enhanced SCPs in the same image:

```bash
python -m evaluation.urgent2026_spksim \
  --ref-scp /path/to/reference.scp \
  --enhanced-scp /path/to/enhanced.scp \
  --model-tag evaluation/espnet/voxcelebs12_rawnet3 \
  --device cuda \
  --output-dir /path/to/spksim-results
```

Enhanced audio is aligned onto the clean reference in memory (mono, sample rate,
and length) before the official RawNet3 16 kHz embedding pass.

WavLM-large SIM from sure-evaluation is a separate metric. Convert SCPs and
score with `evaluation/speaker_sim_wavlm.sh` (see `evaluation/README.md`).

See [`evaluation/README.md`](../evaluation/README.md) for model setup, output
columns, source provenance, and license constraints.

- **SCOREQ** is a no-reference MOS.  Use `--scoreq-domain natural` for recorded
  speech restoration.  It runs directly in the training environment with the
  official ONNX Runtime model, so it does not introduce SCOREQ's NumPy-2 package
  dependency.  The model is stored at
  `/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/audio_metrics/scoreq/adapt_nr_telephone.onnx`; downloads resume
  from a `.part` file and are only published after completion.  The worker checks
  the official natural-model MD5 (`00f512e40db4e447df54d73150efbebe`) before
  scoring.  Pre-fetch it with:

```bash
python scripts/scoreq_worker.py --domain natural --download-only
```
- **UTMOS22** is a no-reference MOS. The first run downloads the pinned
  `tarepan/SpeechMOS:v1.2.0` Torch Hub port of the official UTMOS22 strong
  learner; use `--cache-dir` to choose its cache location.
- **NISQA v2.0** is a multidimensional no-reference metric from the official
  `gabrielmittag/NISQA` repository. Its pretrained weights are CC BY-NC-SA 4.0.
- **SRMR** is no-reference and is available in the training environment after
  installing `gammatone`.
