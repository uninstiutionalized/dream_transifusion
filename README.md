# SenSE: Semantic-Aware High-Fidelity Universal Speech Enhancement

[![arXiv](https://img.shields.io/badge/arXiv-2509.24708-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2509.24708)
[![demo](https://img.shields.io/badge/GitHub-Demo%20page-orange.svg)](https://stellanli.github.io/SenSE-demo/)
[![models](https://img.shields.io/badge/🤗-Models-yellow)](https://huggingface.co/ASLP-lab/SenSE)

<p align="center">
    <img src="figures/SenSE.png" width="900"/>
<p>

## 本地复现实验与文档

本分支正在使用当前 Emilia EN/ZH 数据、161.12 小时过滤噪声和 RIR，进行 SenSE Base
CFM 在线训练。训练条件使用 clean speech 提取的 **GT S3 token**，推理才使用 SASLM
预测 token。2026-10-08 启动的正式实验采用单机 8 NPU、全局 614,400 帧预算、87,500
次更新及 W&B 离线记录；这是用户选择的 4 倍 batch 配方，与论文的 350K 步配方有区别。

- [CFM 在线复现：数据、CFG、启动恢复、当前实验与验证记录](docs/cfm_paper_online.md)
- [推理指南：论文默认值、滑窗、checkpoint 与 CFG](src/sense/infer/REAMD.md)
- [Emilia 数据整理与审计](docs/emilia_transport.md)
- [LLM 在线训练](docs/llm_online_training.md)
- [无参考 CFM 专项微调](docs/cfm_enhancement_finetune.md)

## Installation

### Create a separate environment if needed

```bash
# Create a python 3.10 conda env (you could also use virtualenv)
conda create -n sense python=3.10
conda activate sense
```

### Install PyTorch with matched device

```bash
> # Install pytorch with your CUDA version, e.g.
conda install pytorch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 pytorch-cuda=12.1 -c pytorch -c nvidia
```


### Then you can install the environment as follows:

```bash
cd SenSE
# git submodule update --init --recursive  # (optional, if need > bigvgan)
pip install -e .
```


## Inference

Please read the [Inference Guidance](src/sense/infer/REAMD.md)
 before running the inference code to ensure correct results.

Our models are available at https://huggingface.co/ASLP-lab/SenSE.

General inference defaults follow the paper: **CFG 0.5, 8 Euler steps, sway -1, seed 0**.
Single-file and batch inference use 10-second windows with a 9-second hop by default; this sliding
window policy is a local implementation choice. Pass `--disable_chunking` for whole-utterance inference
within the model's length limit. Strict enhancement checkpoints trained without an unconditional
branch require an explicit `--cfg_strength 0.0`.

```bash
accelerate launch src/sense/eval/eval_infer_batch.py \
    --seed 0 \
    --llm_model SenSE_LLM_Base \
    --llm_ckpt_file "/path/to/llm_ckpt" \
    --fm_model SenSE_CFM_Base \
    --fm_ckpt_file "/path/to/cfm_ckpt" \
    --exp_name evaluation \
    --save_sample_rate 16000 \
    --testset dns_challenge_no_reverb \
    --nfestep 8 \
    --cfg_strength 0.5 \
    --swaysampling -1 \
    # --no_ref_audio
```


## Training

For the current online CFM experiment, run inside a single allocated 8-NPU task:

```bash
CFM_PROCESSES=8 bash scripts/launch_cfm_paper.sh \
    --config src/sense/configs/SenSE_CFM_Online_4x.yaml \
    --output runs/my_cfm_online_4x
```

Use the [online training guide](docs/cfm_paper_online.md) to monitor or resume the existing experiment.
The original offline/prepared-data training commands are:

```bash
# for LLM stage training:
accelerate launch src/sense/train/train_llm.py \
    --config-name SenSE_LLM_Base.yaml

# for CFM stage training:
accelerate launch src/sense/train/train_cfm.py \
    --config-name SenSE_CFM_Base.yaml
```

## Citation

If you find this work useful, please cite our paper:

```bibtex
@article{li2025sense,
  title={SenSE: Semantic-Aware High-Fidelity Universal Speech Enhancement},
  author={Li, Xingchen and Xie, Hanke and Wang, Ziqian and Zhang, Zihan and Xiao, Longshuai and Xie, Lei},
  journal={arXiv preprint arXiv:2509.24708},
  year={2025}
}
```

## Acknowledgements

We sincerely thank all collaborators and Prof. [Shuai Wang](https://github.com/wsstriving) for their valuable contributions to this work and the accompanying paper.

In addition, this implementation is based on [F5-TTS](https://github.com/SWivid/F5-TTS). We appreciate their excellent work.

## Contact Us

If you are interested in leaving a message to our research team, feel free to email `lixingchen0126@gmail.com`.
<p align="center">
    <a href="http://www.nwpu-aslp.org/">
        <img src="figures/ASLP.jpg" width="400"/>
    </a>
</p>
