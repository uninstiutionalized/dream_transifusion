# Dream-GSR training / inference image.
# Base: official PyTorch CUDA image (torch + torchaudio already included).
# Host tip: this machine has driver 580 / CUDA 12.8-capable GPUs (A800).

# Target image: docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:v1.0
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Audio I/O (soundfile) and common build/runtime libs.
# Use Tsinghua Ubuntu mirrors; default Ubuntu archives are often slow/unreachable here.
RUN sed -i \
        -e 's|http://archive.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' \
        -e 's|http://security.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' \
        /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 \
        libsndfile1-dev \
        ffmpeg \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/dream-gsr

# Install project Python deps from Tsinghua PyPI mirror.
# Do NOT reinstall torch/torchaudio from PyPI (would risk breaking the CUDA build).
COPY requirements.docker.txt /tmp/requirements.docker.txt
RUN pip install \
        -i https://pypi.tuna.tsinghua.edu.cn/simple \
        --trusted-host pypi.tuna.tsinghua.edu.cn \
        -r /tmp/requirements.docker.txt \
    && rm -f /tmp/requirements.docker.txt \
    && python - <<'PY'
import torch, torchaudio, transformers, peft, numpy, soundfile, pytest
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("torchaudio", torchaudio.__version__)
print("transformers", transformers.__version__)
print("peft", peft.__version__)
print("numpy", numpy.__version__)
print("pytest", pytest.__version__)
assert numpy.__version__.startswith("1."), f"expected numpy<2, got {numpy.__version__}"
print("docker deps ok")
PY

RUN pip install datasets -i https://pypi.tuna.tsinghua.edu.cn/simple
RUN pip install torchcodec==0.7.0 -i https://pypi.tuna.tsinghua.edu.cn/simple

# Model weights / datasets should be mounted at runtime, e.g.:
#   -v /path/to/ckpts:/ckpts -v /path/to/data:/data
CMD ["bash"]
