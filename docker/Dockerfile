# SenSE inference environment
# Base: F5-TTS stack (SenSE is built on F5-TTS; most deps already present)
FROM docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-f5tts:v1.0

WORKDIR /workspace/SenSE

# Use Tsinghua PyPI mirror for faster installs on HPC
ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple

# f5tts base already provides: torch, torchaudio, transformers, hydra, accelerate,
# vocos, torchdiffeq, x_transformers, ema_pytorch, librosa, safetensors, etc.
RUN pip install --no-cache-dir -i ${PIP_INDEX} \
    openai-whisper \
    s3tokenizer \
    s3prl \
    "wespeaker @ git+https://gitclone.com/github.com/wenet-e2e/wespeaker.git"

# Install SenSE without re-resolving deps (eval extras still installed separately if needed)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -i ${PIP_INDEX} -e . --no-deps

# FP16 inference fix for Whisper LayerNorm (see src/sense/infer/REAMD.md)
RUN python - <<'PY'
import pathlib

path = pathlib.Path("/opt/conda/lib/python3.11/site-packages/whisper/model.py")
text = path.read_text()

old = """class LayerNorm(nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.float()).type(x.dtype)"""

new = """class LayerNorm(nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(
            x.float(),
            self.normalized_shape,
            self.weight.float() if self.weight is not None else None,
            self.bias.float() if self.bias is not None else None,
            self.eps
        ).type(x.dtype)"""

if old not in text:
    print("Whisper LayerNorm patch skipped (already patched or upstream changed)")
else:
    if "import torch.nn.functional as F" not in text:
        text = text.replace(
            "import torch.nn as nn",
            "import torch.nn as nn\nimport torch.nn.functional as F",
            1,
        )
    path.write_text(text.replace(old, new))
    print("Patched whisper LayerNorm for FP16 inference")
PY

ENV PYTHONUNBUFFERED=1

# Default: keep container alive for interactive use on HPC
CMD ["bash"]
