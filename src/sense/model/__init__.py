from sense.model.backbones.dit import DiT
from sense.model.backbones.mmdit import MMDiT
from sense.model.backbones.unett import UNetT
from sense.model.cfm import CFM


__all__ = ["CFM", "LLM_LLaMA", "UNetT", "DiT", "MMDiT", "Trainer_CFM", "Trainer_LLM"]


def __getattr__(name):
    """Avoid importing optional LLM/training dependency trees for CFM-only use."""
    if name == "LLM_LLaMA":
        from sense.model.llama_llm import LLM_LLaMA

        return LLM_LLaMA
    if name == "Trainer_CFM":
        from sense.model.trainer_cfm import Trainer_CFM

        return Trainer_CFM
    if name == "Trainer_LLM":
        from sense.model.trainer_llm import Trainer_LLM

        return Trainer_LLM
    raise AttributeError(name)
