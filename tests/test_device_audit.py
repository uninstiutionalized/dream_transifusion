import torch
from torch import nn

from enhance_dream.device_audit import dream_device_audit, module_device_summary


class _Condition(nn.Module):
    def __init__(self):
        super().__init__()
        self.acoustic_encoder = nn.Linear(3, 4)
        self.semantic_encoder = nn.Module()
        self.semantic_encoder.wavlm = nn.Linear(4, 4)

    def freeze_feature_extractors(self):
        self.semantic_encoder.wavlm.eval()


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Linear(4, 4)
        self.condition_encoder = _Condition()
        self.audio_input_embeddings = nn.Embedding(8, 4)
        self.custom_input_embeddings = nn.Embedding(2, 4)
        self.audio_output_head = nn.Linear(4, 8)


def test_module_device_summary_reports_cpu_parameters():
    summary = module_device_summary(nn.Linear(2, 3))
    assert summary["present"]
    assert summary["parameter_devices"] == ["cpu"]
    assert summary["trainable_parameters"] == 9


def test_dream_device_audit_has_no_cpu_violations():
    model = _Model()
    audit = dream_device_audit(model, expected_device=torch.device("cpu"))
    assert audit["violations"] == {}
    assert audit["modules"]["semantic_backbone"]["parameter_devices"] == ["cpu"]
