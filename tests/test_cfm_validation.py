"""The shared CFM validator must not require discrete semantic targets."""
from contextlib import nullcontext

import pytest
import torch

from enhance_joint_cfm.train import validation


@pytest.mark.parametrize('with_codes', [False, True])
def test_validation_supports_continuous_and_discrete_conditions(with_codes):
    class Accelerator:
        device = torch.device('cpu')
        autocast = staticmethod(nullcontext)

        @staticmethod
        def reduce(value, reduction):
            assert reduction == 'mean'
            return value

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = []

        def forward(self, batch, forced_modes):
            assert not self.training and not torch.is_grad_enabled()
            assert forced_modes.shape == (3,)
            self.seen.append(forced_modes.tolist())
            return None, {'ntp_loss': torch.tensor(0.), 'fm_loss': torch.tensor(2.)}

    batch = {'clean_mel': torch.zeros(3, 17, 100)}
    if with_codes:
        batch['codes'] = torch.zeros(3, 8, dtype=torch.long)
    model = Model()
    result = validation(model, [batch], Accelerator(), {
        'model': {'semantic_architecture': 'ctc_latent_cfm' if not with_codes else 'native_latent_cfm'},
        'conditioning': {'pred_condition_prob': 0.0},
    })
    assert model.seen == [[0, 0, 0], [2, 2, 2]]
    assert result['valid/gt_fm'] == result['valid/drop_fm'] == 2.
    assert model.training
