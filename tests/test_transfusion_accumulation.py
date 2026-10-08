"""Two original batches retain the full objective; disabled AR is never invoked."""
import copy
from unittest.mock import patch

import torch
from enhance_transfusion.batching import reference_batch_slices
from enhance_transfusion.config import load_config
from enhance_transfusion.train import enabled_modes, metric_sums, metric_means
from test_transfusion import tiny, batch


def test_two_batch_accumulation_matches_full_branch_gradients():
    model = tiny(checkpointing=True)
    accumulated = copy.deepcopy(model)
    data = {k: torch.cat([v, v, v], 0) for k, v in batch().items()}
    data['clean_mel'][4] *= 2
    modes = torch.tensor([0, 2, 0, 2, 0, 2])
    def constant_time(*args, **kwargs):
        return torch.full(args, .4, **kwargs)
    with patch('enhance_transfusion.model.torch.rand', constant_time), \
         patch('enhance_transfusion.model.torch.randn_like', torch.ones_like):
        loss, _ = model(data, forced_modes=modes)
        loss.backward()
        for left, right in reference_batch_slices(6, 2, 7, frame_budget=21):
            part = {k: v[left:right] for k,v in data.items()}
            loss, _ = accumulated(part, forced_modes=modes[left:right])
            (loss*((right-left)/6)).backward()
    for (name,p), (_,q) in zip(model.named_parameters(), accumulated.named_parameters()):
        assert p.grad is not None, name
        torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-4)


def test_disabled_prediction_and_weighted_metrics():
    model, data = tiny(), batch()
    with patch.object(model, 'generate', side_effect=AssertionError('AR must stay disabled')):
        loss, metrics = model(data, p_pred=0, p_drop=.2)
        loss.backward()
    assert not metrics['modes'].eq(1).any()
    cfg = load_config('configs/transfusion/qwen3_06b_prefix_10s_stage1.yaml')
    assert enabled_modes(cfg) == [0, 2]
    data['audio_seconds'] = 1.
    sums = metric_sums(loss, metrics, data)
    result = metric_means(sums + sums)
    assert result['samples'] == 4 and result['audio_seconds'] == 2.
    assert abs(result['loss'] - float(loss.detach())) < 1e-6
