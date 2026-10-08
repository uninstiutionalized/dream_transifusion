"""Direct forward/gradient parity with the pinned, separately cloned reference."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

from test_transfusion import tiny, batch


@pytest.mark.parametrize('modes', [[0, 2], [1, 2]])
def test_reference_forward_and_all_parameter_gradients(modes):
    root = Path(__file__).resolve().parents[1] / 'dependencies/dream_transifusion/enhance_transfusion'
    if not (root / '__init__.py').is_file():
        pytest.skip('Optional pinned reference checkout is absent')
    name = '_transfusion_pinned_reference'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, root / '__init__.py',
                                                       submodule_search_locations=[str(root)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
    from importlib import import_module
    reference_type = import_module(name + '.model').Transfusion
    local = tiny(checkpointing=True)
    reference = reference_type(local.spec, codebook_size=8, mel_dim=4, noisy_mel_layout='prefix',
                               semantic_fm_grad=True, gradient_checkpointing=True)
    reference.load_state_dict(local.state_dict())
    data = batch()
    outputs = []
    for model in (local, reference):
        torch.manual_seed(919)
        loss, metrics = model(data, forced_modes=torch.tensor(modes))
        loss.backward()
        outputs.append((loss, metrics))
    torch.testing.assert_close(outputs[0][0], outputs[1][0], rtol=1e-6, atol=1e-6)
    for key in outputs[0][1]:
        torch.testing.assert_close(outputs[0][1][key], outputs[1][1][key], rtol=1e-6, atol=1e-6)
    for (name, p), (other, q) in zip(local.named_parameters(), reference.named_parameters()):
        assert name == other
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6)
