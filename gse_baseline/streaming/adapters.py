"""One adapter per process: upstream repositories use conflicting `models` imports."""
import os
from pathlib import Path
import sys
import types
import torch
import yaml
from .dsp import SpectralStream
from .mamba import enable_portable_steps

BASE = Path(__file__).resolve().parents[1]


def _exact_gelu(self, x):
    # CANN 8.2/torch_npu 2.6 returns tanh GELU even for approximate='none'.
    # Preserve the released model's exact CPU GELU using NPU real operators.
    return .5 * x * (1 + torch.erf(x / (2 ** .5)))


def enable_exact_npu_gelu(model):
    count = 0
    for module in model.modules():
        if isinstance(module, torch.nn.GELU) and module.approximate == 'none':
            module.forward = types.MethodType(_exact_gelu, module)
            count += 1
    return count


def _streamfm_resnet_state(module):
    # Upstream initializes five entries but unpacks a sixth unused `state_se`.
    return type(module).init_state(module) + (None,)


class RTSEMamba:
    def __init__(self, variant, device):
        root = BASE / 'rt-semamba'
        sys.path.insert(0, str(root))
        os.environ['SEMAMBA_MAMBA_COMPAT'] = '1'
        from models.generator import SEMamba
        self.config_path = root / f'recipes/{variant}/{variant}.yaml'
        self.cfg = yaml.safe_load(self.config_path.read_text())
        self.checkpoints = [root / 'ckpts' / ('g_00766000.pth' if variant == 'KD1' else 'g_00259000.pth')]
        self.model = SEMamba(self.cfg)
        self.model.load_state_dict(torch.load(self.checkpoints[0], map_location='cpu', weights_only=False)['generator'], strict=True)
        enable_portable_steps(self.model)
        self.device = torch.device(device)
        self.model.eval().to(self.device)
        exact_gelu_count = enable_exact_npu_gelu(self.model) if self.device.type == 'npu' else 0
        self.model.set_streaming(True)
        self.sample_rate = self.cfg['stft_cfg']['sampling_rate']
        self.n_fft = self.cfg['stft_cfg']['n_fft']
        self.hop = self.cfg['stft_cfg']['hop_size']
        self.compression = self.cfg['model_cfg']['compress_factor']
        self.metadata = dict(model='RT-SEMamba '+variant, sample_rate=self.sample_rate,
                             algorithm_window_ms=self.n_fft/self.sample_rate*1000,
                             lookahead_frames=0, streaming_state=True, end_fade=False,
                             exact_gelu='erf_on_npu' if exact_gelu_count else 'pytorch_cpu',
                             exact_gelu_modules=exact_gelu_count)

    def reset(self):
        self.model.reset_streaming_state()

    def make_dsp(self):
        return SpectralStream(self.n_fft, self.hop, torch.hann_window(self.n_fft)+1e-3,
                              False, self.frame)

    def frame(self, spec):
        mag = spec.abs().clamp_min(1e-10).pow(self.compression)[None, :, None]
        pha = spec.angle()[None, :, None]
        mag, pha, _ = self.model(mag.to(self.device), pha.to(self.device))
        mag = mag.cpu().flatten().clamp_min(1e-10).pow(1/self.compression)
        return torch.polar(mag, pha.cpu().flatten())


class RealtimeReuse:
    def __init__(self, device, exit_layer=12):
        root = BASE / 'realtime_reuse'
        sys.path.insert(0, str(root))
        from local_inference import load_model
        from online_inference import StreamingSEMamba
        self.config_path = next((root/'recipes').glob('*.yaml'))
        self.checkpoints = [root/'model.safetensors']
        self.device = torch.device(device)
        self.offline, self.cfg = load_model(str(self.config_path), str(self.checkpoints[0]), self.device)
        enable_portable_steps(self.offline)
        self.model = StreamingSEMamba(self.offline).eval()
        self.exit_layer = exit_layer
        self.sample_rate = self.cfg['stft_cfg']['sampling_rate']
        self.n_fft = self.cfg['stft_cfg']['n_fft']
        self.hop = self.cfg['stft_cfg']['hop_size']
        self.metadata = dict(model='Real-time RE-USE', sample_rate=self.sample_rate,
                             exit_layer=exit_layer, lookahead_frames=0,
                             algorithm_window_ms=self.n_fft/self.sample_rate*1000,
                             streaming_state=True, bandwidth_extension=False)

    def reset(self):
        self.model.reset((self.n_fft//2+1)//2+1)

    def make_dsp(self):
        return SpectralStream(self.n_fft, self.hop, torch.hann_window(self.n_fft), True, self.frame)

    def frame(self, spec):
        mag = spec.abs().log1p()[None, :, None]
        pha = spec.angle()[None, :, None]
        mag, pha = self.model(mag.to(self.device), pha.to(self.device), self.exit_layer, 0)
        # Official frame-local sweep artifact suppression (no .item device sync).
        mag = torch.where((mag <= 0).float().mean(dim=1, keepdim=True)>0.5, torch.zeros_like(mag), mag)
        return torch.polar(mag.cpu().flatten().relu().expm1(), pha.cpu().flatten())


class StreamFM:
    def __init__(self, device, steps=5):
        root = BASE/'sources/streamfm'
        sys.path.insert(0, str(root))
        from sgmse.backbones.streaming_unet import CausalNCSNpp, CausalConv2d, CausalResnetBlockBigGANpp
        self.config_path = root/'config/streamfm_se_predgen.yaml'
        self.cfg = yaml.safe_load(self.config_path.read_text())
        pred_cfg = yaml.safe_load((root/'config/streamfm_se_predictor.yaml').read_text())
        self.device = torch.device(device)
        self.checkpoints = [BASE/'weights/streamfm/streamfm_se_predgen.ckpt',
                            BASE/'weights/streamfm/streamfm_se_predictor.ckpt']
        self.models = []
        for cfg in (pred_cfg, self.cfg):
            kwargs = dict(cfg['model']['backbone']); kwargs.pop('_target_')
            # PyYAML treats upstream `1e-5` as text; Hydra interprets it as float.
            kwargs['init_scale'] = float(kwargs['init_scale'])
            self.models.append(CausalNCSNpp(**kwargs))
        state = torch.load(self.checkpoints[0], map_location='cpu', weights_only=False)['state_dict']
        # Official combined checkpoint overrides the separate predictor checkpoint.
        for model, prefix in zip(self.models, ('initial_predictor.dnn.', 'dnn.')):
            model.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}, strict=True)
            # Upstream forward_step reads this flag, but standard Conv2d.__init__
            # omits it. The released checkpoint uses standard, uncompressed convs.
            for module in model.modules():
                if isinstance(module, CausalConv2d) and not hasattr(module,'depthwise_separable'):
                    module.depthwise_separable = False
                if isinstance(module, CausalResnetBlockBigGANpp):
                    module.init_state = types.MethodType(_streamfm_resnet_state,module)
            model.eval().to(self.device)
        self.window = state['feature_extractor.window_tensor'].cpu().float()
        for prefix in ('feature_extractor.', 'initial_predictor.feature_extractor.'):
            if float(state[prefix+'alpha']) != .5 or float(state[prefix+'beta']) != 1.:
                raise ValueError('Unexpected checkpoint amplitude compression')
        self.predictor, self.generator = self.models
        self.sample_rate, self.n_fft, self.hop = 16000, 512, 256
        self.steps = steps
        self.sigma = self.cfg['model']['sigma_e']
        self.metadata = dict(model='Stream.FM SE predgen', sample_rate=16000, sampling_steps=steps,
                             solver='euler', algorithm_window_ms=32, streaming_state=True,
                             predictor_checkpoint='embedded in combined checkpoint', seed=137)

    def reset(self):
        self.pred_state = self.predictor.init_state()
        self.flow_states = [self.generator.init_state() for _ in range(self.steps)]
        self.rng = torch.Generator(device='cpu').manual_seed(137)

    def make_dsp(self):
        return SpectralStream(512, 256, self.window, True, self.frame, normalized=True)

    @staticmethod
    def forward_step(model, x, state, time=None):
        # Unwrap only this call; preserve the upstream CUDA compile entrypoint.
        fn = getattr(type(model).forward_step, '__wrapped__', type(model).forward_step)
        return fn(model, x, time_cond=time, state=state)

    def frame(self, spec):
        comp = torch.polar(spec.abs().sqrt(), (spec+1e-12).angle())[:-1]
        y = torch.stack((comp.real, comp.imag))[None, :, :, None].to(self.device)
        e, self.pred_state = self.forward_step(self.predictor, y, self.pred_state)
        # Complex standard Gaussian has real/imag variance 1/2.
        z = torch.randn(e.shape, generator=self.rng) / (2**0.5)
        x = e + self.sigma*z.to(self.device)
        for i in range(self.steps):
            t = torch.full((1,), i/self.steps, device=self.device)
            # Upstream concatenates complex channels first, then reals and imags.
            features = torch.cat((x[:, :1], e[:, :1], y[:, :1], x[:, 1:], e[:, 1:], y[:, 1:]), dim=1)
            velocity, self.flow_states[i] = self.forward_step(self.generator, features, self.flow_states[i], t)
            x = x + velocity/self.steps
        x = x.cpu()[0, :, :, 0]
        c = torch.complex(x[0], x[1])
        c = torch.polar(c.abs().square(), (c+1e-12).angle())
        return torch.cat((c, c.new_zeros(1)))


def load_adapter(name, device='cpu'):
    if name == 'streamfm':
        return StreamFM(device)
    if name == 'realtime_reuse':
        return RealtimeReuse(device)
    if name in ('rt_semamba_kd1', 'rt_semamba_kd8'):
        return RTSEMamba(name.rsplit('_',1)[1].upper(), device)
    raise ValueError(name)
