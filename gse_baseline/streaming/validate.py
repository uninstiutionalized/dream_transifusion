"""Streaming invariants, numerical comparisons, and CPU/NPU result comparison."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import soxr
from .dsp import SpectralStream, AudioStream
from .adapters import load_adapter
from .run import run_audio
from .metrics import error


def assert_close(a,b,atol=1e-5,rtol=1e-4):
    result=error(a,b)
    if not np.allclose(a,b,atol=atol,rtol=rtol):raise AssertionError(result)
    return result


def phase_error(a, b):
    # Phase is circular, and relative error around zero is not meaningful.
    delta = np.angle(np.exp(1j*(a.astype(np.float64)-b.astype(np.float64))))
    result = dict(max_radians=float(np.abs(delta).max()),
                  rms_radians=float(np.sqrt(np.mean(delta**2))))
    if result['max_radians'] > 5e-4 or result['rms_radians'] > 2e-5:
        raise AssertionError(result)
    return result


@torch.inference_mode()
def frontend_tests(adapter):
    """Compare the actual streaming FFT frames with official feature extraction."""
    x = torch.from_numpy(np.random.default_rng(138).normal(0,.02,3207).astype(np.float32))
    stream = adapter.make_dsp()
    specs = []
    stream.frame_fn = lambda z: (specs.append(z.clone()) or z)
    for i in range(0,len(x),317):stream.process(x[i:i+317])
    stream.flush()
    spec = torch.stack(specs,-1)
    if not stream.center:
        # Official RT streaming flush adds one zero-padded final frame.
        needed = (len(specs)-1)*stream.hop+stream.n_fft
        x = torch.nn.functional.pad(x,(0,needed-len(x)))
    if hasattr(adapter,'models'):
        from sgmse.feature_extractors import CompressedAmplitudeComplexSTFT
        kw = dict(adapter.cfg['model']['feature_extractor'])
        kw.pop('_target_');kw['sampling_rate']=adapter.sample_rate
        ref = CompressedAmplitudeComplexSTFT(**kw)(x[None,None])[0,0]
        actual = torch.polar(spec.abs().sqrt(),(spec+1e-12).angle())[:-1]
        return assert_close(torch.view_as_real(ref).numpy(),torch.view_as_real(actual).numpy(),atol=2e-5)
    from models.stfts import mag_phase_stft
    mag, pha, _ = mag_phase_stft(x[None],adapter.n_fft,adapter.hop,adapter.n_fft,
                                adapter.cfg['model_cfg']['compress_factor'],center=stream.center)
    actual = spec.abs().log1p() if hasattr(adapter,'offline') else spec.abs().clamp_min(1e-10).pow(adapter.compression)
    return dict(magnitude=assert_close(mag[0].numpy(),actual.numpy()),
                phase=phase_error(pha[0].numpy(),spec.angle().numpy()))


def dsp_tests():
    rng=np.random.default_rng(137);rows=[]
    for n_fft,hop,center,eps in ((400,100,False,1e-3),(320,160,True,0),(512,256,True,0)):
        for length in (1,73,400,737,16137):
            x=rng.normal(0,.02,length).astype(np.float32)
            stream=SpectralStream(n_fft,hop,torch.hann_window(n_fft)+eps,center,lambda z:z)
            y=np.concatenate([stream.process(x[i:i+137]).numpy() for i in range(0,length,137)]+[stream.flush().numpy()])
            rows.append(dict(n_fft=n_fft,length=length,error=assert_close(x,y,atol=1e-5)))
    return rows


@torch.inference_mode()
def sampling_test(adapter):
    """Check the complete Stream.FM predictor/Euler graph against full forward."""
    from sgmse.feature_extractors import CompressedAmplitudeComplexSTFT
    kw=dict(adapter.cfg['model']['feature_extractor']);kw.pop('_target_')
    kw['sampling_rate']=adapter.sample_rate
    fe=CompressedAmplitudeComplexSTFT(**kw)
    x=torch.from_numpy(np.random.default_rng(913).normal(0,.03,1537).astype(np.float32))
    Y=fe(x[None,None])
    real=torch.cat((Y.real,Y.imag),dim=1).to(adapter.device)
    e=adapter.predictor(real)
    rng=torch.Generator().manual_seed(137)
    z=torch.cat([torch.randn(e[...,:1].shape,generator=rng) for _ in range(e.shape[-1])],dim=-1)/(2**.5)
    latent=e+adapter.sigma*z.to(adapter.device)
    for i in range(adapter.steps):
        t=torch.full((1,),i/adapter.steps,device=adapter.device)
        features=torch.cat((latent[:,:1],e[:,:1],real[:,:1],latent[:,1:],e[:,1:],real[:,1:]),dim=1)
        latent=latent+adapter.generator(features,time_cond=t)/adapter.steps
    latent=latent.cpu()
    full=fe.invert(torch.complex(latent[:,:1],latent[:,1:]),T_orig=len(x)).flatten().numpy()
    stream,_,_=run_audio(adapter,x.numpy(),adapter.sample_rate,100)
    return assert_close(full,stream,atol=3e-5,rtol=3e-4)


def synthesis_test():
    """Check OLA on changed spectra, including RT's small boundary window."""
    torch.manual_seed(139)
    x=torch.randn(3207)*.03
    window=torch.hann_window(400)+1e-3
    specs=[]
    def modify(spec):
        # Deliberately inconsistent overlapping frames, as after neural enhancement.
        spec=spec+torch.complex(torch.randn_like(spec.real),torch.randn_like(spec.real))*.001
        specs.append(spec)
        return spec
    dsp=SpectralStream(400,100,window,False,modify)
    y=torch.cat([dsp.process(x[i:i+1600]) for i in range(0,len(x),1600)]+[dsp.flush()])
    reference=torch.istft(torch.stack(specs,-1),400,100,window=window,center=False,length=len(x))
    return assert_close(reference.numpy(),y.numpy(),atol=1e-5)


def resampler_tests():
    """Changing packet boundaries must not restart the input sample-rate converter."""
    class IdentityAdapter:
        def __init__(self,sr):self.sample_rate=sr
        def reset(self):pass
        def make_dsp(self):return SpectralStream(320,160,torch.hann_window(320),True,lambda z:z)
    rows=[]
    for output_sr in (8000,16000):
        for input_sr in (16000,24000,32000,44100,48000):
            x=np.random.default_rng(input_sr).normal(0,.02,(input_sr+137,2)).astype(np.float32)
            ref=soxr.resample(x.mean(1),input_sr,output_sr,quality='HQ')
            results=[]
            for ms in (20,100):
                stream=AudioStream(IdentityAdapter(output_sr),input_sr)
                size=round(input_sr*ms/1000)
                results.append(np.concatenate([stream.process(x[i:i+size]) for i in range(0,len(x),size)]+[stream.flush()]))
            rows.append(dict(input_sr=input_sr,output_sr=output_sr,
                             offline_parity=assert_close(ref,results[0]),
                             packet_invariance=assert_close(*results)))
    return rows


@torch.inference_mode()
def model_tests(adapter):
    rng=np.random.default_rng(137)
    x=rng.normal(0,.02,round(adapter.sample_rate*.437)).astype(np.float32)
    # Packet-boundary independence and reproducible reset.
    a,_,_=run_audio(adapter,x,adapter.sample_rate,100)
    b,_,_=run_audio(adapter,x,adapter.sample_rate,20)
    packet=assert_close(a,b)
    c,_,_=run_audio(adapter,x,adapter.sample_rate,100)
    reset=assert_close(a,c)
    # Prefix emissions cannot depend on a different, not-yet-delivered suffix.
    out=[]
    for suffix in (np.zeros_like(x),rng.normal(0,.3,len(x)).astype(np.float32)):
        stream=AudioStream(adapter,adapter.sample_rate)
        before=stream.process(x).copy()
        stream.process(suffix);stream.flush()
        out.append(before)
    causal=assert_close(*out)
    short={}
    for length in (1,737):
        y,_,_=run_audio(adapter,np.zeros(length,np.float32),16000,100)
        short[str(length)]=dict(samples=len(y),finite=bool(np.isfinite(y).all()))
    recurrence=[]
    for module in getattr(adapter,'model',getattr(adapter,'predictor',torch.nn.Identity())).modules():
        if hasattr(module,'A_log') and hasattr(module,'step'):
            z=torch.randn(2,7,module.d_model,device=adapter.device)*.1
            full=module(z)
            conv,ssm=module.allocate_inference_cache(2)
            sequential=torch.cat([module.step(z[:,i:i+1],conv,ssm)[0] for i in range(7)],dim=1)
            recurrence.append(assert_close(full.cpu().numpy(),sequential.cpu().numpy(),atol=2e-5,rtol=2e-4))
            if len(recurrence)==2:break
    upstream=[]
    if hasattr(adapter,'models'):
        # For each Stream.FM backbone, frame stepping must equal official forward.
        for model in adapter.models:
            z=torch.randn(1,model.input_channels,256,7,device=adapter.device)*.1
            t=torch.full((1,),.4,device=adapter.device) if model.conditional else None
            full=model(z,time_cond=t)
            state=model.init_state(); ys=[]
            for i in range(z.shape[-1]):
                y,state=adapter.forward_step(model,z[...,i:i+1],state,t);ys.append(y)
            upstream.append(assert_close(full.cpu().numpy(),torch.cat(ys,-1).cpu().numpy(),atol=3e-5,rtol=3e-4))
    else:
        f=adapter.n_fft//2+1
        mag=torch.rand(1,f,7,device=adapter.device)
        pha=torch.rand_like(mag)*2-1
        if hasattr(adapter,'offline'):
            full=adapter.offline(mag,pha,adapter.exit_layer,0)[:2]
            adapter.reset()
            parts=[adapter.model(mag[...,i:i+1],pha[...,i:i+1],adapter.exit_layer,0) for i in range(7)]
            seq=[torch.stack([r[k] for r in parts],-1) for k in range(2)]
        else:
            adapter.model.set_streaming(False)
            full=adapter.model(mag,pha)[:2]
            adapter.model.set_streaming(True)
            parts=[adapter.model(mag[...,i:i+1],pha[...,i:i+1]) for i in range(7)]
            seq=[torch.cat([r[k] for r in parts],-1) for k in range(2)]
        upstream.append(assert_close(full[0].cpu().numpy(),seq[0].cpu().numpy(),atol=3e-5,rtol=3e-4))
        upstream.append(phase_error(full[1].cpu().numpy(),seq[1].cpu().numpy()))
    result = dict(packet_invariance=packet,reset=reset,no_future_access=causal,short_inputs=short,
                  mamba_recurrence=recurrence,official_forward_parity=upstream,
                  official_frontend_parity=frontend_tests(adapter))
    if adapter.device.type == 'npu' and adapter.metadata.get('exact_gelu_modules'):
        x = torch.linspace(-5, 5, 10001)
        reference = torch.nn.functional.gelu(x, approximate='none')
        raw = torch.nn.functional.gelu(x.to(adapter.device), approximate='none').cpu()
        module = next(m for m in adapter.model.modules() if isinstance(m, torch.nn.GELU))
        patched = module(x.to(adapter.device)).cpu()
        result['exact_gelu'] = dict(raw_api_error=error(reference.numpy(), raw.numpy()),
            patched=assert_close(reference.numpy(), patched.numpy(), atol=2e-6, rtol=1e-6))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model');p.add_argument('--device',default='cpu')
    p.add_argument('--sampling-only',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--compare',type=Path,nargs=2)
    args=p.parse_args();torch.set_num_threads(4);torch.manual_seed(137)
    if args.device.startswith('npu'):
        import torch_npu
        torch.npu.set_device(args.device)
        torch.npu.conv.allow_hf32 = False
        torch.npu.matmul.allow_hf32 = False
    if args.compare:
        left,right=args.compare;rows=[]
        if {f.name for f in left.glob('*.wav')} != {f.name for f in right.glob('*.wav')}:
            raise AssertionError('CPU and NPU file sets differ')
        for f in sorted(left.glob('*.wav')):
            if not (right/f.name).exists():raise FileNotFoundError(right/f.name)
            a,sr=sf.read(f);b,sr2=sf.read(right/f.name)
            if sr!=sr2:raise AssertionError('sample rate mismatch')
            e=error(a,b)
            # Predeclared waveform parity gate, before PCM16 clipping.
            passed=e['nrmse']<=1e-3 and e['rmse']<=1e-4 and e['max_abs']<=1e-2
            rows.append(dict(file=f.name,**e,passed=passed))
        result=dict(kind='cpu_npu_parity',thresholds=dict(nrmse=1e-3,rmse=1e-4,max_abs=1e-2),
                    files=rows,passed=bool(rows) and all(r['passed'] for r in rows))
    else:
        result=dict(dsp=dsp_tests(),changed_spectrum_synthesis=synthesis_test(),resampling=resampler_tests())
        if args.model:
            adapter=load_adapter(args.model,args.device)
            if not args.sampling_only:result['model']=model_tests(adapter)
            if hasattr(adapter,'models'):result['complete_sampling_parity']=sampling_test(adapter)
        result['passed']=True
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
