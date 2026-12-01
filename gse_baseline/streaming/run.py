"""Example: python -m gse_baseline.streaming.run --model rt_semamba_kd1 --manifest ... --output ..."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import numpy as np
import soundfile as sf
import torch
from .adapters import load_adapter
from .dsp import AudioStream


def sync(device):
    if str(device).startswith('npu'):
        torch.npu.synchronize(device)


@torch.inference_mode()
def run_audio(adapter, audio, sr, chunk_ms=100, paced=False):
    stream = AudioStream(adapter, sr)
    size = round(sr*chunk_ms/1000)
    if size < 1 or len(audio) < 1:
        raise ValueError('Require positive packet length and nonempty audio')
    outputs, events = [], []
    start = time.perf_counter()
    virtual_finish = 0.
    emitted = 0
    for offset in range(0, len(audio), size):
        end = min(offset+size, len(audio))
        arrival = end/sr
        if paced:
            time.sleep(max(0., start+arrival-time.perf_counter()))
        sync(adapter.device)
        t0 = time.perf_counter()
        y = stream.process(audio[offset:end])
        sync(adapter.device)
        elapsed = time.perf_counter()-t0
        virtual_finish = max(arrival, virtual_finish)+elapsed
        outputs.append(y)
        emitted += len(y)
        events.append(dict(input_samples=end, output_samples=len(y), process_ms=elapsed*1000,
                           packet_duration_ms=(end-offset)/sr*1000, emitted_samples=emitted,
                           arrival_s=arrival, virtual_finish_s=virtual_finish,
                           backlog_ms=(virtual_finish-arrival)*1000,
                           output_lag_ms=(arrival-emitted/adapter.sample_rate)*1000,
                           wall_finish_s=time.perf_counter()-start,
                           resampler_pending_samples=stream.resampler.delay() if stream.resampler else 0))
    t0 = time.perf_counter()
    tail=stream.flush()
    outputs.append(tail)
    sync(adapter.device)
    flush_s = time.perf_counter()-t0
    y = np.concatenate(outputs)
    if not np.isfinite(y).all():
        raise RuntimeError('Non-finite model output; no silent nan_to_num')
    expected = round(len(audio)*adapter.sample_rate/sr)
    if abs(len(y)-expected)>1:
        raise RuntimeError(f'Length mismatch {len(y)} vs {expected}')
    ms = np.array([e['process_ms'] for e in events])
    first = next((e for e in events if e['output_samples']), None)
    eof_finish=max(virtual_finish,len(audio)/sr)+flush_s
    first_virtual=first['virtual_finish_s'] if first else (eof_finish if len(tail) else None)
    first_arrival=first['arrival_s'] if first else (len(audio)/sr if len(tail) else None)
    metrics = dict(duration_s=len(audio)/sr, rtf=(ms.sum()/1000+flush_s)/(len(audio)/sr),
                   p50_ms=float(np.percentile(ms,50)), p95_ms=float(np.percentile(ms,95)),
                   p99_ms=float(np.percentile(ms,99)), deadline_miss_rate=float((ms>chunk_ms).mean()),
                   flush_ms=flush_s*1000, first_output_virtual_ms=first_virtual*1000 if first_virtual is not None else None,
                   first_output_input_ms=first_arrival*1000 if first_arrival is not None else None,
                   first_output_at_eof=first is None, eof_finish_s=eof_finish,
                   max_backlog_ms=max(e['backlog_ms'] for e in events),
                   peak=float(np.abs(y).max()), pcm16_saturation_fraction=float((np.abs(y)>1).mean()),
                   output_samples=len(y), output_sr=adapter.sample_rate, frames=stream.dsp.frames)
    return y, metrics, events


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,choices=['streamfm','realtime_reuse','rt_semamba_kd1','rt_semamba_kd8'])
    p.add_argument('--device',default='cpu')
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--chunk-ms',type=int,default=100)
    p.add_argument('--paced',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--num-shards',type=int,default=1)
    p.add_argument('--shard-index',type=int,default=0)
    args=p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Choose an empty output directory; preserve previous partial/completed results')
    if args.device.startswith('npu'):
        import torch_npu
        torch.npu.set_device(args.device)
        # Match the FP32 CPU reference; do not silently use HF32 convolutions.
        torch.npu.conv.allow_hf32 = False
        torch.npu.matmul.allow_hf32 = False
    if args.chunk_ms<=0 or args.cpu_threads<=0:raise ValueError('Positive chunk and thread counts required')
    if not 0<=args.shard_index<args.num_shards:raise ValueError('Invalid shard index/count')
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(137)
    adapter=load_adapter(args.model,args.device)
    networks=getattr(adapter,'models',[adapter.model] if hasattr(adapter,'model') else [])
    placement={str(p.device) for m in networks for p in m.parameters()}
    if placement != {str(adapter.device)}:
        raise RuntimeError(f'Unexpected network placement: {placement}')
    args.output.mkdir(parents=True,exist_ok=True)
    run_name = '__'.join(args.output.resolve().parts[-3:])
    config=dict(adapter.metadata,run_name=run_name,chunk_ms=args.chunk_ms,device=args.device,batch_size=1,node=socket.gethostname(),
                learning_rate=None,warmup_steps=None,cond_drop_prob=None,cfg_strength=None,
                checkpoints=[dict(path=str(c),sha256=digest(c)) for c in adapter.checkpoints],
                config=str(adapter.config_path),config_sha256=digest(adapter.config_path),
                precision='fp32',paced=args.paced,torch_version=torch.__version__,
                cpu_threads=args.cpu_threads,network_devices=sorted(placement),
                spectral_device='cpu',resampler='soxr HQ stateful',
                manifest=str(args.manifest.resolve()),manifest_sha256=digest(args.manifest))
    if args.device.startswith('npu'):
        config.update(torch_npu_version=torch_npu.__version__,
                      conv_allow_hf32=torch.npu.conv.allow_hf32,
                      matmul_allow_hf32=torch.npu.matmul.allow_hf32,
                      visible_physical_devices=os.environ.get('ASCEND_VISIBLE_DEVICES'))
    config['implementation_sha256'] = {name: digest(Path(__file__).with_name(name))
        for name in ('adapters.py', 'dsp.py', 'mamba.py', 'run.py')}
    config.update(num_shards=args.num_shards,shard_index=args.shard_index)
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    entries=json.loads(args.manifest.read_text())['files']
    if args.limit:entries=entries[:args.limit]
    entries=entries[args.shard_index::args.num_shards]
    if not entries:raise ValueError('Empty selection')
    with torch.inference_mode():
        # Separate warmup sequence; reset all model and DSP states afterwards.
        run_audio(adapter,np.zeros(round(adapter.sample_rate*.3),np.float32),adapter.sample_rate,args.chunk_ms)
        rows=[]
        for entry in entries:
            path=Path(entry['path'])
            audio,sr=sf.read(path,dtype='float32',always_2d=True)
            y,metrics,events=run_audio(adapter,audio,sr,args.chunk_ms,args.paced)
            sf.write(args.output/(path.stem+'.wav'),y,adapter.sample_rate,subtype='FLOAT')
            row=dict(file=path.stem,input=str(path),**metrics);rows.append(row)
            (args.output/(path.stem+'.timing.json')).write_text(json.dumps(events,indent=2)+'\n')
            (args.output/'progress.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(json.dumps(row),flush=True)
    summary=dict(config=config,num_files=len(rows),files=rows,status='complete')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (args.output/'wandb_metrics.json').write_text(json.dumps(dict(project='dream-gsr',name=run_name,
        config=config,history=rows,summary={'streaming/rtf':sum(r['rtf']*r['duration_s'] for r in rows)/sum(r['duration_s'] for r in rows)}),indent=2)+'\n')


if __name__=='__main__':main()
