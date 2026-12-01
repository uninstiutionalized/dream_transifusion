"""Profile three 100 ms packets after stateful warmup; not a latency benchmark."""
import argparse
import json
from pathlib import Path
import soundfile as sf
import torch
from .adapters import load_adapter
from .dsp import AudioStream


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--device', required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    import torch_npu
    torch.set_num_threads(4)
    torch.npu.set_device(a.device)
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False
    adapter = load_adapter(a.model, a.device)
    stream = AudioStream(adapter, sf.info(a.input).samplerate)
    audio, sr = sf.read(a.input, dtype='float32', always_2d=True)
    size = round(sr*.1)
    if len(audio) < 8*size: raise ValueError('Need at least 0.8 seconds')
    for i in range(5): stream.process(audio[i*size:(i+1)*size])
    torch.npu.synchronize(a.device)
    a.output.mkdir(parents=True, exist_ok=False)
    activities = [torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU]
    with torch_npu.profiler.profile(activities=activities, record_shapes=True,
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=3, repeat=1),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(a.output))) as prof:
        for i in range(5, 8):
            with torch.profiler.record_function('streaming_100ms_packet'):
                stream.process(audio[i*size:(i+1)*size])
                torch.npu.synchronize(a.device)
            prof.step()
    (a.output/'metadata.json').write_text(json.dumps(dict(model=a.model, device=a.device,
        input=str(a.input), packets=3, warmup_packets=5, batch=1, precision='fp32',
        profiling_overhead=True, model_config=adapter.metadata), indent=2)+'\n')
    print('PROFILE_COMPLETE', str(a.output), flush=True)


if __name__ == '__main__':
    main()
