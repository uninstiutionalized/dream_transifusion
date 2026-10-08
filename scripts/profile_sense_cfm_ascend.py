"""Run the existing training entry point with synchronized stage timing.

Accepts the same CLI arguments as train_sense_cfm_ascend.py. Use an isolated
output directory and a small update limit; synchronization is diagnostic only.
"""
import json
import os
import time
from pathlib import Path

import torch
import train_sense_cfm_ascend as training


def main():
    original_builder = training._build_trainer_class

    def build():
        base = original_builder()

        class ProfileTrainer(base):
            def train_exact(self, *args, **kwargs):
                acc = self.accelerator
                if acc.device.type != 'npu':
                    raise RuntimeError(f'Profiler requires NPU, got {acc.device}')
                rank = acc.process_index
                out = Path(self.checkpoint_path)
                out.mkdir(parents=True, exist_ok=True)
                metrics = {}
                def sync():
                    torch.npu.synchronize(acc.device)
                def wrap(obj, name, label):
                    original = getattr(obj, name)
                    def timed(*a, **kw):
                        sync()
                        start = time.perf_counter()
                        result = original(*a, **kw)
                        sync()
                        metrics[label] = metrics.get(label, 0.) + time.perf_counter() - start
                        return result
                    setattr(obj, name, timed)
                wrap(self.batch_processor.s3, 'encode', 's3_s')
                wrap(self.batch_processor.mel_spec, 'forward', 'mel_s')
                wrap(self.model, 'forward', 'forward_s')
                wrap(acc, 'backward', 'backward_s')
                wrap(acc, 'clip_grad_norm_', 'clip_s')
                wrap(self.optimizer, 'step', 'optimizer_s')
                original_zero = self.optimizer.zero_grad
                sync()
                last = time.perf_counter()
                step = 0
                def zero(*a, **kw):
                    nonlocal last, step
                    result = original_zero(*a, **kw)
                    sync()
                    now = time.perf_counter()
                    step += 1
                    record = dict(rank=rank, step=step, total_s=now-last,
                                  device=str(acc.device), threads=torch.get_num_threads(), **metrics)
                    with (out / f'timing_rank{rank}.jsonl').open('a') as handle:
                        handle.write(json.dumps(record) + '\n')
                    print('CFM_PROFILE ' + json.dumps(record), flush=True)
                    metrics.clear()
                    last = now
                    return result
                self.optimizer.zero_grad = zero
                return super().train_exact(*args, **kwargs)
        return ProfileTrainer
    training._build_trainer_class = build
    training.main()


if __name__ == '__main__':
    main()
