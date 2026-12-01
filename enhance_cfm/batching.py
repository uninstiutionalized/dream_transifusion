"""Weighted file draws, duration grouping, bounded padded frames, explicit cursor."""
import bisect
import math
import random


class FrameSampler:
    def __init__(self, durations, weights, *, frame_budget, max_samples, max_seconds,
                 world_size=1, rank=0, window_samples=65536, seed=666,
                 cursor=(0, 0), stress=False):
        self.durations = durations
        self.frame_budget = int(frame_budget)
        self.max_samples = int(max_samples)
        self.max_seconds = float(max_seconds)
        self.world_size, self.rank = int(world_size), int(rank)
        self.window_samples = int(window_samples)
        self.seed, self.cursor, self.stress = int(seed), tuple(cursor), stress
        self.closed = False
        if (not durations or len(durations) != len(weights) or any(len(x) == 0 for x in durations)
                or not 0 <= rank < world_size or self.frame_budget < math.ceil(max_seconds * 24000 / 256)
                or max_samples < 1 or window_samples < world_size or window_samples % world_size):
            raise ValueError(f'Invalid duration/frame/rank/window configuration: world={world_size} rank={rank} frame_budget={self.frame_budget} max_samples={max_samples} window={window_samples} max_seconds={max_seconds}')
        self.cumulative = []
        for w in weights:
            if not math.isfinite(w) or w <= 0:
                raise ValueError('Weights must be finite and positive')
            self.cumulative.append(float(w) + (self.cumulative[-1] if self.cumulative else 0))

    def window(self, number):
        rng = random.Random(self.seed + number * 1000003)
        rows = []
        for _ in range(self.window_samples):
            source = min(bisect.bisect_right(self.cumulative, rng.random() * self.cumulative[-1]),
                         len(self.durations) - 1)
            index = rng.randrange(len(self.durations[source]))
            # Small metadata/MP3 decoding discrepancies are allowed for in allocation.
            seconds = min(self.durations[source][index] + .06, self.max_seconds)
            frames = max(1, math.ceil(seconds * 24000 / 256))
            rows.append((frames, source, index))
        rows.sort(key=lambda r: r[0])
        batches, batch = [], []
        for start in range(0, len(rows), self.world_size):
            group = rows[start:start + self.world_size]
            local_count = (len(batch) + self.world_size) // self.world_size
            if batch and (local_count > self.max_samples or local_count * group[-1][0] > self.frame_budget):
                batches.append(batch)
                batch = []
            batch.extend(group)
        if batch:
            batches.append(batch)
        if self.stress:
            return [max(batches, key=lambda b: len(b) * b[-1][0] ** 2),
                    max(batches, key=lambda b: len(b) * b[-1][0]),
                    max(batches, key=len)]
        rng.shuffle(batches)
        for batch in batches:
            rng.shuffle(batch)
        return batches

    def close(self):
        """Stop dispatching tickets; already-prefetched pairs can be drained."""
        self.closed = True

    def __iter__(self):
        window, offset = self.cursor
        while not self.closed:
            batches = self.window(window)
            if not 0 <= offset <= len(batches):
                raise ValueError('Invalid saved batch cursor')
            for slot in range(offset, len(batches)):
                if self.closed:
                    return
                following = (window, slot + 1) if slot + 1 < len(batches) else (window + 1, 0)
                batch = batches[slot]
                # Each rank has the same count and closely matched lengths.
                local = batch[self.rank::self.world_size]
                yield [(source, index,
                        self.seed + window * 1000000007 + slot * 100003 + i * self.world_size + self.rank,
                        following) for i, (_, source, index) in enumerate(local)]
            window, offset = window + 1, 0


def stage_for_frames(config, frames):
    return 1 if frames < config['stages'][0]['target_frames'] else 2


def stage_for_progress(config, frames, update):
    if 'target_updates' in config['stages'][0]:
        return 1 if update < config['stages'][0]['target_updates'] else 2
    return stage_for_frames(config, frames)


def training_finished(config, frames, update):
    last = config['stages'][-1]
    return update >= last['target_updates'] if 'target_updates' in last else frames >= last['target_frames']


def learning_rate(config, stage, frames, update=None):
    spec = config['stages'][stage - 1]
    by_update = 'target_updates' in spec
    target_key, warmup_key = ('target_updates', 'warmup_updates') if by_update else ('target_frames', 'warmup_frames')
    if by_update and update is None:
        raise ValueError('Step-based scheduling requires the consumed update count')
    previous = 0 if stage == 1 else config['stages'][0][target_key]
    progress = max(0, (update if by_update else frames) - previous)
    warmup = spec[warmup_key]
    nominal = 1 if by_update else config['batch']['frames_per_rank'] * config['world_size']
    if warmup and progress < warmup:
        ratio = min(1., (progress + nominal) / warmup)
    else:
        fraction = min(1., max(0., (progress - warmup) / (spec[target_key] - previous - warmup)))
        ratio = 1. - .9 * fraction
    return spec['learning_rate'] * ratio
