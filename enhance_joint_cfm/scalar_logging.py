"""Sparse TensorBoard windows; raw per-update records remain in JSONL."""


class ScalarWindow:
    def __init__(self, interval, first_update):
        self.interval = interval
        self.first_update = first_update
        self.sums = {}
        self.counts = {}

    def add(self, scalars, update, *, final=False):
        for key, value in scalars.items():
            self.sums[key] = self.sums.get(key, 0.0) + value
            self.counts[key] = self.counts.get(key, 0) + 1
        boundary = update % self.interval == 0 or final
        if not boundary and update != self.first_update:
            return None
        result = {key: value / self.counts[key] for key, value in self.sums.items()}
        # Learning rates and cumulative counters describe the window endpoint.
        for key, value in scalars.items():
            if key.startswith('train/lr_') or key in (
                'train/update', 'train/stage_update', 'train/stage', 'train/rank',
                'train/consumed_audio_hours', 'train/peak_allocated_gib',
                'train/peak_reserved_gib',
            ):
                result[key] = value
        if boundary:
            self.sums.clear()
            self.counts.clear()
        return result
