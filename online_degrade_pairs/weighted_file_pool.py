"""Weighted pools of audio file paths for noise / RIR sampling."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence


class WeightedFilePool:
    """Sample a path by first picking a source by weight, then a file uniformly."""

    def __init__(
        self,
        pools: Sequence[tuple[str, Sequence[Path], float]],
    ) -> None:
        self.names: list[str] = []
        self.pools: list[list[Path]] = []
        weights: list[float] = []
        for name, files, weight in pools:
            file_list = [Path(p) for p in files]
            if not file_list:
                continue
            if float(weight) <= 0:
                raise ValueError(f"Pool {name!r} weight must be > 0, got {weight}")
            self.names.append(str(name))
            self.pools.append(file_list)
            weights.append(float(weight))
        if not self.pools:
            self.weights: list[float] = []
            self._cumulative: list[float] = []
            return
        total = sum(weights)
        self.weights = [w / total for w in weights]
        running = 0.0
        self._cumulative = []
        for w in self.weights:
            running += w
            self._cumulative.append(running)

    def __bool__(self) -> bool:
        return bool(self.pools)

    def __len__(self) -> int:
        return sum(len(pool) for pool in self.pools)

    @property
    def num_sources(self) -> int:
        return len(self.pools)

    def all_files(self) -> list[Path]:
        files: list[Path] = []
        for pool in self.pools:
            files.extend(pool)
        return files

    def sample(self) -> tuple[Path, str]:
        if not self.pools:
            raise RuntimeError("Cannot sample from an empty WeightedFilePool")
        draw = random.random()
        source_index = 0
        for index, threshold in enumerate(self._cumulative):
            if draw <= threshold:
                source_index = index
                break
        else:
            source_index = len(self.pools) - 1
        path = random.choice(self.pools[source_index])
        return path, self.names[source_index]

    def summary(self) -> list[dict[str, object]]:
        return [
            {
                "name": name,
                "num_files": len(pool),
                "weight": weight,
            }
            for name, pool, weight in zip(self.names, self.pools, self.weights)
        ]
