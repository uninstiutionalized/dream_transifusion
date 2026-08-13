# enhance_dream/diffusion_mask.py

from __future__ import annotations

import math
import random

import torch


def sample_mask_ratio(
    min_ratio: float = 0.1,
    max_ratio: float = 1.0,
    schedule: str = "cosine",
) -> float:
    t = random.random()

    if schedule == "uniform":
        r = t
    elif schedule == "cosine":
        r = math.cos((1.0 - t) * math.pi / 2.0)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    return min_ratio + (max_ratio - min_ratio) * r


def _sample_random_mask(length: int, num_mask: int, device: torch.device) -> torch.BoolTensor:
    mask = torch.zeros(length, dtype=torch.bool, device=device)
    if num_mask <= 0:
        return mask
    indices = torch.randperm(length, device=device)[:num_mask]
    mask[indices] = True
    return mask


def _sample_span_mask(
    length: int,
    num_mask: int,
    device: torch.device,
    span_min: int,
    span_max: int,
) -> torch.BoolTensor:
    mask = torch.zeros(length, dtype=torch.bool, device=device)
    if num_mask <= 0:
        return mask

    span_min = max(1, min(span_min, length))
    span_max = max(span_min, min(span_max, length))

    attempts = 0
    while int(mask.sum().item()) < num_mask and attempts < length * 4:
        remaining = num_mask - int(mask.sum().item())
        span_len = random.randint(span_min, span_max)
        span_len = max(1, min(span_len, remaining, length))
        start = random.randint(0, length - span_len)
        mask[start:start + span_len] = True
        attempts += 1

    if int(mask.sum().item()) < num_mask:
        missing = num_mask - int(mask.sum().item())
        candidates = (~mask).nonzero(as_tuple=False).flatten()
        if candidates.numel() > 0:
            chosen = candidates[torch.randperm(candidates.numel(), device=device)[:missing]]
            mask[chosen] = True

    return mask


def sample_token_mask(
    batch_size: int,
    length: int,
    mask_ratio: float,
    pattern: str = "mixed",
    span_min: int = 5,
    span_max: int = 50,
    device: torch.device | None = None,
    lengths: torch.Tensor | None = None,
) -> torch.BoolTensor:
    if pattern not in {"random", "span", "mixed"}:
        raise ValueError(f"Unknown mask pattern: {pattern}")
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")

    device = device or torch.device("cpu")
    ratio = max(0.0, min(1.0, float(mask_ratio)))

    masks = []
    for index in range(batch_size):
        valid_len = int(lengths[index].item()) if lengths is not None else length
        valid_len = max(1, min(valid_len, length))
        num_mask = max(1, min(valid_len, int(round(valid_len * ratio))))

        item_pattern = pattern
        if pattern == "mixed":
            item_pattern = "span" if random.random() < 0.5 else "random"

        if item_pattern == "random":
            valid_mask = _sample_random_mask(valid_len, num_mask, device)
        else:
            valid_mask = _sample_span_mask(
                length=valid_len,
                num_mask=num_mask,
                device=device,
                span_min=span_min,
                span_max=span_max,
            )
        if valid_len == length:
            masks.append(valid_mask)
        else:
            row = torch.zeros(length, dtype=torch.bool, device=device)
            row[:valid_len] = valid_mask
            masks.append(row)

    return torch.stack(masks, dim=0)
