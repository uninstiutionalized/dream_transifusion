"""Waveform error metrics usable without importing an accelerator runtime."""
import numpy as np


def error(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise AssertionError((a.shape, b.shape))
    delta = a - b
    return dict(max_abs=float(np.abs(delta).max()),
                rmse=float(np.sqrt(np.mean(delta*delta))),
                nrmse=float(np.linalg.norm(delta)/max(np.linalg.norm(a), 1e-8)),
                correlation=float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
                    if np.std(a)>1e-8 and np.std(b)>1e-8 else None)
