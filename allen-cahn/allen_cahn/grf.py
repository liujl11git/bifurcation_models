"""Numerical routines retained from the paper implementation."""

from __future__ import annotations

import math
import numpy as np


def sample_grf_stack(
    *,
    num_samples: int,
    num_trajectories: int,
    n: int,
    domain_length: float,
    scale: float,
    alpha: float,
    ell: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dx = domain_length / max(n - 1, 1)
    kx = 2.0 * math.pi * np.fft.fftfreq(n, d=dx)
    ky = 2.0 * math.pi * np.fft.fftfreq(n, d=dx)
    kx, ky = np.meshgrid(kx, ky, indexing="ij")
    k2 = kx * kx + ky * ky
    filt = np.exp(-k2 / (2.0 * ell * ell)) / np.power(1.0 + k2, alpha / 2.0)

    out = np.zeros((num_samples, num_trajectories, n, n), dtype=np.float32)
    for i in range(num_samples):
        for j in range(num_trajectories):
            coeff = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            coeff[0, 0] = 0.0
            field = np.fft.ifft2(coeff * filt).real
            field -= field.mean()
            field /= field.std() + 1e-6
            out[i, j] = (scale * field).astype(np.float32)
    return out
