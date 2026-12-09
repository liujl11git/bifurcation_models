"""Numerical routines retained from the paper implementation."""

from __future__ import annotations

import math
from typing import Dict, Tuple
import numpy as np


def make_wavenumbers(n: int, L: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = 2.0 * math.pi * np.fft.fftfreq(n, d=L / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    K2 = KX * KX + KY * KY
    return KX, KY, K2


def sample_grf_forcing(
    n: int,
    L: float,
    rng: np.random.Generator,
    *,
    amp: float,
    alpha: float,
    ell: float,
    mean: float = 0.0,
    zero_mode_random: bool = False,
) -> np.ndarray:
    """
    Sample a smooth periodic random field via filtered Fourier coefficients.

    Parameters
    ----------
    amp:
        Target standard deviation of the sampled field after filtering.
    alpha:
        Power-law spectral decay. Larger alpha => smoother field.
    ell:
        Gaussian low-pass parameter in Fourier space. Smaller ell => lower-frequency field.
    mean:
        Constant mean added back after sampling.
    zero_mode_random:
        If False, set the Fourier zero mode to zero before inverse FFT and then add `mean`.
        This is the most natural choice for zero-mean forcing families.
    """
    KX, KY, K2 = make_wavenumbers(n=n, L=L)
    coeff = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))

    # Smooth low-pass GRF in Fourier space.
    filt = np.exp(-K2 / (2.0 * ell * ell)) / (1.0 + K2) ** (alpha / 2.0)

    if not zero_mode_random:
        coeff[0, 0] = 0.0

    field = np.fft.ifft2(coeff * filt).real
    field -= field.mean()
    field /= field.std() + 1e-12
    field = amp * field + mean
    return field.astype(np.float32)


def generate_dataset(
    *,
    n_train: int,
    n_test: int,
    n: int,
    L: float,
    eps_min: float,
    eps_max: float,
    amp_min: float,
    amp_max: float,
    alpha_min: float,
    alpha_max: float,
    ell_min: float,
    ell_max: float,
    mean_min: float,
    mean_max: float,
    seed: int,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    total = n_train + n_test

    forcing = np.empty((total, n, n), dtype=np.float32)
    eps_arr = np.empty((total,), dtype=np.float32)
    amp_arr = np.empty((total,), dtype=np.float32)
    alpha_arr = np.empty((total,), dtype=np.float32)
    ell_arr = np.empty((total,), dtype=np.float32)
    mean_arr = np.empty((total,), dtype=np.float32)

    for i in range(total):
        eps = float(rng.uniform(eps_min, eps_max))
        amp = float(rng.uniform(amp_min, amp_max))
        alpha = float(rng.uniform(alpha_min, alpha_max))
        ell = float(rng.uniform(ell_min, ell_max))
        mean = float(rng.uniform(mean_min, mean_max))

        forcing[i] = sample_grf_forcing(
            n=n, L=L, rng=rng, amp=amp, alpha=alpha, ell=ell, mean=mean, zero_mode_random=False
        )
        eps_arr[i] = eps
        amp_arr[i] = amp
        alpha_arr[i] = alpha
        ell_arr[i] = ell
        mean_arr[i] = mean

    return {
        "forcing_train": forcing[:n_train],
        "forcing_test": forcing[n_train:],
        "eps_train": eps_arr[:n_train],
        "eps_test": eps_arr[n_train:],
        "amp_all": amp_arr,
        "alpha_all": alpha_arr,
        "ell_all": ell_arr,
        "mean_all": mean_arr,
    }
