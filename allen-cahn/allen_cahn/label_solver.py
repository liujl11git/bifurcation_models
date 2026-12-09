"""Numerical routines retained from the paper implementation."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class TrialInfo:
    init_name: str
    steps: int
    residual_l2: float
    wall_time: float
    dt_used: float
    converged: bool
    retry_count: int


def make_wavenumbers(n: int, L: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = 2.0 * math.pi * np.fft.fftfreq(n, d=L / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    K2 = KX * KX + KY * KY
    return KX, KY, K2


def energy(u: np.ndarray, f: np.ndarray, eps: float, KX: np.ndarray, KY: np.ndarray) -> float:
    uhat = np.fft.fft2(u)
    ux = np.fft.ifft2(1j * KX * uhat).real
    uy = np.fft.ifft2(1j * KY * uhat).real
    dens = 0.5 * eps**2 * (ux**2 + uy**2) + 0.25 * (u**2 - 1.0) ** 2 - f * u
    return float(dens.mean())


def sample_grf_initialization(
    n: int,
    L: float,
    rng: np.random.Generator,
    *,
    scale: float,
    alpha: float,
    ell: float,
    mean: float = 0.0,
) -> np.ndarray:
    _, _, K2 = make_wavenumbers(n=n, L=L)
    coeff = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    coeff[0, 0] = 0.0
    filt = np.exp(-K2 / (2.0 * ell * ell)) / (1.0 + K2) ** (alpha / 2.0)
    field = np.fft.ifft2(coeff * filt).real
    field -= field.mean()
    field /= field.std() + 1e-12
    return (scale * field + mean).astype(np.float32)


def solve_steady_imex(
    u0: np.ndarray,
    f: np.ndarray,
    eps: float,
    K2: np.ndarray,
    *,
    dt: float,
    max_steps: int,
    check_every: int,
    tol: float,
) -> Tuple[np.ndarray, int, float, bool]:
    denom = 1.0 + dt * eps * eps * K2
    one_plus_dt = 1.0 + dt
    dt_f = dt * f
    u = u0.astype(np.float64, copy=True)

    for step in range(1, max_steps + 1):
        rhs = one_plus_dt * u - dt * (u * u * u) + dt_f
        u = np.fft.ifft2(np.fft.fft2(rhs) / denom).real

        if step % check_every == 0 or step == max_steps:
            lap_u = np.fft.ifft2(-K2 * np.fft.fft2(u)).real
            residual = -eps * eps * lap_u + u * u * u - u - f
            residual_l2 = float(np.sqrt(np.mean(residual * residual)))
            if residual_l2 < tol:
                return u.astype(np.float32), step, residual_l2, True

    lap_u = np.fft.ifft2(-K2 * np.fft.fft2(u)).real
    residual = -eps * eps * lap_u + u * u * u - u - f
    residual_l2 = float(np.sqrt(np.mean(residual * residual)))
    return u.astype(np.float32), max_steps, residual_l2, False


def solve_with_fallback(
    u0: np.ndarray,
    f: np.ndarray,
    eps: float,
    K2: np.ndarray,
    *,
    dt_schedule: List[float],
    max_steps: int,
    check_every: int,
    tol: float,
) -> Tuple[np.ndarray, TrialInfo]:
    best_u = u0.astype(np.float32, copy=True)
    best_info = TrialInfo(
        init_name="",
        steps=max_steps,
        residual_l2=float("inf"),
        wall_time=0.0,
        dt_used=dt_schedule[-1],
        converged=False,
        retry_count=max(0, len(dt_schedule) - 1),
    )

    for retry_count, dt in enumerate(dt_schedule):
        t0 = time.perf_counter()
        u, steps, residual_l2, converged = solve_steady_imex(
            u0,
            f,
            eps,
            K2,
            dt=dt,
            max_steps=max_steps,
            check_every=check_every,
            tol=tol,
        )
        wall_time = time.perf_counter() - t0
        info = TrialInfo(
            init_name="",
            steps=steps,
            residual_l2=residual_l2,
            wall_time=wall_time,
            dt_used=dt,
            converged=converged,
            retry_count=retry_count,
        )
        if converged or residual_l2 < best_info.residual_l2:
            best_u = u
            best_info = info
        if converged:
            break

    return best_u, best_info
