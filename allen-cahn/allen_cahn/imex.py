"""Numerical routines retained from the paper implementation."""

from __future__ import annotations

import math
import numpy as np


def make_wavenumbers(n: int, L: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = 2.0 * math.pi * np.fft.fftfreq(n, d=L / n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k2 = kx * kx + ky * ky
    return kx, ky, k2


def residual_l2(u: np.ndarray, f: np.ndarray, eps: float, k2: np.ndarray) -> float:
    lap_u = np.fft.ifft2(-k2 * np.fft.fft2(u)).real
    r = -(eps * eps) * lap_u + u * u * u - u - f
    return float(np.sqrt(np.mean(r * r)))


def energy_value(u: np.ndarray, f: np.ndarray, eps: float, kx: np.ndarray, ky: np.ndarray) -> float:
    uhat = np.fft.fft2(u)
    ux = np.fft.ifft2(1j * kx * uhat).real
    uy = np.fft.ifft2(1j * ky * uhat).real
    density = 0.5 * (eps * eps) * (ux * ux + uy * uy) + 0.25 * ((u * u - 1.0) ** 2) - f * u
    return float(np.mean(density))


def solve_steady_imex(
    u0: np.ndarray,
    f: np.ndarray,
    eps: float,
    k2: np.ndarray,
    *,
    dt: float,
    max_steps: int,
    tol: float,
) -> tuple[np.ndarray, bool, int, float]:
    denom = 1.0 + dt * eps * eps * k2
    one_plus_dt = 1.0 + dt
    dt_f = dt * f
    u = u0.astype(np.float64, copy=True)
    res = residual_l2(u, f, eps, k2)
    if res < tol:
        return u, True, 0, res

    for step in range(1, max_steps + 1):
        rhs = one_plus_dt * u - dt * (u * u * u) + dt_f
        u = np.fft.ifft2(np.fft.fft2(rhs) / denom).real
        res = residual_l2(u, f, eps, k2)
        if res < tol:
            return u, True, step, res
    return u, False, max_steps, res


def solve_with_fallback(
    u0: np.ndarray,
    f: np.ndarray,
    eps: float,
    kx: np.ndarray,
    ky: np.ndarray,
    k2: np.ndarray,
    *,
    dt_schedule: list[float],
    max_steps: int,
    tol: float,
) -> tuple[np.ndarray, dict]:
    best_u = u0.astype(np.float64, copy=True)
    best = {
        "steps": int(max_steps),
        "final_residual_l2": float("inf"),
        "final_energy": float("inf"),
        "converged": False,
        "dt_used": float(dt_schedule[-1]),
        "retry_count": int(max(0, len(dt_schedule) - 1)),
    }
    for retry_count, dt in enumerate(dt_schedule):
        u, converged, steps, final_res = solve_steady_imex(
            u0,
            f,
            eps,
            k2,
            dt=dt,
            max_steps=max_steps,
            tol=tol,
        )
        final_eng = energy_value(u, f, eps, kx, ky)
        if converged or final_res < best["final_residual_l2"]:
            best_u = u
            best = {
                "steps": int(steps),
                "final_residual_l2": float(final_res),
                "final_energy": float(final_eng),
                "converged": bool(converged),
                "dt_used": float(dt),
                "retry_count": int(retry_count),
            }
        if converged:
            break
    return best_u.astype(np.float32), best
