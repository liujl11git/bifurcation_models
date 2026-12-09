"""Numerical routines retained from the paper implementation."""

from __future__ import annotations

import numpy as np
import torch


def get_grid_wavenumbers(
    size: int, domain_length: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    k = 2.0 * np.pi * torch.fft.fftfreq(size, d=domain_length / size, device=device)
    ky, kx = torch.meshgrid(k, k, indexing="ij")
    return kx, ky


def allen_cahn_energy_loss_periodic(
    u: torch.Tensor,
    forcing: torch.Tensor,
    eps: torch.Tensor,
    *,
    domain_length: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    size = u.shape[-1]
    kx, ky = get_grid_wavenumbers(size, domain_length, u.device)
    uhat = torch.fft.fft2(u)
    ux = torch.fft.ifft2(1j * kx.unsqueeze(0) * uhat).real
    uy = torch.fft.ifft2(1j * ky.unsqueeze(0) * uhat).real

    eps_term = eps.view(-1, 1, 1)
    density = 0.5 * (eps_term**2) * (ux.square() + uy.square())
    density = density + 0.25 * (u.square() - 1.0).square() - forcing * u
    energy_per_sample = density.mean(dim=(-2, -1))
    return energy_per_sample.mean(), energy_per_sample


def allen_cahn_residual_l2_periodic(
    u: torch.Tensor,
    forcing: torch.Tensor,
    eps: torch.Tensor,
    *,
    domain_length: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    size = u.shape[-1]
    kx, ky = get_grid_wavenumbers(size, domain_length, u.device)
    k2 = kx.square() + ky.square()
    uhat = torch.fft.fft2(u)
    lap_u = torch.fft.ifft2(-k2.unsqueeze(0) * uhat).real
    eps_term = eps.view(-1, 1, 1)
    residual = -(eps_term**2) * lap_u + u.pow(3) - u - forcing
    residual_per_sample = torch.sqrt(torch.mean(residual.square(), dim=(-2, -1)))
    return residual_per_sample.mean(), residual_per_sample
