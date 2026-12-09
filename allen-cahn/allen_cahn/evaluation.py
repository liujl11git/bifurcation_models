"""Raw trajectories, alpha sensitivity, and numerical refinement."""

import math
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import torch

from . import imex
from .data import normalize
from .metrics import cluster_count, pairwise_rmse_mean
from .training import allen_cahn_energy_loss, allen_cahn_residual_l2


def state_metrics(states, threshold):
    if not np.isfinite(states).all():
        raise ValueError("Nonfinite states cannot be counted as solutions.")
    return dict(
        diversity=np.array([pairwise_rmse_mean(row) for row in states]),
        num_solutions=np.array([cluster_count(row, threshold) for row in states]),
    )


def torch_bank(model, count, trajectories, n, batch_size, device):
    bank = np.empty((count, trajectories, n, n), dtype=np.float32)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        ref = torch.empty((stop - start) * trajectories, n, n, device=device)
        bank[start:stop] = (
            model.sample_state(ref).cpu().numpy().reshape(stop - start, trajectories, n, n)
        )
    return bank


def discard_training_initializations(model, count, trajectories, n, batch_size, device):
    """Match the old full-evaluation RNG stream without evaluating unused train curves."""
    for start in range(0, count, batch_size):
        ref = torch.empty(min(batch_size, count - start) * trajectories, n, n, device=device)
        model.sample_state(ref)


@torch.no_grad()
def learned(model, raw, bank, steps, batch_size, device, hybrid=False):
    samples, trajectories, n, _ = bank.shape
    norm = normalize(raw["forcing_test"][:samples], raw["forcing_train"][:512])
    result = {
        key: np.zeros((samples, trajectories, steps + 1), dtype=np.float32)
        for key in ("residual_mse", "energy")
    }
    result["final_states"] = np.zeros_like(bank)
    result["fp_residual"] = np.zeros((samples, trajectories), dtype=np.float32)
    result["switch_step"] = np.full((samples, trajectories), steps, dtype=np.int32)
    result["switched_by_threshold"] = np.zeros((samples, trajectories), dtype=bool)
    result["iteration_seconds"] = np.zeros(steps + 1)
    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        b = stop - start
        x = (
            torch.from_numpy(norm[start:stop, ..., None])
            .to(device)
            .repeat_interleave(trajectories, 0)
        )
        f = (
            torch.from_numpy(raw["forcing_test"][start:stop])
            .to(device)
            .repeat_interleave(trajectories, 0)
        )
        eps = (
            torch.from_numpy(raw["eps_test"][start:stop])
            .to(device)
            .repeat_interleave(trajectories, 0)
        )
        y = torch.from_numpy(bank[start:stop].reshape(-1, n, n)).to(device)
        cond = model.conditioning(x)
        ids = np.arange(b * trajectories)
        flat_mse = result["residual_mse"][start:stop].reshape(-1, steps + 1)
        flat_eng = result["energy"][start:stop].reshape(-1, steps + 1)
        limit = min(50, steps) if hybrid else steps
        for t in range(limit + 1):
            if y.is_cuda:
                torch.cuda.synchronize(y.device)
            clock = perf_counter()
            if t:
                previous = y
                y = model.step(y, cond)
                fp = (y - previous).square().mean((-2, -1)).sqrt()
            _, residual = allen_cahn_residual_l2(y, f, eps, 2 * math.pi)
            _, energy = allen_cahn_energy_loss(y, f, eps, 2 * math.pi)
            flat_mse[ids, t] = np.square(residual.cpu().numpy())
            flat_eng[ids, t] = energy.cpu().numpy()
            if y.is_cuda:
                torch.cuda.synchronize(y.device)
            result["iteration_seconds"][t] += perf_counter() - clock
            if not t:
                continue
            done = (fp <= 0.01).cpu().numpy() if hybrid else np.zeros(len(ids), dtype=bool)
            if t == limit:
                done[:] = True
            if done.any():
                sample, trajectory = start + ids[done] // trajectories, ids[done] % trajectories
                result["final_states"][sample, trajectory] = y[done].cpu().numpy()
                result["fp_residual"][sample, trajectory] = fp[done].cpu().numpy()
                result["switch_step"][sample, trajectory] = t
                result["switched_by_threshold"][sample, trajectory] = (
                    (fp[done] <= 0.01).cpu().numpy()
                )
            if hybrid:
                if done.all():
                    break
                ids = ids[~done]
                y, cond, f, eps = (v[~done] for v in (y, cond, f, eps))
        print(f"learned {stop}/{samples}", flush=True)
    if hybrid:
        continue_imex(raw, result, steps)
    return result


def continue_imex(raw, result, steps, dt=0.2):
    samples, trajectories, n, _ = result["final_states"].shape
    kx, ky, k2 = imex.make_wavenumbers(n, 2 * math.pi)
    for i in range(samples):
        # Preserve float32 forcing multiplication before adding to float64 u.
        f = raw["forcing_test"][i]
        eps = float(raw["eps_test"][i])
        for j in range(trajectories):
            u = result["final_states"][i, j].astype(np.float64)
            start = int(result["switch_step"][i, j])
            for t in range(start + 1, steps + 1):
                clock = perf_counter()
                rhs = (1 + dt) * u - dt * (u * u * u) + dt * f
                u = np.fft.ifft2(np.fft.fft2(rhs) / (1 + dt * eps * eps * k2)).real
                result["residual_mse"][i, j, t] = imex.residual_l2(u, f, eps, k2) ** 2
                result["energy"][i, j, t] = imex.energy_value(u, f, eps, kx, ky)
                result["iteration_seconds"][t] += perf_counter() - clock
            result["final_states"][i, j] = u.astype(np.float32)
    return result


def pure_imex(raw, bank, steps):
    samples, trajectories, n, _ = bank.shape
    result = dict(
        final_states=bank.copy(),
        switch_step=np.zeros((samples, trajectories), dtype=np.int32),
        residual_mse=np.zeros((samples, trajectories, steps + 1), dtype=np.float32),
        energy=np.zeros((samples, trajectories, steps + 1), dtype=np.float32),
        iteration_seconds=np.zeros(steps + 1),
    )
    kx, ky, k2 = imex.make_wavenumbers(n, 2 * math.pi)
    for i in range(samples):
        for j in range(trajectories):
            u = bank[i, j].astype(np.float64)
            f = raw["forcing_test"][i]
            eps = float(raw["eps_test"][i])
            result["residual_mse"][i, j, 0] = imex.residual_l2(u, f, eps, k2) ** 2
            result["energy"][i, j, 0] = imex.energy_value(u, f, eps, kx, ky)
    return continue_imex(raw, result, steps)


def _refine_instance(task):
    states, forcing, eps, settings = task
    f = forcing
    kx, ky, k2 = imex.make_wavenumbers(f.shape[-1], 2 * math.pi)
    outputs, info = [], []
    for state in states:
        u, metadata = imex.solve_with_fallback(state, f, float(eps), kx, ky, k2, **settings)
        outputs.append(u)
        info.append(metadata)
    return np.array(outputs), info


def refine(raw, states, settings, workers):
    tasks = (
        (u, f, eps, settings) for u, f, eps in zip(states, raw["forcing_test"], raw["eps_test"])
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_refine_instance, tasks, chunksize=1))
    output = dict(final_states=np.stack([row[0] for row in results]))
    for key in results[0][1][0]:
        output[key] = np.array([[item[key] for item in row[1]] for row in results])
    return output
