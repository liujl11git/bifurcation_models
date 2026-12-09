"""Numerical routines retained from the paper implementation."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def summarize_numeric(npz_path: Path) -> tuple[float, float, float, float]:
    with np.load(npz_path) as data:
        residual_mse = data["residual_mse"]
        energy = data["energy"]

    best_residual_mse = residual_mse.min(axis=2)
    best_energy = energy.min(axis=2)
    per_instance_res_mean = best_residual_mse.mean(axis=1)
    per_instance_res_std = best_residual_mse.std(axis=1)
    per_instance_eng_mean = best_energy.mean(axis=1)
    per_instance_eng_std = best_energy.std(axis=1)
    return (
        float(per_instance_res_mean.mean()),
        float(per_instance_res_std.mean()),
        float(per_instance_eng_mean.mean()),
        float(per_instance_eng_std.mean()),
    )


def pairwise_rmse_mean(arr: np.ndarray) -> float:
    n = arr.shape[0]
    flat = arr.reshape(n, -1)
    dsum = 0.0
    cnt = 0
    for i in range(n):
        diff = flat[i + 1 :] - flat[i]
        if diff.size == 0:
            continue
        ds = np.sqrt(np.mean(diff * diff, axis=1))
        dsum += float(ds.sum())
        cnt += int(ds.shape[0])
    return dsum / max(cnt, 1)


def cluster_count(arr: np.ndarray, threshold: float) -> int:
    reps: list[np.ndarray] = []
    labels = 0
    flat = arr.reshape(arr.shape[0], -1)
    for vec in flat:
        assigned = False
        for rep in reps:
            diff = np.sqrt(np.mean((vec - rep) ** 2))
            if diff < threshold:
                assigned = True
                break
        if not assigned:
            reps.append(vec.copy())
            labels += 1
    return labels
