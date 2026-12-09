"""Forcing-only data and the single-GRF-label supervised baseline."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def load_raw(path):
    with np.load(path) as arrays:
        return {
            key: arrays[key].astype(np.float32)
            for key in ("forcing_train", "forcing_test", "eps_train", "eps_test")
        }


def normalize(forcing, train):
    return ((forcing - float(train.mean())) / float(train.std() + 1e-6)).astype(np.float32)


class AllenCahnDataset(Dataset):
    def __init__(self, forcing, eps, target, stats):
        self.forcing, self.eps, self.target, self.stats = forcing, eps, target, stats

    def __len__(self):
        return len(self.eps)

    def __getitem__(self, index):
        forcing = self.forcing[index]
        x = ((forcing - self.stats[0]) / self.stats[1])[..., None]
        target = torch.from_numpy(self.target[index])
        # Preserve the batch interface used by the stability suite.
        return (
            torch.from_numpy(x),
            target,
            target,
            target,
            torch.from_numpy(forcing),
            torch.tensor(float(self.eps[index]), dtype=torch.float32),
        )


def loaders(cfg, dataset, labels=None):
    raw = load_raw(dataset)
    if raw["forcing_train"].shape[-2:] != (cfg.resolution, cfg.resolution):
        raise ValueError("Training preset and dataset resolution disagree.")
    targets = {}
    if cfg.loss_mode == "supervised":
        if labels is None:
            raise ValueError(
                "The supervised baseline requires --labels; zero labels are not a fallback."
            )
        with np.load(labels) as archive:
            for split in ("train", "test"):
                idx = archive[f"{split}_indices"]
                raw[f"forcing_{split}"] = raw[f"forcing_{split}"][idx]
                raw[f"eps_{split}"] = raw[f"eps_{split}"][idx]
                targets[split] = archive[f"solution_random_grf_{split}"].astype(np.float32)
    else:
        targets = {split: np.zeros_like(raw[f"forcing_{split}"]) for split in ("train", "test")}
    n = cfg.train_instances
    if len(raw["forcing_train"]) < n + cfg.nval or len(raw["forcing_test"]) < cfg.ntest:
        raise ValueError("Dataset/labels do not contain the requested train/validation/test split.")
    stats = (float(raw["forcing_train"][:n].mean()), float(raw["forcing_train"][:n].std() + 1e-6))
    result = []
    for split, selection, shuffle in (
        ("train", slice(0, n), True),
        ("train", slice(n, n + cfg.nval), False),
        ("test", slice(0, cfg.ntest), False),
    ):
        data = AllenCahnDataset(
            raw[f"forcing_{split}"][selection],
            raw[f"eps_{split}"][selection],
            targets[split][selection],
            stats,
        )
        result.append(
            DataLoader(
                data,
                batch_size=cfg.batch_size,
                shuffle=shuffle,
                num_workers=cfg.num_workers,
                pin_memory=True,
            )
        )
    cfg.ntrain = n
    return result
