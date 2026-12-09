"""Only the Allen-Cahn figures used in the paper."""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .io import begin_run, seed_all


def figure6(root, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for method, label in [("learned", "Learned"), ("imex", "IMEX"), ("hybrid", "Learned + IMEX")]:
        with np.load(root / f"{method}.npz") as data:
            for axis, metric in zip(axes, ("energy", "residual_mse")):
                values = data[metric].reshape(-1, data[metric].shape[-1]).mean(0)
                axis.plot(np.arange(len(values)), values, label=label)
    for axis, label in zip(axes, ("Energy", "Residual MSE")):
        axis.set(xlabel="Iteration", ylabel=label)
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    axes[1].set_yscale("log")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def figure4(args):
    from .data import load_raw, normalize
    from .grf import sample_grf_stack
    from .model import load_model

    out = begin_run(
        args.output,
        {**vars(args), "seed": 0, "steps": 50, "trajectories": 5},
        [args.data, args.energy_checkpoint, args.diversity_checkpoint],
    )
    raw = load_raw(args.data)
    if not 0 <= args.instance < len(raw["forcing_test"]):
        raise ValueError("Invalid forcing instance index")
    seed_all(0)
    n = raw["forcing_test"].shape[-1]
    bank = sample_grf_stack(
        num_samples=1,
        num_trajectories=5,
        n=n,
        domain_length=2 * math.pi,
        scale=0.5,
        alpha=3.0,
        ell=8.0,
        seed=0,
    )[0]
    normalized = normalize(
        raw["forcing_test"][args.instance : args.instance + 1], raw["forcing_train"][:512]
    )
    x = torch.from_numpy(normalized[..., None]).to(args.device).repeat_interleave(5, 0)
    panels = [bank]
    with torch.no_grad():
        for checkpoint in (args.energy_checkpoint, args.diversity_checkpoint):
            model, _ = load_model(checkpoint, args.device)
            u = model(x, iters=50, latent_init=torch.from_numpy(bank).to(args.device)).squeeze(-1)
            panels.append(u.cpu().numpy())
    np.savez_compressed(
        out / "figure4_data.npz",
        initial=panels[0],
        energy=panels[1],
        diversity=panels[2],
        forcing=raw["forcing_test"][args.instance],
    )
    fig, axes = plt.subplots(3, 5, figsize=(12, 7), layout="constrained")
    for i, panel in enumerate(panels):
        for j, field in enumerate(panel):
            axes[i, j].imshow(
                field.T,
                origin="lower",
                cmap="coolwarm",
                vmin=-1.5 if i == 0 else -1.1,
                vmax=1.5 if i == 0 else 1.1,
            )
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(f"Trajectory {j+1}")
        axes[i, 0].set_ylabel(["Initial state", "Energy only", "Diversity (1.2)"][i])
    fig.savefig(out / "figure4.png", dpi=300)
    plt.close(fig)
