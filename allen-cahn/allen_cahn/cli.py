"""One entry point for the experiments present in neurips_final.pdf."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from .io import PAPER, begin_run, save_json, seed_all, training_config


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for name in (
        "data",
        "labels",
        "train",
        "stability",
        "evaluate",
        "refine",
        "imex",
        "alpha",
        "convergence",
        "figure4",
        "import",
        "report",
    ):
        q = commands.add_parser(name)
        q.add_argument(
            "--output",
            type=Path,
            required=True,
            help="New directory; existing paths are never overwritten",
        )
        if name in ("data",):
            q.add_argument("--resolution", type=int, choices=(64, 96, 128), required=True)
        if name in (
            "labels",
            "train",
            "stability",
            "evaluate",
            "refine",
            "imex",
            "alpha",
            "convergence",
            "figure4",
        ):
            q.add_argument("--data", type=Path, required=True, help="Forcing .npz")
        if name in ("train", "stability", "evaluate", "alpha", "convergence", "figure4"):
            q.add_argument("--device", default="cuda:0")
        if name in (
            "data",
            "labels",
            "train",
            "stability",
            "evaluate",
            "imex",
            "alpha",
            "convergence",
        ):
            q.add_argument(
                "--smoke", action="store_true", help="Tiny plumbing test, NOT a paper result"
            )
        if name in ("train", "evaluate"):
            q.add_argument("--preset", choices=tuple(PAPER["models"]), required=True)
        if name == "train":
            q.add_argument("--labels", type=Path)
        if name == "stability":
            q.add_argument("--mode", choices=("bptt", "equilibrium"), required=True)
        if name in ("evaluate", "alpha", "convergence"):
            q.add_argument("--checkpoint", type=Path, required=True)
        if name == "figure4":
            q.add_argument("--energy-checkpoint", type=Path, required=True)
            q.add_argument("--diversity-checkpoint", type=Path, required=True)
            q.add_argument("--instance", type=int, default=0)
        if name in ("labels", "refine"):
            q.add_argument("--workers", type=int, default=8)
        if name == "refine":
            q.add_argument("--states", type=Path, required=True)
        if name == "imex":
            q.add_argument(
                "--bank", type=Path, required=True, help="Use evaluate(p20)/z0.npz for Table 4"
            )
        if name == "import":
            q.add_argument(
                "--source", type=Path, required=True, help="Original research archive root"
            )
            q.add_argument(
                "--copy",
                action="store_true",
                help="Copy artifacts; default is read-only symlink use",
            )
        if name == "report":
            q.add_argument("--input", type=Path, required=True)
            q.add_argument("--table", choices=("4", "14", "15", "16", "17", "all"), default="all")
    return p


def make_data(args):
    from .forcing import generate_dataset

    config = dict(
        n_train=10000,
        n_test=1000,
        n=args.resolution,
        L=2 * math.pi,
        eps_min=0.01,
        eps_max=0.01,
        amp_min=0.08,
        amp_max=0.20,
        alpha_min=1.4,
        alpha_max=2.8,
        ell_min=8.0,
        ell_max=14.0,
        mean_min=-0.03,
        mean_max=0.03,
        seed=PAPER["data_seeds"][str(args.resolution)],
    )
    if args.smoke:
        config.update(n_train=4, n_test=2)
    out = begin_run(args.output, {**vars(args), **config})
    np.savez_compressed(out / "ac_grf_forcing_dataset.npz", **generate_dataset(**config))


def _make_label(task):
    from .label_solver import make_wavenumbers, sample_grf_initialization, solve_with_fallback

    index, f, eps = task
    u0 = sample_grf_initialization(
        f.shape[-1], 2 * math.pi, np.random.default_rng(index), scale=0.5, alpha=3.0, ell=8.0
    )
    _, _, k2 = make_wavenumbers(f.shape[-1], 2 * math.pi)
    u, info = solve_with_fallback(
        u0,
        f,
        float(eps),
        k2,
        dt_schedule=[0.6, 0.3, 0.2],
        max_steps=12000,
        check_every=25,
        tol=1e-5,
    )
    return u, asdict(info)


def make_labels(args):
    from .data import load_raw

    raw = load_raw(args.data)
    out = begin_run(
        args.output,
        {
            **vars(args),
            "seed": 0,
            "tol": 1e-5,
            "max_steps": 12000,
            "dt_schedule": [0.6, 0.3, 0.2],
            "check_every": 25,
            "train_samples": 2 if args.smoke else 2000,
            "test_samples": 2 if args.smoke else 1000,
            "grf": {"scale": 0.5, "alpha": 3.0, "ell": 8.0},
            "domain_length": 2 * math.pi,
        },
        [args.data],
    )
    arrays, diagnostics = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split, count in (("train", 2000), ("test", 1000)):
            count = 2 if args.smoke else count
            if len(raw[f"forcing_{split}"]) < count:
                raise ValueError("Dataset is too small for the paper label collection.")
            rows = list(
                pool.map(
                    _make_label,
                    ((i, raw[f"forcing_{split}"][i], raw[f"eps_{split}"][i]) for i in range(count)),
                    chunksize=1,
                )
            )
            arrays[f"{split}_indices"] = np.arange(count, dtype=np.int32)
            arrays[f"solution_random_grf_{split}"] = np.stack([row[0] for row in rows])
            diagnostics[split] = [row[1] for row in rows]
    np.savez_compressed(out / "labels.npz", **arrays)
    save_json(out / "diagnostics.json", diagnostics)


def train(args):
    from .data import loaders
    from .model import RecurrentFNO
    from . import training, stability

    cfg = training_config(args.preset if args.command == "train" else "energy")
    if args.command == "stability":
        cfg.update(
            dict(
                epochs=30,
                num_workers=0,
                eval_iters=50,
                stability_mode=args.mode,
                stability_train_iters=20,
                stability_big_spike_threshold=0.05,
                solver_steps=20,
                effective_solver_tolerance=1e-9,
            )
        )
    if args.smoke:
        cfg.update(
            dict(
                epochs=1,
                train_instances=2,
                nval=2,
                ntest=2,
                batch_size=1,
                num_workers=0,
                num_latent_samples=2,
                eval_num_latent_samples=2,
                test_num_latent_samples=2,
                curriculum_iters=[2] * 6,
                eval_iters=2,
                stability_train_iters=2,
            )
        )
    inputs = [args.data] + ([args.labels] if getattr(args, "labels", None) else [])
    out = begin_run(
        args.output,
        {**vars(args), **OmegaConf.to_container(cfg), "architecture": PAPER["architecture"]},
        inputs,
    )
    seed_all(cfg.seed)
    model = RecurrentFNO().to(args.device)
    train_loader, val_loader, test_loader = loaders(cfg, args.data, getattr(args, "labels", None))
    module = stability if args.command == "stability" else training
    module.train(cfg, train_loader, val_loader, model, args.device, out, out.name)
    if args.command == "stability":
        module.test(cfg, test_loader, model, args.device, out)


def evaluate(args):
    from .data import load_raw
    from .evaluation import torch_bank, learned, discard_training_initializations
    from .model import load_model

    raw = load_raw(args.data)
    n = PAPER["models"][args.preset]["resolution"]
    if raw["forcing_test"].shape[-2:] != (n, n):
        raise ValueError("Preset and data resolution disagree.")
    count, m, steps = (2, 2, 2) if args.smoke else (1000, 20, 50)
    batch = {64: 32, 96: 12, 128: 4}[n]
    state_batch = 16 if args.preset in ("p06", "p07", "p10", "p11") else batch
    out = begin_run(
        args.output,
        {
            **vars(args),
            "samples": count,
            "trajectories": m,
            "steps": steps,
            "batch_size": batch,
            "seed": 0,
            "state_batch_size": state_batch,
            "accuracy_rng_train_prefix": len(raw["forcing_train"]),
            "grf": {"scale": 0.5, "alpha": 3.0, "ell": 8.0},
            "normalization_train_instances": 512,
        },
        [args.checkpoint, args.data],
    )
    seed_all(0)
    model, _ = load_model(args.checkpoint, args.device)
    discard_training_initializations(model, len(raw["forcing_train"]), m, n, batch, args.device)
    bank = torch_bank(model, count, m, n, batch, args.device)
    np.savez_compressed(out / "accuracy_z0.npz", z0=bank)
    curves = learned(model, raw, bank, steps, batch, args.device)
    np.savez_compressed(out / "trajectories.npz", **curves)
    # Historical raw-state evaluations were independent test-only seeded runs.
    seed_all(0)
    model, _ = load_model(args.checkpoint, args.device)
    bank = torch_bank(model, count, m, n, state_batch, args.device)
    np.savez_compressed(out / "z0.npz", z0=bank)
    states = learned(model, raw, bank, steps, state_batch, args.device)
    np.savez_compressed(out / "states.npz", **states)


def numerical(args):
    from .data import load_raw
    from .evaluation import pure_imex, refine

    raw = load_raw(args.data)
    path = args.states if args.command == "refine" else args.bank
    with np.load(path) as archive:
        states = archive["final_states" if "final_states" in archive else "z0"]
    if args.command == "imex" and args.smoke:
        states = states[:2, :2]
    steps = 2 if getattr(args, "smoke", False) else 50
    out = begin_run(
        args.output,
        {
            **vars(args),
            "refinement": PAPER["refinement"],
            "imex_dt": 0.2,
            "samples": len(states),
            "trajectories": states.shape[1],
            "steps": steps if args.command == "imex" else None,
            "domain_length": 2 * math.pi,
        },
        [args.data, path],
    )
    if args.command == "refine":
        result = refine(raw, states, PAPER["refinement"], args.workers)
        np.savez_compressed(out / "refined.npz", **result)
        save_json(
            out / "summary.json",
            {
                "converged_fraction": float(result["converged"].mean()),
                "max_residual_l2": float(result["final_residual_l2"].max()),
            },
        )
    else:
        result = pure_imex(raw, states, steps)
        np.savez_compressed(out / "trajectories.npz", **result)
        np.savez_compressed(out / "states.npz", final_states=result["final_states"])


def bank_experiment(args):
    from .data import load_raw
    from .evaluation import learned, pure_imex
    from .grf import sample_grf_stack
    from .model import load_model

    raw = load_raw(args.data)
    alpha_sweep = args.command == "alpha"
    count, m, steps = (1000, 20, 50) if alpha_sweep else (100, 5, 200)
    if args.smoke:
        count, m, steps = 2, 2, 2
    out = begin_run(
        args.output,
        {
            **vars(args),
            "seed": 0,
            "scale": 0.5,
            "ell": 8.0,
            "alpha_values": [1, 2, 3, 4] if args.command == "alpha" else [3],
            "switch_threshold": 0.01,
            "learned_max_steps": 50,
            "imex_dt": 0.2,
            "samples": count,
            "trajectories": m,
            "steps": steps,
            "batch_size": 20 if alpha_sweep else 16,
            "domain_length": 2 * math.pi,
        },
        [args.data, args.checkpoint],
    )
    seed_all(0)
    model, _ = load_model(args.checkpoint, args.device)
    for alpha in [1, 2, 3, 4] if alpha_sweep else [3]:
        bank = sample_grf_stack(
            num_samples=count,
            num_trajectories=m,
            n=raw["forcing_test"].shape[-1],
            domain_length=2 * math.pi,
            scale=0.5,
            alpha=alpha,
            ell=8.0,
            seed=0,
        )
        np.savez_compressed(out / f"alpha{alpha}_z0.npz", z0=bank)
        if alpha_sweep:
            result = learned(model, raw, bank, steps, 20, args.device)
            # Table 15 uses final-iterate metrics, not minima over time.
            result["residual_mse"] = result["residual_mse"][..., -1]
            result["energy"] = result["energy"][..., -1]
            np.savez_compressed(out / f"alpha{alpha}.npz", **result)
        else:
            for kind in ("learned", "hybrid", "imex"):
                result = (
                    pure_imex(raw, bank, steps)
                    if kind == "imex"
                    else learned(
                        model, raw, bank, steps, 16, args.device, hybrid=(kind == "hybrid")
                    )
                )
                np.savez_compressed(out / f"{kind}.npz", **result)


def main():
    args = parser().parse_args()
    if args.command == "data":
        make_data(args)
    elif args.command == "labels":
        make_labels(args)
    elif args.command in ("train", "stability"):
        train(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command in ("refine", "imex"):
        numerical(args)
    elif args.command in ("alpha", "convergence"):
        bank_experiment(args)
    elif args.command == "import":
        from .artifacts import import_archive

        import_archive(args)
    elif args.command == "report":
        from .report import report

        report(args)
    elif args.command == "figure4":
        from .plotting import figure4

        figure4(args)


if __name__ == "__main__":
    main()
