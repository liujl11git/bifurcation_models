"""The original final-state BPTT curriculum, restricted to the paper's models."""

import copy
import json
from time import perf_counter

import torch
from omegaconf import OmegaConf

from .adam import Adam
from .loss import LpLoss
from .physics import allen_cahn_energy_loss_periodic, allen_cahn_residual_l2_periodic


def allen_cahn_energy_loss(u, forcing, eps, domain_length, boundary_condition="periodic"):
    return allen_cahn_energy_loss_periodic(u, forcing, eps, domain_length=domain_length)


def allen_cahn_residual_l2(u, forcing, eps, domain_length, boundary_condition="periodic"):
    return allen_cahn_residual_l2_periodic(u, forcing, eps, domain_length=domain_length)


def append_jsonl(path, payload):
    with path.open("a") as stream:
        stream.write(json.dumps(payload) + "\n")


def tee_print(message, path):
    print(message, flush=True)
    with path.open("a") as stream:
        stream.write(message + "\n")


def get_eval_iters(args):
    return int(args.eval_iters)


def expand_training_batch(x, target, forcing, eps, num_latent_samples):
    return tuple(t.repeat_interleave(num_latent_samples, dim=0) for t in (x, target, forcing, eps))


def compute_losses(args, prediction, target, forcing, eps, supervised_loss_fn):
    energy, energies = allen_cahn_energy_loss(prediction, forcing, eps, args.domain_length)
    residual, residuals = allen_cahn_residual_l2(prediction, forcing, eps, args.domain_length)
    supervised = None
    total = torch.zeros((), device=prediction.device)
    if args.loss_mode == "supervised":
        supervised = supervised_loss_fn(
            prediction.reshape(len(prediction), -1), target.reshape(len(target), -1)
        )
        total = total + args.supervised_weight * supervised
    else:
        total = total + args.energy_weight * energy
    return dict(
        total=total,
        supervised=supervised,
        energy=energy,
        energy_per_sample=energies,
        residual_l2=residual,
        residual_per_sample=residuals,
        residual_mse=residuals.square().mean(),
    )


def diversity_score(prediction, trajectories):
    flat = prediction.reshape(-1, trajectories, prediction.shape[-2] * prediction.shape[-1])
    pairwise = (flat.unsqueeze(2) - flat.unsqueeze(1)).square().mean(-1)
    mask = ~torch.eye(trajectories, device=prediction.device, dtype=torch.bool)
    return pairwise[:, mask].mean()


def evaluate(args, loader, model, device, loss_fn, iters, num_latent_samples):
    model.eval()
    totals = dict(energy=0.0, residual_l2=0.0, residual_mse=0.0)
    if args.loss_mode == "supervised":
        totals["target_l2"] = 0.0
    count = 0
    m = num_latent_samples
    with torch.no_grad():
        for x, target, _, _, forcing, eps in loader:
            b = len(x)
            x, target, forcing, eps = [t.to(device) for t in (x, target, forcing, eps)]
            x, target, forcing, eps = expand_training_batch(x, target, forcing, eps, m)
            u = model(
                x,
                iters=iters,
                latent_init_scale=args.latent_init_scale,
                latent_init_alpha=args.latent_init_alpha,
                latent_init_ell=args.latent_init_ell,
                domain_length=args.domain_length,
            ).squeeze(-1)
            _, energy = allen_cahn_energy_loss(u, forcing, eps, args.domain_length)
            _, residual = allen_cahn_residual_l2(u, forcing, eps, args.domain_length)
            residual = residual.view(b, m).mean(1)
            totals["energy"] += energy.view(b, m).mean(1).sum().item()
            totals["residual_l2"] += residual.sum().item()
            # Preserve the historical validation metric, NOT the Table 4 MSE.
            totals["residual_mse"] += residual.square().sum().item()
            if args.loss_mode == "supervised":
                totals["target_l2"] += (
                    loss_fn(u.reshape(b * m, -1), target.reshape(b * m, -1)).item() * b
                )
            count += b
    return {key: value / count for key, value in totals.items()}


def train(args, train_loader, val_loader, model, device, run_dir, run_name):
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = LpLoss(size_average=False)
    m = args.num_latent_samples
    # These initial evaluations consume RNG draws in the original experiment.
    for loader, steps, replicas in (
        (train_loader, args.curriculum_iters[0], m),
        (val_loader, 2 * args.curriculum_iters[0], args.eval_num_latent_samples),
    ):
        evaluate(args, loader, model, device, loss_fn, steps, replicas)
    best = float("inf")
    best_payload = None
    for epoch in range(args.epochs):
        start = perf_counter()
        stage = max(
            i for i, boundary in enumerate(args.curriculum_stage_epochs) if epoch >= boundary
        )
        steps = args.curriculum_iters[stage]
        weight = args.diversity_stage_lambdas[stage]
        model.train()
        totals = 0.0
        for x, target, _, _, forcing, eps in train_loader:
            x, target, forcing, eps = [
                t.to(device, non_blocking=True) for t in (x, target, forcing, eps)
            ]
            x, target, forcing, eps = expand_training_batch(x, target, forcing, eps, m)
            optimizer.zero_grad()
            u = model(
                x,
                iters=steps,
                latent_init_scale=args.latent_init_scale,
                latent_init_alpha=args.latent_init_alpha,
                latent_init_ell=args.latent_init_ell,
                domain_length=args.domain_length,
            ).squeeze(-1)
            losses = compute_losses(args, u, target, forcing, eps, loss_fn)
            diversity = diversity_score(u, m)
            if weight != 0:
                losses["total"] = losses["total"] - weight * diversity
            loss = losses["total"] / m
            loss.backward()
            optimizer.step()
            totals += loss.item()
        validation = evaluate(
            args, val_loader, model, device, loss_fn, 2 * steps, args.eval_num_latent_samples
        )
        selection = args.val_selection_metric.removeprefix("val_")
        if validation[selection] < best:
            best = validation[selection]
            best_payload = dict(
                model=copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
                args=OmegaConf.to_container(args, resolve=True),
                best_epoch=epoch,
                best_stage=stage,
                best_val_value=best,
                best_val_metric=selection,
            )
            torch.save(best_payload, run_dir / "best_model.pth")
        metrics = dict(
            epoch=epoch,
            train_total_loss=totals / args.ntrain,
            **{f"val_{k}": v for k, v in validation.items()},
            train_unroll_iters=steps,
            val_unroll_iters=2 * steps,
            diversity_lambda=weight,
            lr=optimizer.param_groups[0]["lr"],
            epoch_seconds=perf_counter() - start,
        )
        append_jsonl(run_dir / "metrics.jsonl", metrics)
        tee_print(json.dumps(metrics), run_dir / "train.log")
    if best_payload is None:
        raise RuntimeError("No finite validation checkpoint produced.")
    (run_dir / "best_summary.json").write_text(
        json.dumps({k: v for k, v in best_payload.items() if k not in ("model", "args")}, indent=2)
    )
