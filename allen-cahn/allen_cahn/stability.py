"""Numerical routines retained from the paper implementation."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from timeit import default_timer
from typing import Dict
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from .adam import Adam
from .training import (
    LpLoss,
    append_jsonl,
    tee_print,
    compute_losses,
    expand_training_batch,
    evaluate,
    get_eval_iters,
)


def mode_forward_train(
    args: DictConfig,
    model: torch.nn.Module,
    x: torch.Tensor,
    *,
    train_step: int,
    latent_samples: int,
) -> torch.Tensor:
    common_kwargs = dict(
        train_step=train_step,
        eps=args.deq_eps,
        latent_init_mode=args.train_latent_init_mode,
        latent_init_scale=args.latent_init_scale,
        latent_init_alpha=args.latent_init_alpha,
        latent_init_ell=args.latent_init_ell,
        num_latent_samples=latent_samples,
        boundary_condition=str(args.boundary_condition),
        dirichlet_bc_value=float(args.dirichlet_bc_value),
        domain_length=float(args.domain_length),
    )
    if str(args.stability_mode) == "bptt":
        out = model(x, iters=int(args.stability_train_iters), **common_kwargs)
    else:
        out = model(x, **common_kwargs)
    return out.squeeze(-1)


def mode_forward_eval(
    args: DictConfig,
    model: torch.nn.Module,
    x: torch.Tensor,
    *,
    latent_samples: int,
) -> torch.Tensor:
    common_kwargs = dict(
        eps=args.deq_eps,
        latent_init_mode=args.eval_latent_init_mode,
        latent_init_scale=args.latent_init_scale,
        latent_init_alpha=args.latent_init_alpha,
        latent_init_ell=args.latent_init_ell,
        num_latent_samples=latent_samples,
        boundary_condition=str(args.boundary_condition),
        dirichlet_bc_value=float(args.dirichlet_bc_value),
        domain_length=float(args.domain_length),
    )
    if str(args.stability_mode) == "bptt":
        out = model(x, iters=get_eval_iters(args), **common_kwargs)
    else:
        out = model(x, train_step=-1, **common_kwargs)
    return out.squeeze(-1)


def evaluate_stability(
    args: DictConfig,
    loader,
    model: torch.nn.Module,
    device: torch.device,
    loss_fn: LpLoss,
) -> Dict[str, float]:
    if str(args.stability_mode) == "bptt":
        metrics = evaluate(
            args,
            loader,
            model,
            device,
            loss_fn,
            iters=get_eval_iters(args),
            num_latent_samples=args.test_num_latent_samples,
        )
        metrics["total_loss"] = (
            float(args.energy_weight) * metrics["energy"]
            + float(args.residual_weight) * metrics["residual_mse"]
        )
        return metrics

    model.eval()
    total_energy = 0.0
    total_residual_l2 = 0.0
    total_residual_mse = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            x, target, _y_zero, _y_random, forcing, eps = batch
            batch_size = x.shape[0]
            x = x.to(device)
            target = target.to(device)
            forcing = forcing.to(device)
            eps = eps.to(device)

            eval_replicas = int(args.test_num_latent_samples)
            x_rep, target_rep, forcing_rep, eps_rep = expand_training_batch(
                x, target, forcing, eps, num_latent_samples=eval_replicas
            )
            out = mode_forward_eval(args, model, x_rep, latent_samples=eval_replicas)
            losses = compute_losses(args, out, target_rep, forcing_rep, eps_rep, loss_fn)

            energy_per = losses["energy_per_sample"].view(batch_size, eval_replicas).mean(dim=1)
            residual_per = losses["residual_per_sample"].view(batch_size, eval_replicas).mean(dim=1)
            total_energy += float(energy_per.sum().item())
            total_residual_l2 += float(residual_per.sum().item())
            total_residual_mse += float(residual_per.square().sum().item())
            total_samples += batch_size

    denom = max(total_samples, 1)
    energy = total_energy / denom
    residual_l2 = total_residual_l2 / denom
    residual_mse = total_residual_mse / denom
    return {
        "energy": energy,
        "residual_l2": residual_l2,
        "residual_mse": residual_mse,
        "total_loss": float(args.energy_weight) * energy
        + float(args.residual_weight) * residual_mse,
    }


def grad_norm_and_finite(model: torch.nn.Module) -> tuple[float, bool]:
    sq_sum = 0.0
    is_finite = True
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            is_finite = False
        sq_sum += float(torch.abs(g).pow(2).sum().item())
    return float(sq_sum**0.5), is_finite


def summarize_run(
    run_dir: Path,
    *,
    train_losses: list[float],
    total_nonfinite_grad_batches: int,
    total_restore_events: int,
    total_forward_hit_max_iter_batches: int,
    total_forward_prot_break_batches: int,
    total_backward_hit_max_iter_batches: int,
    total_backward_prot_break_batches: int,
    total_forward_batches: int,
    total_backward_batches: int,
    wall_time_sec: float,
) -> None:
    metrics_path = run_dir / "metrics.jsonl"
    epoch_metrics = []
    with open(metrics_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                epoch_metrics.append(json.loads(line))
    upward_jumps = [train_losses[i] - train_losses[i - 1] for i in range(1, len(train_losses))]
    big_thr = float(epoch_metrics[0].get("big_spike_threshold", 0.05)) if epoch_metrics else 0.05
    summary = {
        "mode": epoch_metrics[0]["stability_mode"] if epoch_metrics else "unknown",
        "best_train_loss": min(train_losses) if train_losses else None,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "num_epoch_increases": int(sum(delta > 0 for delta in upward_jumps)),
        "num_big_spikes": int(sum(delta > big_thr for delta in upward_jumps)),
        "max_upward_jump": float(max([0.0] + upward_jumps)),
        "restore_events": int(total_restore_events),
        "nonfinite_grad_batches_total": int(total_nonfinite_grad_batches),
        "epoch_grad_norm_max_mean": (
            float(np.mean([m["epoch_grad_norm_max"] for m in epoch_metrics]))
            if epoch_metrics
            else 0.0
        ),
        "epoch_grad_norm_max_max": float(
            max([m["epoch_grad_norm_max"] for m in epoch_metrics], default=0.0)
        ),
        "wall_time_sec": float(wall_time_sec),
        "forward_hit_max_iter_batches_total": int(total_forward_hit_max_iter_batches),
        "forward_prot_break_batches_total": int(total_forward_prot_break_batches),
        "backward_hit_max_iter_batches_total": int(total_backward_hit_max_iter_batches),
        "backward_prot_break_batches_total": int(total_backward_prot_break_batches),
        "forward_solver_batches_total": int(total_forward_batches),
        "backward_solver_batches_total": int(total_backward_batches),
    }
    test_path = run_dir / "test_metrics.json"
    if test_path.exists():
        with open(test_path, "r", encoding="utf-8") as fh:
            summary.update(json.load(fh))
    with open(run_dir / "stability_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)


def train(args: DictConfig, train_loader, val_loader, model, device, run_dir: Path, run_name: str):
    optimizer = Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    loss_fn = LpLoss(size_average=False)
    train_log_path = run_dir / "train.log"
    metrics_path = run_dir / "metrics.jsonl"
    train_losses: list[float] = []
    best_val = float("inf")
    best_payload = None
    best_epoch = -1
    train_step = 0
    start_time = default_timer()

    total_nonfinite_grad_batches = 0
    total_restore_events = 0
    total_forward_hit_max_iter_batches = 0
    total_forward_prot_break_batches = 0
    total_backward_hit_max_iter_batches = 0
    total_backward_prot_break_batches = 0
    total_forward_batches = 0
    total_backward_batches = 0

    for ep in range(int(args.epochs)):
        model.train()
        epoch_total = 0.0
        epoch_energy = 0.0
        epoch_residual_l2 = 0.0
        epoch_residual_mse = 0.0
        epoch_grad_norm_max = 0.0
        epoch_nonfinite_grad_batches = 0
        epoch_restore_events = 0
        epoch_forward_hit_max_iter = 0
        epoch_forward_prot_break = 0
        epoch_backward_hit_max_iter = 0
        epoch_backward_prot_break = 0
        epoch_forward_batches = 0
        epoch_backward_batches = 0
        epoch_batches = 0
        t1 = default_timer()

        for batch in train_loader:
            x, target, _y_zero, _y_random, forcing, eps = batch
            x = x.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            forcing = forcing.to(device, non_blocking=True)
            eps = eps.to(device, non_blocking=True)

            latent_samples = int(args.num_latent_samples)
            x, target, forcing, eps = expand_training_batch(
                x, target, forcing, eps, num_latent_samples=latent_samples
            )

            optimizer.zero_grad()
            if hasattr(model, "reset_deq_debug_stats"):
                model.reset_deq_debug_stats()
            batch_state = copy.deepcopy(model.state_dict())

            out = mode_forward_train(
                args, model, x, train_step=train_step, latent_samples=latent_samples
            )
            train_step += 1
            losses = compute_losses(args, out, target, forcing, eps, loss_fn)
            total_loss = losses["total"] / max(latent_samples, 1)

            if not torch.isfinite(total_loss):
                model.load_state_dict(batch_state)
                optimizer.zero_grad(set_to_none=True)
                total_nonfinite_grad_batches += 1
                total_restore_events += 1
                epoch_nonfinite_grad_batches += 1
                epoch_restore_events += 1
                continue

            total_loss.backward()
            grad_norm, grad_is_finite = grad_norm_and_finite(model)
            epoch_grad_norm_max = max(epoch_grad_norm_max, grad_norm)
            if not grad_is_finite:
                model.load_state_dict(batch_state)
                optimizer.zero_grad(set_to_none=True)
                total_nonfinite_grad_batches += 1
                total_restore_events += 1
                epoch_nonfinite_grad_batches += 1
                epoch_restore_events += 1
                continue

            optimizer.step()
            epoch_batches += 1
            epoch_total += float(total_loss.item())
            epoch_energy += float(losses["energy"].item()) / max(latent_samples, 1)
            epoch_residual_l2 += float(losses["residual_l2"].item()) / max(latent_samples, 1)
            epoch_residual_mse += float(losses["residual_mse"].item()) / max(latent_samples, 1)

            debug_stats = (
                model.consume_deq_debug_stats() if hasattr(model, "consume_deq_debug_stats") else {}
            )
            if "forward_hit_max_iter" in debug_stats:
                epoch_forward_batches += 1
                total_forward_batches += 1
                epoch_forward_hit_max_iter += int(debug_stats.get("forward_hit_max_iter", 0))
                epoch_forward_prot_break += int(debug_stats.get("forward_prot_break", 0))
                total_forward_hit_max_iter_batches += int(
                    debug_stats.get("forward_hit_max_iter", 0)
                )
                total_forward_prot_break_batches += int(debug_stats.get("forward_prot_break", 0))
            if "backward_hit_max_iter" in debug_stats:
                epoch_backward_batches += 1
                total_backward_batches += 1
                epoch_backward_hit_max_iter += int(debug_stats.get("backward_hit_max_iter", 0))
                epoch_backward_prot_break += int(debug_stats.get("backward_prot_break", 0))
                total_backward_hit_max_iter_batches += int(
                    debug_stats.get("backward_hit_max_iter", 0)
                )
                total_backward_prot_break_batches += int(debug_stats.get("backward_prot_break", 0))

        val_metrics = evaluate_stability(args, val_loader, model, device, loss_fn)
        current_val = float(val_metrics["total_loss"])
        if current_val < best_val:
            best_val = current_val
            best_epoch = ep
            best_payload = {
                "model": copy.deepcopy(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()}
                ),
                "args": OmegaConf.to_container(args, resolve=True),
                "best_val_loss": best_val,
                "best_epoch": best_epoch,
            }
            torch.save(best_payload, run_dir / "best_model.pth")

        epoch_train_loss = epoch_total / max(epoch_batches, 1)
        train_losses.append(epoch_train_loss)
        t2 = default_timer()
        epoch_metrics = {
            "epoch": ep,
            "stability_mode": str(args.stability_mode),
            "big_spike_threshold": float(args.stability_big_spike_threshold),
            "train_total_loss": epoch_train_loss,
            "train_energy_loss": epoch_energy / max(epoch_batches, 1),
            "train_residual_l2": epoch_residual_l2 / max(epoch_batches, 1),
            "train_residual_mse": epoch_residual_mse / max(epoch_batches, 1),
            "val_total_loss": float(val_metrics["total_loss"]),
            "val_energy": float(val_metrics["energy"]),
            "val_residual_l2": float(val_metrics["residual_l2"]),
            "val_residual_mse": float(val_metrics["residual_mse"]),
            "epoch_grad_norm_max": float(epoch_grad_norm_max),
            "nonfinite_grad_batches": int(epoch_nonfinite_grad_batches),
            "restore_events": int(epoch_restore_events),
            "forward_hit_max_iter_batches": int(epoch_forward_hit_max_iter),
            "forward_prot_break_batches": int(epoch_forward_prot_break),
            "backward_hit_max_iter_batches": int(epoch_backward_hit_max_iter),
            "backward_prot_break_batches": int(epoch_backward_prot_break),
            "forward_solver_batches": int(epoch_forward_batches),
            "backward_solver_batches": int(epoch_backward_batches),
            "epoch_seconds": float(t2 - t1),
            "best_val_loss": float(best_val),
        }
        append_jsonl(metrics_path, {"run_name": run_name, **epoch_metrics})
        tee_print(
            " ".join(
                [
                    f"epoch={ep:04d}",
                    f"mode={args.stability_mode}",
                    f"train_total_loss={epoch_train_loss:.6e}",
                    f"val_total_loss={val_metrics['total_loss']:.6e}",
                    f"val_energy={val_metrics['energy']:.6e}",
                    f"val_residual_l2={val_metrics['residual_l2']:.6e}",
                    f"epoch_grad_norm_max={epoch_grad_norm_max:.6e}",
                    f"nonfinite_grad_batches={epoch_nonfinite_grad_batches}",
                    f"restore_events={epoch_restore_events}",
                    f"forward_hit_max_iter_batches={epoch_forward_hit_max_iter}",
                    f"backward_hit_max_iter_batches={epoch_backward_hit_max_iter}",
                    f"epoch_seconds={t2 - t1:.2f}",
                ]
            ),
            train_log_path,
        )

    if best_payload is None:
        raise RuntimeError("No valid checkpoint produced.")
    with open(run_dir / "best_summary.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "run_name": run_name,
                "best_val_loss": best_val,
                "best_epoch": best_epoch,
                "checkpoint": str(run_dir / "best_model.pth"),
            },
            fh,
            indent=2,
        )
    summarize_run(
        run_dir,
        train_losses=train_losses,
        total_nonfinite_grad_batches=total_nonfinite_grad_batches,
        total_restore_events=total_restore_events,
        total_forward_hit_max_iter_batches=total_forward_hit_max_iter_batches,
        total_forward_prot_break_batches=total_forward_prot_break_batches,
        total_backward_hit_max_iter_batches=total_backward_hit_max_iter_batches,
        total_backward_prot_break_batches=total_backward_prot_break_batches,
        total_forward_batches=total_forward_batches,
        total_backward_batches=total_backward_batches,
        wall_time_sec=default_timer() - start_time,
    )


def test(args: DictConfig, test_loader, model, device, run_dir: Path):
    loss_fn = LpLoss(size_average=False)
    saved = torch.load(run_dir / "best_model.pth", map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    metrics = evaluate_stability(args, test_loader, model, device, loss_fn)
    payload = {
        "test_total_loss": float(metrics["total_loss"]),
        "test_energy": float(metrics["energy"]),
        "test_residual_l2": float(metrics["residual_l2"]),
        "test_residual_mse": float(metrics["residual_mse"]),
        "test_eval_mode": str(args.stability_mode),
    }
    with open(run_dir / "test_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    tee_print(
        " ".join(
            [
                f"test_{k}={v:.6e}" if isinstance(v, float) else f"{k}={v}"
                for k, v in payload.items()
            ]
        ),
        run_dir / "test.log",
    )
    with open(run_dir / "stability_summary.json", "r", encoding="utf-8") as fh:
        summary = json.load(fh)
    summary.update(payload)
    with open(run_dir / "stability_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
