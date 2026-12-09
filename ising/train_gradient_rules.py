"""Matched phantom/equilibrium physical-spin experiment for Table 16.

Defaults: seeds 0,1,2; 60 epochs; Adam(1e-3); batch size 32; ten finite
forward updates; at most 25 backward Jacobi iterations, RMS tolerance 1e-5.
Paired runs reset weights, shuffle order and training priors to the same seed.
The original spike rule restores best training weights and halves Adam's LR
(retaining Adam moments). Test starts are fixed and never select a checkpoint.

Outputs include per-batch raw measurements, per-epoch histories, best and final
physical-spin checkpoints, and measured final test objective / peak gradient
statistics across seeds. These are new runs, not reproduced historical values.

    python train_gradient_rules.py --device cuda:0
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from data import DATA_DIR, load_split
from equilibrium import equilibrium_rollout
from metrics import energy_loss, mean_std
from model import CHECKPOINT_DIR, IsingGNN, initial_state, rollout, save_checkpoint


def json_safe(value):
    """Keep nonfinite observations explicit via flags, with JSON null values."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def write_json(path, value):
    path.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n")


def gradient_stats(net):
    grads = [p.grad.detach() for p in net.parameters() if p.grad is not None]
    norm = math.sqrt(sum(float(g.double().square().sum().item()) for g in grads))
    maximum = max((float(g.abs().max().item()) for g in grads), default=0.0)
    return dict(grad_norm=norm, grad_max_abs=maximum,
                grad_nonfinite=any(not bool(torch.isfinite(g).all().item()) for g in grads))


@torch.no_grad()
def test_objective(net, loader, device, seed, steps, damping):
    net.eval()
    generator = torch.Generator(device=device).manual_seed(seed + 1000000)
    total, nodes, rows = 0.0, 0, []
    for index, batch in enumerate(loader):
        batch = batch.to(device)
        s0 = initial_state(batch, mode="random", generator=generator)
        s = rollout(net, batch, s0, steps=steps, damping=damping, gradient="bptt")
        loss = float(energy_loss(s, batch.edge_index, batch.edge_weight).item())
        rows.append(dict(batch=index, nodes=batch.num_nodes, objective=loss))
        total += loss * batch.num_nodes
        nodes += batch.num_nodes
    return total / nodes, rows


def run(args, rule, seed, train_graphs, test_graphs, source_sizes):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = IsingGNN(hidden_dim=64, num_heads=1).to(args.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    test_loader = DataLoader(test_graphs, batch_size=args.batch_size, shuffle=False)
    prior_generator = torch.Generator(device=args.device).manual_seed(seed)
    config = dict(kind="recurrent_energy", objective="energy", gradient=rule,
                  initialization="random", sigma=1.0, bias=2.0, penalty=1.0,
                  steps=args.steps, damping=args.damping, backward_steps=args.backward_steps,
                  backward_tol=args.backward_tol, epochs=args.epochs, seed=seed,
                  lr=args.lr, batch_size=args.batch_size, restore=not args.no_restore,
                  data_dir=str(args.data_dir), n_graphs=args.n_graphs,
                  smoke_subset=args.n_graphs is not None, train_graphs=len(train_graphs),
                  test_graphs=len(test_graphs), source_graphs=source_sizes,
                  experiment="gradient-rules", selection="training-objective")
    stem = "{}_seed{}".format(rule, seed)
    checkpoint = args.out / (stem + ".pt")
    history_path = args.out / (stem + ".history.json")
    best, best_state, peak, restores = float("inf"), None, 0.0, 0
    history, status, final_test = [], "complete", None
    started = time.perf_counter()
    with (args.out / (stem + ".batches.jsonl")).open("w") as raw:
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            net.train()
            total, nodes, epoch_peak = 0.0, 0, 0.0
            for index, batch in enumerate(train_loader):
                batch = batch.to(args.device)
                s0 = initial_state(batch, mode="random", generator=prior_generator)
                optimizer.zero_grad(set_to_none=True)
                stats = {}
                if rule == "equilibrium":
                    s = equilibrium_rollout(net, batch, s0, steps=args.steps,
                                            damping=args.damping, backward_steps=args.backward_steps,
                                            backward_tol=args.backward_tol, stats=stats)
                else:
                    s = rollout(net, batch, s0, steps=args.steps,
                                damping=args.damping, gradient="phantom")
                loss = energy_loss(s, batch.edge_index, batch.edge_weight)
                row = dict(epoch=epoch, batch=index, nodes=batch.num_nodes,
                           objective=float(loss.item()), loss_nonfinite=not bool(torch.isfinite(loss)))
                if not row["loss_nonfinite"]:
                    loss.backward()
                    row.update(gradient_stats(net))
                    if row["grad_nonfinite"]:
                        peak = float("inf")
                    else:
                        epoch_peak = max(epoch_peak, row["grad_norm"])
                        peak = max(peak, epoch_peak)
                row.update(stats)
                raw.write(json.dumps(json_safe(row), allow_nan=False) + "\n")
                raw.flush()
                if row["loss_nonfinite"] or row.get("grad_nonfinite", False):
                    status = "nonfinite"
                    break
                optimizer.step()
                total += loss.item() * batch.num_nodes
                nodes += batch.num_nodes
            if status != "complete":
                history.append(dict(epoch=epoch, status=status,
                                    seconds=time.perf_counter() - epoch_started))
                write_json(history_path, dict(config=config, history=history))
                break
            train_loss, restored = total / nodes, False
            if train_loss < best:
                best, best_state = train_loss, copy.deepcopy(net.state_dict())
                save_checkpoint(args.out / (stem + "_best.pt"), net, config,
                                epoch=epoch, train_objective=best)
            elif not args.no_restore and train_loss > (2 * best if best >= 0 else 0.5 * best):
                net.load_state_dict(best_state)
                for group in optimizer.param_groups:
                    group["lr"] *= 0.5
                restores += 1
                restored = True
            final_test, test_rows = test_objective(net, test_loader, args.device, seed,
                                                 args.steps, args.damping)
            if not math.isfinite(final_test):
                status = "nonfinite"
            row = dict(epoch=epoch, train_objective=train_loss, test_objective=final_test,
                       peak_gradient=epoch_peak, restored=restored,
                       lr=optimizer.param_groups[0]["lr"], test_batches=test_rows,
                       seconds=time.perf_counter() - epoch_started, status=status)
            history.append(row)
            write_json(history_path, dict(config=config, history=history))
            print("{} epoch {} train {:.6g} test {:.6g} peak-grad {:.6g}".format(
                stem, epoch, train_loss, final_test, epoch_peak), flush=True)
            if status != "complete":
                break
    summary = dict(rule=rule, seed=seed, status=status, config=config,
                   epochs_completed=sum(row.get("status") == "complete" for row in history),
                   final_test_objective=final_test, peak_gradient=peak, restore_events=restores,
                   seconds=time.perf_counter() - started, checkpoint=str(checkpoint))
    # This is the final observed state, distinct from the best-training checkpoint.
    save_checkpoint(checkpoint, net, config, summary=json_safe(summary))
    write_json(args.out / (stem + ".summary.json"), summary)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", choices=("both", "phantom", "equilibrium"), default="both")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    seeds.add_argument("--seed", type=int, help="run one matched seed instead of the three-seed suite")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--damping", type=float, default=1.0)
    parser.add_argument("--backward-steps", type=int, default=25)
    parser.add_argument("--backward-tol", type=float, default=1e-5)
    parser.add_argument("--no-restore", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--n-graphs", type=int, help="smoke subset of each split; omit for scientific runs")
    parser.add_argument("--out", "--output", type=Path, default=CHECKPOINT_DIR / "gradient_rules",
                        help="directory for per-seed checkpoints, raw history and aggregate.json")
    args = parser.parse_args(argv)
    if args.seed is not None:
        args.seeds = [args.seed]
    if min(args.epochs, args.batch_size, args.steps, args.backward_steps) < 1:
        parser.error("epochs, batch-size and solver step counts must be positive")
    if args.n_graphs is not None and args.n_graphs < 1:
        parser.error("n-graphs must be positive")
    if not 0 < args.damping <= 1 or args.backward_tol < 0:
        parser.error("damping must be in (0,1] and backward-tol nonnegative")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(1)
    train = load_split("train", data_dir=args.data_dir)
    test = load_split("test", data_dir=args.data_dir)
    source_sizes = dict(train=len(train), test=len(test))
    if args.n_graphs is not None:
        train, test = train[:args.n_graphs], test[:args.n_graphs]
    if not train or not test:
        raise ValueError("both train and test splits must be nonempty")
    args.out.mkdir(parents=True, exist_ok=True)
    rules = ("phantom", "equilibrium") if args.rule == "both" else (args.rule,)
    runs = []
    for seed in args.seeds:
        for rule in rules:
            runs.append(run(args, rule, seed, train, test, source_sizes))
            aggregate = {}
            for mode in rules:
                selected = [row for row in runs if row["rule"] == mode]
                complete = [row for row in selected if row["status"] == "complete"]
                aggregate[mode] = dict(runs=len(selected), completed=len(complete),
                                       failed=len(selected) - len(complete))
                for key in ("final_test_objective", "peak_gradient"):
                    aggregate[mode][key] = mean_std([row[key] for row in complete]) if complete else None
            result = dict(runs=runs, aggregate=aggregate,
                          note="New physical-spin measurements; summaries include only complete runs.")
            write_json(args.out / "aggregate.json", result)
    print(json.dumps(json_safe(aggregate), indent=2, allow_nan=False), flush=True)
    return result


if __name__ == "__main__":
    main()
