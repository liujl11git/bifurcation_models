"""Train a physical-spin POL baseline (Table 9).

Default recipe: 200 epochs, Adam(1e-4, weight_decay=1e-6), batch size 32,
four particles and five detached steps. All lambdas share the coherent prior.
Select by rounded energy on the first 200 *training* graphs, four starts and
exactly ten updates, every 20 epochs. This is not a held-out validation split.

    python train_pol.py --lam 0.1 --device cuda:0
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from data import DATA_DIR, load_split
from metrics import ising_energy
from model import CHECKPOINT_DIR, IsingGNN, save_checkpoint
from pol import sample_configs, sample_prior, trajectory_loss


@torch.no_grad()
def selection_energy(net, graphs, device, seed=0):
    was_training = net.training
    net.eval()
    energies = [float(np.mean(ising_energy(
        sample_configs(net, graph, i, k=4, device=device, seed=seed), graph)))
        / graph.num_nodes for i, graph in enumerate(graphs)]
    net.train(was_training)
    return float(np.mean(energies))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lam", "--proximal-weight", type=float, required=True)
    parser.add_argument("--prior", choices=["coherent"], default="coherent")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--particles", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", "--weight_decay", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--eval-every", "--eval_every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--n-graphs", type=int, help="smoke subset; omit for scientific runs")
    parser.add_argument("--out", "--output", type=Path,
                        help="checkpoint (default: checkpoints/pol_lam<LAMBDA>.pt)")
    args = parser.parse_args(argv)
    if min(args.horizon, args.particles, args.epochs, args.batch_size, args.eval_every) < 1:
        parser.error("horizon, particles, epochs, batch-size and eval-every must be positive")
    if args.lam < 0 or not np.isfinite(args.lam):
        parser.error("lam must be finite and nonnegative")
    if args.n_graphs is not None and args.n_graphs < 1:
        parser.error("n-graphs must be positive")
    if args.out is None:
        args.out = CHECKPOINT_DIR / "pol_lam{:g}.pt".format(args.lam)
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    np.random.seed(args.seed)
    graphs = load_split("train", data_dir=args.data_dir)
    source_graphs = len(graphs)
    if args.n_graphs is not None:
        graphs = graphs[:args.n_graphs]
    if not graphs:
        raise ValueError("empty training split")
    loader = DataLoader(graphs, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    net = IsingGNN(hidden_dim=64, num_heads=1).to(args.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    config = dict(kind="pol", objective="energy", proximal_weight=args.lam,
                  initialization="random", prior="coherent", sigma=1.0, bias=2.0,
                  steps=10, damping=1.0, gradient="phantom", horizon=args.horizon,
                  training_objective="sum-detached-proximal", particles=args.particles,
                  penalty=1.0, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
                  batch_size=args.batch_size, seed=args.seed,
                  selection="training-rounded-energy", selection_graphs=min(200, len(graphs)),
                  selection_starts=4, eval_every=args.eval_every, data_dir=str(args.data_dir),
                  n_graphs=args.n_graphs, smoke_subset=args.n_graphs is not None,
                  train_graphs=len(graphs), source_graphs=source_graphs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        net.train()
        total, count = 0.0, 0
        for batch in loader:
            batch = batch.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = sum(trajectory_loss(net, batch, sample_prior(batch), args.lam,
                                       horizon=args.horizon)
                       for _ in range(args.particles)) / args.particles
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite POL loss at epoch {}".format(epoch))
            loss.backward()
            optimizer.step()
            total += loss.item() * batch.num_graphs
            count += batch.num_graphs
        row = dict(epoch=epoch, train_objective=total / count)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            energy = selection_energy(net, graphs[:200], args.device, args.seed)
            row["selection_energy"] = energy
            if energy < best:
                best = energy
                save_checkpoint(args.out, net, config, epoch=epoch, selection_energy=best)
                row["saved"] = True
        row["seconds"] = time.perf_counter() - epoch_started
        history.append(row)
        args.out.with_suffix(".history.json").write_text(json.dumps(
            dict(config=config, history=history, seconds=time.perf_counter() - started),
            indent=2, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
    return args.out


if __name__ == "__main__":
    main()
