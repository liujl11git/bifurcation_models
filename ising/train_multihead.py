"""Train the K=4 single-update physical-spin baselines of Table 8.

    python train_multihead.py --labels canonical
    python train_multihead.py --match hungarian
    python train_multihead.py --labels random
    python train_multihead.py --objective energy

Every row uses the same multi_solution_labels training cohort, Adam(1e-3),
batch size 32 and 1500 epochs. Energy control ignores labels after filtering.
All heads come from one shared IsingGNN update at a scalar zero spin state.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool

from data import DATA_DIR, load_split, multi_solution_labels
from metrics import energy_loss
from model import CHECKPOINT_DIR, IsingGNN, initial_state, save_checkpoint


def multihead_loss(s, batch, objective="label", match="fixed", penalty=1.0):
    if objective == "energy":
        return torch.stack([energy_loss(s[:, h:h + 1], batch.edge_index,
                                        batch.edge_weight, penalty=penalty)
                            for h in range(s.size(1))]).mean()
    if objective != "label" or match not in ("fixed", "hungarian"):
        raise ValueError("unknown objective or label matching rule")
    y = batch.y_cat
    if s.shape != y.shape:
        raise ValueError("head outputs and multi-solution labels must have the same shape")
    if match == "hungarian":
        k = s.size(1)
        pairwise = (s.unsqueeze(2) - y.unsqueeze(1)).square()
        cost = global_mean_pool(pairwise.reshape(-1, k * k), batch.batch).reshape(-1, k, k)
        # Only the discrete assignment is detached; MSE still differentiates all heads.
        permutations = np.stack([linear_sum_assignment(c)[1]
                                 for c in cost.detach().cpu().numpy()])
        indices = torch.as_tensor(permutations, dtype=torch.long, device=s.device)
        y = torch.gather(y, 1, indices[batch.batch])
    return (s - y).square().mean()


def run_epoch(net, loader, args, optimizer=None):
    net.train(optimizer is not None)
    total, nodes = 0.0, 0
    for batch in loader:
        batch = batch.to(args.device)
        with torch.set_grad_enabled(optimizer is not None):
            s0 = initial_state(batch, mode="zero")
            s = net(s0, batch.edge_index, batch.edge_weight)
            loss = multihead_loss(s, batch, args.objective, args.match)
        if optimizer is not None:
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite multi-head loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total += loss.item() * batch.num_nodes
        nodes += batch.num_nodes
    if not nodes:
        raise ValueError("empty multi-head training cohort")
    return total / nodes


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", choices=["canonical", "random"], default="canonical")
    parser.add_argument("--match", choices=["fixed", "hungarian"], default="fixed")
    parser.add_argument("--objective", choices=["label", "energy"], default="label")
    parser.add_argument("--K", "--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--n-graphs", type=int,
                        help="smoke limit AFTER pool filtering; omit for scientific runs")
    parser.add_argument("--out", "--output", type=Path,
                        help="checkpoint (default: checkpoints/multihead_<ROW>.pt)")
    args = parser.parse_args(argv)
    if min(args.K, args.epochs, args.batch_size) < 1:
        parser.error("heads, epochs and batch-size must be positive")
    if args.n_graphs is not None and args.n_graphs < 1:
        parser.error("n-graphs must be positive")
    if args.out is None:
        row = "energy" if args.objective == "energy" else (
            "hungarian" if args.match == "hungarian" else args.labels)
        args.out = CHECKPOINT_DIR / "multihead_{}.pt".format(row)
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    np.random.seed(args.seed)
    source = load_split("train", pool=True, data_dir=args.data_dir)
    train = multi_solution_labels(source,
                                  K=args.K, order=args.labels, seed=args.seed)
    cohort_size = len(train)
    if args.n_graphs is not None:
        train = train[:args.n_graphs]
    if not train:
        raise ValueError("no training graphs have the requested number of near-optimal labels")
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    net = IsingGNN(hidden_dim=64, num_heads=args.K).to(args.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    config = dict(kind="multihead", objective=args.objective, labels=args.labels,
                  match=args.match, num_heads=args.K, steps=1, initialization="zero",
                  damping=1.0, gradient="bptt", penalty=1.0, pool_gap=0.05,
                  lr=args.lr, batch_size=args.batch_size, epochs=args.epochs,
                  seed=args.seed, data_dir=str(args.data_dir), selection="training-objective",
                  n_graphs=args.n_graphs, smoke_subset=args.n_graphs is not None,
                  train_graphs=len(train), cohort_graphs=cohort_size, source_graphs=len(source))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best, history = float("inf"), []
    started = time.perf_counter()
    print("{} training graphs; one scalar-state update, {} heads".format(len(train), args.K))
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        loss = run_epoch(net, loader, args, optimizer)
        row = dict(epoch=epoch, train_objective=loss)
        if loss < best:
            best = loss
            save_checkpoint(args.out, net, config, epoch=epoch, train_objective=best)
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
