"""Train the shared physical-spin GNN with label or energy supervision."""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from data import DATA_DIR, load_split
from metrics import energy_loss, label_loss
from model import CHECKPOINT_DIR, PAPER_MODELS, IsingGNN, initial_state, load_checkpoint, rollout, save_checkpoint


def run_epoch(net, loader, config, device, optimizer=None):
    net.train(optimizer is not None)
    total, nodes, peak_gradient = 0.0, 0, 0.0
    for graph in loader:
        graph = graph.to(device)
        s0 = initial_state(graph, config["initialization"])
        with torch.set_grad_enabled(optimizer is not None):
            s = rollout(net, graph, s0, steps=config["steps"], damping=config["damping"],
                        gradient=config["gradient"])
            loss = label_loss(s, graph.y) if config["objective"] == "label" else energy_loss(
                s, graph.edge_index, graph.edge_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss; previous best checkpoint retained.")
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            norm = torch.sqrt(sum(p.grad.detach().square().sum() for p in net.parameters() if p.grad is not None))
            peak_gradient = max(peak_gradient, float(norm))
            if not torch.isfinite(norm):
                raise FloatingPointError("Non-finite gradient; previous best checkpoint retained.")
            optimizer.step()
        total += float(loss) * graph.num_nodes
        nodes += graph.num_nodes
    return total / nodes, peak_gradient


def train(config, output, data_dir=DATA_DIR, device="cpu", seed=0, batch_size=32,
          hidden_dim=64, warm_start=None, n_graphs=None):
    """Select checkpoints by training loss, never by test loss."""
    config = dict(config)
    config.update(seed=seed, batch_size=batch_size, data_dir=str(data_dir), n_graphs=n_graphs)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    train_graphs, test_graphs = load_split("train", data_dir=data_dir), load_split("test", data_dir=data_dir)
    if n_graphs is not None:
        train_graphs, test_graphs = train_graphs[:n_graphs], test_graphs[:n_graphs]
    if config["objective"] == "label" and any(getattr(g, "y", None) is None for g in train_graphs + test_graphs):
        raise ValueError("Supervised training needs labels; run label_data.py first.")
    loaders = [DataLoader(train_graphs, batch_size=batch_size, shuffle=True),
               DataLoader(test_graphs, batch_size=batch_size)]
    net = IsingGNN(hidden_dim=hidden_dim).to(device)
    if warm_start is not None:
        warm_net, warm_payload = load_checkpoint(warm_start, device)
        if warm_payload["config"].get("kind") != config["kind"]:
            raise ValueError("Warm start must match the model kind.")
        net.load_state_dict(warm_net.state_dict())
        config["warm_start"] = str(warm_start)
    optimizer = torch.optim.Adam(net.parameters(), lr=config["learning_rate"])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best, best_state = float("inf"), None
    t0 = time.perf_counter()
    with output.with_suffix(".jsonl").open("w") as history:
        for epoch in range(1, config["epochs"] + 1):
            loss, peak = run_epoch(net, loaders[0], config, device, optimizer)
            row = dict(epoch=epoch, train_loss=loss, peak_gradient=peak,
                       learning_rate=optimizer.param_groups[0]["lr"], seconds=time.perf_counter() - t0)
            if loss < best:
                best, best_state = loss, copy.deepcopy(net.state_dict())
                row["test_loss"], _ = run_epoch(net, loaders[1], config, device)
                save_checkpoint(output, net, config, epoch=epoch, train_loss=best)
                row["selected"] = True
            elif config.get("restore", False) and loss > (2 * best if best >= 0 else 0.5 * best):
                net.load_state_dict(best_state)
                for group in optimizer.param_groups:
                    group["lr"] *= 0.5
                row["restored_best"] = True
            elif epoch % 10 == 0:
                row["test_loss"], _ = run_epoch(net, loaders[1], config, device)
            history.write(json.dumps(row) + "\n")
            history.flush()
            print(json.dumps(row), flush=True)
    save_checkpoint(output.with_name(output.stem + "_last.pt"), net, config,
                    epoch=config["epochs"], elapsed_seconds=time.perf_counter() - t0)
    return output


def main(default_model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(PAPER_MODELS), default=default_model,
                        required=default_model is None)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", "--out", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--initialization", choices=("zero", "random"))
    parser.add_argument("--warm-start", type=Path, help="initialize weights only; Adam is reset for each run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-graphs", type=int, help="smoke subset; omit for scientific runs")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    config = dict(PAPER_MODELS[args.model], kind=args.model)
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.lr is not None:
        config["learning_rate"] = args.lr
    if args.initialization is not None:
        if args.model.startswith("vanilla_") and args.initialization != "zero":
            parser.error("One-shot GNNs are deterministic; random initialization is a recurrent ablation.")
        config["initialization"] = args.initialization
    warm = args.warm_start
    train(config, args.output or CHECKPOINT_DIR / (args.model + ".pt"), args.data_dir, args.device,
          args.seed, args.batch_size, args.hidden_dim, warm, args.n_graphs)


if __name__ == "__main__":
    main()
