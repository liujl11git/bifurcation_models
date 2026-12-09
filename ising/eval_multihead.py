"""Table 8: four outputs from one multi-head update versus four recurrent starts.

All methods use the same test cohort selected by multi_solution_labels(K=4).
Metrics have equal graph weights; rounding occurs only after the final update.
Default checkpoints are checkpoints/{recurrent_energy,multihead_<ROW>}.pt.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from data import DATA_DIR, load_split, multi_solution_labels
from metrics import ising_energy, mean_std, num_distinct_z2, pool_recall, round_spins, spread
from model import CHECKPOINT_DIR, initial_state, load_checkpoint, rollout

K = 4
ROWS = ("recurrent_energy", "multihead_canonical", "multihead_hungarian",
        "multihead_random", "multihead_energy")


@torch.no_grad()
def candidates(net, graph, config, device="cpu", seed=0, k=K):
    """K rounded configurations; the caller retains a CPU graph for metrics."""
    local = graph.clone().to(device)
    if config["kind"] == "multihead":
        if config.get("steps") != 1 or config.get("initialization") != "zero":
            raise ValueError("multi-head checkpoints must specify one update from zero")
        s = net(initial_state(local, mode="zero"), local.edge_index, local.edge_weight)
        if s.shape != (graph.num_nodes, k):
            raise ValueError("multi-head checkpoint does not have {} heads".format(k))
        return round_spins(s.T.cpu().numpy())
    generator = torch.Generator(device=device)
    outputs = []
    for j in range(k):
        generator.manual_seed(seed * 100000 + int(graph.index) * 100 + j)
        s0 = initial_state(local, mode=config["initialization"],
                           sigma=config.get("sigma", 1.0), bias=config.get("bias", 2.0),
                           generator=generator, side=1.0 if j % 2 == 0 else -1.0)
        s = rollout(net, local, s0=s0, steps=config["steps"],
                    damping=config.get("damping", 1.0), gradient="bptt")
        outputs.append(s.view(-1).cpu().numpy())
    return round_spins(np.asarray(outputs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--checkpoints", dest="checkpoints", nargs="+", type=Path,
                        default=[CHECKPOINT_DIR / "{}.pt".format(row) for row in ROWS])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-graphs", type=int, default=None, help="optional filtered-cohort limit")
    parser.add_argument("--out", "--output", type=Path,
                        default=Path("results/table8_multihead.json"))
    args = parser.parse_args(argv)
    if args.n_graphs is not None and args.n_graphs < 1:
        parser.error("n-graphs must be positive")
    raw_graphs = load_split("test", pool=True, data_dir=args.data_dir)
    graphs = multi_solution_labels(raw_graphs, K=K, seed=args.seed)
    if args.n_graphs is not None:
        graphs = graphs[:args.n_graphs]
    if not graphs:
        raise ValueError("no test graphs have four near-optimal labels")
    results = dict(num_graphs=len(graphs), candidates=K, seed=args.seed,
                   gurobi_energy=mean_std([g.E_opt / g.num_nodes for g in graphs]), models={})
    started = time.perf_counter()
    for path in args.checkpoints:
        net, payload = load_checkpoint(path, device=args.device)
        config = payload["config"]
        if config.get("kind") not in ("multihead", "recurrent_energy"):
            raise ValueError("expected a multihead or recurrent_energy checkpoint: {}".format(path))
        rows = []
        for graph in graphs:
            configs = candidates(net, graph, config, args.device, args.seed)
            pool = raw_graphs[int(graph.index)].y_pool.numpy()
            rows.append(dict(graph=int(graph.index),
                             energy=float(np.mean(ising_energy(configs, graph))) / graph.num_nodes,
                             num_sols=num_distinct_z2(configs), spread=spread(configs),
                             recall=pool_recall(configs, pool)))
        metrics = {key: mean_std([row[key] for row in rows])
                   for key in ("energy", "num_sols", "spread", "recall")}
        results["models"][str(path)] = dict(config=config, metrics=metrics, per_graph=rows)
        print("{}: {}".format(path, json.dumps(metrics)), flush=True)
    results["seconds"] = time.perf_counter() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results


if __name__ == "__main__":
    main()
