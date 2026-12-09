"""Evaluate physical-spin POL checkpoints: 200 graphs, 20 starts, ten updates.

Includes the recurrent energy comparator on the identical starts and cohort.
Report graphwise rounded energy, Z2 solution count, spread and pool recall.
No legacy checkpoints are accepted; configuration comes from load_checkpoint.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from data import DATA_DIR, load_split
from metrics import ising_energy, mean_std, num_distinct_z2, pool_recall, spread
from model import CHECKPOINT_DIR, load_checkpoint
from pol import sample_configs


def evaluate(net, graphs, config, device="cpu", k=20, seed=0):
    rows = []
    for i, graph in enumerate(graphs):
        configs = sample_configs(net, graph, i, k=k, device=device, seed=seed,
                                 steps=config.get("steps", 10),
                                 damping=config.get("damping", 1.0),
                                 sigma=config.get("sigma", 1.0), bias=config.get("bias", 2.0))
        rows.append(dict(graph=i, energy=float(np.mean(ising_energy(configs, graph)))
                         / graph.num_nodes, num_sols=num_distinct_z2(configs),
                         spread=spread(configs),
                         recall=pool_recall(configs, graph.y_pool.numpy())))
    return dict(metrics={key: mean_std([row[key] for row in rows])
                         for key in ("energy", "num_sols", "spread", "recall")},
                per_graph=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--checkpoints", dest="checkpoints", nargs="+", type=Path,
                        default=[CHECKPOINT_DIR / "recurrent_energy.pt"]
                        + [CHECKPOINT_DIR / "pol_lam{}.pt".format(lam)
                                 for lam in ("0", "0.1", "1", "10")])
    parser.add_argument("--n-graphs", "--n_graphs", type=int, default=200)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", "--output", type=Path, default=Path("results/table9_pol.json"))
    args = parser.parse_args(argv)
    if args.n_graphs < 1 or args.k < 2:
        parser.error("n-graphs must be positive and k must be at least two for spread")
    graphs = load_split("test", pool=True, data_dir=args.data_dir)[:args.n_graphs]
    if not graphs:
        raise ValueError("empty test split")
    results = dict(num_graphs=len(graphs), starts=args.k, seed=args.seed,
                   gurobi_energy=mean_std([g.E_opt / g.num_nodes for g in graphs]), models={})
    started = time.perf_counter()
    for path in args.checkpoints:
        net, payload = load_checkpoint(path, device=args.device)
        config = payload["config"]
        if (config.get("kind") not in ("pol", "recurrent_energy")
                or payload["model"]["num_heads"] != 1
                or config.get("initialization") != "random"
                or config.get("prior", "coherent") != "coherent"):
            raise ValueError("{} is not a coherent-prior POL or recurrent_energy checkpoint".format(path))
        row = evaluate(net, graphs, config, args.device, args.k, args.seed)
        row.update(checkpoint=str(path), config=config)
        results["models"][str(path)] = row
        print("{}: {}".format(path, json.dumps(row["metrics"])), flush=True)
    results["seconds"] = time.perf_counter() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results


if __name__ == "__main__":
    main()
