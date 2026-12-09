"""Seeded continuous-output perturbation statistics (new Table 3 measurements).

First 50 graphs, 20 dJ=0.005*N(0,I) perturbations, 10 random starts. Measure
||s(J+dJ)-s(J)||_2 / ||dJ||_2 without rounding. Clean and perturbed runs share
exactly the same initial physical state. Noise is independent per directed edge
entry (not constrained to preserve reverse-edge symmetry), shared across starts
and models. Zero-initialized models have one unique deterministic start.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import model
from data import load_split
from evaluate import (NEW_MEASUREMENTS, PAPER_FOUR, add_common_arguments, load_experiment,
                      make_generator, make_initial, positive_int, save_json)

PERCENTILES = (40, 50, 60, 70, 80, 90, 95)


@torch.no_grad()
def ratios(net, config, graph, eps=0.005, n_perturb=20, starts=10, device="cpu", seed=0, graph_index=0):
    if not np.isfinite(eps) or eps <= 0 or n_perturb < 1 or starts < 1:
        raise ValueError("eps, n_perturb and starts must be positive")
    g = graph.clone().to(device)
    # Draw on CPU, so the actual perturbation bank is the same on CPU and CUDA.
    gen = make_generator("cpu", seed, graph_index, stream=1)
    deltas = [eps * torch.randn(graph.edge_weight.shape, generator=gen,
                               dtype=graph.edge_weight.dtype).to(device) for _ in range(n_perturb)]
    out = []
    count = starts if config["initialization"] == "random" else 1
    for j in range(count):
        s0 = make_initial(g, config, seed, graph_index, j)
        clean = model.rollout(net, g, s0=s0.clone(), steps=config["steps"],
                              damping=config["damping"], gradient=config["gradient"])
        for delta in deltas:
            changed = g.clone()
            changed.edge_weight = g.edge_weight + delta
            prediction = model.rollout(net, changed, s0=s0.clone(), steps=config["steps"],
                                       damping=config["damping"], gradient=config["gradient"])
            denominator = torch.linalg.vector_norm(delta).item()
            if denominator == 0:
                raise ValueError("Cannot measure perturbation ratio on an edgeless/zero-noise graph")
            out.append(float(torch.linalg.vector_norm(prediction - clean).item() / denominator))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, checkpoint=None, n_graphs=50, starts=10)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--perturbations", type=positive_int, default=20)
    parser.add_argument("--steps", type=positive_int)
    parser.add_argument("--output", default="results/table3_perturbation.json")
    args = parser.parse_args(argv)
    if not np.isfinite(args.epsilon) or args.epsilon <= 0:
        parser.error("--epsilon must be positive and finite")
    graphs = load_split("test", data_dir=args.data_dir)[:args.n_graphs]
    paths = [(Path(args.checkpoint).stem, args.checkpoint)] if args.checkpoint else [
        (name, args.checkpoint_dir / (name + ".pt")) for name in PAPER_FOUR]
    results = {}
    for name, path in paths:
        net, cfg = load_experiment(path, args.device, args.steps)
        per_graph = [ratios(net, cfg, g, args.epsilon, args.perturbations, args.starts,
                            args.device, args.seed, i) for i, g in enumerate(graphs)]
        values = [r for row in per_graph for r in row]
        results[name] = {"checkpoint": str(path), "config": cfg, "count": len(values),
                         "unique_starts_per_graph": args.starts if cfg["initialization"] == "random" else 1,
                         "percentiles": {"p{}".format(p): float(np.percentile(values, p)) for p in PERCENTILES},
                         "ratios_per_graph": per_graph}
        print(name, results[name]["percentiles"])
    save_json(args.output, {"measurement_note": NEW_MEASUREMENTS,
                           "seed": args.seed, "device": args.device, "epsilon": args.epsilon,
                           "data_dir": str(args.data_dir), "n_graphs_requested": args.n_graphs,
                           "n_graphs": len(graphs), "perturbations": args.perturbations, "starts": args.starts,
                           "output": "continuous, not rounded",
                           "noise": "independent directed edge entries; shared across models and starts",
                           "aggregation": "percentiles pooled over graphs, unique starts and perturbations",
                           "models": results})


if __name__ == "__main__":
    main()
