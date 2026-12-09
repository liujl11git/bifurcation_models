"""Initialization sensitivity: fixed-horizon quality plus a separate convergence run.

Paper grid, first 200 graphs, K=20, raw sigma*Gaussian + bias*graph_sign.
Quality uses exactly 10 updates by default. The separate diagnostic allows 200
updates and tests the physical-state L2 update residual < 1e-4. Budget exhaustion
is censored, never silently reported as convergence. No early stop in quality.
"""

import argparse

import numpy as np
import torch

import model
from data import load_split
from evaluate import (NEW_MEASUREMENTS, add_common_arguments, load_experiment,
                      make_generator, positive_int, save_json, summary)
from metrics import ising_energy, num_distinct_z2, round_spins

SWEEP = [("sigma", 0.2, 2.0), ("sigma", 0.5, 2.0), ("sigma", 1.0, 2.0), ("sigma", 2.0, 2.0),
         ("bias", 1.0, 1.0), ("bias", 1.0, 2.0), ("bias", 1.0, 4.0), ("bias", 1.0, 8.0)]


@torch.no_grad()
def steps_to_converge(net, graph, s0, damping=1.0, max_steps=200, tol=1e-4):
    if max_steps < 1 or tol <= 0:
        raise ValueError("max_steps and tol must be positive")
    s = s0.clone()
    for t in range(1, max_steps + 1):
        next_s = model.step(net, s, graph, damping=damping)
        residual = float(torch.linalg.vector_norm(next_s - s).item())
        s = next_s
        if residual < tol:
            return {"converged": True, "iterations": t, "steps_taken": t, "residual": residual}
    return {"converged": False, "iterations": None, "steps_taken": max_steps, "residual": residual}


@torch.no_grad()
def run(net, config, graphs, sigma, bias, starts=20, device="cpu", seed=0, max_steps=200, tol=1e-4):
    rows, diagnostics = [], []
    for i, graph in enumerate(graphs):
        g = graph.clone().to(device)
        outputs, attempts = [], []
        for j in range(starts):
            s0 = model.initial_state(g, mode="random", sigma=sigma, bias=bias,
                                     side=1.0 if j % 2 == 0 else -1.0,
                                     generator=make_generator(device, seed, i, j))
            out = model.rollout(net, g, s0=s0, steps=config["steps"],
                                damping=config["damping"], gradient=config["gradient"])
            outputs.append(out.cpu().numpy().reshape(-1))
            attempts.append(steps_to_converge(net, g, s0, config["damping"], max_steps, tol))
        configs = round_spins(np.asarray(outputs))
        energy = np.asarray(ising_energy(configs, graph)) / graph.num_nodes
        rows.append({"graph_index": i, "energy": float(energy.mean()),
                     "num_sols": num_distinct_z2(configs),
                     "convergence_success": float(np.mean([a["converged"] for a in attempts])),
                     "diagnostics": attempts})
        diagnostics.extend(attempts)
    successful = [a["iterations"] for a in diagnostics if a["converged"]]
    return {"energy": summary([r["energy"] for r in rows]),
            "num_sols": summary([r["num_sols"] for r in rows]),
            "convergence_success": summary([r["convergence_success"] for r in rows]),
            "converged_trajectories": len(successful), "total_trajectories": len(diagnostics),
            "iterations_success_only": summary(successful),
            "steps_taken_including_censored": summary([a["steps_taken"] for a in diagnostics]),
            "per_graph": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, n_graphs=200)
    parser.add_argument("--steps", type=positive_int, default=10)
    parser.add_argument("--max-steps", type=positive_int, default=200)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--output", default="results/table7_init.json")
    args = parser.parse_args(argv)
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("--tolerance must be positive and finite")
    net, config = load_experiment(args.checkpoint, args.device, steps=args.steps, initialization="random")
    graphs = load_split("test", data_dir=args.data_dir)[:args.n_graphs]
    cache, rows = {}, []
    for sweep, sigma, bias in SWEEP:
        if (sigma, bias) not in cache:
            cache[sigma, bias] = run(net, config, graphs, sigma, bias, args.starts, args.device,
                                    args.seed, args.max_steps, args.tolerance)
        row = dict(cache[sigma, bias], sweep=sweep, sigma=sigma, bias=bias)
        rows.append(row)
        print(sweep, sigma, bias, row["energy"], "success", row["convergence_success"])
    save_json(args.output, {"measurement_note": NEW_MEASUREMENTS, "checkpoint": args.checkpoint,
                           "config": config, "device": args.device, "seed": args.seed, "starts": args.starts,
                           "n_graphs": len(graphs), "n_graphs_requested": args.n_graphs,
                           "data_dir": str(args.data_dir),
                           "max_steps": args.max_steps, "tolerance": args.tolerance,
                           "residual": "L2 norm of physical damped update minus physical state",
                           "initialization": "Raw Gaussian plus graph-shared sign, alternating +1/-1 over starts",
                           "std_unit": "graphs; iteration statistics are over trajectories and labeled separately",
                           "rows": rows})


if __name__ == "__main__":
    main()
