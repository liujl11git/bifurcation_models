"""Table 13 timing measurements on ten-graph size cohorts.

GNN: exactly T=10 updates, 20 SERIAL candidates, two warmup passes and minimum
of three synchronized timed passes. Graph transfer, initial-state sampling and
energy calculation are excluded from GNN timing. Repeats reuse the same bank.
Gurobi is opt-in (--gurobi), via gurobipy with a suitable installed license;
AMPL is not used. Solver timing includes model construction and optimization,
with optimize-only time also reported. Timeouts are not certified optima.
Run on an idle machine; these hardware-dependent numbers are not old results.
"""

import argparse
import os
import platform
import time

import numpy as np
import torch

import model
from data import load_graphs
from evaluate import (NEW_MEASUREMENTS, add_common_arguments, load_experiment, make_initial,
                      positive_int, save_json, summary)
from metrics import ising_energy, round_spins

COHORTS = ("n0086", "n0738", "n3037", "n12000x")


def synchronize(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def hardware_info(device):
    device = torch.device(device)
    return {"device": str(device), "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
            "torch_threads": torch.get_num_threads(), "torch": str(torch.__version__),
            "cuda_runtime": torch.version.cuda, "platform": platform.platform(),
            "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None}


@torch.no_grad()
def time_gnn(net, config, graph, device="cpu", starts=20, warmup=2, repeats=3, seed=0, graph_index=0):
    if starts < 1 or warmup < 0 or repeats < 1:
        raise ValueError("starts/repeats must be positive and warmup nonnegative")
    g = graph.clone().to(device)
    bank = [make_initial(g, config, seed, graph_index, j) for j in range(starts)]

    def run():
        outputs = []
        for s0 in bank:
            outputs.append(model.rollout(net, g, s0=s0, steps=config["steps"],
                                         damping=config["damping"], gradient=config["gradient"]).reshape(-1))
        return torch.stack(outputs)

    for _ in range(warmup):
        run()
    times = []
    for _ in range(repeats):
        synchronize(device)
        started = time.perf_counter()
        outputs = run()
        synchronize(device)
        times.append(time.perf_counter() - started)
    energies = np.asarray(ising_energy(round_spins(outputs.cpu().numpy()), graph)) / graph.num_nodes
    return {"seconds": float(min(times)), "repeat_seconds": times,
            "mean_energy": float(energies.mean()), "best_energy": float(energies.min()),
            "trajectory_energy": energies.tolist(), "starts": starts, "steps": config["steps"]}


def solve_gurobi(graph, time_limit=300.0, threads=40):
    """Solve the exact directed-edge energy convention, including any self-loops."""
    try:
        import gurobipy as gp
    except ImportError as error:
        raise RuntimeError("--gurobi requires gurobipy and a suitable Gurobi license") from error
    started = time.perf_counter()
    try:
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            with gp.Model(env=env) as solver:
                solver.Params.TimeLimit = time_limit
                solver.Params.Threads = threads
                solver.Params.Seed = 0
                solver.Params.MIPGap = 0.0
                solver.Params.MIPGapAbs = 1e-8
                spins = solver.addVars(graph.num_nodes, vtype=gp.GRB.BINARY)
                src, dst = graph.edge_index.cpu().numpy()
                weights = graph.edge_weight.cpu().numpy().reshape(-1)
                solver.setObjective(gp.quicksum(
                    -0.5 * float(w) * (4 * spins[int(u)] * spins[int(v)]
                                      - 2 * spins[int(u)] - 2 * spins[int(v)] + 1)
                    for u, v, w in zip(src, dst, weights)), gp.GRB.MINIMIZE)
                solver.optimize()
                has_solution = solver.SolCount > 0
                bound = float(solver.ObjBound)
                return {"seconds": time.perf_counter() - started, "optimize_seconds": solver.Runtime,
                        "status": int(solver.Status), "solution_count": int(solver.SolCount),
                        "energy": float(solver.ObjVal / graph.num_nodes) if has_solution else None,
                        "bound": bound / graph.num_nodes if abs(bound) < gp.GRB.INFINITY else None,
                        "relative_gap": float(solver.MIPGap) if has_solution and solver.MIPGap < gp.GRB.INFINITY else None,
                        "proved_optimal": solver.Status == gp.GRB.OPTIMAL}
    except gp.GurobiError as error:
        return {"seconds": time.perf_counter() - started, "energy": None,
                "proved_optimal": False, "error": str(error)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, n_graphs=10)
    parser.add_argument("--cohorts", default=",".join(COHORTS), help="comma-separated timing cohorts")
    parser.add_argument("--checkpoints", nargs="+", help="one checkpoint per selected cohort, in --cohorts order")
    parser.add_argument("--steps", type=positive_int, default=10)
    parser.add_argument("--warmups", type=positive_int, default=2)
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--gurobi", action="store_true", help="also time licensed gurobipy; otherwise GNN only")
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--threads", "--solver-threads", dest="solver_threads", type=positive_int, default=40)
    parser.add_argument("--output", default="results/table13_runtime.json")
    args = parser.parse_args(argv)
    if not np.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("--time-limit must be positive and finite")
    cohorts = args.cohorts.split(",")
    if not set(cohorts).issubset(COHORTS):
        parser.error("unknown cohort; choose from " + ", ".join(COHORTS))
    if args.checkpoints is not None and len(args.checkpoints) != len(cohorts):
        parser.error("--checkpoints requires one path per selected cohort")
    paths = dict(zip(cohorts, args.checkpoints or [args.checkpoint] * len(cohorts)))
    result = {"measurement_note": NEW_MEASUREMENTS, "cohort_checkpoints": paths,
              "hardware": hardware_info(args.device), "seed": args.seed, "starts": args.starts,
              "data_dir": str(args.data_dir),
              "warmups": args.warmups, "repeats": args.repeats, "n_graphs_requested": args.n_graphs,
              "timing": "minimum repeated wall time; serial GNN trajectories; GPU synchronized at boundaries",
              "gnn_excludes": "graph transfer, initial-state bank generation, energy calculation",
              "gurobi_includes": "environment and model construction plus optimization; optimize-only time also provided",
              "gurobi_requested": args.gurobi, "solver_threads": args.solver_threads,
              "time_limit": args.time_limit, "cohorts": {}}
    datasets = {c: load_graphs(args.data_dir / ("scaling_" + c + ".npz"))[:args.n_graphs] for c in cohorts}
    # Complete accelerator timings before starting any solver jobs.
    for cohort, graphs in datasets.items():
        net, cfg = load_experiment(paths[cohort], args.device, steps=args.steps)
        rows = [dict(time_gnn(net, cfg, graph, args.device, args.starts, args.warmups,
                             args.repeats, args.seed, i), graph_index=i, num_nodes=graph.num_nodes)
                for i, graph in enumerate(graphs)]
        result["cohorts"][cohort] = {
            "checkpoint": paths[cohort], "config": cfg,
            "n_graphs": len(graphs), "num_nodes": summary([g.num_nodes for g in graphs]),
            "gnn_seconds": summary([r["seconds"] for r in rows]),
            "gnn_energy": summary([r["mean_energy"] for r in rows]), "gnn_per_graph": rows}
        print(cohort, result["cohorts"][cohort]["gnn_seconds"], flush=True)
    save_json(args.output, result)
    if args.gurobi:
        for cohort, graphs in datasets.items():
            rows = [solve_gurobi(g, args.time_limit, args.solver_threads) for g in graphs]
            result["cohorts"][cohort].update(
                gurobi_per_graph=rows, gurobi_seconds=summary([r["seconds"] for r in rows]),
                gurobi_energy=summary([r["energy"] if r["energy"] is not None else np.nan for r in rows]),
                gurobi_proved_optimal=sum(r["proved_optimal"] for r in rows))
            save_json(args.output, result)


if __name__ == "__main__":
    main()
