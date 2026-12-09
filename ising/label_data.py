"""Add Gurobi labels to NPZ splits, preserving existing labels and pools.

    python label_data.py --levels compact --pool --workers 20
    python label_data.py --levels L1,L2 --workers 20

gurobipy and a suitable license are optional dependencies, needed only for new
solves. Each graph gets one solver thread. Without --pool, solve only for one
label. With --pool: PoolGap=0.05, PoolSolutions=200, Z2-Hamming dedup=0.05,
at most 64 representatives. Both modes default to 60 seconds per graph.

Single-label solves use MIPGap=MIPGapAbs=0. A time-limited incumbent is stored as
y / E_incumbent, NOT a certified optimum: E_opt remains NaN. Status, objective
bound, gap, runtime, and solution count are saved for every attempted graph.
Bundled E_opt values have historical provenance and are not re-certified here.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from data import DATA_DIR, load_graphs, save_graphs
from generate_data import level_directory, parse_levels
from metrics import ising_energy, z2_hamming


def deduplicate_pool(solutions, energies, threshold=0.05, max_keep=64):
    """Keep the first representative in solver energy order, modulo global flip."""
    kept, kept_energies = [], []
    for spins, energy in zip(solutions, energies):
        if any(z2_hamming(spins, old) == 0 or z2_hamming(spins, old) < threshold
               for old in kept):
            continue
        kept.append(spins)
        kept_energies.append(energy)
        if len(kept) >= max_keep:
            break
    return kept, kept_energies


def solve_graph(graph, pool=False, time_limit=60.0, pool_gap=0.05,
                pool_solutions=200, dedup=0.05, max_keep=64, seed=0):
    """Return solver results, without modifying graph or inventing a certificate."""
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as error:
        raise RuntimeError("New labels require gurobipy and a Gurobi license") from error
    if time_limit <= 0 or pool_gap < 0 or pool_solutions < 1 or max_keep < 1 or not 0 <= dedup <= 0.5:
        raise ValueError("Invalid solver time limit or pool settings")

    # Aggregate both directed copies, matching -1/2 sum J_ij s_i s_j exactly.
    edges = {}
    for (i, j), weight in zip(graph.edge_index.cpu().t().tolist(),
                              graph.edge_weight.cpu().reshape(-1).tolist()):
        key = (min(i, j), max(i, j))
        edges[key] = edges.get(key, 0.0) + 0.5 * weight

    # Separate environments are required when independent solves run in threads.
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as model:
            model.Params.Threads = 1
            model.Params.TimeLimit = time_limit
            model.Params.MIPGap = 0.0
            model.Params.MIPGapAbs = 0.0
            model.Params.Seed = seed
            if pool:
                model.Params.PoolSearchMode = 2
                model.Params.PoolGap = pool_gap
                model.Params.PoolSolutions = pool_solutions
            bits = model.addVars(graph.num_nodes, vtype=GRB.BINARY, name="spin_bit")
            objective = gp.quicksum(-weight * (2 * bits[i] - 1) * (2 * bits[j] - 1)
                                    for (i, j), weight in edges.items())
            model.setObjective(objective, GRB.MINIMIZE)
            model.optimize()
            count = int(model.SolCount)
            certified = bool(count and model.Status == GRB.OPTIMAL)
            result = {
                "solver_status": int(model.Status),
                "solver_bound": float(model.ObjBound),
                "solver_gap": float(model.MIPGap) if count else float("inf"),
                "solver_runtime": float(model.Runtime),
                "solver_solcount": count,
                "solver_optimal": certified,
                "E_incumbent": float("nan"),
                "E_opt": float("nan"),
            }
            if count:
                spins = np.asarray([1 if bits[i].X >= 0.5 else -1
                                    for i in range(graph.num_nodes)], dtype=np.float32)
                result["y"] = spins
                result["E_incumbent"] = ising_energy(spins, graph)
                if certified:
                    result["E_opt"] = result["E_incumbent"]
            if pool:
                result["pool_bound"] = float(model.PoolObjBound)
                solutions, energies = [], []
                for index in range(count):
                    model.Params.SolutionNumber = index
                    spins = np.asarray([1 if bits[i].Xn >= 0.5 else -1
                                        for i in range(graph.num_nodes)], dtype=np.int8)
                    energy = ising_energy(spins, graph)
                    # With a timeout the gap is relative to the incumbent, not an optimum.
                    best = result["E_incumbent"]
                    if energy <= best + pool_gap * abs(best) + 1e-8:
                        solutions.append(spins)
                        energies.append(energy)
                solutions, energies = deduplicate_pool(solutions, energies, dedup, max_keep)
                result["y_pool"] = np.asarray(solutions, dtype=np.int8).reshape(-1, graph.num_nodes)
                result["pool_energies"] = np.asarray(energies, dtype=np.float64)
    return result


def attach_result(graph, result):
    """Attach a solve while leaving pre-existing labels, E_opt and pools intact."""
    for name, value in result.items():
        if name == "y":
            if getattr(graph, "y", None) is None:
                graph.y = torch.from_numpy(value).view(-1, 1)
        elif name == "E_opt":
            if not np.isfinite(getattr(graph, name, np.nan)):
                graph.E_opt = value
        elif name in ("y_pool", "pool_energies"):
            if getattr(graph, name, None) is None or graph[name].numel() == 0:
                graph[name] = torch.from_numpy(value)
        else:
            graph[name] = value


def label_file(path, pool=False, workers=1, save_every=100, **solver_options):
    """Resume in split order; a file with all requested labels is not rewritten."""
    if not 1 <= workers <= 20 or save_every < 1:
        raise ValueError("Use 1..20 workers and save_every >= 1")
    graphs = load_graphs(path, pool=True)
    pending = [i for i, graph in enumerate(graphs)
               if getattr(graph, "y", None) is None or
               (pool and (getattr(graph, "y_pool", None) is None or len(graph.y_pool) == 0))]
    if not pending:
        print("Keeping existing labels: " + str(path), flush=True)
        return 0
    print("{}: labeling {} of {} graphs ({} workers, one thread/graph)".format(
        path, len(pending), len(graphs), workers), flush=True)

    def solve(index):
        return solve_graph(graphs[index], pool=pool, **solver_options)

    # map yields in input order; solver workers never modify shared graphs.
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        try:
            for index, result in zip(pending, executor.map(solve, pending)):
                attach_result(graphs[index], result)
                completed += 1
                if completed % save_every == 0:
                    save_graphs(path, graphs)
                    print("{}: {}/{} new solves saved".format(path, completed, len(pending)), flush=True)
        finally:
            if completed:
                save_graphs(path, graphs)
    certified = sum(bool(getattr(g, "solver_optimal", False)) for g in graphs)
    print("{}: saved {} solves; {} solver-certified optima (preserved legacy labels not counted)".format(
        path, completed, certified), flush=True)
    return completed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--levels", type=parse_levels, default=["compact"])
    parser.add_argument("--splits", default="train,test")
    parser.add_argument("--pool", action="store_true", help="Also collect near-optimal solutions")
    parser.add_argument("--workers", type=int, default=1, help="1..20 independent single-thread solves")
    parser.add_argument("--time-limit", type=float, default=60.0)
    parser.add_argument("--pool-gap", type=float, default=0.05)
    parser.add_argument("--pool-solutions", type=int, default=200)
    parser.add_argument("--dedup", type=float, default=0.05)
    parser.add_argument("--max-keep", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=100)
    args = parser.parse_args(argv)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if not splits or any(s not in ("train", "test") for s in splits):
        parser.error("--splits must contain train and/or test")
    if not 1 <= args.workers <= 20 or args.save_every < 1:
        parser.error("Use 1..20 workers and --save-every >= 1")
    if (args.time_limit <= 0 or args.pool_gap < 0 or args.pool_solutions < 1 or
            args.max_keep < 1 or not 0 <= args.dedup <= 0.5 or args.seed < 0):
        parser.error("Invalid solver time limit, seed, or pool settings")
    for level in args.levels:
        for split in dict.fromkeys(splits):
            path = level_directory(args.data_dir, level) / ("tri_af_" + split + ".npz")
            if not path.exists():
                parser.error("Missing {}; generate this split first".format(path))
            label_file(path, pool=args.pool, workers=args.workers, save_every=args.save_every,
                       time_limit=args.time_limit, pool_gap=args.pool_gap,
                       pool_solutions=args.pool_solutions, dedup=args.dedup,
                       max_keep=args.max_keep, seed=args.seed)


if __name__ == "__main__":
    main()
