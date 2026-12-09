"""New Table 12 measurements using an identical rounded physical-state bank.

Defaults: first 50 graphs, 20 starts, beta=2, 500 CPU Metropolis sweeps, exactly
10 GNN updates (GPU if available). Chains are INTERLEAVED: update/sweep every
chain, then record the bank. Each chain retains its best visited rounded state.
Initial +/-1 states are identical, not continuous for GNN and rounded for MC.

Bank checkpoints report best energy, mean chain-best energy and Z2 Spread.
First gap <=0.1 means 10% relative gap; failed hits are null, not the deadline.
Equal-time MC energy uses the latest checkpoint at or before the GNN full-bank
runtime. Timing includes monitoring, excludes setup, and is checkpoint-resolved.
Only the current/best banks live in memory; histories contain scalars, not states.
Supplied E_opt has explicit certification provenance. Missing/censored references
require --allow-union-reference for an explicitly uncertified union-best fallback.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import model
from data import load_split
from evaluate import (NEW_MEASUREMENTS, add_common_arguments, load_experiment, make_initial,
                      positive_int, save_json, settings, summary)
from eval_runtime import hardware_info, synchronize
from metrics import ising_energy, round_spins, round_torch, spread


def initial_bank(graph, starts=20, seed=0, graph_index=0, config=None):
    cfg = settings(config, initialization="random")
    return torch.cat([round_torch(make_initial(graph, cfg, seed, graph_index, j))
                      for j in range(starts)], dim=1)


def adjacency(graph):
    """Effective symmetric couplings for -1/2 times the directed-edge sum."""
    neighbors = [dict() for _ in range(graph.num_nodes)]
    src, dst = graph.edge_index.cpu().numpy()
    for u, v, w in zip(src, dst, graph.edge_weight.cpu().numpy().reshape(-1)):
        if u == v:
            continue  # Binary self-couplings are constant.
        neighbors[u][v] = neighbors[u].get(v, 0.0) + 0.5 * float(w)
        neighbors[v][u] = neighbors[v].get(u, 0.0) + 0.5 * float(w)
    return [(np.asarray(list(row), dtype=np.int64), np.asarray(list(row.values()), dtype=float))
            for row in neighbors]


def bank_point(best_states, best_energies, num_nodes, iteration):
    per_node = best_energies / num_nodes
    return {"iteration": iteration, "energy": float(per_node.min()),
            "mean_chain_energy": float(per_node.mean()),
            "spread": spread(best_states) if len(best_states) > 1 else None,
            "chain_energy": per_node.tolist()}


def finish_trace(trace, final_energy):
    return {"trace": trace, "seconds": trace[-1]["seconds"], "best_energy": trace[-1]["energy"],
            "final_energy_per_start": final_energy.tolist()}


@torch.no_grad()
def gnn_bank_trace(net, config, graph, bank, device="cpu"):
    g = graph.clone().to(device)
    states = [bank[:, j:j + 1].to(device).clone() for j in range(bank.shape[1])]
    best_states = round_spins(bank.numpy().T)
    best_energy = np.asarray(ising_energy(best_states, graph))
    trace = [dict(bank_point(best_states, best_energy, graph.num_nodes, 0), seconds=0.0)]
    synchronize(device)
    started = time.perf_counter()
    for t in range(1, config["steps"] + 1):
        states = [model.step(net, state, g, damping=config["damping"]) for state in states]
        rounded = round_spins(torch.cat(states, dim=1).cpu().numpy().T)
        energy = np.asarray(ising_energy(rounded, graph))
        improved = energy < best_energy
        best_states[improved] = rounded[improved]
        best_energy = np.minimum(best_energy, energy)
        point = bank_point(best_states, best_energy, graph.num_nodes, t)
        synchronize(device)
        point["seconds"] = time.perf_counter() - started
        trace.append(point)
    return finish_trace(trace, energy / graph.num_nodes)


def metropolis_bank_trace(graph, bank, beta=2.0, sweeps=500, seed=0):
    if not np.isfinite(beta) or beta < 0 or sweeps < 1:
        raise ValueError("beta must be finite/nonnegative and sweeps positive")
    states = np.asarray(bank, dtype=np.int8).T.copy()
    if states.shape[1] != graph.num_nodes or not np.all(np.isin(states, (-1, 1))):
        raise ValueError("Metropolis requires an N x K +/-1 bank")
    neighbors = adjacency(graph)
    rngs = [np.random.RandomState((seed + 10007 * j) % (2 ** 32)) for j in range(len(states))]
    energy = np.asarray(ising_energy(states, graph))
    best_states, best_energy = states.copy(), energy.copy()
    trace = [dict(bank_point(best_states, best_energy, graph.num_nodes, 0), seconds=0.0)]
    started = time.perf_counter()
    for sweep in range(1, sweeps + 1):
        for j, (state, rng) in enumerate(zip(states, rngs)):
            for node in rng.permutation(graph.num_nodes):
                indices, weights = neighbors[node]
                delta = 2.0 * state[node] * float(np.dot(weights, state[indices]))
                if delta <= 0 or rng.random_sample() < np.exp(-beta * delta):
                    state[node] *= -1
                    energy[j] += delta
                    if energy[j] < best_energy[j]:
                        best_energy[j] = energy[j]
                        best_states[j] = state
        point = bank_point(best_states, best_energy, graph.num_nodes, sweep)
        point["seconds"] = time.perf_counter() - started
        trace.append(point)
    return finish_trace(trace, np.asarray(ising_energy(states, graph)) / graph.num_nodes)


def reference_energy(graph, observed_best, allow_union=False):
    value = getattr(graph, "E_opt", None)
    certificate = getattr(graph, "solver_optimal", None)
    if value is not None and np.isfinite(float(value)) and (certificate is None or bool(certificate)):
        return {"energy": float(value) / graph.num_nodes, "source": "supplied_E_opt",
                "certified": bool(certificate) if certificate is not None else False,
                "certification": "solver_optimal metadata" if certificate is not None else "not independently verified; bundled E_opt supplied as optimum"}
    if not allow_union:
        raise ValueError("Missing/censored E_opt: use --allow-union-reference for an explicitly uncertified best-seen reference")
    return {"energy": float(observed_best), "source": "union_best_seen", "certified": False,
            "certification": "none; best seen across shared starts, GNN and Metropolis"}


def annotate_gap(result, reference, target=0.1):
    denominator = max(abs(reference), 1e-12)
    for point in result["trace"]:
        point["relative_gap"] = (point["energy"] - reference) / denominator
    hit = next((p for p in result["trace"] if p["relative_gap"] <= target), None)
    result["time_to_gap"] = hit["seconds"] if hit is not None else None
    result["spread_at_gap"] = hit.get("spread") if hit is not None else None
    result["gap_success"] = hit is not None
    result["relative_gap"] = (result["best_energy"] - reference) / denominator
    return result


def equal_time(gnn, mc):
    budget = gnn["seconds"]
    at_budget = max((p for p in mc["trace"] if p["seconds"] <= budget), key=lambda p: p["seconds"])
    return {"budget_seconds": budget, "gnn_energy": gnn["trace"][-1]["energy"],
            "metropolis_energy": at_budget["energy"], "metropolis_checkpoint_seconds": at_budget["seconds"],
            "gnn_spread": gnn["trace"][-1]["spread"], "metropolis_spread": at_budget["spread"],
            "metropolis_exhausted_before_budget": mc["seconds"] < budget}


def compare_graph(net, config, graph, graph_index=0, starts=20, device="cpu", seed=0,
                  beta=2.0, sweeps=500, target_gap=0.1, allow_union=False, warmups=2):
    bank = initial_bank(graph, starts, seed, graph_index, config)
    for _ in range(warmups):
        gnn_bank_trace(net, config, graph, bank, device)
    gnn = gnn_bank_trace(net, config, graph, bank, device)
    mc = metropolis_bank_trace(graph, bank.numpy(), beta, sweeps, seed + 1000003 * graph_index)
    ref = reference_energy(graph, min(gnn["best_energy"], mc["best_energy"]), allow_union)
    annotate_gap(gnn, ref["energy"], target_gap)
    annotate_gap(mc, ref["energy"], target_gap)
    # No ratios for failed hits or a zero-time GNN hit; never replace failure by a deadline.
    ratio = mc["time_to_gap"] / gnn["time_to_gap"] if (
        gnn["gap_success"] and mc["gap_success"] and gnn["time_to_gap"] > 0) else None
    return {"graph_index": graph_index, "num_nodes": graph.num_nodes, "reference": ref,
            "initial_energy": gnn["trace"][0]["chain_energy"], "gnn": gnn, "metropolis": mc,
            "equal_time": equal_time(gnn, mc), "time_to_gap_ratio_mc_over_gnn": ratio}


def plot_graph(row, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in ("gnn", "metropolis"):
        points = row[name]["trace"]
        ax.step([p["seconds"] for p in points], [p["energy"] for p in points], where="post", label=name)
    ax.axhline(row["reference"]["energy"], color="black", linestyle="--", label=row["reference"]["source"])
    ax.set(xlabel="Interleaved bank time (seconds)", ylabel="Best energy per node", title="Graph {}".format(row["graph_index"]))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, n_graphs=50)
    parser.add_argument("--steps", type=positive_int, default=10)
    parser.add_argument("--sweeps", type=positive_int, default=500)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gap", type=float, default=0.1, help="relative gap threshold; 0.1 means 10 percent")
    parser.add_argument("--warmups", type=positive_int, default=2)
    parser.add_argument("--allow-union-reference", action="store_true")
    parser.add_argument("--plot-graphs", type=int, default=0)
    parser.add_argument("--output", default="results/table12_metropolis.json")
    args = parser.parse_args(argv)
    if not np.isfinite(args.beta) or args.beta < 0 or not np.isfinite(args.gap) or args.gap < 0:
        parser.error("--beta and --gap must be finite and nonnegative")
    if args.plot_graphs < 0:
        parser.error("--plot-graphs must be nonnegative")
    net, cfg = load_experiment(args.checkpoint, args.device, steps=args.steps)
    graphs = load_split("test", data_dir=args.data_dir)[:args.n_graphs]
    if not args.allow_union_reference:
        for g in graphs:
            reference_energy(g, 0.0, False)
    rows = []
    for i, graph in enumerate(graphs):
        row = compare_graph(net, cfg, graph, i, args.starts, args.device, args.seed,
                            args.beta, args.sweeps, args.gap, args.allow_union_reference, args.warmups)
        rows.append(row)
        print(i, "GNN", row["gnn"]["best_energy"], "MC", row["metropolis"]["best_energy"],
              row["reference"]["source"], flush=True)
        if i < args.plot_graphs:
            plot_graph(row, Path(args.output).parent / "metropolis_graph_{:04d}.png".format(i))
    aggregates = {}
    for name in ("gnn", "metropolis"):
        aggregates[name] = {key: summary([row[name][key] for row in rows])
                            for key in ("best_energy", "seconds", "relative_gap", "gap_success")}
        for key in ("time_to_gap", "spread_at_gap"):
            aggregates[name][key + "_success_only"] = summary(
                [row[name][key] if row[name][key] is not None else np.nan for row in rows])
    aggregates["equal_time"] = {key: summary([row["equal_time"][key] for row in rows])
                                for key in ("gnn_energy", "metropolis_energy", "budget_seconds")}
    aggregates["time_to_gap_ratio_mc_over_gnn"] = summary(
        [row["time_to_gap_ratio_mc_over_gnn"] if row["time_to_gap_ratio_mc_over_gnn"] is not None else np.nan for row in rows])
    save_json(args.output, {"measurement_note": NEW_MEASUREMENTS, "checkpoint": args.checkpoint,
                           "config": cfg, "hardware": hardware_info(args.device), "seed": args.seed,
                           "data_dir": str(args.data_dir), "n_graphs_requested": args.n_graphs,
                           "n_graphs": len(graphs), "starts": args.starts, "sweeps": args.sweeps,
                           "beta": args.beta, "target_relative_gap": args.gap, "warmups": args.warmups,
                           "shared_initialization": "CPU rounded Gaussian-mixture bank; identical +/-1 states, overriding checkpoint initialization",
                           "allow_union_reference": args.allow_union_reference,
                           "timing": "interleaved chain banks; includes monitoring, excludes graph/bank/adjacency setup",
                           "trace_resolution": "MC sweep boundaries; GNN update boundaries; failed hits are null",
                           "spread_at_gap": "Z2 Spread of each chain's best-so-far state at the bank's first gap hit",
                           "ratio": "mean of per-graph MC/GNN first-hit time ratios, only both-hit graphs with positive GNN time",
                           "std_unit": "graphs (population std, ddof=0)", "summary": aggregates, "per_graph": rows})


if __name__ == "__main__":
    main()
