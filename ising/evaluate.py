"""New physical-spin checkpoint quality evaluation, not legacy reproduction.

Energy: first 500 test graphs, three starts, mean over starts before graphwise
population mean/std. Diversity: first 200 graphs, 20 trajectories, exact Z2
counts, pairwise Spread, and strict distance < 0.1 finite-pool recall.
``sample_graph`` returns continuous CPU spins of shape (nodes, trajectories).
Zero initialization repeats one deterministic prediction, not invented noise.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import model
from data import DATA_DIR, load_split
from metrics import ising_energy, mean_std, num_distinct_z2, pool_recall, round_spins, spread

PAPER_FOUR = tuple(model.PAPER_MODELS)
NEW_MEASUREMENTS = "New physical-spin-v1 measurements; not the original manuscript numbers."


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def summary(values):
    """Population statistics; missing observations are explicit JSON nulls."""
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    stats = mean_std(valid) if valid.size else {"mean": None, "std": None}
    return dict(stats, n=int(valid.size), missing=int(values.size - valid.size))


def save_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("Wrote {}".format(path))


def settings(config, steps=None, initialization=None):
    cfg = dict(config or {})
    cfg["steps"] = int(cfg.get("steps", 10) if steps is None else steps)
    cfg["initialization"] = cfg.get("initialization", "random") if initialization is None else initialization
    cfg.setdefault("damping", 1.0)
    cfg.setdefault("gradient", "phantom")
    cfg.setdefault("sigma", 1.0)
    cfg.setdefault("bias", 2.0)
    if cfg["steps"] < 1 or cfg["initialization"] not in ("zero", "random"):
        raise ValueError("steps must be positive and initialization must be zero or random")
    if not 0 < float(cfg["damping"]) <= 1:
        raise ValueError("damping must be in (0, 1]")
    return cfg


def load_experiment(checkpoint, device="cpu", steps=None, initialization=None):
    net, payload = model.load_checkpoint(checkpoint, device=device)
    if payload.get("implementation") != "physical-spin-v1":
        raise ValueError("Only newly trained physical-spin-v1 checkpoints are supported")
    if payload["model"].get("num_heads", 1) != 1:
        raise ValueError("These trajectory evaluations require a single-head checkpoint")
    return net, settings(payload["config"], steps, initialization)


def make_generator(device, seed=0, graph_index=0, trajectory=0, stream=0):
    # Independent of requested graph/start budgets, so cheap prefixes are stable.
    value = (int(seed) + 1000003 * graph_index + 10007 * trajectory + 1000000007 * stream) % (2 ** 63 - 1)
    return torch.Generator(device=device).manual_seed(value)


def make_initial(graph, config, seed=0, graph_index=0, trajectory=0, sigma=None, bias=None):
    return model.initial_state(
        graph, mode=config["initialization"],
        sigma=config["sigma"] if sigma is None else sigma,
        bias=config["bias"] if bias is None else bias,
        generator=make_generator(graph.edge_index.device, seed, graph_index, trajectory),
    )


@torch.no_grad()
def sample_graph(net, graph, config=None, trajectories=20, device="cpu", seed=0,
                 graph_index=0, steps=None, initialization=None, sigma=None, bias=None):
    """Return N x K continuous candidates without modifying the CPU graph.

    Single-head models only. Multi-head baselines must instead make one forward
    call at zero, never recursively feed a multi-head output back into the model.
    """
    if trajectories < 1:
        raise ValueError("trajectories must be positive")
    cfg = settings(config, steps, initialization)
    net.eval()
    g = graph.clone().to(device)
    outputs = []
    count = 1 if cfg["initialization"] == "zero" else trajectories
    for j in range(count):
        s0 = make_initial(g, cfg, seed, graph_index, j, sigma, bias)
        out = model.rollout(net, g, s0=s0, steps=cfg["steps"],
                            damping=cfg["damping"], gradient=cfg["gradient"])
        if tuple(out.shape) != (g.num_nodes, 1):
            raise ValueError("Expected a scalar physical state with shape (N, 1)")
        outputs.append(out.detach().cpu())
    spins = torch.cat(outputs, dim=1)
    return spins.repeat(1, trajectories) if count == 1 else spins


def evaluate_energy(net, config, graphs, starts=3, device="cpu", seed=12345):
    rows = []
    for i, graph in enumerate(graphs):
        spins = sample_graph(net, graph, config, starts, device, seed, i)
        energies = np.asarray(ising_energy(round_spins(spins.numpy().T), graph)) / graph.num_nodes
        rows.append({"graph_index": i, "energy": float(energies.mean()),
                     "trajectory_energy": energies.tolist()})
    return {"energy": summary([r["energy"] for r in rows]), "per_graph": rows,
            "n_graphs": len(rows), "starts": starts, "std_unit": "graph means (population std, ddof=0)"}


def evaluate_diversity(net, config, graphs, trajectories=20, device="cpu", seed=0):
    rows = []
    for i, graph in enumerate(graphs):
        spins = sample_graph(net, graph, config, trajectories, device, seed, i)
        configs = round_spins(spins.numpy().T)
        pool = getattr(graph, "y_pool", None)
        valid_pool = pool is not None and pool.numel() > 0
        recall = pool_recall(configs, pool.cpu().numpy(), threshold=0.1) if valid_pool else None
        rows.append({"graph_index": i, "num_sols": num_distinct_z2(configs),
                     "spread": spread(configs) if trajectories > 1 else None,
                     "recall@0.1": recall, "pool_size": int(pool.shape[0]) if valid_pool else 0})
    result = {key: summary([np.nan if row[key] is None else row[key] for row in rows])
              for key in ("num_sols", "spread", "recall@0.1")}
    result.update(per_graph=rows, n_graphs=len(rows), trajectories=trajectories, std_unit="graphs (population std, ddof=0)",
                  recall_definition="Fraction of the finite reference pool with min Z2-Hamming < 0.1; not total ground-state recall")
    return result


def evaluate_checkpoint(checkpoint, graphs, trajectories=20, starts=3, device="cpu", seed=0,
                        steps=None, initialization=None, diversity_graphs=200):
    net, cfg = load_experiment(checkpoint, device, steps, initialization)
    return {"measurement_note": NEW_MEASUREMENTS, "checkpoint": str(checkpoint),
            "config": cfg, "device": str(device), "seed": seed,
            "energy": evaluate_energy(net, cfg, graphs, starts, device, seed),
            "diversity": evaluate_diversity(net, cfg, graphs[:diversity_graphs], trajectories, device, seed)}


def add_common_arguments(parser, checkpoint="checkpoints/recurrent_energy.pt", n_graphs=500, starts=20):
    parser.add_argument("--checkpoint", default=checkpoint)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--n-graphs", type=positive_int, default=n_graphs)
    parser.add_argument("--starts", "--trajectories", dest="starts", type=positive_int, default=starts)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)


def table_main(metric, argv=None):
    """Shared thin-wrapper CLI: all four Table 2 checkpoints or one explicit path."""
    energy = metric == "energy"
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, checkpoint=None, n_graphs=500 if energy else 200, starts=3 if energy else 20)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--steps", type=positive_int)
    parser.add_argument("--initialization", choices=("random", "zero"))
    parser.add_argument("--output", default="results/table2_{}.json".format(metric))
    args = parser.parse_args(argv)
    graphs = load_split(args.split, pool=not energy, data_dir=args.data_dir)[:args.n_graphs]
    paths = [(Path(args.checkpoint).stem, args.checkpoint)] if args.checkpoint else [
        (name, args.checkpoint_dir / (name + ".pt")) for name in PAPER_FOUR]
    result = {"measurement_note": NEW_MEASUREMENTS, "seed": args.seed, "device": args.device,
              "split": args.split, "data_dir": str(args.data_dir), "n_graphs_requested": args.n_graphs, "models": {}}
    for name, path in paths:
        net, cfg = load_experiment(path, args.device, args.steps, args.initialization)
        fn = evaluate_energy if energy else evaluate_diversity
        row = fn(net, cfg, graphs, args.starts, args.device, args.seed)
        result["models"][name] = dict(row, checkpoint=str(path), config=cfg)
        print(name, {k: v for k, v in row.items() if k != "per_graph"})
    save_json(args.output, result)


def main(argv=None, default_checkpoint="checkpoints/recurrent_energy.pt"):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, checkpoint=default_checkpoint)
    parser.add_argument("--energy-starts", type=positive_int, default=3)
    parser.add_argument("--steps", type=positive_int, help="default: checkpoint configuration")
    parser.add_argument("--initialization", choices=("random", "zero"), help="default: checkpoint configuration")
    parser.add_argument("--output", help="default: results/<checkpoint_stem>_quality.json")
    args = parser.parse_args(argv)
    graphs = load_split("test", pool=True, data_dir=args.data_dir)[:args.n_graphs]
    result = evaluate_checkpoint(args.checkpoint, graphs, args.starts, args.energy_starts,
                                 args.device, args.seed, args.steps, args.initialization)
    result.update(data_dir=str(args.data_dir), n_graphs_requested=args.n_graphs)
    output = args.output or str(Path("results") / (Path(args.checkpoint).stem + "_quality.json"))
    save_json(output, result)


if __name__ == "__main__":
    main()
