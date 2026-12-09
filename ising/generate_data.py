"""Generate open triangular AF graphs, without static features or labels.

Run from ising/: python generate_data.py --levels compact,L1 --train-size 2500 --test-size 500
Compact files live directly in data/; larger levels live in data/L1/, ..., data/L8/.
Existing files are skipped unless --overwrite is given.

Sample a requested size uniformly and use side=max(2, floor(sqrt(size))-1)
in NetworkX's triangular_lattice_graph(side, side). Actual node counts are
smaller. Couplings are continuous -Uniform(0.5, 1.5).
"""

import argparse
import math
import time
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

from data import DATA_DIR, save_graphs


LEVELS = {
    "compact": (10, 100),
    "L1": (121, 225),
    "L2": (256, 484),
    "L3": (529, 1024),
    "L4": (1089, 1936),
    "L5": (1936, 3968),
    "L6": (3969, 7920),
    "L7": (7921, 15875),
    "L8": (15876, 32040),
}
RUNTIME_LEVELS = {"n0086": "L1", "n0738": "L4", "n3037": "L6", "n12000x": "L8"}


def parse_levels(value):
    levels = [s.strip() for s in value.split(",") if s.strip()]
    if not levels or any(s not in LEVELS for s in levels):
        raise argparse.ArgumentTypeError("Choose comma-separated levels from " + ",".join(LEVELS))
    return list(dict.fromkeys(levels))


def level_directory(data_dir, level):
    return Path(data_dir) if level == "compact" else Path(data_dir) / level


@lru_cache(maxsize=128)
def _topology(side):
    graph = nx.convert_node_labels_to_integers(nx.triangular_lattice_graph(side, side))
    edges = list(graph.edges())
    lookup = {tuple(sorted(edge)): i for i, edge in enumerate(edges)}
    directed = list(graph.to_directed().edges())
    # Match from_networkx's adjacency order, including both directions.
    edge_index = np.asarray(directed, dtype=np.int64).T.copy()
    weight_index = np.asarray([lookup[tuple(sorted(edge))] for edge in directed])
    pos = np.asarray([graph.nodes[i]["pos"] for i in graph], dtype=np.float32)
    return edge_index, weight_index, pos, len(edges)


def generate_graph(rng, level="compact"):
    low, high = LEVELS[level]
    requested = int(rng.integers(low, high + 1))
    side = max(2, math.isqrt(requested) - 1)
    edge_index, weight_index, pos, num_edges = _topology(side)
    weights = -rng.uniform(0.5, 1.5, num_edges).astype(np.float32)
    return Data(
        num_nodes=len(pos),
        edge_index=torch.from_numpy(edge_index.copy()),
        edge_weight=torch.from_numpy(weights[weight_index]).view(-1, 1),
        pos=torch.from_numpy(pos.copy()),
    )


def generate_split(count, level="compact", seed=0, split="train"):
    """Independent deterministic streams per level/split; no random node features."""
    if count < 0 or split not in ("train", "test"):
        raise ValueError("Use count >= 0 and split 'train' or 'test'")
    level_id = list(LEVELS).index(level)
    rng = np.random.default_rng(np.random.SeedSequence([seed, level_id, int(split == "test")]))
    return [generate_graph(rng, level) for _ in range(count)]


def generate_runtime_cohorts(data_dir, seed=0, overwrite=False):
    """Ten independent graphs per timing level, separate from train/test streams."""
    for cohort, level in RUNTIME_LEVELS.items():
        path = Path(data_dir) / ("scaling_" + cohort + ".npz")
        if path.exists() and not overwrite:
            print("Keeping existing " + str(path), flush=True)
            continue
        rng = np.random.default_rng(np.random.SeedSequence([seed, list(LEVELS).index(level), 2]))
        save_graphs(path, [generate_graph(rng, level) for _ in range(10)])
        print("{}: 10 runtime graphs ({})".format(path, level), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", type=parse_levels, default=["compact"])
    parser.add_argument("--train-size", type=int, default=2500)
    parser.add_argument("--test-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--runtime-cohorts", action="store_true", help="also generate the four timing cohorts")
    args = parser.parse_args(argv)
    if min(args.train_size, args.test_size, args.seed) < 0:
        parser.error("Split sizes and seed must be nonnegative")
    for level in args.levels:
        for split, count in (("train", args.train_size), ("test", args.test_size)):
            if count == 0:
                continue
            path = level_directory(args.data_dir, level) / ("tri_af_" + split + ".npz")
            if path.exists() and not args.overwrite:
                print("Keeping existing " + str(path), flush=True)
                continue
            start = time.perf_counter()
            graphs = generate_split(count, level, args.seed, split)
            save_graphs(path, graphs)
            nodes = np.asarray([g.num_nodes for g in graphs])
            print("{}: {} graphs, nodes {}..{} (mean {:.1f}), {:.1f}s, {:.1f} MB".format(
                path, count, nodes.min(), nodes.max(), nodes.mean(),
                time.perf_counter() - start, path.stat().st_size / 1e6), flush=True)
            del graphs
    if args.runtime_cohorts:
        generate_runtime_cohorts(args.data_dir, args.seed, args.overwrite)


if __name__ == "__main__":
    main()
