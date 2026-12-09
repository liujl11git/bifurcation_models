"""Figures 3/5 from a new Table 2 diversity evaluation, not archived values."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from data import DATA_DIR, load_split
from evaluate import load_experiment, sample_graph
from metrics import canonicalize_z2, ising_energy, round_spins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/table2_diversity.json"))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    result = json.loads(args.results.read_text())
    row = result["models"]["recurrent_energy"]
    counts = np.asarray([r["num_sols"] for r in row["per_graph"]])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(counts, bins=np.arange(0.5, row["trajectories"] + 1.5),
            color="#3b6fb6", edgecolor="black")
    ax.set(xlabel="Distinct rounded states modulo global flip", ylabel="Test graphs")
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig5_num_sols_hist.pdf")
    plt.close(fig)

    # An illustrative high-diversity graph, not a randomly chosen representative.
    index = row["per_graph"][int(counts.argmax())]["graph_index"]
    graph = load_split("test", data_dir=args.data_dir)[index]
    net, _ = load_experiment(row["checkpoint"], args.device)
    spins = sample_graph(net, graph, row["config"], row["trajectories"],
                         args.device, result["seed"], index)
    unique = {}
    for s in round_spins(spins.numpy().T):
        s = canonicalize_z2(s)
        unique.setdefault(s.tobytes(), s)
    samples = list(unique.values())[:6]
    G = nx.Graph()
    G.add_nodes_from(range(graph.num_nodes))
    G.add_edges_from(graph.edge_index.T.tolist())
    pos = graph.pos.numpy()
    fig, axes = plt.subplots(1, len(samples), figsize=(3.2 * len(samples), 3.4), squeeze=False)
    for ax, s in zip(axes.flat, samples):
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.4)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=100,
                               node_color=["#d6604d" if v > 0 else "#2166ac" for v in s])
        ax.set_title("E/N = {:.3f}".format(ising_energy(s, graph) / graph.num_nodes))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig3_solutions.png", dpi=160)
    plt.close(fig)
    (args.output_dir / "figures.json").write_text(json.dumps(dict(
        source=str(args.results), graph_index=index, selection="largest measured state count",
        distinct_states=len(unique), shown=len(samples)), indent=2) + "\n")


if __name__ == "__main__":
    main()
