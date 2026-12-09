"""Ising energy, training losses, and the solution-diversity metrics of Table 2.

Energy convention (paper eq. 4): E(s) = -1/2 sum_{directed (i,j)} J_ij s_i s_j, i.e. each
undirected edge counted once.  Reported energies are per node, E(s) / |V|.
"""

import numpy as np
import torch
from torch_geometric.utils import scatter


# ---------------------------------------------------------------------------
# Torch: losses and batched per-graph energies
# ---------------------------------------------------------------------------

def energy_loss(spins, edge_index, edge_weight, penalty=1.0):
    """Unsupervised training loss: (E(s) + penalty * sum_i (s_i^2 - 1)^2) / |V|."""
    if spins.numel() != spins.size(0):
        raise ValueError("energy_loss takes one scalar spin per node; evaluate heads separately")
    src, dst = edge_index
    energy = -torch.sum(edge_weight.view(-1) * spins[src].view(-1) * spins[dst].view(-1)) / 2.0
    return (energy + penalty * torch.sum((spins ** 2 - 1) ** 2)) / spins.size(0)


def label_loss(spins, y):
    """MSE against the supplied label, without implicit Z2 matching."""
    if spins.numel() != y.numel():
        raise ValueError("Prediction and label must have the same number of spins")
    return torch.mean((spins - y.reshape_as(spins)) ** 2)


def round_torch(spins):
    return torch.where(spins >= 0, torch.ones_like(spins), -torch.ones_like(spins))


def per_graph_energy(spins, batch):
    """Energy per node in a PyG Batch (or one Data), as a (num_graphs,) tensor."""
    if spins.numel() != batch.num_nodes:
        raise ValueError("per_graph_energy takes one scalar spin per node")
    src, dst = batch.edge_index
    s = spins.reshape(-1)
    term = batch.edge_weight.view(-1) * s[src] * s[dst]
    assignment = getattr(batch, "batch", None)
    if assignment is None:
        assignment = torch.zeros(batch.num_nodes, device=s.device, dtype=torch.long)
        num_graphs = 1
    else:
        num_graphs = int(batch.num_graphs)
    energy = -scatter(term, assignment[src], dim=0, dim_size=num_graphs, reduce="sum") / 2.0
    num_nodes = torch.bincount(assignment, minlength=num_graphs)
    return energy / num_nodes


# ---------------------------------------------------------------------------
# NumPy: rounded configurations and diversity
# ---------------------------------------------------------------------------

def _numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def round_spins(spins):
    """Map continuous spins to +/-1; exact zeros go to +1."""
    return np.where(_numpy(spins) >= 0.0, 1, -1).astype(np.int8)


def ising_energy(spins, graph):
    """Total energy of one configuration (N,) / (N, 1), or k rows (k, N)."""
    src, dst = _numpy(graph.edge_index)
    w = _numpy(graph.edge_weight).reshape(-1)
    s = np.asarray(_numpy(spins), dtype=np.float64)
    if s.shape == (graph.num_nodes, 1):
        s = s[:, 0]
    if s.ndim not in (1, 2) or s.shape[-1] != graph.num_nodes:
        raise ValueError("Expected N spins or a K x N array")
    if s.ndim == 1:
        return -0.5 * float(np.sum(w * s[src] * s[dst]))
    return -0.5 * np.sum(w[None, :] * s[:, src] * s[:, dst], axis=1)


def canonicalize_z2(spins):
    """Fix the global flip: the first nonzero spin is made +1."""
    s = np.asarray(_numpy(spins), dtype=np.int8).reshape(-1)
    nz = np.flatnonzero(s)
    return -s if nz.size and s[nz[0]] < 0 else s


def num_distinct_z2(configs):
    """#Sols: distinct rounded configurations modulo the global sign."""
    return len({canonicalize_z2(round_spins(s)).tobytes() for s in configs})


def z2_hamming(a, b):
    """Fraction of differing spins after modding out the global flip, in [0, 0.5]."""
    a, b = _numpy(a).reshape(-1), _numpy(b).reshape(-1)
    if a.shape != b.shape or not a.size:
        raise ValueError("Z2 Hamming distance requires equal, nonempty configurations")
    mismatches = int(np.count_nonzero(a != b))
    return min(mismatches, a.size - mismatches) / a.size


def spread(configs):
    """Spread: mean pairwise Z2-Hamming distance over the k configurations."""
    k = len(configs)
    if k < 2:
        return float("nan")
    return float(np.mean([z2_hamming(configs[i], configs[j])
                          for i in range(k) for j in range(i + 1, k)]))


def pool_recall(configs, pool, threshold=0.1):
    """Recall@threshold: fraction of the Gurobi pool within Z2-Hamming < threshold
    of at least one predicted configuration."""
    if not len(pool):
        return float("nan")
    hit = [any(z2_hamming(c, r) < threshold for c in configs) for r in pool]
    return float(np.mean(hit))


def mean_std(values):
    v = np.asarray(values, dtype=np.float64)
    if not v.size:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(v.mean()), "std": float(v.std())}
