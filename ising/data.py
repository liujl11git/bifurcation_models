"""CPU graph IO for the physical-spin model; no static node features.

NPZ files concatenate nodes and edges, keeping edge indices local to each graph.
``num_nodes`` and ``num_edges`` delimit graphs. Optional arrays are ``pos``, ``y``,
``E_opt``, and variable-size ``y_pool`` / ``pool_energies``. Pools are loaded only
on request, never by the ordinary training loader. Solver labels include status
and bounds, with NaN
``E_opt`` for uncertified incumbents (stored separately as ``E_incumbent``).
"""

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

DATA_DIR = Path(__file__).resolve().parent / "data"

# Defaults allow partially labeled files without inventing optimum certificates.
SCALAR_FIELDS = {
    "E_opt": (np.float64, np.nan),
    "E_incumbent": (np.float64, np.nan),
    "solver_bound": (np.float64, np.nan),
    "solver_gap": (np.float64, np.nan),
    "solver_runtime": (np.float64, np.nan),
    "solver_status": (np.int64, -1),
    "solver_solcount": (np.int64, 0),
    "solver_optimal": (np.bool_, False),
    "pool_bound": (np.float64, np.nan),
}


def _split(arr, sizes):
    return np.split(arr, np.cumsum(sizes)[:-1])


def load_graphs(path, pool=False):
    """Read one npz file of concatenated graphs into a list of PyG ``Data`` objects.

    Optional arrays (y, E_opt, and the pool) are attached when present.  The pool
    attributes (``y_pool``, ``pool_energies``) have a different K per graph and cannot be
    collated by a DataLoader, so they are attached only when pool=True.
    """
    with np.load(path, allow_pickle=False) as archive:
        d = {k: archive[k] for k in archive.files
             if k != "x" and (pool or k not in ("pool_size", "y_pool", "pool_energies"))}
    n, m = d["num_nodes"], d["num_edges"]
    if len(n) == 0:
        return []
    ps = _split(d["pos"], n) if "pos" in d else None
    eis = np.split(d["edge_index"].astype(np.int64), np.cumsum(m)[:-1], axis=1)
    ews = _split(d["edge_weight"], m)
    ys = _split(d["y"], d.get("y_num_nodes", n)) if "y" in d else None
    has_pool = pool and "pool_size" in d
    if has_pool:
        k = d["pool_size"]
        pools, energies = _split(d["y_pool"], k * n), _split(d["pool_energies"], k)

    graphs = []
    for i in range(len(n)):
        g = Data(
            edge_index=torch.from_numpy(eis[i]),
            edge_weight=torch.from_numpy(ews[i]).view(-1, 1),
            num_nodes=int(n[i]),
        )
        if ps is not None:
            g.pos = torch.from_numpy(ps[i])
        if ys is not None and ys[i].size:
            g.y = torch.from_numpy(ys[i]).view(-1, 1)
        for name in SCALAR_FIELDS:
            if name in d:
                g[name] = d[name][i].item()
        if has_pool:
            g.y_pool = torch.from_numpy(pools[i].reshape(int(k[i]), int(n[i])))
            g.pool_energies = torch.from_numpy(energies[i])
        graphs.append(g)
    return graphs


def _numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def save_graphs(path, graphs):
    """Write graphs in split order, without ``x`` or pickle/object arrays.

    Missing labels are represented by lengths (``y_num_nodes``), not fabricated
    spins. Pools have their own lengths. Unknown training-only attributes are not
    serialized. Replacement is atomic so an interrupted write leaves the old file.
    """
    graphs = list(graphs)
    n = np.asarray([g.num_nodes for g in graphs], dtype=np.int64)
    m = np.asarray([g.edge_index.size(1) for g in graphs], dtype=np.int64)
    arrays = {"num_nodes": n, "num_edges": m}
    arrays["edge_index"] = (np.concatenate([_numpy(g.edge_index) for g in graphs], axis=1)
                            if graphs else np.empty((2, 0), dtype=np.int64))
    arrays["edge_weight"] = (np.concatenate([_numpy(g.edge_weight).reshape(-1) for g in graphs])
                             if graphs else np.empty(0, dtype=np.float32))
    if any(getattr(g, "pos", None) is not None for g in graphs):
        if not all(getattr(g, "pos", None) is not None for g in graphs):
            raise ValueError("Positions must be present for all graphs or none")
        arrays["pos"] = np.concatenate([_numpy(g.pos) for g in graphs])
    labeled = [getattr(g, "y", None) is not None for g in graphs]
    if any(labeled):
        labels = [_numpy(g.y).reshape(-1) for g, has in zip(graphs, labeled) if has]
        if any(label.size != g.num_nodes for label, g in
               zip(labels, (g for g, has in zip(graphs, labeled) if has))):
            raise ValueError("Each label must contain exactly num_nodes spins")
        arrays["y"] = np.concatenate(labels)
        if not all(labeled):
            arrays["y_num_nodes"] = n * np.asarray(labeled, dtype=np.int64)
    for name, (dtype, default) in SCALAR_FIELDS.items():
        if any(getattr(g, name, None) is not None for g in graphs):
            arrays[name] = np.asarray([getattr(g, name, default) for g in graphs], dtype=dtype)
    if any(getattr(g, "y_pool", None) is not None for g in graphs):
        pools, energies, sizes = [], [], []
        for g in graphs:
            p = _numpy(g.y_pool) if getattr(g, "y_pool", None) is not None else np.empty((0, g.num_nodes), dtype=np.int8)
            e = _numpy(g.pool_energies).reshape(-1) if len(p) else np.empty(0, dtype=np.float32)
            if p.ndim != 2 or p.shape[1] != g.num_nodes or len(p) != len(e):
                raise ValueError("Expected a K x N pool and K pool energies")
            pools.append(p.reshape(-1))
            energies.append(e)
            sizes.append(len(p))
        arrays["pool_size"] = np.asarray(sizes, dtype=np.int64)
        arrays["y_pool"] = np.concatenate(pools)
        arrays["pool_energies"] = np.concatenate(energies)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_split(split="test", pool=False, data_dir=DATA_DIR):
    """Load a split from data/, or a level directory such as data/L1."""
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    return load_graphs(Path(data_dir) / f"tri_af_{split}.npz", pool=pool)


def load_scaling(cohort, data_dir=DATA_DIR):
    """One size cohort of Table 13: 10 larger triangular antiferromagnetic graphs
    (no labels; Gurobi is run at evaluation time)."""
    return load_graphs(Path(data_dir) / f"scaling_{cohort}.npz")


def multi_solution_labels(graphs, K=4, order="canonical", eps=0.05, seed=0):
    """K-solution labels for the multi-head baselines of Table 8.

    Keeps the graphs whose pool has at least K solutions within a relative ``eps`` of
    the optimum (E <= E_opt + eps |E_opt|) and attaches ``y_cat`` (N x K, one label per
    column) and ``index`` (position in the split).  ``graphs`` must be loaded with
    pool=True; the returned graphs have the pool attributes removed so they collate.

    order="canonical": every label gauge-fixed (first spin +1), sorted by energy and
                       then lexicographically.
    order="random":    Gurobi's signs kept, a fixed random permutation per graph.
    """
    from metrics import canonicalize_z2

    if K < 1 or order not in ("canonical", "random") or eps < 0:
        raise ValueError("Use K >= 1, nonnegative eps, and canonical or random ordering")
    kept = []
    for i, g in enumerate(graphs):
        if getattr(g, "y_pool", None) is None:
            raise ValueError("Multi-solution labels require graphs loaded with pool=True")
        if not np.isfinite(getattr(g, "E_opt", np.nan)):
            continue
        energies = g.pool_energies.numpy()
        valid = energies <= g.E_opt + eps * abs(g.E_opt)
        pool, energies = g.y_pool.numpy()[valid], energies[valid]
        if len(pool) < K:
            continue
        if order == "canonical":
            pool = np.array([canonicalize_z2(s) for s in pool])
            keys = [(float(e), tuple(s.tolist())) for s, e in zip(pool, energies)]
            perm = sorted(range(len(pool)), key=lambda j: keys[j])
        else:
            perm = np.random.RandomState(seed * 100003 + i).permutation(len(pool))
        h = g.clone()
        del h.y_pool, h.pool_energies
        h.y_cat = torch.tensor(pool[perm][:K].T.copy(), dtype=torch.float32)
        h.index = i
        kept.append(h)
    return kept
