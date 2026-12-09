"""POL on physical spins, using exactly the shared IsingGNN parameterization.

The five-step training objective sums energy plus proximal movement, detaching
the input of every step. All proximal weights use the same graph-coherent raw
Gaussian prior as the recurrent energy model (no tanh on the initial sample).
"""

import numpy as np
import torch
from torch_geometric.nn import global_mean_pool

from metrics import per_graph_energy, round_spins
from model import IsingGNN, initial_state, rollout, step

# An alias, not a wrapper: POL checkpoints have the shared model's exact keys.
POL = IsingGNN


def sample_prior(graph, side=None, sigma=1.0, bias=2.0, generator=None):
    return initial_state(graph, mode="random", sigma=sigma, bias=bias,
                         side=side, generator=generator)


def problem_loss(s, batch, penalty=1.0):
    """Energy objective per node, computed separately for every graph."""
    regularizer = global_mean_pool((s.square() - 1.0).square(), batch.batch)
    return per_graph_energy(s, batch) + penalty * regularizer.view(-1)


def transport_loss(s_next, s_prev, batch):
    """Mean squared spin movement per graph (not a batch-wide node mean)."""
    return global_mean_pool((s_next - s_prev).square(), batch.batch).view(-1)


def trajectory_loss(net, batch, s0, proximal_weight, horizon=5, penalty=1.0):
    """Sum, rather than average, the detached-step objectives along one path."""
    if horizon < 1 or proximal_weight < 0:
        raise ValueError("horizon must be positive and proximal_weight nonnegative")
    s, loss = s0, s0.new_zeros(())
    for _ in range(horizon):
        previous = s.detach()
        s = step(net, previous, batch)
        loss = loss + (problem_loss(s, batch, penalty)
                       + proximal_weight * transport_loss(s, previous, batch)).mean()
    return loss


@torch.no_grad()
def iterate(net, s, graph, steps=10, damping=1.0):
    """Exactly ``steps`` physical-spin updates; no convergence early exit."""
    return rollout(net, graph, s0=s, steps=steps, damping=damping, gradient="bptt")


@torch.no_grad()
def sample_configs(net, graph, graph_idx, k=20, device="cpu", steps=10,
                   seed=0, sigma=1.0, bias=2.0, damping=1.0):
    """Rounded K x N outputs, with alternating graph signs and fixed seeds."""
    if k < 1:
        raise ValueError("k must be positive")
    # PyG .to mutates its receiver; leave the source graph on CPU for metrics.
    local = graph.clone().to(device)
    generator = torch.Generator(device=device)
    outputs = []
    for j in range(k):
        generator.manual_seed(seed * 100000 + graph_idx * k + j)
        s0 = sample_prior(local, side=1.0 if j % 2 == 0 else -1.0,
                          sigma=sigma, bias=bias, generator=generator)
        outputs.append(iterate(net, s0, local, steps, damping).view(-1).cpu().numpy())
    return round_spins(np.asarray(outputs))
