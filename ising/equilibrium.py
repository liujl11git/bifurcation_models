"""Finite Picard forward with equilibrium-style implicit differentiation.

Forward returns exactly T physical-spin updates, not a certified equilibrium.
Backward approximates (I - J_F^T) v = dL/ds with bounded Jacobi iteration at
that terminal state, then returns (dF/dtheta)^T v. The approximation is useful
only when the terminal state and linear solve are sufficiently converged.
No hooks, additional layers, latent states, clipping or nonfinite repairs.
"""

import torch
from torch.autograd.function import once_differentiable

from model import initial_state, step


class _ImplicitGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, root, net, graph, damping, max_iter, tol, stats, *parameters):
        ctx.save_for_backward(root, *parameters)
        ctx.net, ctx.graph, ctx.damping = net, graph, damping
        ctx.max_iter, ctx.tol, ctx.stats = max_iter, tol, stats
        return root.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        root, *parameters = ctx.saved_tensors
        with torch.enable_grad():
            s = root.detach().requires_grad_(True)
            f = step(ctx.net, s, ctx.graph, damping=ctx.damping)
            v = grad_output.detach()
            residual, nonfinite = float("inf"), False
            for iteration in range(1, ctx.max_iter + 1):
                jtv = torch.autograd.grad(f, s, v, retain_graph=True)[0]
                next_v = grad_output + jtv
                residual = float((next_v - v).square().mean().sqrt().item())
                nonfinite = not bool(torch.isfinite(next_v).all().item())
                v = next_v
                if nonfinite or residual <= ctx.tol:
                    break
            ctx.stats.update(backward_iters=iteration, backward_residual=residual,
                             backward_nonfinite=nonfinite,
                             backward_converged=not nonfinite and residual <= ctx.tol,
                             backward_hit_max_iter=(iteration == ctx.max_iter
                                                    and residual > ctx.tol))
            parameter_grads = torch.autograd.grad(f, parameters, v, allow_unused=True)
        return (None,) * 7 + parameter_grads


def equilibrium_rollout(net, graph, s0=None, steps=10, damping=1.0,
                        backward_steps=25, backward_tol=1e-5, stats=None):
    """Return the finite Picard state with an implicit, first-order gradient.

``stats`` is an optional mutable dictionary populated by forward and backward.
There is no forward stopping tolerance: the matched phantom/equilibrium
comparison uses identical finite forward trajectories, even near a fixed point.
"""
    if steps < 1 or backward_steps < 1 or backward_tol < 0:
        raise ValueError("step counts must be positive and backward_tol nonnegative")
    if stats is None:
        stats = {}
    stats.clear()
    s = initial_state(graph, mode="zero") if s0 is None else s0
    if s.shape != (graph.num_nodes, 1):
        raise ValueError("equilibrium state must have shape (num_nodes, 1)")
    with torch.no_grad():
        for _ in range(steps):
            previous = s
            s = step(net, s, graph, damping=damping)
        residual = float((s - previous).square().mean().sqrt().item())
    stats.update(forward_iters=steps, forward_residual=residual)
    parameters = tuple(p for p in net.parameters() if p.requires_grad)
    if not torch.is_grad_enabled() or not parameters:
        return s
    return _ImplicitGradient.apply(s, net, graph, damping, backward_steps,
                                   backward_tol, stats, *parameters)
