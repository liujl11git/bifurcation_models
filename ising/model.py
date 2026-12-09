"""Physical-spin GNN: s[t+1] = g(s[t], G), without auxiliary node features."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GraphConv

IMPLEMENTATION = "physical-spin-v1"
HIDDEN_DIM = 64
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"


class IsingGNN(nn.Module):
    """Shared scalar-state update, with two-layer node/edge encoders and readout.

    GraphConv takes scalar edge weights, so its learned edge encoder projects
    back to one weight. The energy objective always uses the original J.
    Multiple readout heads are only used by the one-shot four-output baseline.
    """
    def __init__(self, hidden_dim=HIDDEN_DIM, num_heads=1):
        super().__init__()
        self.hidden_dim, self.num_heads = hidden_dim, num_heads
        self.encoder = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.edge_encoder = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.convolutions = nn.ModuleList(GraphConv(hidden_dim, hidden_dim) for _ in range(3))
        self.readout = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, num_heads))

    def forward(self, s, edge_index, edge_weight):
        h = self.encoder(s.reshape(-1, 1))
        weights = self.edge_encoder(edge_weight.reshape(-1, 1)).reshape(-1)
        for convolution in self.convolutions:
            h = F.relu(convolution(h, edge_index, edge_weight=weights))
        return torch.tanh(s.reshape(-1, 1) + self.readout(h))


def step(net, s, graph, damping=1.0):
    proposal = net(s, graph.edge_index, graph.edge_weight)
    return proposal if damping == 1.0 else (1.0 - damping) * s + damping * proposal


def initial_state(graph, mode="random", sigma=1.0, bias=2.0, generator=None, side=None):
    """Scalar Gaussian-mixture state; one mixture sign is shared per graph."""
    device = graph.edge_weight.device
    if mode == "zero":
        return torch.zeros(graph.num_nodes, 1, device=device)
    if mode != "random":
        raise ValueError("initialization must be 'zero' or 'random'")
    batch = graph.batch if getattr(graph, "batch", None) is not None else torch.zeros(
        graph.num_nodes, dtype=torch.long, device=device)
    n_graphs = int(batch.max()) + 1
    signs = (2 * torch.randint(0, 2, (n_graphs, 1), device=device, generator=generator) - 1
             if side is None else torch.full((n_graphs, 1), float(side), device=device))
    return sigma * torch.randn(graph.num_nodes, 1, device=device, generator=generator) + bias * signs[batch]


def rollout(net, graph, s0=None, steps=10, damping=1.0, gradient="phantom"):
    """Exactly T updates. Phantom detaches T-1 steps; BPTT differentiates all T.

    Normal rollouts have neither an extra readout update nor early stopping.
    Convergence is measured separately by diagnostic evaluators.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    s = initial_state(graph, "zero") if s0 is None else s0
    if gradient == "equilibrium":
        from equilibrium import equilibrium_rollout
        return equilibrium_rollout(net, graph, s, steps=steps, damping=damping)
    if gradient not in {"phantom", "bptt"}:
        raise ValueError("unknown gradient rule: " + gradient)
    if gradient == "phantom":
        with torch.no_grad():
            for _ in range(steps - 1):
                s = step(net, s, graph, damping)
        return step(net, s.detach(), graph, damping)
    for _ in range(steps):
        s = step(net, s, graph, damping)
    return s


PAPER_MODELS = {
    "vanilla_label": dict(steps=1, damping=1.0, initialization="zero", gradient="bptt",
                          objective="label", learning_rate=1e-3, epochs=1000, restore=True),
    "vanilla_energy": dict(steps=1, damping=1.0, initialization="zero", gradient="bptt",
                           objective="energy", learning_rate=1e-3, epochs=1000, restore=True),
    "recurrent_energy": dict(steps=10, damping=1.0, initialization="random", gradient="phantom",
                             objective="energy", learning_rate=1e-3, epochs=1000, restore=True),
    "recurrent_label_vanilla": dict(steps=10, damping=1.0, initialization="zero", gradient="phantom",
                                    objective="label", learning_rate=1e-3, epochs=1000, restore=True),
}


def save_checkpoint(path, net, config, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(implementation=IMPLEMENTATION,
                    model=dict(hidden_dim=net.hidden_dim, num_heads=net.num_heads),
                    config=dict(config), state_dict=net.state_dict(), **metadata), path)


def load_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("implementation") != IMPLEMENTATION:
        raise ValueError("Expected physical-spin-v1, not a historical latent-state checkpoint.")
    net = IsingGNN(**payload["model"]).to(device)
    net.load_state_dict(payload["state_dict"])
    return net.eval(), payload
