import unittest
import torch
from torch import nn
from torch_geometric.data import Data
from model import IsingGNN, initial_state, rollout


def graph():
    return Data(num_nodes=3, edge_index=torch.tensor([[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]]),
                edge_weight=-torch.ones(6, 1))


class CounterMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.calls = 0

    def forward(self, s, edge_index, edge_weight):
        self.calls += 1
        return self.scale * s


class ModelTests(unittest.TestCase):
    def test_exact_horizon_and_gradient(self):
        net, g = CounterMap(), graph()
        s = rollout(net, g, torch.ones(3, 1), steps=4)
        self.assertEqual(net.calls, 4)
        torch.testing.assert_close(s, torch.full((3, 1), 0.5 ** 4))
        s.mean().backward()
        self.assertAlmostEqual(net.scale.grad.item(), 0.5 ** 3)
        net.zero_grad()
        rollout(net, g, torch.ones(3, 1), steps=4, gradient="bptt").mean().backward()
        self.assertAlmostEqual(net.scale.grad.item(), 4 * 0.5 ** 3)

    def test_no_identifiers_and_shapes(self):
        net, g = IsingGNN(), graph()
        self.assertEqual(net.encoder[0].in_features, 1)
        self.assertFalse(hasattr(net, "identifier_encoder"))
        s = rollout(net, g, initial_state(g), steps=10)
        self.assertEqual(tuple(s.shape), (3, 1))
        self.assertTrue(bool((s.abs() <= 1).all()))
        self.assertEqual(tuple(rollout(IsingGNN(num_heads=4), g, steps=1).shape), (3, 4))

    def test_initialization_and_determinism(self):
        g, net = graph(), IsingGNN()
        torch.testing.assert_close(initial_state(g, sigma=0, side=1), torch.full((3, 1), 2.0))
        torch.testing.assert_close(rollout(net, g), rollout(net, g))

    def test_permutation_equivariance(self):
        g, net = graph(), IsingGNN()
        s, perm = torch.tensor([[-0.4], [0.2], [0.8]]), torch.tensor([2, 0, 1])
        a = net(s, g.edge_index, g.edge_weight)[perm]
        b = net(s[perm], torch.argsort(perm)[g.edge_index], g.edge_weight)
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
