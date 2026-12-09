"""Small synthetic tests only; never load or train on the scientific dataset.

Run from ising/: python -m unittest discover -s tests -p test_baselines.py -v
"""

import contextlib
import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch, Data

import eval_multihead
import eval_pol
import train_gradient_rules
import train_multihead
import train_pol
from data import multi_solution_labels
from equilibrium import equilibrium_rollout
from metrics import energy_loss
from model import IsingGNN, initial_state, load_checkpoint, rollout, save_checkpoint
from pol import POL, iterate, problem_loss, sample_configs, sample_prior, trajectory_loss, transport_loss
from train_multihead import multihead_loss


def graph(pairs=3, pool=False):
    """Disjoint antiferromagnetic pairs with an exactly known four-state pool."""
    source = torch.arange(2 * pairs, dtype=torch.long)
    g = Data(num_nodes=2 * pairs, edge_index=torch.stack((source, source ^ 1)),
             edge_weight=-torch.ones(2 * pairs, 1))
    configurations = []
    for signs in itertools.product((-1.0, 1.0), repeat=pairs - 1):
        spins = [1.0, -1.0]
        for sign in signs:
            spins.extend((sign, -sign))
        configurations.append(spins)
    g.y = torch.tensor(configurations[0]).reshape(-1, 1)
    g.E_opt = -float(pairs)
    if pool:
        g.y_pool = torch.tensor(configurations[:4])
        g.pool_energies = torch.full((4,), g.E_opt)
    return g


class LinearMap(nn.Module):
    def __init__(self, slope=0.2, offset=0.3):
        super().__init__()
        self.slope = nn.Parameter(torch.tensor(slope, dtype=torch.float64))
        self.offset = nn.Parameter(torch.tensor(offset, dtype=torch.float64))
        self.inputs = []

    def forward(self, s, edge_index, edge_weight):
        self.inputs.append(s.requires_grad)
        return self.slope * s + self.offset


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(0)

    def test_pol_is_the_shared_backbone(self):
        self.assertIs(POL, IsingGNN)
        net = POL(hidden_dim=8)
        self.assertEqual(set(net.state_dict()), set(IsingGNN(hidden_dim=8).state_dict()))
        self.assertFalse(any(key.startswith("backbone.") for key in net.state_dict()))

    def test_pol_prior_is_raw_and_graph_coherent(self):
        batch = Batch.from_data_list([graph(3), graph(4)])
        state = sample_prior(batch, sigma=0.0, side=1.0)
        torch.testing.assert_close(state, torch.full((14, 1), 2.0))
        gen = torch.Generator().manual_seed(123)
        a = sample_prior(batch, generator=gen)
        gen.manual_seed(123)
        b = initial_state(batch, mode="random", generator=gen)
        torch.testing.assert_close(a, b)
        state = sample_prior(batch, sigma=0.0, generator=torch.Generator().manual_seed(4))
        for i in range(2):
            self.assertEqual(state[batch.batch == i].unique().numel(), 1)
        self.assertIsNone(batch.x)

    def test_pol_losses_are_per_graph_means(self):
        graphs = [graph(3), graph(4)]
        batch = Batch.from_data_list(graphs)
        s = torch.cat((torch.full((6, 1), 0.2), torch.full((8, 1), 0.8)))
        expected = torch.stack([energy_loss(s[:6], graphs[0].edge_index, graphs[0].edge_weight),
                                energy_loss(s[6:], graphs[1].edge_index, graphs[1].edge_weight)])
        torch.testing.assert_close(problem_loss(s, batch), expected)
        torch.testing.assert_close(transport_loss(s, torch.zeros_like(s), batch),
                                   torch.tensor([0.04, 0.64]))

    def test_pol_five_steps_sum_with_detached_inputs(self):
        batch = Batch.from_data_list([Data(num_nodes=3, edge_index=torch.empty(2, 0, dtype=torch.long),
                                           edge_weight=torch.empty(0, 1))])
        net = LinearMap(slope=0.5, offset=0.0)
        s0 = torch.full((3, 1), 0.6, dtype=torch.float64, requires_grad=True)
        loss = trajectory_loss(net, batch, s0, proximal_weight=0.1)
        expected_loss, expected_gradient, previous = 0.0, 0.0, 0.6
        for _ in range(5):
            current = 0.5 * previous
            expected_loss += (current * current - 1) ** 2 + 0.1 * (current - previous) ** 2
            expected_gradient += (4 * (current * current - 1) * current
                                  + 0.2 * (current - previous)) * previous
            previous = current
        self.assertAlmostEqual(loss.item(), expected_loss, places=10)
        loss.backward()
        self.assertAlmostEqual(net.slope.grad.item(), expected_gradient, places=10)
        self.assertEqual(net.inputs, [False] * 5)
        self.assertIsNone(s0.grad)

    def test_pol_evaluation_never_early_stops(self):
        net, g = LinearMap(slope=0.0, offset=0.0), graph()
        result = iterate(net, torch.zeros(6, 1, dtype=torch.float64), g, steps=10)
        self.assertEqual(len(net.inputs), 10)
        torch.testing.assert_close(result, torch.zeros_like(result))

    def test_pol_sampling_reproducible_and_keeps_cpu_graph(self):
        net, g = IsingGNN(hidden_dim=8), graph()
        a = sample_configs(net, g, 7, k=4, seed=2)
        b = sample_configs(net, g, 7, k=4, seed=2)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (4, 6))
        self.assertEqual(g.edge_weight.device.type, "cpu")
        self.assertIsNone(g.x)

    def test_multihead_single_update_from_scalar_zero(self):
        g = multi_solution_labels([graph(pool=True)])[0]
        net = IsingGNN(hidden_dim=8, num_heads=4)
        calls = []
        handle = net.register_forward_pre_hook(lambda module, inputs: calls.append(inputs[0].clone()))
        cfg = dict(kind="multihead", steps=1, initialization="zero")
        outputs = eval_multihead.candidates(net, g, cfg)
        handle.remove()
        self.assertEqual(outputs.shape, (4, 6))
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(calls[0], torch.zeros(6, 1))

    def test_multihead_hungarian_is_per_graph(self):
        batch = Batch.from_data_list(multi_solution_labels([graph(3, True), graph(4, True)]))
        y = batch.y_cat
        s = torch.cat((y[:6, [3, 1, 0, 2]], y[6:, [2, 0, 3, 1]])).requires_grad_()
        self.assertGreater(multihead_loss(s, batch).item(), 0)
        matched = multihead_loss(s, batch, match="hungarian")
        self.assertEqual(matched.item(), 0)
        matched.backward()
        self.assertIsNotNone(s.grad)
        # A nonzero residual verifies gradients are not detached with the assignment.
        shifted = (s.detach() + 0.1).requires_grad_()
        multihead_loss(shifted, batch, match="hungarian").backward()
        torch.testing.assert_close(shifted.grad, torch.full_like(shifted, 0.2 / shifted.numel()))

    def test_multihead_energy_control_uses_every_head(self):
        batch = Batch.from_data_list([graph(3), graph(4)])
        s = torch.randn(14, 4, requires_grad=True)
        expected = sum(energy_loss(s[:, j], batch.edge_index, batch.edge_weight)
                       for j in range(4)) / 4
        loss = multihead_loss(s, batch, objective="energy")
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(bool((s.grad.abs().sum(0) > 0).all()))

    def test_multihead_labels_use_shared_pool_filter(self):
        source = [graph(3, True), graph(4, True)]
        a = multi_solution_labels(source, order="random", seed=7)
        b = multi_solution_labels(source, order="random", seed=7)
        for left, right in zip(a, b):
            torch.testing.assert_close(left.y_cat, right.y_cat)
            self.assertNotIn("y_pool", left)
            self.assertNotIn("pool_energies", left)
            self.assertIsNone(left.x)

    def test_equilibrium_matches_finite_picard_forward(self):
        g, net = graph(), LinearMap()
        s0 = torch.full((6, 1), -0.7, dtype=torch.float64)
        stats = {}
        implicit = equilibrium_rollout(net, g, s0, steps=10, stats=stats)
        self.assertEqual(len(net.inputs), 10)
        phantom = rollout(net, g, s0, steps=10, gradient="phantom")
        torch.testing.assert_close(implicit, phantom)
        self.assertEqual(stats["forward_iters"], 10)

    def test_equilibrium_linear_scalar_gradient_without_hooks(self):
        g, net = graph(), LinearMap()
        root = float(net.offset.item() / (1 - net.slope.item()))
        stats = {}
        with mock.patch.object(torch.Tensor, "register_hook", side_effect=AssertionError("no hooks")):
            s = equilibrium_rollout(net, g, torch.full((6, 1), root, dtype=torch.float64),
                                    stats=stats)
            s.mean().backward()
        self.assertAlmostEqual(net.offset.grad.item(), 1 / 0.8, places=5)
        self.assertAlmostEqual(net.slope.grad.item(), root / 0.8, places=5)
        self.assertTrue(stats["backward_converged"])
        self.assertLessEqual(stats["backward_iters"], 25)
        self.assertEqual(len(net.inputs), 11)  # Ten forward updates, one backward linearization.

    def test_equilibrium_damped_gradient_and_dispatch(self):
        g, net = graph(), LinearMap()
        s0 = torch.full((6, 1), 0.375, dtype=torch.float64)
        output = rollout(net, g, s0, steps=10, damping=0.5, gradient="equilibrium")
        output.mean().backward()
        self.assertAlmostEqual(net.offset.grad.item(), 1.25, places=4)
        self.assertAlmostEqual(net.slope.grad.item(), 0.46875, places=4)

    def test_equilibrium_backward_budget_and_no_grad_inference(self):
        g, net, stats = graph(), LinearMap(slope=1.05, offset=0), {}
        s = equilibrium_rollout(net, g, torch.ones(6, 1, dtype=torch.float64), stats=stats)
        s.mean().backward()
        self.assertEqual(stats["backward_iters"], 25)
        self.assertTrue(stats["backward_hit_max_iter"])
        self.assertFalse(stats["backward_converged"])
        net.inputs.clear()
        with torch.no_grad():
            s = equilibrium_rollout(net, g, steps=10)
        self.assertFalse(s.requires_grad)
        self.assertEqual(len(net.inputs), 10)

    def test_shared_checkpoint_roundtrip_and_legacy_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new.pt"
            net = POL(hidden_dim=8)
            config = dict(kind="pol", proximal_weight=0.1, steps=10, initialization="random",
                          damping=1.0, gradient="phantom")
            save_checkpoint(path, net, config)
            loaded, payload = load_checkpoint(path)
            self.assertFalse(loaded.training)
            self.assertEqual(payload["implementation"], "physical-spin-v1")
            self.assertEqual(payload["config"], config)
            for key, value in net.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[key], value)
            torch.save(net.state_dict(), path)
            with self.assertRaises(ValueError):
                load_checkpoint(path)

    def test_cli_defaults(self):
        pol = train_pol.parse_args(["--lam", "10"])
        self.assertEqual((pol.epochs, pol.horizon, pol.particles), (200, 5, 4))
        self.assertEqual(pol.prior, "coherent")
        self.assertEqual(pol.out.name, "pol_lam10.pt")
        self.assertEqual(pol.out.parent.name, "checkpoints")
        multihead = train_multihead.parse_args([])
        self.assertEqual((multihead.epochs, multihead.K, multihead.lr), (1500, 4, 1e-3))
        gradient = train_gradient_rules.parse_args([])
        self.assertEqual(gradient.seeds, [0, 1, 2])
        self.assertEqual((gradient.epochs, gradient.steps, gradient.backward_steps), (60, 10, 25))
        self.assertEqual(gradient.backward_tol, 1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_synthetic_backward_and_cpu_metric_source(self):
        source = graph()
        batch = Batch.from_data_list([source, graph(4)]).to("cuda:0")
        for rule in ("phantom", "equilibrium", "pol", "multihead"):
            net = IsingGNN(hidden_dim=8, num_heads=4 if rule == "multihead" else 1).to("cuda:0")
            if rule == "pol":
                loss = trajectory_loss(net, batch, sample_prior(batch), proximal_weight=0.1)
            elif rule == "multihead":
                spins = net(initial_state(batch, "zero"), batch.edge_index, batch.edge_weight)
                loss = multihead_loss(spins, batch, objective="energy")
            else:
                spins = rollout(net, batch, initial_state(batch), steps=10, gradient=rule)
                loss = energy_loss(spins, batch.edge_index, batch.edge_weight)
            loss.backward()
            self.assertTrue(bool(torch.isfinite(loss)))
            for parameter in net.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
        net = IsingGNN(hidden_dim=8).to("cuda:0")
        configs = sample_configs(net, source, 0, k=4, device="cuda:0")
        self.assertEqual(configs.shape, (4, 6))
        self.assertEqual(source.edge_weight.device.type, "cpu")

    def test_synthetic_train_eval_smoke_and_subset_metadata(self):
        def load(split="test", pool=False, data_dir=None):
            return [graph(3, pool), graph(4, pool)]

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            pol_path, multi_path = root / "pol.pt", root / "multihead.pt"
            shared = ["--epochs", "1", "--device", "cpu", "--n-graphs", "1"]
            with mock.patch.object(train_pol, "load_split", side_effect=load):
                train_pol.main(shared + ["--lam", "0.1", "--out", str(pol_path)])
            with mock.patch.object(train_multihead, "load_split", side_effect=load):
                train_multihead.main(shared + ["--match", "hungarian", "--out", str(multi_path)])
            for path in (pol_path, multi_path):
                _, payload = load_checkpoint(path)
                self.assertEqual(payload["config"]["n_graphs"], 1)
                self.assertEqual(payload["config"]["train_graphs"], 1)
                self.assertEqual(payload["config"]["source_graphs"], 2)
                self.assertTrue(payload["config"]["smoke_subset"])
                self.assertTrue(path.with_suffix(".history.json").exists())
            net, payload = load_checkpoint(pol_path)
            recurrent_path = root / "recurrent.pt"
            save_checkpoint(recurrent_path, net, dict(payload["config"], kind="recurrent_energy"))
            with mock.patch.object(eval_pol, "load_split", side_effect=load):
                result = eval_pol.main(["--checkpoints", str(pol_path), str(recurrent_path), "--k", "4",
                                        "--out", str(root / "eval_pol.json")])
                self.assertEqual(result["num_graphs"], 2)
                self.assertEqual(result["models"][str(pol_path)]["per_graph"],
                                 result["models"][str(recurrent_path)]["per_graph"])
            with mock.patch.object(eval_multihead, "load_split", side_effect=load):
                result = eval_multihead.main(["--checkpoints", str(multi_path),
                                              "--out", str(root / "eval_multihead.json")])
                self.assertEqual(result["num_graphs"], 2)
            with mock.patch.object(train_gradient_rules, "load_split", side_effect=load):
                result = train_gradient_rules.main(shared + ["--seed", "0", "--out", str(root / "rules")])
            self.assertEqual(len(result["runs"]), 2)
            first_batch_losses = []
            for row in result["runs"]:
                self.assertEqual(row["status"], "complete")
                self.assertEqual(row["epochs_completed"], 1)
                self.assertTrue(row["config"]["smoke_subset"])
                loaded, payload = load_checkpoint(row["checkpoint"])
                self.assertFalse(loaded.training)
                self.assertEqual(payload["config"]["train_graphs"], 1)
                stem = Path(row["checkpoint"]).stem
                raw_path = root / "rules" / (stem + ".batches.jsonl")
                measurements = [json.loads(line) for line in raw_path.read_text().splitlines()]
                self.assertEqual(len(measurements), 1)
                first_batch_losses.append(measurements[0]["objective"])
                self.assertIn("grad_norm", measurements[0])
                self.assertGreater(row["peak_gradient"], 0)
                if row["rule"] == "equilibrium":
                    self.assertIn("backward_iters", measurements[0])
            self.assertEqual(first_batch_losses[0], first_batch_losses[1])


if __name__ == "__main__":
    unittest.main()
