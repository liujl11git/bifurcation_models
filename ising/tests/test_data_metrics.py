"""Run from ising/: python -m unittest discover -s tests -p test_data_metrics.py.

No solver is required. RUN_GUROBI_TESTS=1 additionally checks exact tiny solves
against enumeration using an installed, licensed gurobipy.
"""

import itertools
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import from_networkx

from data import load_graphs, load_split, multi_solution_labels, save_graphs
from generate_data import (LEVELS, RUNTIME_LEVELS, generate_graph, generate_runtime_cohorts,
                           generate_split, main as generate_main)
from label_data import attach_result, deduplicate_pool, label_file, solve_graph
from metrics import (canonicalize_z2, energy_loss, ising_energy, label_loss,
                     mean_std, num_distinct_z2, per_graph_energy, pool_recall,
                     round_spins, round_torch, spread, z2_hamming)


def triangle():
    return Data(num_nodes=3,
                edge_index=torch.tensor([[0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0]]),
                edge_weight=-torch.ones(6, 1),
                pos=torch.tensor([[0., 0.], [1., 0.], [0.5, 0.866]]))


class DataTests(unittest.TestCase):
    def test_roundtrip_labels_pools_and_scalar_metadata(self):
        a, b = triangle(), triangle()
        a.y = torch.tensor([[1.], [-1.], [1.]])
        b.y = -a.y
        for graph in (a, b):
            graph.E_opt = -1.0
            graph.E_incumbent = -1.0
            graph.solver_status = 2
            graph.solver_optimal = True
            graph.solver_bound = -1.0
            graph.solver_gap = 0.0
        a.y_pool = torch.tensor([[1, -1, 1]], dtype=torch.int8)
        b.y_pool = torch.tensor([[1, -1, 1], [1, 1, -1]], dtype=torch.int8)
        a.pool_energies = torch.tensor([-1.])
        b.pool_energies = torch.tensor([-1., -1.])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graphs.npz"
            save_graphs(path, [a, b])
            result = load_graphs(path, pool=True)
            for expected, actual in zip((a, b), result):
                self.assertEqual(set(expected.keys()), set(actual.keys()))
                for name in expected.keys():
                    if torch.is_tensor(expected[name]):
                        torch.testing.assert_close(expected[name], actual[name])
                        self.assertEqual(actual[name].device.type, "cpu")
                    else:
                        self.assertEqual(expected[name], actual[name])
            plain = load_graphs(path)
            self.assertNotIn("y_pool", plain[0])
            self.assertNotIn("pool_energies", plain[0])
            batch = next(iter(DataLoader(plain, batch_size=2)))
            self.assertEqual(batch.num_nodes, 6)
            self.assertNotIn("x", batch)
            torch.testing.assert_close(batch.edge_index[:, 6:], b.edge_index + 3)

    def test_missing_optional_arrays_and_legacy_features(self):
        graph = triangle()
        del graph.pos
        graph.x = torch.randn(3, 16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graphs.npz"
            save_graphs(path, [graph])
            with np.load(path) as archive:
                self.assertNotIn("x", archive.files)
                arrays = dict(archive)
            arrays["x"] = np.ones((3, 16), dtype=np.float32)
            np.savez(path, **arrays)
            loaded = load_graphs(path, pool=True)[0]
            self.assertNotIn("x", loaded)
            self.assertNotIn("y", loaded)
            self.assertNotIn("pos", loaded)
            self.assertNotIn("y_pool", loaded)

    def test_partial_labels_have_no_fabricated_spins(self):
        a, b = triangle(), triangle()
        b.y = torch.tensor([[1.], [-1.], [1.]])
        b.E_opt = float("nan")
        b.E_incumbent = -1.0
        b.solver_status = 9
        b.solver_optimal = False
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.npz"
            save_graphs(path, [a, b])
            with np.load(path) as archive:
                self.assertEqual(len(archive["y"]), 3)
                np.testing.assert_array_equal(archive["y_num_nodes"], [0, 3])
            result = load_graphs(path)
            self.assertNotIn("y", result[0])
            torch.testing.assert_close(result[1].y, b.y)
            self.assertTrue(np.isnan(result[1].E_opt))
            self.assertEqual(result[1].E_incumbent, -1.0)
            self.assertFalse(result[1].solver_optimal)

    def test_empty_split_and_load_split(self):
        with tempfile.TemporaryDirectory() as directory:
            save_graphs(Path(directory) / "tri_af_test.npz", [])
            self.assertEqual(load_split(data_dir=directory, pool=True), [])
        with self.assertRaises(ValueError):
            load_split("validation")

    def test_multisolution_order_filter_and_no_mutation(self):
        graph = triangle()
        graph.E_opt = -1.0
        graph.y_pool = torch.tensor([[-1, 1, -1], [1, 1, -1], [1, 1, 1]], dtype=torch.int8)
        graph.pool_energies = torch.tensor([-1., -1., 3.])
        kept = multi_solution_labels([graph], K=2)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].index, 0)
        torch.testing.assert_close(kept[0].y_cat, torch.tensor([[1., 1.], [-1., 1.], [1., -1.]]))
        self.assertIn("y_pool", graph)
        self.assertNotIn("y_pool", kept[0])
        self.assertEqual(multi_solution_labels([graph], K=3), [])
        for order in ("canonical", "random"):
            a = multi_solution_labels([graph], K=2, order=order, seed=123)[0]
            b = multi_solution_labels([graph], K=2, order=order, seed=123)[0]
            torch.testing.assert_close(a.y_cat, b.y_cat)
            self.assertEqual(next(iter(DataLoader([a, b], batch_size=2))).y_cat.shape, (6, 2))

    def test_generated_data_roundtrip_without_features(self):
        with tempfile.TemporaryDirectory() as directory:
            for split, count in (("train", 3), ("test", 2)):
                path = Path(directory) / ("tri_af_" + split + ".npz")
                save_graphs(path, generate_split(count, split=split))
                with np.load(path, allow_pickle=False) as archive:
                    self.assertNotIn("x", archive.files)
                graphs = load_split(split, data_dir=directory)
                self.assertEqual(len(graphs), count)
                self.assertNotIn("x", graphs[0])
                self.assertNotIn("y_pool", graphs[0])

    def test_current_physical_model_consumes_loaded_batch(self):
        from model import IsingGNN, initial_state, rollout

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graphs.npz"
            save_graphs(path, [triangle(), triangle()])
            batch = next(iter(DataLoader(load_graphs(path), batch_size=2)))
            net = IsingGNN(hidden_dim=8, num_heads=1)
            initial = initial_state(batch, mode="zero")
            spins = rollout(net, batch, initial, steps=2, damping=1., gradient="phantom")
            self.assertEqual(spins.shape, (6, 1))
            loss = energy_loss(spins, batch.edge_index, batch.edge_weight)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(any(p.grad is not None for p in net.parameters()))


class GenerationTests(unittest.TestCase):
    def test_runtime_cohort_streams_and_preserve_existing(self):
        from eval_runtime import COHORTS

        self.assertEqual(tuple(RUNTIME_LEVELS), COHORTS)
        self.assertEqual(tuple(RUNTIME_LEVELS.values()), ("L1", "L4", "L6", "L8"))
        with tempfile.TemporaryDirectory() as directory, \
                patch("generate_data.RUNTIME_LEVELS", {"tiny": "compact"}):
            generate_runtime_cohorts(directory, seed=7)
            path = Path(directory) / "scaling_tiny.npz"
            before = path.read_bytes()
            graphs = load_graphs(path)
            self.assertEqual(len(graphs), 10)
            train = generate_split(1, seed=7)[0]
            test = generate_split(1, seed=7, split="test")[0]
            for other in (train, test):
                self.assertFalse(torch.equal(graphs[0].edge_weight, other.edge_weight))
            generate_runtime_cohorts(directory, seed=99)
            self.assertEqual(before, path.read_bytes())
            generate_runtime_cohorts(directory, seed=7, overwrite=True)
            torch.testing.assert_close(graphs[0].edge_weight, load_graphs(path)[0].edge_weight)
        with patch("generate_data.generate_runtime_cohorts") as run:
            generate_main(["--train-size", "0", "--test-size", "0", "--runtime-cohorts", "--seed", "3"])
            self.assertEqual(run.call_args.args[1:], (3, False))
    def test_original_networkx_recipe_and_edge_order(self):
        seed = 31
        rng = np.random.default_rng(seed)
        requested = int(rng.integers(10, 101))
        side = max(2, int(np.sqrt(requested)) - 1)
        reference = nx.convert_node_labels_to_integers(nx.triangular_lattice_graph(side, side))
        for i, j in reference.edges():
            reference[i][j]["weight"] = -float(rng.uniform(0.5, 1.5))
        reference = from_networkx(reference)
        actual = generate_graph(np.random.default_rng(seed))
        torch.testing.assert_close(actual.edge_index, reference.edge_index)
        torch.testing.assert_close(actual.edge_weight.flatten(), reference.weight.float())
        torch.testing.assert_close(actual.pos, reference.pos)
        self.assertNotIn("x", actual)

    def test_reproducible_independent_splits(self):
        a = generate_split(3, seed=12)
        b = generate_split(3, seed=12)
        c = generate_split(3, seed=12, split="test")
        for left, right in zip(a, b):
            torch.testing.assert_close(left.edge_weight, right.edge_weight)
            torch.testing.assert_close(left.edge_index, right.edge_index)
        self.assertFalse(torch.equal(a[0].edge_weight, c[0].edge_weight))
        for graph in a:
            self.assertTrue(torch.all((graph.edge_weight >= -1.5) & (graph.edge_weight <= -0.5)))
            edges = {(int(i), int(j)): float(w) for (i, j), w in
                     zip(graph.edge_index.t(), graph.edge_weight.flatten())}
            for (i, j), weight in edges.items():
                self.assertEqual(weight, edges[j, i])

    def test_level_ranges_and_cli_preserves_existing(self):
        self.assertEqual(LEVELS["L5"], (1936, 3968))
        self.assertEqual(LEVELS["L8"], (15876, 32040))
        with tempfile.TemporaryDirectory() as directory:
            args = ["--levels", "compact,L1", "--train-size", "2", "--test-size", "1",
                    "--data-dir", directory]
            generate_main(args)
            paths = [Path(directory) / "tri_af_train.npz", Path(directory) / "L1/tri_af_test.npz"]
            before = [p.read_bytes() for p in paths]
            generate_main(args + ["--seed", "99"])
            self.assertEqual(before, [p.read_bytes() for p in paths])
            self.assertEqual(len(load_split("train", data_dir=directory)), 2)


class MetricTests(unittest.TestCase):
    def test_triangle_energy_and_double_counting(self):
        graph = triangle()
        self.assertEqual(ising_energy([1, 1, 1], graph), 3.)
        states = np.asarray(list(itertools.product((-1, 1), repeat=3)))
        energies = ising_energy(states, graph)
        self.assertEqual(energies.min(), -1.)
        np.testing.assert_allclose(energies, ising_energy(-states, graph))
        self.assertEqual(ising_energy(torch.tensor([[1.], [-1.], [1.]]), graph), -1.)

    def test_batched_per_node_energy_and_isolated_node(self):
        a = triangle()
        b = Data(num_nodes=1, edge_index=torch.empty(2, 0, dtype=torch.long),
                 edge_weight=torch.empty(0, 1))
        del a.pos
        batch = Batch.from_data_list([a, b])
        spins = torch.tensor([[1.], [-1.], [1.], [1.]])
        torch.testing.assert_close(per_graph_energy(spins, batch), torch.tensor([-1./3, 0.]))
        torch.testing.assert_close(per_graph_energy(spins[:3], a), torch.tensor([-1./3]))
        self.assertAlmostEqual(float(energy_loss(spins, batch.edge_index, batch.edge_weight)), -0.25)

    def test_differentiable_loss_and_shape_safe_mse(self):
        graph = triangle()
        spins = torch.tensor([[0.2], [-0.4], [0.8]], dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda s: energy_loss(s, graph.edge_index, graph.edge_weight), (spins,)))
        zeros = torch.zeros(3, 1)
        self.assertEqual(float(energy_loss(zeros, graph.edge_index, graph.edge_weight, penalty=2.)), 2.)
        labels = torch.tensor([1., -1., 1.])
        self.assertEqual(float(label_loss(labels.view(-1, 1), labels)), 0.)
        self.assertEqual(float(label_loss(-labels, labels)), 4.)

    def test_rounding_gauge_and_distinctness(self):
        values = torch.tensor([-0.2, 0., 0.2])
        np.testing.assert_array_equal(round_spins(values), [-1, 1, 1])
        torch.testing.assert_close(round_torch(values), torch.tensor([-1., 1., 1.]))
        np.testing.assert_array_equal(canonicalize_z2([0, -1, 1]), [0, 1, -1])
        np.testing.assert_array_equal(canonicalize_z2([0, 0]), [0, 0])
        self.assertEqual(num_distinct_z2([[1, -1], [-1, 1], [1, 1]]), 2)
        self.assertEqual(num_distinct_z2([[0.1, -0.4], [-0.9, 0.6]]), 1)

    def test_hamming_spread_recall_and_empty_cases(self):
        a = np.ones(10, dtype=np.int8)
        b = a.copy()
        b[0] = -1
        self.assertEqual(z2_hamming(a, -a), 0.)
        self.assertAlmostEqual(z2_hamming(a[:, None], b), 0.1)
        self.assertAlmostEqual(spread([a, b]), 0.1)
        self.assertEqual(pool_recall([a], [b], threshold=0.1), 0.)
        self.assertEqual(pool_recall([a], [b], threshold=0.11), 1.)
        self.assertEqual(pool_recall([], [a]), 0.)
        self.assertTrue(np.isnan(pool_recall([a], [])))
        self.assertTrue(np.isnan(spread([a])))
        self.assertEqual(mean_std([1, 3]), {"mean": 2., "std": 1.})


class LabelTests(unittest.TestCase):
    def test_pool_dedup_and_cap(self):
        a = np.ones(20, dtype=np.int8)
        b = a.copy()
        b[0] = -1
        states, energies = deduplicate_pool([a, -a, b], [-3., -3., -2.])
        self.assertEqual(len(states), 2)  # Exactly 0.05 is retained (strict threshold).
        self.assertEqual(energies, [-3., -2.])
        self.assertEqual(len(deduplicate_pool([a, b], [-3., -2.], max_keep=1)[0]), 1)

    def test_skip_existing_labels_and_preserve_pools(self):
        graph = triangle()
        graph.y = torch.tensor([[1.], [-1.], [1.]])
        graph.E_opt = -1.
        graph.y_pool = torch.tensor([[1, -1, 1]], dtype=torch.int8)
        graph.pool_energies = torch.tensor([-1.])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graphs.npz"
            save_graphs(path, [graph])
            before = path.read_bytes()
            with patch("label_data.solve_graph", side_effect=AssertionError("must not solve")):
                self.assertEqual(label_file(path, pool=True), 0)
                self.assertEqual(label_file(path, pool=False), 0)
            self.assertEqual(before, path.read_bytes())

    def test_timeout_incumbent_not_certified_and_no_incumbent(self):
        for count in (0, 1):
            module = MagicMock()
            module.GRB.OPTIMAL = 2
            model = module.Model.return_value.__enter__.return_value
            model.SolCount, model.Status = count, 9
            model.ObjBound, model.MIPGap, model.Runtime = -2., 1., 0.01
            bits = [MagicMock(X=v) for v in (1., 0., 1.)]
            model.addVars.return_value = bits
            with patch.dict("sys.modules", {"gurobipy": module}):
                result = solve_graph(triangle())
            self.assertFalse(result["solver_optimal"])
            self.assertTrue(np.isnan(result["E_opt"]))
            self.assertEqual(result["solver_bound"], -2.)
            self.assertEqual("y" in result, bool(count))
            if count:
                self.assertEqual(result["E_incumbent"], -1.)
            self.assertEqual(model.Params.Threads, 1)
            self.assertEqual(model.Params.MIPGap, 0.)
            self.assertEqual(model.Params.MIPGapAbs, 0.)

    def test_attach_does_not_replace_legacy_label(self):
        graph = triangle()
        graph.y = torch.tensor([[1.], [-1.], [1.]])
        graph.E_opt = -1.
        before = graph.y.clone()
        attach_result(graph, {"y": np.asarray([-1., 1., -1.], dtype=np.float32),
                              "E_opt": float("nan"), "E_incumbent": -1., "solver_optimal": False})
        torch.testing.assert_close(graph.y, before)
        self.assertEqual(graph.E_opt, -1.)
        self.assertFalse(graph.solver_optimal)

    def test_parallel_labeling_keeps_split_order(self):
        graphs = [triangle(), triangle(), triangle()]
        for i, graph in enumerate(graphs):
            graph.edge_weight *= i + 1

        def solve(graph, **kwargs):
            weight = float(graph.edge_weight[0])
            return {"y": np.asarray([1., -1., 1.], dtype=np.float32),
                    "E_opt": weight, "E_incumbent": weight, "solver_optimal": True}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graphs.npz"
            save_graphs(path, graphs)
            with patch("label_data.solve_graph", side_effect=solve):
                self.assertEqual(label_file(path, workers=2, save_every=2), 3)
            self.assertEqual([g.E_opt for g in load_graphs(path)], [-1., -2., -3.])
        with self.assertRaises(ValueError):
            label_file("unused.npz", workers=21)

    @unittest.skipUnless(os.environ.get("RUN_GUROBI_TESTS") == "1", "optional licensed solver integration")
    def test_gurobi_against_enumeration_and_pool(self):
        graph = triangle()
        states = np.asarray(list(itertools.product((-1, 1), repeat=graph.num_nodes)))
        optimum = ising_energy(states, graph).min()
        for pool in (False, True):
            result = solve_graph(graph, pool=pool, time_limit=5.)
            self.assertTrue(result["solver_optimal"])
            self.assertEqual(result["E_opt"], optimum)
            self.assertAlmostEqual(result["solver_bound"], optimum)
            if pool:
                self.assertEqual(len(result["y_pool"]), 3)
                np.testing.assert_allclose(result["pool_energies"], optimum)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
