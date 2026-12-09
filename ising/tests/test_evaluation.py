"""Tiny CPU tests, no cached results/old checkpoints/dataset/solver required."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data

import evaluate as ev
import eval_init_sensitivity as init
import eval_metropolis as mc
import eval_perturbation as perturb
import eval_runtime as runtime
import eval_spin_flips as flips
import model
from metrics import ising_energy


def graph(weight=-1.):
    return Data(num_nodes=2, edge_index=torch.tensor([[0, 1], [1, 0]]),
                edge_weight=torch.full((2, 1), weight))


class Toy(nn.Module):
    def __init__(self, scale=0.5, offset=0., edge=0.):
        super().__init__()
        self.scale, self.offset, self.edge = scale, offset, edge
        self.calls, self.inputs = 0, []

    def forward(self, s, edge_index, edge_weight):
        self.calls += 1
        self.inputs.append(s.detach().clone())
        return self.scale * s + self.offset + self.edge * edge_weight.sum()


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_zero_repeat_and_exact_horizon_at_fixed_point(self):
        net, g = Toy(), graph()
        s = ev.sample_graph(net, g, {"initialization": "zero", "steps": 10}, trajectories=20)
        self.assertEqual(s.shape, (2, 20))
        self.assertEqual(net.calls, 10)
        torch.testing.assert_close(s, torch.zeros(2, 20))
        self.assertNotIn("x", g)
        self.assertFalse(s.requires_grad)

    def test_random_seed_prefix_is_budget_independent(self):
        cfg = {"steps": 3, "initialization": "random"}
        a = ev.sample_graph(Toy(), graph(), cfg, trajectories=2, seed=7, graph_index=4)
        b = ev.sample_graph(Toy(), graph(), cfg, trajectories=3, seed=7, graph_index=4)
        torch.testing.assert_close(a, b[:, :2])
        self.assertFalse(torch.equal(a[:, 0], a[:, 1]))

    def test_equilibrium_dispatch_matches_phantom_forward(self):
        net, cfg = Toy(), {"steps": 4, "gradient": "equilibrium"}
        a = ev.sample_graph(net, graph(), cfg, trajectories=1)
        self.assertEqual(net.calls, 4)
        b = ev.sample_graph(Toy(), graph(), dict(cfg, gradient="phantom"), trajectories=1)
        torch.testing.assert_close(a, b)

    def test_new_checkpoint_preserves_smoke_metadata_and_rejects_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new.pt"
            model.save_checkpoint(path, model.IsingGNN(hidden_dim=4),
                                  {"steps": 1, "initialization": "zero", "n_graphs": 1})
            g = graph()
            g.y_pool = torch.tensor([[1, -1]], dtype=torch.int8)
            result = ev.evaluate_checkpoint(path, [g], trajectories=2, starts=2)
            self.assertEqual(result["config"]["n_graphs"], 1)
            self.assertEqual(result["energy"]["n_graphs"], 1)
            torch.save({"state_dict": {}}, path)
            with self.assertRaisesRegex(ValueError, "physical-spin"):
                ev.load_experiment(path)

    def test_multihead_rejected_before_recurrence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "multi.pt"
            model.save_checkpoint(path, model.IsingGNN(hidden_dim=4, num_heads=4), {"steps": 1})
            with self.assertRaisesRegex(ValueError, "single-head"):
                ev.load_experiment(path)

    def test_energy_std_over_graph_means(self):
        with patch.object(ev, "sample_graph", return_value=torch.tensor([[1., 1.], [1., -1.]])):
            result = ev.evaluate_energy(None, {}, [graph(), graph(-3.)], starts=2)
        self.assertEqual(result["energy"]["std"], 0.)
        self.assertEqual(result["per_graph"][1]["trajectory_energy"], [1.5, -1.5])

    def test_exact_z2_and_strict_recall(self):
        g = Data(num_nodes=10, edge_index=torch.empty((2, 0), dtype=torch.long), edge_weight=torch.empty(0, 1))
        g.y_pool = torch.ones(1, 10, dtype=torch.int8)
        s = torch.ones(10, 1)
        s[0] = -1
        with patch.object(ev, "sample_graph", return_value=torch.cat((s, -s), dim=1)):
            result = ev.evaluate_diversity(None, {}, [g], trajectories=2)
        self.assertEqual(result["num_sols"]["mean"], 1)
        self.assertEqual(result["spread"]["mean"], 0)
        self.assertEqual(result["recall@0.1"]["mean"], 0)

    def test_missing_pool_and_single_start_use_json_null(self):
        result = ev.evaluate_diversity(Toy(), {"initialization": "zero"}, [graph()], trajectories=1)
        self.assertIsNone(result["recall@0.1"]["mean"])
        self.assertIsNone(result["spread"]["mean"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "out.json"
            ev.save_json(path, result)
            self.assertNotIn("NaN", path.read_text())

    def test_budget_exhaustion_is_not_convergence(self):
        result = init.steps_to_converge(Toy(scale=1, offset=0.1), graph(), torch.zeros(2, 1), max_steps=4)
        self.assertFalse(result["converged"])
        self.assertIsNone(result["iterations"])
        self.assertEqual(result["steps_taken"], 4)
        stable = init.steps_to_converge(Toy(), graph(), torch.zeros(2, 1))
        self.assertEqual(stable["iterations"], 1)

    def test_quality_and_convergence_are_separate(self):
        net = Toy()
        result = init.run(net, ev.settings({"steps": 10}), [graph()], 0, 0, starts=2, max_steps=4)
        self.assertEqual(net.calls, 22)
        self.assertEqual(result["iterations_success_only"]["mean"], 1)

    def test_persistent_flips_before_update_and_extra_clean_step(self):
        net = Toy(scale=1, offset=0.25)
        initial = torch.full((2, 1), 0.1)
        with patch.object(flips, "flip_spins", wraps=flips.flip_spins) as flip:
            out = flips.persistent_state(net, graph(), initial, 3, 1., 1., ev.make_generator("cpu"))
        self.assertEqual(flip.call_count, 3)
        self.assertEqual(net.calls, 4)
        for actual, expected in zip(net.inputs, (-0.1, -0.15, -0.1, 0.15)):
            torch.testing.assert_close(actual, torch.full((2, 1), expected))
        torch.testing.assert_close(out, torch.full((2, 1), 0.4))
        torch.testing.assert_close(initial, torch.full((2, 1), 0.1))

    def test_persistent_zero_noise_and_fixed_point_still_use_t_plus_one_updates(self):
        for steps in (1, 3, 10):
            for initial in (torch.zeros(2, 1), torch.ones(2, 1)):
                with self.subTest(steps=steps, initial=float(initial[0])):
                    net = Toy()
                    out = flips.persistent_state(net, graph(), initial, steps, 1., 0., ev.make_generator("cpu"))
                    self.assertEqual(net.calls, steps + 1)
                    torch.testing.assert_close(out, initial * 0.5 ** (steps + 1))

    def test_persistent_random_flips_and_damping_match_manual_protocol(self):
        g, initial = graph(), torch.tensor([[0.2], [-0.6]])
        for damping in (1., 0.2):
            net, reference = Toy(offset=0.1), Toy(offset=0.1)
            generator, manual_generator = ev.make_generator("cpu", seed=7), ev.make_generator("cpu", seed=7)
            actual = flips.persistent_state(net, g, initial, 4, damping, 0.3, generator)
            expected = initial.clone()
            for _ in range(4):
                mask = torch.rand(expected.shape, generator=manual_generator) < 0.3
                expected = model.step(reference, torch.where(mask, -expected, expected), g, damping)
            expected = model.step(reference, expected, g, damping)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(net.calls, 5)
            torch.testing.assert_close(generator.get_state(), manual_generator.get_state())

    def test_one_time_flip_and_exact_recovery_unchanged(self):
        net = Toy(scale=1, offset=0.25)
        perturbed, recovered = flips.recovery_states(net, graph(), torch.full((2, 1), 0.3), 1., ev.make_generator("cpu"))
        torch.testing.assert_close(perturbed, torch.full((2, 1), -0.3))
        torch.testing.assert_close(recovered, torch.full((2, 1), 2.2))
        self.assertEqual(net.calls, 10)

    def test_zero_noise_baseline_and_std_conventions(self):
        net = Toy()
        result = flips.run_graph(net, ev.settings({"steps": 3}), graph(), 0, 0., starts=2)
        self.assertEqual(net.calls, 2 * (3 + 4 + 10))
        self.assertEqual(result["clean"], result["perturbed"])
        stats = flips.aggregate([{"persistent": [-1, 1]}, {"persistent": [-2, 2]}], "persistent")
        self.assertEqual(stats["graph_means"]["std"], 0)
        self.assertGreater(stats["trajectories"]["std"], 0)

    def test_noise_cli_defaults_and_explicit_protocol_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "noise.json"
            with patch.object(flips, "load_split", return_value=[graph()]), \
                    patch.object(flips, "load_experiment", return_value=(Toy(), ev.settings({"steps": 3}))) as load:
                flips.main(["--probabilities", "0,0.1", "--steps", "3", "--recovery-steps", "4",
                            "--n-graphs", "1", "--starts", "2", "--device", "cpu", "--output", str(output)])
            result = json.loads(output.read_text())
            self.assertEqual(set(result["models"]), {"recurrent_energy", "recurrent_label_vanilla"})
            self.assertEqual([Path(call.args[0]).stem for call in load.call_args_list], list(flips.MODELS))
            self.assertEqual(result["persistent_protocol"], "physical_preupdate_flip_extra_clean_v1")
            self.assertEqual(result["persistent_loop_updates"], 3)
            self.assertEqual(result["persistent_extra_clean_updates"], 1)
            self.assertEqual(result["persistent_total_updates"], 4)
            self.assertEqual(result["recovery_steps"], 4)

    def test_continuous_perturbations_share_initial_state(self):
        net, g, cfg = Toy(edge=0.1), graph(), ev.settings({"steps": 1})
        before = g.edge_weight.clone()
        values = perturb.ratios(net, cfg, g, n_perturb=3, starts=2, seed=9)
        self.assertEqual(len(values), 6)
        self.assertTrue(any(v > 0 for v in values))
        for j in range(2):
            for k in range(1, 4):
                torch.testing.assert_close(net.inputs[4*j], net.inputs[4*j+k])
        torch.testing.assert_close(before, g.edge_weight)
        self.assertEqual(values, perturb.ratios(Toy(edge=0.1), cfg, g, n_perturb=3, starts=2, seed=9))

    def test_metropolis_delta_matches_directed_energy_with_self_loop(self):
        g = Data(num_nodes=2, edge_index=torch.tensor([[0, 1, 0], [1, 0, 0]]),
                 edge_weight=torch.tensor([[-1.], [-3.], [7.]]))
        s = np.array([1, -1])
        for node, (indices, weights) in enumerate(mc.adjacency(g)):
            changed = s.copy()
            changed[node] *= -1
            self.assertAlmostEqual(2*s[node]*np.dot(weights, s[indices]), ising_energy(changed, g)-ising_energy(s, g))

    def test_interleaved_bank_best_monotone_and_spread_recorded(self):
        bank = torch.ones(2, 3)
        result = mc.metropolis_bank_trace(graph(), bank.numpy(), sweeps=3)
        self.assertEqual(result["best_energy"], -0.5)
        self.assertEqual(result["trace"][-1]["iteration"], 3)
        energies = [p["energy"] for p in result["trace"]]
        self.assertEqual(energies, sorted(energies, reverse=True))
        self.assertTrue(all(len(p["chain_energy"]) == 3 and p["spread"] is not None for p in result["trace"]))
        net = Toy()
        gnn = mc.gnn_bank_trace(net, ev.settings({"steps": 10}), graph(), bank)
        self.assertEqual(net.calls, 30)
        self.assertEqual(len(gnn["trace"]), 11)
        self.assertEqual(gnn["trace"][0]["chain_energy"], result["trace"][0]["chain_energy"])

    def test_shared_binary_bank_and_reference_flag(self):
        g, cfg = graph(), ev.settings({"steps": 2})
        bank = mc.initial_bank(g, starts=3, config=cfg)
        self.assertTrue(bool(((bank == 1) | (bank == -1)).all()))
        with patch.object(mc, "gnn_bank_trace", wraps=mc.gnn_bank_trace) as gn, \
             patch.object(mc, "metropolis_bank_trace", wraps=mc.metropolis_bank_trace) as met:
            result = mc.compare_graph(Toy(), cfg, g, starts=3, sweeps=2, warmups=0, allow_union=True)
        np.testing.assert_array_equal(gn.call_args.args[3].numpy(), met.call_args.args[1])
        self.assertFalse(result["reference"]["certified"])
        with self.assertRaisesRegex(ValueError, "allow-union-reference"):
            mc.reference_energy(g, -0.5)
        g.E_opt, g.solver_optimal = -1., True
        self.assertTrue(mc.reference_energy(g, -0.5)["certified"])
        g.solver_optimal = False
        self.assertEqual(mc.reference_energy(g, -0.5, True)["source"], "union_best_seen")

    def test_gap_nohit_null_and_spread_at_first_hit(self):
        result = {"trace": [{"seconds": 0., "energy": 0., "spread": 0.},
                             {"seconds": 2., "energy": -0.95, "spread": 0.25}], "best_energy": -0.95}
        mc.annotate_gap(result, -1.)
        self.assertEqual(result["time_to_gap"], 2.)
        self.assertEqual(result["spread_at_gap"], 0.25)
        mc.annotate_gap(result, -2.)
        self.assertFalse(result["gap_success"])
        self.assertIsNone(result["time_to_gap"])
        self.assertIsNone(result["spread_at_gap"])

    def test_equal_time_uses_latest_checkpoint_not_future_improvement(self):
        gnn = {"seconds": 2., "trace": [{"seconds": 2., "energy": -1., "spread": 0.1}]}
        met = {"seconds": 3., "trace": [{"seconds": 0., "energy": 1., "spread": 0.},
                                        {"seconds": 1., "energy": 0., "spread": 0.2},
                                        {"seconds": 3., "energy": -2., "spread": 0.4}]}
        result = mc.equal_time(gnn, met)
        self.assertEqual(result["metropolis_energy"], 0.)
        self.assertEqual(result["metropolis_checkpoint_seconds"], 1.)

    def test_runtime_exact_steps_and_timing_repeats(self):
        net = Toy()
        result = runtime.time_gnn(net, ev.settings({"steps": 10}), graph(), starts=3)
        self.assertEqual(net.calls, 5*3*10)
        self.assertEqual(result["seconds"], min(result["repeat_seconds"]))

    def test_runtime_cohort_checkpoints_threads_and_energy_train_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out.json"
            with patch.object(runtime, "load_graphs", return_value=[graph()]), \
                 patch.object(runtime, "load_experiment", return_value=(Toy(), ev.settings({"steps": 10}))) as load:
                runtime.main(["--cohorts", "n0086,n0738", "--checkpoints", "L1.pt", "L4.pt", "--n-graphs", "1",
                              "--starts", "1", "--device", "cpu", "--output", str(output)])
            self.assertEqual([c.args[0] for c in load.call_args_list], ["L1.pt", "L4.pt"])
            self.assertEqual(json.loads(output.read_text())["solver_threads"], 40)
            with patch.object(ev, "load_split", return_value=[graph()]) as load, \
                 patch.object(ev, "load_experiment", return_value=(Toy(), ev.settings({"steps": 1}))):
                ev.table_main("energy", ["--checkpoint", "new.pt", "--split", "train", "--n-graphs", "2500",
                                         "--device", "cpu", "--output", str(output)])
            self.assertEqual(load.call_args.args[0], "train")
            self.assertEqual(json.loads(output.read_text())["n_graphs_requested"], 2500)

    def test_default_supervised_checkpoint_and_output(self):
        name = "recurrent_label_vanilla"
        self.assertEqual(set(ev.PAPER_FOUR),
                         {"vanilla_label", "vanilla_energy", "recurrent_energy", name})
        with patch.object(ev, "load_split", return_value=[]), patch.object(ev, "evaluate_checkpoint", return_value={}), \
             patch.object(ev, "save_json") as save:
            ev.main(["--device", "cpu"], default_checkpoint="checkpoints/" + name + ".pt")
        self.assertEqual(save.call_args.args[0], "results/" + name + "_quality.json")

    def test_help_without_checkpoint_access(self):
        for main in (ev.main, init.main, perturb.main, flips.main, runtime.main, mc.main):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
                main(["--help"])
            self.assertEqual(raised.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
