import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from allen_cahn.adam import Adam
from allen_cahn.data import loaders
from allen_cahn.evaluation import learned, pure_imex, state_metrics
from allen_cahn.imex import make_wavenumbers, residual_l2, solve_with_fallback
from allen_cahn.io import PAPER, begin_run, training_config
from allen_cahn.metrics import cluster_count, pairwise_rmse_mean, summarize_numeric
from allen_cahn.model import RecurrentFNO
from allen_cahn.training import allen_cahn_energy_loss, allen_cahn_residual_l2, diversity_score


class NumericalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(0)

    def test_paper_forcing_seeds(self):
        self.assertEqual(PAPER["data_seeds"], {"64": 12100, "96": 9100, "128": 10100})

    def test_constant_solution(self):
        u = torch.ones(2, 16, 16)
        f, eps = torch.zeros_like(u), torch.full((2,), 0.01)
        self.assertEqual(allen_cahn_energy_loss(u, f, eps, 2 * math.pi)[0].item(), 0)
        self.assertEqual(allen_cahn_residual_l2(u, f, eps, 2 * math.pi)[0].item(), 0)

    def test_residual_matches_numpy(self):
        u = torch.randn(2, 16, 16, dtype=torch.float64)
        f = torch.randn_like(u) * 0.1
        eps = torch.tensor([0.01, 0.01], dtype=torch.float64)
        _, torch_res = allen_cahn_residual_l2(u, f, eps, 2 * math.pi)
        _, _, k2 = make_wavenumbers(16, 2 * math.pi)
        np.testing.assert_allclose(
            torch_res.numpy(),
            [residual_l2(a.numpy(), b.numpy(), 0.01, k2) for a, b in zip(u, f)],
            rtol=1e-8,
        )

    def test_clusters_and_diversity(self):
        states = np.array([np.zeros((2, 2)), np.ones((2, 2)), np.ones((2, 2))], dtype=np.float32)
        self.assertEqual(cluster_count(states, 1.0), 2)  # Strict < threshold.
        self.assertEqual(cluster_count(states, 1.001), 1)
        self.assertAlmostEqual(pairwise_rmse_mean(states), 2 / 3)
        self.assertEqual(pairwise_rmse_mean(states[:1]), 0)
        self.assertAlmostEqual(diversity_score(torch.from_numpy(states), 3).item(), 2 / 3)
        with self.assertRaises(ValueError):
            state_metrics(np.full((1, 2, 2, 2), np.nan), 0.8)

    def test_best_over_time_aggregation(self):
        mse = np.array([[[4.0, 2.0, 3.0], [3.0, 6.0, 1.0]]])
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "curves.npz"
            np.savez(file, residual_mse=mse, energy=-mse)
            self.assertEqual(summarize_numeric(file), (1.5, 0.5, -5.0, 1.0))

    def test_imex_fixed_point_and_metadata(self):
        kx, ky, k2 = make_wavenumbers(8, 2 * math.pi)
        u, info = solve_with_fallback(
            np.ones((8, 8)),
            np.zeros((8, 8)),
            0.01,
            kx,
            ky,
            k2,
            dt_schedule=[0.6, 0.3],
            max_steps=5,
            tol=1e-7,
        )
        np.testing.assert_array_equal(u, 1.0)
        self.assertTrue(info["converged"])
        self.assertEqual(info["steps"], 0)

    def test_grf_and_unrolling(self):
        model = RecurrentFNO(width=4, modes=3)
        x = torch.randn(2, 16, 16, 1)
        torch.manual_seed(1)
        a = model.sample_state(x[..., 0])
        torch.manual_seed(1)
        b = model.sample_state(x[..., 0])
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertLess(a.mean((-2, -1)).abs().max().item(), 1e-6)
        cond = model.conditioning(x)
        y = model.step(model.step(a, cond), cond)
        torch.testing.assert_close(model(x, latent_init=a, iters=2).squeeze(-1), y)
        y.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_equilibrium_backward_cpu(self):
        model = RecurrentFNO(width=2, modes=2, solver_steps=4)
        x = torch.zeros(1, 8, 8, 1)
        model(x).square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertIn("backward_nstep", model.consume_deq_debug_stats())

    def test_complex_adam(self):
        p = torch.nn.Parameter(torch.tensor([1 + 2j], dtype=torch.cfloat))
        opt = Adam([p], lr=0.1)
        p.grad = torch.tensor([3 + 4j])
        opt.step()
        torch.testing.assert_close(p, torch.tensor([0.94 + 1.92j]))

    def test_no_output_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            begin_run(output, {"seed": 0})
            with self.assertRaises(FileExistsError):
                begin_run(output, {"seed": 1})

    def test_small_evaluation_shapes(self):
        model = RecurrentFNO(width=4, modes=3).eval()
        raw = dict(
            forcing_train=np.zeros((2, 16, 16), np.float32),
            forcing_test=np.zeros((1, 16, 16), np.float32),
            eps_test=np.array([0.01], np.float32),
        )
        bank = np.zeros((1, 2, 16, 16), np.float32)
        for result in (learned(model, raw, bank, 2, 1, "cpu"), pure_imex(raw, bank, 2)):
            self.assertEqual(result["energy"].shape, (1, 2, 3))
            self.assertTrue(np.isfinite(result["residual_mse"]).all())

    def test_missing_supervised_labels_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "data.npz"
            np.savez(
                file,
                forcing_train=np.zeros((4, 64, 64)),
                forcing_test=np.zeros((2, 64, 64)),
                eps_train=np.full(4, 0.01),
                eps_test=np.full(2, 0.01),
            )
            with self.assertRaises(ValueError):
                loaders(training_config("supervised"), file)


if __name__ == "__main__":
    unittest.main()
