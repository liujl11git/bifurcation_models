"""Training budgets and weight-only cross-level initialization."""
import sys
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch_geometric.data import Data

import train
import reproduce
from model import IsingGNN, PAPER_MODELS, load_checkpoint, save_checkpoint
from reproduce import scaling_workflows


def option(cmd, key):
    return cmd[cmd.index(key) + 1]


class TrainingPlanTests(unittest.TestCase):
    def test_all_main_defaults_are_1000(self):
        for kind in PAPER_MODELS:
            with self.subTest(kind=kind), patch.object(sys, "argv", ["train.py", "--model", kind]), \
                    patch.object(train, "train") as run:
                train.main()
                self.assertEqual(run.call_args.args[0]["epochs"], 1000)
                self.assertIsNone(run.call_args.args[7])
        self.assertEqual(len(PAPER_MODELS), 4)
        supervised = PAPER_MODELS["recurrent_label_vanilla"]
        self.assertEqual(supervised["learning_rate"], 1e-3)
        self.assertEqual(supervised["damping"], 1.0)
        self.assertEqual(supervised["gradient"], "phantom")
        self.assertEqual(supervised["initialization"], "zero")
        self.assertTrue(supervised["restore"])
        for key in set(supervised) - {"objective", "initialization"}:
            self.assertEqual(supervised[key], PAPER_MODELS["recurrent_energy"][key])

    def test_cli_accepts_same_model_warm_start(self):
        argv = ["train.py", "--model", "recurrent_energy", "--epochs", "300",
                "--warm-start", "checkpoints/L1/recurrent_energy.pt"]
        with patch.object(sys, "argv", argv), patch.object(train, "train") as run:
            train.main()
        self.assertEqual(run.call_args.args[0]["epochs"], 300)
        self.assertEqual(run.call_args.args[7], Path("checkpoints/L1/recurrent_energy.pt"))

    def test_four_chains_and_26_level_jobs(self):
        workflows = scaling_workflows()
        self.assertEqual([len(w) for w in workflows], [8, 8, 5, 5])
        self.assertEqual(sum(map(len, workflows)), 26)
        for workflow in workflows:
            kind = option(workflow[0], "--model")
            supervised = PAPER_MODELS[kind]["objective"] == "label"
            previous = "checkpoints/{}.pt".format(kind) if supervised else None
            for level, cmd in enumerate(workflow, 1):
                self.assertEqual(option(cmd, "--model"), kind)
                self.assertEqual(option(cmd, "--data-dir"), "data/L" + str(level))
                self.assertEqual(int(option(cmd, "--epochs")),
                                 200 if supervised or level >= 5 else 300)
                if previous is None:
                    self.assertNotIn("--warm-start", cmd)
                else:
                    self.assertEqual(option(cmd, "--warm-start"), previous)
                    self.assertNotIn("_last.pt", previous)
                self.assertNotIn("--lr", cmd)  # Keep the release learning rates.
                previous = option(cmd, "--output")

    def test_weight_transfer_and_fresh_optimizer(self):
        graph = Data(num_nodes=2, edge_index=torch.tensor([[0, 1], [1, 0]]),
                     edge_weight=-torch.ones(2, 1), y=torch.tensor([[1.], [-1.]]))
        for kind, source in [(k, k) for k in PAPER_MODELS]:
            with self.subTest(kind=kind, source=source), tempfile.TemporaryDirectory() as tmp:
                parent, output = Path(tmp) / "parent.pt", Path(tmp) / "next.pt"
                net = IsingGNN(hidden_dim=4)
                save_checkpoint(parent, net, dict(PAPER_MODELS[source], kind=source))

                def epoch(model, loader, config, device, optimizer=None):
                    for name, value in model.state_dict().items():
                        torch.testing.assert_close(value, net.state_dict()[name])
                    if optimizer is not None:
                        self.assertEqual(len(optimizer.state), 0)
                    return 0.5, 0.0

                config = dict(PAPER_MODELS[kind], kind=kind, epochs=1)
                with patch.object(train, "load_split", return_value=[graph]), \
                        patch.object(train, "run_epoch", side_effect=epoch):
                    train.train(config, output, hidden_dim=4, warm_start=parent)
                _, payload = load_checkpoint(output)
                self.assertEqual(payload["config"]["warm_start"], str(parent))
                self.assertEqual(payload["config"]["kind"], kind)

    def test_rejects_cross_objective_warm_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "energy.pt"
            save_checkpoint(parent, IsingGNN(hidden_dim=4),
                            dict(PAPER_MODELS["vanilla_energy"], kind="vanilla_energy"))
            graph = Data(num_nodes=2, edge_index=torch.tensor([[0, 1], [1, 0]]),
                         edge_weight=-torch.ones(2, 1), y=torch.ones(2, 1))
            with patch.object(train, "load_split", return_value=[graph]), \
                    self.assertRaisesRegex(ValueError, "model kind"):
                train.train(dict(PAPER_MODELS["recurrent_label_vanilla"], kind="recurrent_label_vanilla", epochs=1),
                            Path(tmp) / "next.pt", hidden_dim=4, warm_start=parent)

    def test_runner_uses_only_four_main_models_and_prepares_data(self):
        commands = []
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(reproduce, "ROOT", Path(tmp)), \
                patch.object(reproduce.os, "chdir"), \
                patch.object(sys, "argv", ["reproduce.py", "all", "--dry-run"]), \
                patch("builtins.print", side_effect=lambda text, **kw: commands.append(text)):
            reproduce.main()
        commands = [shlex.split(c) for c in commands]
        self.assertEqual(commands[0][1], "generate_data.py")
        self.assertIn("--runtime-cohorts", commands[0])
        self.assertEqual(commands[1][1], "label_data.py")
        self.assertIn("--pool", commands[1])
        main_training = [c for c in commands if c[1] == "train.py" and "--data-dir" not in c]
        self.assertEqual([option(c, "--model") for c in main_training], list(PAPER_MODELS))
        root = Path(train.__file__).parent
        for cmd in commands:
            self.assertTrue((root / cmd[1]).is_file(), cmd)
            if "--model" in cmd:
                self.assertIn(option(cmd, "--model"), PAPER_MODELS)

    def test_evaluate_only_does_not_generate_or_train(self):
        commands = []
        with patch.object(reproduce.os, "chdir"), \
                patch.object(sys, "argv", ["reproduce.py", "all", "--stage", "evaluate", "--dry-run"]), \
                patch("builtins.print", side_effect=lambda text, **kw: commands.append(text)):
            reproduce.main()
        scripts = [shlex.split(c)[1] for c in commands]
        self.assertFalse(any(s in {"generate_data.py", "label_data.py"} or s.startswith("train") for s in scripts))


if __name__ == "__main__":
    unittest.main()
