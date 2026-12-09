"""Configuration, provenance, and non-overwriting output directories."""

import hashlib
import json
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

PACKAGE = Path(__file__).resolve().parent
PAPER = json.loads((PACKAGE / "paper.json").read_text())


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n")


def begin_run(output, config, inputs=()):
    output = Path(output)
    for path in inputs:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "config.json", config)

    def git(*args):
        run = subprocess.run(["git", *args], cwd=PACKAGE, capture_output=True, text=True)
        return run.stdout.strip() if run.returncode == 0 else None

    save_json(
        output / "provenance.json",
        {
            "utc_start": datetime.now(timezone.utc).isoformat(),
            "command": sys.argv,
            "git_commit": git("rev-parse", "HEAD"),
            "git_status": git("status", "--short"),
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "inputs": {str(Path(p).resolve()): sha256(p) for p in inputs},
        },
    )
    (output / "git.diff").write_text(git("diff", "HEAD") or "")
    return output


def training_config(preset):
    cfg = {**PAPER["common"], **PAPER["models"][preset]}
    # Compatibility fields used by the unchanged stability experiment.
    cfg.update(
        boundary_condition="periodic",
        dirichlet_bc_value=1.0,
        train_latent_init_mode="grf",
        eval_latent_init_mode="grf",
        deq_eps=1e-4,
    )
    return OmegaConf.create(cfg)
