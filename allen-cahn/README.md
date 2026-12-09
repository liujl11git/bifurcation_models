# Bifurcation Models: Allen-Cahn

Minimal reproduction code for the **Allen-Cahn results in `neurips_final.pdf`**:
Table 4, Tables 14-17 (Allen-Cahn entries), and Figures 4 and 6.
Only the periodic problem with epsilon=0.01 is included. There is one recurrent
FNO architecture, supervised/energy-diversity training, and the BPTT/equilibrium
training-rule comparison. No Ising, POL, other PDEs, alternative boundaries,
unused model variants, pilot sweeps, W&B, or machine-specific schedulers.

## Install

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m allen_cahn --help
```

Validated with Python 3.9, PyTorch 2.8.0+cu128, NumPy 2.0.2,
OmegaConf 2.3.0, Matplotlib 3.9.4, and NVIDIA Quadro RTX 6000.
Install the appropriate PyTorch CUDA build for your machine before installing
this package. CPU runs work, but full training/evaluation should use a GPU.
Set `OMP_NUM_THREADS=2` for small tests or multi-process IMEX jobs.

## Reproduce

- **Existing paper artifacts:** import the original archive, then recompute the
  tables and Figure 6 directly from its raw arrays. This does not retrain models.
- **From scratch:** generate forcing fields and supervised labels, train the
  paper presets, then run evaluation and reporting.

Both routes, including complete commands for every table, are in
[REPRODUCE.md](REPRODUCE.md). All actual training configurations and lambda
schedules are in [allen_cahn/paper.json](allen_cahn/paper.json). The 0.9 row
intentionally uses the manually selected training seed 1.

Read [REPRODUCIBILITY.md](REPRODUCIBILITY.md) before interpreting reproduction
differences. In particular, the saved implementation uses 512 training samples,
not the 1000 stated in the PDF, and constant learning rate 0.001. These behaviors
are preserved rather than silently changed during cleanup.

## Layout

```text
allen_cahn/
  model.py                 One shared recurrent FNO
  training.py, stability.py Paper training rules
  physics.py, adam.py       Original numerical conventions
  forcing.py, data.py       Dataset generation/loading
  label_solver.py, imex.py  Supervised labels and numerical refinement
  evaluation.py, grf.py     Saved trajectories and initialization bank
  metrics.py, report.py     Raw metrics -> Markdown/CSV/JSON tables
  plotting.py              Paper figures
  cli.py, io.py             Commands and reproducibility records
  paper.json               Only paper-used configurations
  artifacts.json           Original artifact paths and checkpoint checksums
tests/                     Numerical and safety tests
```

Generated data, checkpoints, logs, and figures are ignored by Git. No large
research artifacts are committed. Commands require a **new output directory**
and refuse to overwrite one. Every experiment records its resolved settings,
input checksums, Git revision/diff, command, software versions, and hardware.
The `--smoke` flag creates a small plumbing test, not a paper result.

The research workspace is not needed to run from scratch. It is needed only for
the optional import route; checkpoints and datasets are not bundled or hosted
by this repository.
