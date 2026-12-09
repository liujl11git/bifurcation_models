# Reproduction Commands

Run from the repository root after installation. Commands below use a single
GPU unless explicitly assigned otherwise. The full experiment suite is costly;
none of these long jobs runs automatically on installation.

## A. Exact Tables From the Existing Archive

```bash
python -m allen_cahn import --source /path/to/original/Allen-Cahn-FNO --output artifacts/paper
python -m allen_cahn report --input artifacts/paper --output results/paper_reports --table all
```

Import validates the 23 paper checkpoint hashes and records checksums for all
129 selected artifacts. By default it creates symlinks; source files are only
read, never modified. Add `--copy` to make a self-contained artifact directory
before moving/sharing it. This directory is deliberately not tracked by Git.

Reports include Table 4, Table 14, Table 15, Allen-Cahn rows of Table 16, Table 17,
all 201 saved hybrid/IMEX convergence iterations, and `figure6.png`.
Tables are emitted as Markdown, CSV, and full-precision JSON. To rebuild only
one table, use `--table 4` (or 14, 15, 16, 17) with a new output directory.

For Figure 4's shared-initialization visualization:

```bash
python -m allen_cahn figure4 --data artifacts/paper/data/n64.npz \
  --energy-checkpoint artifacts/paper/models/energy/best_model.pth \
  --diversity-checkpoint artifacts/paper/models/p12/best_model.pth \
  --instance 0 --output results/figure4
```

This recreates the experiment and records all plotted fields. The original
Figure 4 plotting script/selected initial-state bank was not located; this is
not a claim of pixel-identical regeneration of the PDF panel.

## B. Generate Data and Train

The following commands use only this release, not the research archive.

```bash
for n in 64 96 128; do
  python -m allen_cahn data --resolution "$n" --output "data/n$n"
  OMP_NUM_THREADS=1 python -m allen_cahn labels \
    --data "data/n$n/ac_grf_forcing_dataset.npz" --workers 8 --output "data/labels-n$n"
done
```

The forcing generator creates 10000 training-bank fields followed by 1000 test
fields; do not shorten that bank, because its size determines the test RNG
stream. The original forcing-data seeds are 12100 at n64, 9100 at n96, and
10100 at n128, as configured in `paper.json`. These are distinct from the
model-training seeds. Training uses indices 0:512 and validation 512:1512.
Label generation retains the original 2000/1000 collection sizes, but generates only the GRF
labels actually used in the paper, not the unused zero-initialized labels.
Inspect `diagnostics.json` for label convergence failures.

Table 4 models, including the supervised baseline:

```bash
for model in energy p05 p06 p07 p08 p09 p10 p11 p12 p20 p25 p30 supervised; do
  python -m allen_cahn train --preset "$model" \
    --data data/n64/ac_grf_forcing_dataset.npz --labels data/labels-n64/labels.npz \
    --output "results/models/$model"
done
```

The labels argument is used only by the supervised preset. All seeds, schedules,
batch sizes, validation selection criteria, and training horizons come from
`paper.json`; there are no arbitrary model/hyperparameter overrides.
`p05` means lambda_init=0.5, `p20` means 2.0, etc.

Table 14 models:

```bash
for n in 96 128; do
  for model in energy p05 p12 p20 supervised; do
    python -m allen_cahn train --preset "n${n}_$model" \
      --data "data/n$n/ac_grf_forcing_dataset.npz" --labels "data/labels-n$n/labels.npz" \
      --output "results/models/n${n}_$model"
  done
done
```

To reuse paper checkpoints instead of retraining, replace
`results/models/.../best_model.pth` below with `artifacts/paper/models/.../best_model.pth`.

## C. Evaluate Tables 4 and 14

Table 4 evaluates 1000 instances, 20 trajectories, and 50 steps, then refines
the raw final states for the refined-diversity column:

```bash
for model in energy p05 p06 p07 p08 p09 p10 p11 p12 p20 p25 p30 supervised; do
  python -m allen_cahn evaluate --preset "$model" \
    --data data/n64/ac_grf_forcing_dataset.npz \
    --checkpoint "results/models/$model/best_model.pth" --output "results/table4/$model"
  OMP_NUM_THREADS=1 python -m allen_cahn refine \
    --data data/n64/ac_grf_forcing_dataset.npz --states "results/table4/$model/states.npz" \
    --workers 8 --output "results/table4/$model/refinement"
done

python -m allen_cahn imex --data data/n64/ac_grf_forcing_dataset.npz \
  --bank results/table4/p20/z0.npz --output results/table4/imex
OMP_NUM_THREADS=1 python -m allen_cahn refine --data data/n64/ac_grf_forcing_dataset.npz \
  --states results/table4/p20/z0.npz --workers 8 --output results/table4/imex/refinement

python -m allen_cahn report --input results --table 4 --output results/table4_report
```

IMEX is run from the same physical initial states as the p20 raw-state
evaluation. Refinement uses tolerance 1e-7, up to 30000 steps **per retry**, and
dt=[0.6,0.3,0.2,0.1,0.05]. It can be much slower than learned inference. Its
convergence flags, retry counts, steps, residuals, and energies are retained;
nonconverged outputs must not be described as fully converged solutions.
For the pure-IMEX refined-diversity column, start directly from the shared
initial bank as in the original experiment, not from its step-50 states.

Table 14 does not require refinement:

```bash
for n in 96 128; do
  for model in energy p05 p12 p20 supervised; do
    python -m allen_cahn evaluate --preset "n${n}_$model" \
      --data "data/n$n/ac_grf_forcing_dataset.npz" \
      --checkpoint "results/models/n${n}_$model/best_model.pth" \
      --output "results/table14/n${n}_$model"
  done
done
python -m allen_cahn report --input results --table 14 --output results/table14_report
```

## D. Appendix Experiments

Table 15 varies only alpha=1,2,3,4 for lambda_init=1.2, with scale=0.5, ell=8,
1000 instances, 20 trajectories, and 50 learned steps. No IMEX is used.

```bash
python -m allen_cahn alpha --data data/n64/ac_grf_forcing_dataset.npz \
  --checkpoint results/models/p12/best_model.pth --output results/table15
python -m allen_cahn report --input results --table 15 --output results/table15_report
```

Table 16 uses the paper's single-seed, 30-epoch stress comparison. Run sequentially
as below, or launch the commands in separate terminals with different devices.

```bash
python -m allen_cahn stability --mode bptt --data data/n64/ac_grf_forcing_dataset.npz \
  --device cuda:0 --output results/table16/bptt
python -m allen_cahn stability --mode equilibrium --data data/n64/ac_grf_forcing_dataset.npz \
  --device cuda:1 --output results/table16/equilibrium
python -m allen_cahn report --input results --table 16 --output results/table16_report
```

Figure 6 and Table 17 use a separate shared NumPy GRF bank: 100 instances,
5 trajectories, 200 steps. Each command saves the initial bank and all
learned/IMEX/hybrid curves. The hybrid switches at update RMSE<=0.01 or step 50.

```bash
for model in energy p10 p11 p12; do
  python -m allen_cahn convergence --data data/n64/ac_grf_forcing_dataset.npz \
    --checkpoint "results/models/$model/best_model.pth" --output "results/convergence/$model"
done
python -m allen_cahn report --input results --table 17 --output results/table17_report
python -m allen_cahn report --input results --table all --output results/all_paper_reports
```

The published Table 17 uses the **original estimated** per-step costs, not the
new machine's elapsed times. New runs also record measured iteration costs;
do not label the estimated column as a new wall-clock benchmark.

## Quick Checks

```bash
python -m unittest discover -s tests -v
python -m allen_cahn train --preset energy --data data/n64/ac_grf_forcing_dataset.npz \
  --smoke --output results/smoke-training
python -m allen_cahn evaluate --preset p12 --data data/n64/ac_grf_forcing_dataset.npz \
  --checkpoint results/models/p12/best_model.pth --smoke --output results/smoke-evaluation
```

Use a fresh output path for each invocation. `--smoke` must not be used for
publication tables. Do not compare reduced tests against full-bank paper values.
