# Ising Experiments

Run all commands below from this directory.

## Installation

Python 3.8, PyTorch 2.4.1, PyG 2.6.1, and CUDA 12.1 were used. Install the
appropriate PyTorch build for your GPU, then:

```bash
pip install -r requirements.txt
pip install gurobipy==11.0.3
python -m unittest discover -s tests -v
```

Data labeling and solver timing require a working Gurobi license. To include
licensed solver tests, set `RUN_GUROBI_TESTS=1`. Neural scripts accept
`--device cpu` or `--device cuda:0`.

## Run Everything

```bash
python reproduce.py all --devices cuda:0,cuda:1,cuda:2,cuda:3
```

This generates data, obtains labels and reference pools, trains the main models,
and runs the appendix experiments. One workflow runs per listed GPU. Timing
runs execute sequentially; use an otherwise idle machine. To inspect commands:

```bash
python reproduce.py all --devices cuda:0,cuda:1,cuda:2,cuda:3 --dry-run
```

The runner records commands and start/end times in `../command_history.txt`.
Checkpoints go to `checkpoints/`, logs/results to `results/`. Failures stop the
runner. Re-running a training group starts its training jobs afresh; existing
data files and labels are preserved.

To run the main experiments first:

```bash
python reproduce.py data
python reproduce.py main --devices cuda:0,cuda:1,cuda:2,cuda:3
```

Other groups are `baselines`, `robustness`, `scaling`, `gradients`, and `timing`.
They require the corresponding main or level-specific checkpoints. Use
`--stage train` or `--stage evaluate` to run only that part of a group.

## Data

The code package contains no datasets. The generator creates 2,500 training and
500 test graphs per level, using seed 0 and separate streams for each level and
split. Graphs are open triangular lattices with independent undirected
couplings `J ~ -Uniform(0.5,1.5)`; each edge is stored in both directions.
There are no random node features. Node positions are used only for plotting.

The requested size is sampled uniformly from the following inclusive ranges.
The lattice is `triangular_lattice_graph(side, side)`, where
`side = max(2, floor(sqrt(requested_size))-1)`; actual node counts are smaller.
Compact graphs contain 6-55 nodes.

| Level | Requested size |
|---|---|
| compact | 10-100 |
| L1 | 121-225 |
| L2 | 256-484 |
| L3 | 529-1024 |
| L4 | 1089-1936 |
| L5 | 1936-3968 |
| L6 | 3969-7920 |
| L7 | 7921-15875 |
| L8 | 15876-32040 |

Individual generation and labeling commands:

```bash
python generate_data.py --levels compact --runtime-cohorts
python label_data.py --levels compact --pool --workers 20
python generate_data.py --levels L1,L2,L3,L4,L5,L6,L7,L8
python label_data.py --levels L1,L2,L3,L4,L5 --workers 20
```

Files are `data/tri_af_{train,test}.npz` and
`data/Lk/tri_af_{train,test}.npz`. Runtime cohorts contain ten independently
generated graphs each at L1/L4/L6/L8, saved as `scaling_n0086.npz`,
`scaling_n0738.npz`, `scaling_n3037.npz`, and `scaling_n12000x.npz`.
Generation skips existing files unless `--overwrite` is supplied.

Each label solve uses one thread, a 60-second limit, and zero MIP gap tolerance.
Incumbents, objective bounds, gaps, and solver status are saved; a timeout is
not treated as proof of optimality. Compact pools use PoolSearchMode=2,
PoolSolutions=200, PoolGap=0.05, followed by greedy symmetry-adjusted Hamming
separation of at least 0.05, keeping at most 64 representatives. Supervised
scaling runs use L1-L5 only.

## Model and Training

`model.py` implements a shared scalar-spin update `s_next = g(s, G)`:

- Node encoder: `1 -> 64 -> 64`, ReLU and LayerNorm.
- Edge encoder: `1 -> 64 -> 1`, ReLU.
- Three weighted `GraphConv(64,64)` layers with sum aggregation and ReLU.
- Readout: `64 -> 64 -> 1`, ReLU, followed by `tanh(s + readout)`.

There are 33,602 parameters; the four-output baseline has 33,797. Recurrence
shares weights and acts directly on physical spins. The one-shot models make
one call with constant-zero input. Recurrent models make exactly ten updates.
Random starts are `s0 = xi + 2*sign_graph`: independent standard-normal noise
per node and one equiprobable mixture sign per graph.

| Model ID | Loss | Initial state/input | Gradient | Epochs |
|---|---|---|---|---:|
| `vanilla_label` | Single-label MSE | Zero input | Backpropagation | 1,000 |
| `vanilla_energy` | Physical objective | Zero input | Backpropagation | 1,000 |
| `recurrent_energy` | Physical objective | Random | Phantom | 1,000 |
| `recurrent_label_vanilla` | Single-label MSE | Zero state | Phantom | 1,000 |

All four use Adam LR 1e-3, batch size 32, width 64, seed 0, damping 1, no
curriculum, and no weight decay. Phantom gradients detach the first nine
updates and differentiate the final update. Training samples one start per
graph. Supervised recurrence uses a fixed start to predict one selected label;
`--initialization random` enables the random-start ablation.

The physical training loss is
`[-0.5*sum_directed(J_ij*s_i*s_j) + sum_i(s_i^2-1)^2] / number_of_nodes`.
It uses the original couplings, not learned edge weights. MSE compares against
one Gurobi label without sign matching. Training losses weight nodes equally
within a batch. Checkpoints minimize training loss; test loss is diagnostic.
If training loss exceeds twice a positive best loss or half a negative best
loss, training restores the best weights and halves LR, retaining Adam moments.
Best checkpoints, final `_last.pt` checkpoints, and per-epoch `.jsonl` logs are saved.

```bash
python train.py --model recurrent_energy --device cuda:0
python train_supervised_vanilla.py --device cuda:1
python evaluate_supervised_vanilla.py --device cuda:0
```

Scaling uses four independent chains and transfers only best-checkpoint weights;
Adam is reset at each level. Energy models train for 300 epochs at L1-L4 and
200 at L5-L8, starting L1 from scratch. Both supervised models train for 200
epochs at L1-L5, starting L1 from their own compact checkpoint. Each subsequent
level uses the preceding level's checkpoint of the same model.

Four-head baselines use graphs with at least four available reference labels:
canonical ordering, random ordering, Hungarian MSE matching, or energy training.
They use Adam 1e-3 for 1,500 epochs. POL uses the shared GNN, the same coherent
prior for lambda in {0,0.1,1,10}, four particles, five detached training
transitions, Adam 1e-4, weight decay 1e-6, and 200 epochs. It selects by rounded
energy on the first 200 training graphs every 20 epochs and tests at ten updates.
The gradient comparison uses three seeds, 60 epochs, ten forward updates, and
phantom or equilibrium-style backward Jacobi iterations (maximum 25, RMS
tolerance 1e-5).

## Evaluation Commands

| Experiment | Command | Output under `results/` |
|---|---|---|
| Table 2 energy | `python eval_energy.py` | `table2_energy.json` |
| Table 2 diversity | `python eval_diversity.py` | `table2_diversity.json` |
| Figures 3/5 | `python plot_results.py --device cuda:0` | `fig3_solutions.png`, `fig5_num_sols_hist.pdf` |
| Recall with 50 starts | `python eval_diversity.py --checkpoint checkpoints/recurrent_energy.pt --starts 50 --output results/recall_k50.json` | `recall_k50.json` |
| Table 3 perturbation | `python eval_perturbation.py` | `table3_perturbation.json` |
| Tables 5/6 scaling | `python reproduce.py scaling --devices cuda:0,cuda:1,cuda:2,cuda:3` | `table5_datasets.json`, `scaling/` |
| Table 7 initialization | `python eval_init_sensitivity.py` | `table7_init.json` |
| Tables 8/9 baselines | `python reproduce.py baselines --devices cuda:0,cuda:1,cuda:2,cuda:3` | `table8_multihead.json`, `table9_pol.json` |
| Tables 10/11 spin flips | `python eval_spin_flips.py` | `table10_11_spin_flips.json` |
| Tables 12/13 timing | `python reproduce.py timing --devices cuda:0` | `table12_L*.json`, `table13_runtime.json` |
| Table 16 gradients | `python reproduce.py gradients --devices cuda:0` | Aggregate at `../checkpoints/gradient_rules/aggregate.json` relative to `results/` |

Default model lists use the four recipes above. Noise comparisons use recurrent
energy and `recurrent_label_vanilla`. Individual scripts accept `--help`.

## Metrics and Noise Protocol

- **Energy:** round terminal spins to +/-1 (zero maps to +1), then compute
  physical energy per node without double-well loss or local-search polishing.
  Table 2 averages three starts per graph over 500 test graphs.
- **#Sols:** distinct rounded states modulo global sign flip, among 20 outputs
  on the first 200 test graphs. No energy or convergence filtering is applied.
- **Spread:** mean pairwise `min(Hamming(s,r), Hamming(s,-r))/N`, including
  duplicates. The range is [0,0.5].
- **Recall@10%:** reference-pool fraction matched within strictly less than
  0.1 symmetry-adjusted Hamming distance. This is a distance threshold, not
  a 10% energy-gap threshold or recall over the full optimal set.
- **Mean +/- std:** population statistics over graphs (`ddof=0`), not training
  seeds, except the explicitly three-seed gradient comparison.
- **Convergence:** the initialization diagnostic measures the first update with
  L2 spin residual <1e-4, capped at 200, reporting success rate and iterations
  among successes. Other evaluations retain their fixed horizons.
- **Persistent noise:** independently flip each physical spin before each of
  ten updates, then perform one extra noise-free update. This gives 11 updates,
  including two clean updates after the final flip. The same applies at p=0;
  there is no early stopping.
- **One-time noise:** run ten clean updates, flip spins once, then run ten clean
  recovery updates. Clean, persistent-noise, and recovered p=0 horizons are
  therefore 10, 11, and 20 updates. JSON records the protocol and update counts.
- **Timing:** synchronized wall-clock measurements. GNN timing uses 20 serial
  starts and excludes graph transfer, initial sampling, and energy calculation.
  Solver timing includes model construction; optimize-only time is also saved.
- **Metropolis:** 20 chains, beta=2, matched rounded initial states, no polishing.
  A sweep proposes one flip per node. Budgets are 500/200/50 sweeps for L1-L3 /
  L4-L5 / L6-L8. Relative gap is `(E-E_ref)/abs(E_ref)`. Without certified labels,
  the runner uses and explicitly marks the union-best-observed reference.

## Resource Estimates

On a 24-GB Quadro RTX 6000, compact training takes roughly 17-25 minutes per
one-shot model and 27-40 minutes per recurrent model; evaluation is additional.
Larger levels require substantially longer. At 20 workers, the 60-second
labeling cap for 3,000 graphs gives a nominal 2.5-hour solver budget per level,
plus overhead. Four timing cohorts at a 300-second cap require up to about
3.3 hours of serial solver time. Actual times depend on hardware and solver.
