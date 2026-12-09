"""New physical-spin robustness measurements for Tables 10 and 11.

Persistent: independently negate physical spins BEFORE each of T updates, then
apply one additional noise-free update before measurement (T+1 updates total).
One-time: negate the clean T-step physical state, then apply exactly ten
noise-free recovery updates. Magnitudes are retained; no latent projection or
early stopping. Defaults compare energy training with zero-init vanilla supervision.
All p values, including p=0, use the same protocol. Both graph-mean and pooled
trajectory population std are reported, never a copied Table 2 baseline.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import model
from data import load_split
from evaluate import (NEW_MEASUREMENTS, add_common_arguments, load_experiment, make_generator,
                      make_initial, positive_int, save_json, summary)
from metrics import ising_energy, round_spins

MODELS = ("recurrent_energy", "recurrent_label_vanilla")
P_PERSISTENT = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
P_ONE_TIME = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


def flip_spins(spins, probability, generator):
    if not 0 <= probability <= 1:
        raise ValueError("flip probability must lie in [0, 1]")
    mask = torch.rand(spins.shape, device=spins.device, generator=generator) < probability
    return torch.where(mask, -spins, spins)


@torch.no_grad()
def persistent_state(net, graph, s0, steps, damping, probability, generator):
    """T pre-update flips, then one extra clean update; also used at p=0."""
    state = s0.clone()
    for _ in range(steps):
        state = flip_spins(state, probability, generator)
        state = model.step(net, state, graph, damping=damping)
    return model.step(net, state, graph, damping=damping)


@torch.no_grad()
def recovery_states(net, graph, clean, probability, generator, steps=10, damping=1.0):
    perturbed = flip_spins(clean, probability, generator)
    recovered = perturbed.clone()
    for _ in range(steps):
        recovered = model.step(net, recovered, graph, damping=damping)
    return perturbed, recovered


@torch.no_grad()
def run_graph(net, config, graph, graph_index, probability, starts=20, device="cpu", recovery_steps=10, seed=0):
    g = graph.clone().to(device)
    out = {"clean": [], "persistent": [], "perturbed": [], "recovered": []}
    for j in range(starts):
        s0 = make_initial(g, config, seed, graph_index, j)
        clean = model.rollout(net, g, s0=s0, steps=config["steps"],
                              damping=config["damping"], gradient=config["gradient"])
        persistent = persistent_state(net, g, s0, config["steps"], config["damping"], probability,
                                      make_generator(device, seed, graph_index, j, stream=2))
        perturbed, recovered = recovery_states(
            net, g, clean, probability, make_generator(device, seed, graph_index, j, stream=3),
            recovery_steps, config["damping"])
        for key, state in (("clean", clean), ("persistent", persistent),
                           ("perturbed", perturbed), ("recovered", recovered)):
            spins = round_spins(state.cpu().numpy().reshape(-1))
            out[key].append(float(ising_energy(spins, graph) / graph.num_nodes))
    return out


def aggregate(rows, key):
    values = np.asarray([row[key] for row in rows])
    return {"graph_means": summary(values.mean(axis=1)), "trajectories": summary(values.reshape(-1)),
            "per_graph_mean": values.mean(axis=1).tolist()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, checkpoint=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--probabilities", help="comma-separated override for both experiments, e.g. 0,0.1")
    parser.add_argument("--steps", type=positive_int, default=10)
    parser.add_argument("--recovery-steps", type=positive_int, default=10)
    parser.add_argument("--output", default="results/table10_11_spin_flips.json")
    args = parser.parse_args(argv)
    persistent_ps, one_time_ps = P_PERSISTENT, P_ONE_TIME
    if args.probabilities:
        try:
            persistent_ps = one_time_ps = tuple(float(p) for p in args.probabilities.split(","))
        except ValueError:
            parser.error("--probabilities must be comma-separated numbers")
        if any(not 0 <= p <= 1 for p in persistent_ps):
            parser.error("probabilities must lie in [0, 1]")
    graphs = load_split("test", data_dir=args.data_dir)[:args.n_graphs]
    paths = [(Path(args.checkpoint).stem, args.checkpoint)] if args.checkpoint else [
        (name, args.checkpoint_dir / (name + ".pt")) for name in MODELS]
    results = {}
    for name, path in paths:
        net, cfg = load_experiment(path, args.device, steps=args.steps)
        rows = {}
        for probability in sorted(set(persistent_ps) | set(one_time_ps)):
            values = [run_graph(net, cfg, graph, i, probability, args.starts, args.device,
                                args.recovery_steps, args.seed) for i, graph in enumerate(graphs)]
            keys = ["clean"]
            if probability in persistent_ps:
                keys.append("persistent")
            if probability in one_time_ps:
                keys.extend(("perturbed", "recovered"))
            rows[str(probability)] = {key: aggregate(values, key) for key in keys}
            print(name, probability, {key: rows[str(probability)][key]["graph_means"] for key in keys})
        results[name] = {"checkpoint": str(path), "config": cfg, "probabilities": rows}
    save_json(args.output, {"measurement_note": NEW_MEASUREMENTS, "models": results,
                           "seed": args.seed, "device": args.device, "starts": args.starts,
                           "data_dir": str(args.data_dir), "n_graphs_requested": args.n_graphs,
                           "n_graphs": len(graphs), "recovery_steps": args.recovery_steps,
                           "persistent_protocol": "physical_preupdate_flip_extra_clean_v1",
                           "persistent_order": "independent spin negation before every physical update, then one extra noise-free update",
                           "persistent_loop_updates": args.steps,
                           "persistent_extra_clean_updates": 1,
                           "persistent_total_updates": args.steps + 1,
                           "one_time_order": "clean final state, one flip, then noise-free recovery updates",
                           "std_convention": "ddof=0; graph_means vs pooled trajectories reported separately at every p",
                           "p_zero": "fresh measurement; clean uses T updates, persistent T+1, recovered T+recovery_steps, also at p=0"})


if __name__ == "__main__":
    main()
