"""Regenerate the paper's tables from raw numerical artifacts, not pasted values."""

import csv
import json

import numpy as np

from .evaluation import state_metrics
from .io import PAPER, begin_run, save_json
from .metrics import summarize_numeric


def number(value):
    mantissa, exponent = f"{value:.3e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def write_table(output, name, headers, rows, numeric):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    (output / f"{name}.md").write_text("\n".join(lines) + "\n")
    save_json(output / f"{name}.json", numeric)
    with (output / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(numeric[0]))
        writer.writeheader()
        writer.writerows(numeric)


def metric_table(root, output, resolution_table=False):
    rows, numeric = [], []
    models = list(PAPER["models"])
    if resolution_table:
        models = [name for name in models if name.startswith("n")]
        table = "table14"
    else:
        models = (
            ["supervised"]
            + [name for name in models if not name.startswith("n") and name != "supervised"]
            + ["imex"]
        )
        table = "table4"
    for model in models:
        path = root / table / model
        res, res_std, energy, energy_std = summarize_numeric(path / "trajectories.npz")
        n = PAPER["models"].get(model, {}).get("resolution", 64)
        threshold = PAPER["evaluation"]["cluster_thresholds"][str(n)]
        with np.load(path / "states.npz") as archive:
            state = state_metrics(archive["final_states"], threshold)
        count, count_std = float(state["num_solutions"].mean()), float(state["num_solutions"].std())
        item = dict(
            model=model,
            resolution=n,
            residual_mse=res,
            residual_mse_std=res_std,
            energy=energy,
            energy_std=energy_std,
            num_solutions=count,
            num_solutions_std=count_std,
        )
        row = [
            model,
            f"{number(res)} +/- {number(res_std)}",
            f"{number(energy)} +/- {number(energy_std)}",
            f"{count:.2f} +/- {count_std:.2f}",
        ]
        if not resolution_table:
            for key in ("diversity", "refined_diversity"):
                if key == "refined_diversity":
                    source = path / "refined.npz"
                    if not source.exists():
                        source = path / "refinement" / "refined.npz"
                    with np.load(source) as archive:
                        state = state_metrics(archive["final_states"], threshold)
                value, std = float(state["diversity"].mean()), float(state["diversity"].std())
                item[key], item[key + "_std"] = value, std
                row.append(f"{number(value)} +/- {number(std)}")
        rows.append(row)
        numeric.append(item)
        print(f"{table}: {model}", flush=True)
    headers = ["Model", "Test residual MSE", "Test energy", "# Sols"]
    if not resolution_table:
        headers += ["Diversity", "Refined diversity"]
    write_table(output, table, headers, rows, numeric)


def alpha_table(root, output):
    rows, numeric = [], []
    for alpha in range(1, 5):
        with np.load(root / "table15" / f"alpha{alpha}.npz") as archive:
            mse, energy = float(archive["residual_mse"].mean()), float(archive["energy"].mean())
            state = state_metrics(archive["final_states"], 0.8)
        count = float(state["num_solutions"].mean())
        rows.append([str(alpha), number(mse), number(energy), f"{count:.2f}"])
        numeric.append(dict(alpha=alpha, residual_mse=mse, energy=energy, num_solutions=count))
    write_table(output, "table15", ["Alpha", "Residual MSE", "Energy", "# Sols"], rows, numeric)


def stability_table(root, output):
    rows, numeric = [], []
    for mode in ("bptt", "equilibrium"):
        data = json.loads((root / "table16" / mode / "stability_summary.json").read_text())
        objective, gradient = data["test_total_loss"], data["epoch_grad_norm_max_max"]
        rows.append([mode, f"{objective:.4f}", number(gradient)])
        numeric.append(dict(mode=mode, test_objective=objective, peak_gradient=gradient))
    write_table(
        output, "table16_ac", ["Training rule", "Test objective", "Peak gradient"], rows, numeric
    )


def elapsed(switch, count):
    iteration = np.arange(count)[None, :]
    switch = switch.reshape(-1, 1)
    return (
        np.minimum(iteration, switch) * 0.0888838875
        + np.maximum(0, iteration - switch) * 0.416732205
    ).mean(0)


def convergence_table(root, output):
    rows, numeric = [], []
    for model in ("p10", "p11", "p12", "imex"):
        file = (
            root
            / "convergence"
            / (model if model != "imex" else "p12")
            / ("hybrid.npz" if model != "imex" else "imex.npz")
        )
        with np.load(file) as archive:
            energy = archive["energy"].reshape(-1, archive["energy"].shape[-1]).mean(0)
            mse = archive["residual_mse"].reshape(-1, archive["residual_mse"].shape[-1]).mean(0)
            time = (
                elapsed(archive["switch_step"], len(energy))
                if model != "imex"
                else np.arange(len(energy)) * 0.416732205
            )
        row = [model]
        for budget in (10, 20, 50):
            index = np.flatnonzero(time <= budget)[-1]
            row.append(f"{number(mse[index])} / {energy[index]:.4f}")
            numeric.append(
                dict(
                    model=model,
                    estimated_budget=budget,
                    iteration=int(index),
                    estimated_seconds=float(time[index]),
                    residual_mse=float(mse[index]),
                    energy=float(energy[index]),
                )
            )
        rows.append(row)
        all_rows = [
            [str(i), f"{time[i]:.6f}", number(mse[i]), number(energy[i])] for i in range(len(time))
        ]
        all_numeric = [
            dict(
                iteration=i,
                estimated_seconds=float(time[i]),
                residual_mse=float(mse[i]),
                energy=float(energy[i]),
            )
            for i in range(len(time))
        ]
        write_table(
            output,
            f"{model}_all_iterations",
            ["Iteration", "Estimated seconds", "Residual MSE", "Energy"],
            all_rows,
            all_numeric,
        )
    write_table(output, "table17", ["Method", "10 s", "20 s", "50 s"], rows, numeric)


def report(args):
    output = begin_run(args.output, vars(args))
    for name, func in [
        ("4", metric_table),
        ("14", lambda r, o: metric_table(r, o, True)),
        ("15", alpha_table),
        ("16", stability_table),
        ("17", convergence_table),
    ]:
        if args.table in (name, "all"):
            func(args.input, output)
    if args.table == "all":
        from .plotting import figure6

        figure6(args.input / "convergence" / "energy", output / "figure6.png")
