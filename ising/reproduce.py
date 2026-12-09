"""Small experiment runner; records commands/times and stops on failures.

Examples: python reproduce.py main --devices cuda:0,cuda:1,cuda:2,cuda:3
          python reproduce.py all --stage evaluate --devices cuda:0 --dry-run
Large-scale runs require generated data and Gurobi labels for L1-L5; see README.
No settings are silently shortened, and existing checkpoints are not skipped.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
from queue import Queue
import shlex
import subprocess
import sys
from threading import Event, Lock
import time

from model import PAPER_MODELS

ROOT = Path(__file__).resolve().parent
LOCK = Lock()
GROUPS = ("data", "main", "baselines", "robustness", "scaling", "gradients", "timing")


def command(script, *arguments):
    return [sys.executable, script] + [str(x) for x in arguments]


def scaling_workflows():
    """Four independent model chains; transfer best weights between levels."""
    workflows = []
    for kind in ("vanilla_energy", "recurrent_energy", "vanilla_label", "recurrent_label_vanilla"):
        supervised = PAPER_MODELS[kind]["objective"] == "label"
        previous = "checkpoints/{}.pt".format(kind) if supervised else None
        workflow = []
        for level in range(1, 6 if supervised else 9):
            output = "checkpoints/L{}/{}.pt".format(level, kind)
            epochs = 200 if supervised or level >= 5 else 300
            cmd = command("train.py", "--model", kind, "--data-dir", "data/L" + str(level),
                          "--epochs", epochs, "--output", output)
            if previous is not None:
                cmd += ["--warm-start", previous]
            workflow.append(cmd)
            previous = output
        workflows.append(workflow)
    return workflows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS + ("all",))
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--devices", default="cuda:0", help="comma-separated; one job per device")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    args = parser.parse_args()
    devices = [x.strip() for x in args.devices.split(",") if x.strip()]
    if not devices:
        parser.error("supply at least one device")
    os.chdir(ROOT)
    queue = Queue()
    for device in devices:
        queue.put(device)
    counter = [0]

    def run(cmd, device=None):
        if device is not None:
            cmd = cmd + ["--device", device]
        with LOCK:
            counter[0] += 1
            tag = "{:03d}_{}".format(counter[0], Path(cmd[1]).stem)
            rendered = shlex.join(cmd)
            print(rendered, flush=True)
        if args.dry_run:
            return
        logdir = ROOT / "results" / "commands" / stamp
        logdir.mkdir(parents=True, exist_ok=True)
        start = datetime.now().astimezone().isoformat(timespec="seconds")
        t0 = time.monotonic()
        history = ROOT.parent / "command_history.txt"
        with LOCK, history.open("a") as handle:
            handle.write("START {} | {} | {}\n".format(start, tag, rendered))
        # One BLAS thread per worker avoids CPU oversubscription; Gurobi sets its own threads.
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        with (logdir / (tag + ".log")).open("w") as handle:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        end = datetime.now().astimezone().isoformat(timespec="seconds")
        with LOCK, history.open("a") as handle:
            handle.write("END {} | {} | exit={} | {:.1f}s | {}\n".format(
                end, tag, result.returncode, time.monotonic() - t0, logdir / (tag + ".log")))
        if result.returncode:
            raise RuntimeError("{} failed; see {}".format(tag, logdir / (tag + ".log")))

    def parallel(workflows):
        failed = Event()
        def worker(workflow):
            device = queue.get()
            try:
                for cmd in workflow:
                    if failed.is_set():
                        return
                    run(cmd, device)
            except Exception:
                failed.set()
                raise
            finally:
                queue.put(device)
        # Each workflow is sequential (e.g. warm-start dependency); workflows are independent.
        if args.dry_run:
            for i, workflow in enumerate(workflows):
                for cmd in workflow:
                    run(cmd, devices[i % len(devices)])
        else:
            with ThreadPoolExecutor(max_workers=len(devices)) as pool:
                list(pool.map(worker, workflows))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    train = args.stage != "evaluate"
    evaluate = args.stage != "train"
    selected = GROUPS if args.group == "all" else (args.group,)
    for group in selected:
        if group == "data" and train:
            run(command("generate_data.py", "--runtime-cohorts"))
            run(command("label_data.py", "--levels", "compact", "--pool", "--workers", 20))
        elif group == "main":
            if train:
                parallel([[command("train.py", "--model", kind)] for kind in PAPER_MODELS])
            if evaluate:
                parallel([[command("eval_energy.py")], [command("eval_diversity.py")]])
                run(command("plot_results.py"), devices[0])
                run(command("eval_diversity.py", "--checkpoint", "checkpoints/recurrent_energy.pt",
                            "--starts", 50, "--output", "results/recall_k50.json"), devices[0])
        elif group == "baselines":
            heads = ("canonical", "hungarian", "random", "energy")
            options = ([], ["--match", "hungarian"], ["--labels", "random"], ["--objective", "energy"])
            if train:
                jobs = [[command("train_multihead.py", *opts, "--output", "checkpoints/multihead_{}.pt".format(row))]
                        for row, opts in zip(heads, options)]
                jobs += [[command("train_pol.py", "--lam", lam, "--output", "checkpoints/pol_lam{}.pt".format(lam))]
                         for lam in ("0", "0.1", "1", "10")]
                parallel(jobs)
            if evaluate:
                parallel([[command("eval_multihead.py", "--checkpoints", "checkpoints/recurrent_energy.pt",
                                   *["checkpoints/multihead_{}.pt".format(x) for x in heads])],
                          [command("eval_pol.py", "--checkpoints", "checkpoints/recurrent_energy.pt",
                                   *["checkpoints/pol_lam{}.pt".format(x) for x in ("0", "0.1", "1", "10")])]])
        elif group == "robustness" and evaluate:
            parallel([[command("eval_perturbation.py")], [command("eval_init_sensitivity.py")],
                      [command("eval_spin_flips.py")]])
        elif group == "scaling":
            if train:
                run(command("generate_data.py", "--levels", ",".join("L" + str(i) for i in range(1, 9))))
                run(command("label_data.py", "--levels", "L1,L2,L3,L4,L5", "--workers", 20))
                parallel(scaling_workflows())
            if evaluate:
                run(command("dataset_stats.py"))
                workflows = []
                for i in range(1, 9):
                    kinds = ["vanilla_energy", "recurrent_energy"]
                    if i <= 5:
                        kinds += ["vanilla_label", "recurrent_label_vanilla"]
                    for kind in kinds:
                        for split, size in (("train", 2500), ("test", 500)):
                            workflows.append([command("eval_energy.py", "--checkpoint", "checkpoints/L{}/{}.pt".format(i, kind),
                                                      "--data-dir", "data/L" + str(i), "--split", split, "--n-graphs", size,
                                                      "--output", "results/scaling/L{}_{}_{}.json".format(i, kind, split))])
                parallel(workflows)
        elif group == "gradients" and train:
            # This script itself emits the three-seed Table 16 aggregate.
            run(command("train_gradient_rules.py"), devices[0])
        elif group == "timing" and evaluate:
            # Keep timing sequential and do not overlap it with training or labeling.
            for i in range(1, 9):
                sweeps = 500 if i <= 3 else (200 if i <= 5 else 50)
                run(command("eval_metropolis.py", "--checkpoint", "checkpoints/L{}/recurrent_energy.pt".format(i),
                            "--data-dir", "data/L" + str(i), "--allow-union-reference",
                            "--sweeps", sweeps,
                            "--output", "results/table12_L{}.json".format(i)), devices[0])
            run(command("eval_runtime.py", "--gurobi", "--checkpoints",
                        *["checkpoints/L{}/recurrent_energy.pt".format(i) for i in (1, 4, 6, 8)]), devices[0])


if __name__ == "__main__":
    main()
