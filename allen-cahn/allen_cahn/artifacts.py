"""Map only paper artifacts from the research archive into a portable layout."""

import json
import shutil

from .io import PACKAGE, begin_run, save_json, sha256


def import_archive(args):
    manifest = json.loads((PACKAGE / "artifacts.json").read_text())
    files = dict(manifest["files"])
    checkpoints = {}
    for name, entry in manifest["models"].items():
        table = "table14" if name.startswith("n") else "table4"
        for field, target in (
            ("trajectories", "trajectories.npz"),
            ("states", "states.npz"),
            ("refined", "refined.npz"),
        ):
            if field in entry:
                files[f"{table}/{name}/{target}"] = entry[field]
        if "checkpoint" in entry:
            files[f"models/{name}/best_model.pth"] = entry["checkpoint"]
            checkpoints[entry["checkpoint"]] = entry["checkpoint_sha256"]
    for name, source in manifest["data"].items():
        files[f"data/{name}.npz"] = source
    missing = [
        str(args.source / path) for path in files.values() if not (args.source / path).is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing paper artifacts:\n" + "\n".join(missing))
    for path, digest in checkpoints.items():
        if sha256(args.source / path) != digest:
            raise ValueError(f"Checkpoint checksum mismatch: {path}")
    out = begin_run(args.output, vars(args), [PACKAGE / "artifacts.json"])
    records = {}
    for target, relative in files.items():
        source = (args.source / relative).resolve()
        dest = out / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        if args.copy:
            shutil.copy2(source, dest)
        else:
            dest.symlink_to(source)
        records[target] = dict(source=relative, bytes=source.stat().st_size, sha256=sha256(source))
    save_json(out / "artifact_checksums.json", records)
    print(f"Imported {len(files)} paper artifacts into {out}")
