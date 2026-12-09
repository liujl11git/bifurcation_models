"""Table 5: realized node/undirected-edge statistics for saved datasets."""
import argparse
import json
from pathlib import Path

import numpy as np

from data import DATA_DIR, load_split
from generate_data import level_directory, parse_levels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=parse_levels, default=["L" + str(i) for i in range(1, 9)])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=Path("results/table5_datasets.json"))
    args = parser.parse_args()
    rows = []
    for level in args.levels:
        for split in ("train", "test"):
            graphs = load_split(split, data_dir=level_directory(args.data_dir, level))
            row = dict(level=level, split=split, graphs=len(graphs))
            for key, values in (("nodes", [g.num_nodes for g in graphs]),
                                ("edges", [g.edge_index.shape[1] // 2 for g in graphs])):
                row[key] = dict(min=int(np.min(values)), max=int(np.max(values)), mean=float(np.mean(values)))
            rows.append(row)
            print(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
