import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json
import csv
import itertools
import platform
import argparse

import numpy as np
import pandas as pd
import psutil
import scipy

from measure import run_isolated
from setcover.generator import generate, instance_stats
from setcover.instance import SetCoverInstance

CSV_COLUMNS = [
    "instance_id", "n", "m", "density", "clustered",
    "cost_scheme", "seed", "d", "algorithm", "cost",
    "n_selected", "feasible", "status", "lower_bound",
    "time_s", "peak_mem_mb"
]


def instance_id(n, m, density, clustered, cost_scheme, seed):
    return f"n{n}_m{m}_d{density}_c{int(clustered)}_{cost_scheme}_s{seed}"


def load_done(csv_path):
    if not csv_path.exists():
        return set()

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        return {
            (row["instance_id"], row["algorithm"])
            for row in csv.DictReader(f)
        }


def save_machine_info(path):
    path.parent.mkdir(parents=True, exist_ok=True)

    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "total_ram": psutil.virtual_memory().total,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/raw/results.csv"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    instances_dir = Path("results/raw/instances")
    instances_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    save_machine_info(Path("results/machine.json"))
    done = load_done(args.out)

    total_runs = (
        len(cfg["sizes"]) *
        len(cfg["density"]) *
        len(cfg["clustered"]) *
        len(cfg["cost_scheme"]) *
        len(cfg["seeds"]) *
        len(cfg["algorithms"])
    )

    run_count = 0

    for (n, m), density, clustered, cost_scheme, seed in itertools.product(
        cfg["sizes"],
        cfg["density"],
        cfg["clustered"],
        cfg["cost_scheme"],
        cfg["seeds"],
    ):
        iid = instance_id(n, m, density, clustered, cost_scheme, seed)
        path = instances_dir / f"{iid}.npz"

        if path.exists():
            inst = SetCoverInstance.load(path)
        else:
            inst = generate(n, m, density, clustered, cost_scheme, seed)
            inst.save(path)

        stats = instance_stats(inst)

        for alg in cfg["algorithms"]:
            if (iid, alg) in done:
                continue

            row = run_isolated(alg, path, cfg["time_limit"])

            row.update({
                "instance_id": iid,
                "n": n,
                "m": m,
                "density": density,
                "clustered": clustered,
                "cost_scheme": cost_scheme,
                "seed": seed,
                "d": stats["d"],
                "algorithm": alg,
            })

            file_exists = args.out.exists() and args.out.stat().st_size > 0

            with open(args.out, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)

                if not file_exists:
                    writer.writeheader()

                writer.writerow(row)

            done.add((iid, alg))
            run_count += 1

            print(
                f"[{run_count}/{total_runs}] {iid} | {alg} | "
                f"status={row['status']} | time={row['time_s']:.2f}s"
            )


if __name__ == "__main__":
    main()