import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def harmonic(d):
    """calculate the harmonic approximation bound"""

    return sum(1/i for i in range(1, int(d)+1))

def save_figure(fig, output_dir, filename):
    """save and close a generated figure"""

    fig.tight_layout()
    fig.savefig(output_dir/filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_approximation(results, output_dir):
    """compare greedy solution quality against the theoretical approximation bound"""

    exact = results[(results["algorithm"] == "exact") & (results["status"] == "optimal") & results["feasible"]]
    exact = exact[["instance_id", "cost"]].rename(columns={"cost": "optimal_cost"})
    greedy = results[(results["algorithm"] == "greedy_lazy") & results["feasible"]].copy()
    comparison = greedy.merge(exact, on="instance_id")
    comparison = comparison[comparison["optimal_cost"] > 0].copy()
    if comparison.empty:
        print("Skipping approximation plot because no optimal comparisons are available")
        return
    comparison["ratio"] = comparison["cost"]/comparison["optimal_cost"]
    comparison["bound"] = comparison["d"].apply(harmonic)
    bound_data = comparison[["d", "bound"]].drop_duplicates().sort_values("d")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(comparison["d"], comparison["ratio"], alpha=0.6, label="Observed greedy ratio")
    ax.plot(bound_data["d"], bound_data["bound"], linestyle="--", label="Harmonic bound H(d)")
    ax.axhline(1, linestyle=":", color="gray", label="Optimal solution")
    ax.set_xlabel("Maximum candidate set size (d)")
    ax.set_ylabel("Approximation ratio")
    ax.set_title("Greedy Approximation Ratio vs Theoretical Bound")
    ax.legend()
    ax.grid(alpha=0.2)
    save_figure(fig, output_dir, "rq1_approximation_bound.png")

def plot_optimality_gap(results, output_dir):
    """compare the optimality gaps of the approximation algorithms"""

    exact = results[(results["algorithm"] == "exact") & (results["status"] == "optimal") & results["feasible"]]
    exact = exact[["instance_id", "cost"]].rename(columns={"cost": "optimal_cost"})
    comparison = results[(results["algorithm"] != "exact") & results["feasible"]].merge(exact, on="instance_id")
    comparison = comparison[comparison["optimal_cost"] > 0].copy()
    if comparison.empty:
        print("Skipping optimality gap plot because no optimal comparisons are available")
        return
    comparison["gap_pct"] = 100*(comparison["cost"]-comparison["optimal_cost"])/comparison["optimal_cost"]
    algorithms = ["greedy_naive", "greedy_lazy", "greedy_lazy+removal"]
    labels = ["Naive Greedy", "Lazy Greedy", "Lazy + Removal"]
    values = []
    available_labels = []
    for algorithm, label in zip(algorithms, labels):
        gaps = comparison.loc[comparison["algorithm"] == algorithm, "gap_pct"].dropna()
        if len(gaps) > 0:
            values.append(gaps.to_numpy())
            available_labels.append(label)
    if not values:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(values, tick_labels=available_labels)
    ax.set_ylabel("Optimality gap (%)")
    ax.set_title("Solution Quality Across Approximation Algorithms")
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, output_dir, "rq1_optimality_gap.png")

def plot_redundancy_removal(results, output_dir):
    """measure the cost savings and runtime overhead of redundancy removal"""

    lazy = results[(results["algorithm"] == "greedy_lazy") & results["feasible"]]
    removal = results[(results["algorithm"] == "greedy_lazy+removal") & results["feasible"]]
    lazy = lazy[["instance_id", "n", "cost", "time_s", "n_selected"]]
    removal = removal[["instance_id", "cost", "time_s", "n_selected"]]
    comparison = lazy.merge(removal, on="instance_id", suffixes=("_lazy", "_removal"))
    comparison = comparison[comparison["cost_lazy"] > 0].copy()
    if comparison.empty:
        print("Skipping redundancy removal plot because no paired results are available")
        return
    comparison["savings_pct"] = 100*(comparison["cost_lazy"]-comparison["cost_removal"])/comparison["cost_lazy"]
    comparison["extra_time"] = comparison["time_s_removal"]-comparison["time_s_lazy"]
    comparison["removed_sets"] = comparison["n_selected_lazy"]-comparison["n_selected_removal"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(comparison["extra_time"], comparison["savings_pct"], alpha=0.6)
    ax.set_xlabel("Additional runtime (seconds)")
    ax.set_ylabel("Cost savings (%)")
    ax.set_title("Redundancy Removal Cost Savings vs Runtime Overhead")
    ax.grid(alpha=0.2)
    save_figure(fig, output_dir, "rq2_removal_tradeoff.png")

    summary = comparison.groupby("n")[["savings_pct", "removed_sets"]].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(summary.index.astype(str), summary["savings_pct"])
    ax.set_xlabel("Number of candidates (n)")
    ax.set_ylabel("Mean cost savings (%)")
    ax.set_title("Cost Savings from Redundancy Removal by Instance Size")
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, output_dir, "rq2_cost_savings.png")

def plot_runtime(results, output_dir):
    """compare runtime scaling across the algorithms"""

    valid = results[results["feasible"] & (results["time_s"] > 0)].copy()
    if valid.empty:
        return
    summary = valid.groupby(["algorithm", "n"])["time_s"].median().reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    for algorithm, group in summary.groupby("algorithm"):
        group = group.sort_values("n")
        label = algorithm
        if len(group) >= 2:
            slope = np.polyfit(np.log(group["n"]), np.log(group["time_s"]), 1)[0] # estimate the empirical scaling slope
            label = f"{algorithm} (slope={slope:.2f})"
        ax.plot(group["n"], group["time_s"], marker="o", label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of candidates (n)")
    ax.set_ylabel("Median runtime (seconds)")
    ax.set_title("Empirical Runtime Scaling")
    ax.legend()
    ax.grid(alpha=0.2)
    save_figure(fig, output_dir, "rq3_runtime_scaling.png")

def plot_memory(results, output_dir):
    """compare peak memory usage across the algorithms"""

    valid = results[results["feasible"] & (results["peak_mem_mb"] >= 0)]
    if valid.empty:
        return
    summary = valid.groupby(["algorithm", "n"])["peak_mem_mb"].median().reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    for algorithm, group in summary.groupby("algorithm"):
        group = group.sort_values("n")
        ax.plot(group["n"], group["peak_mem_mb"], marker="o", label=algorithm)
    ax.set_xlabel("Number of candidates (n)")
    ax.set_ylabel("Median peak memory (MB)")
    ax.set_title("Memory Usage Across Algorithms")
    ax.legend()
    ax.grid(alpha=0.2)
    save_figure(fig, output_dir, "rq3_memory_scaling.png")

def plot_speedup(results, output_dir):
    """compare the speedup of lazy greedy relative to naive greedy"""

    naive = results[(results["algorithm"] == "greedy_naive") & results["feasible"]]
    lazy = results[(results["algorithm"] == "greedy_lazy") & results["feasible"]]
    naive = naive[["instance_id", "n", "time_s"]]
    lazy = lazy[["instance_id", "time_s"]]
    comparison = naive.merge(lazy, on="instance_id", suffixes=("_naive", "_lazy"))
    comparison = comparison[(comparison["time_s_lazy"] > 0) & (comparison["time_s_naive"] > 0)].copy()
    if comparison.empty:
        return
    comparison["speedup"] = comparison["time_s_naive"]/comparison["time_s_lazy"]
    summary = comparison.groupby("n")["speedup"].median()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(summary.index, summary.values, marker="o")
    ax.axhline(1, linestyle="--", color="gray", label="Equal runtime")
    ax.set_xlabel("Number of candidates (n)")
    ax.set_ylabel("Median speedup (Naive / Lazy)")
    ax.set_title("Lazy Greedy Speedup Relative to Naive Greedy")
    ax.legend()
    ax.grid(alpha=0.2)
    save_figure(fig, output_dir, "rq3_lazy_speedup.png")

def plot_instance_factors(results, output_dir):
    """compare runtime and solution quality across instance characteristics"""

    valid = results[results["feasible"] & (results["algorithm"] != "exact")].copy()
    if valid.empty:
        return
    exact = results[(results["algorithm"] == "exact") & (results["status"] == "optimal") & results["feasible"]]
    exact = exact[["instance_id", "cost"]].rename(columns={"cost": "optimal_cost"})
    comparison = valid.merge(exact, on="instance_id")
    comparison = comparison[comparison["optimal_cost"] > 0].copy()
    comparison["gap_pct"] = 100*(comparison["cost"]-comparison["optimal_cost"])/comparison["optimal_cost"]
    factors = {
        "density": "Coverage density",
        "clustered": "Clustered targets",
        "cost_scheme": "Cost scheme"
    }
    for factor, label in factors.items():
        summary = valid.groupby([factor, "algorithm"])["time_s"].median().unstack()
        if not summary.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            summary.plot(kind="bar", ax=ax)
            ax.set_xlabel(label)
            ax.set_ylabel("Median runtime (seconds)")
            ax.set_title(f"Effect of {label} on Runtime")
            ax.tick_params(axis="x", rotation=0)
            ax.grid(axis="y", alpha=0.2)
            save_figure(fig, output_dir, f"rq3_{factor}_runtime.png")
        if not comparison.empty:
            gap_summary = comparison.groupby([factor, "algorithm"])["gap_pct"].mean().unstack()
            fig, ax = plt.subplots(figsize=(8, 5))
            gap_summary.plot(kind="bar", ax=ax)
            ax.set_xlabel(label)
            ax.set_ylabel("Mean optimality gap (%)")
            ax.set_title(f"Effect of {label} on Solution Quality")
            ax.tick_params(axis="x", rotation=0)
            ax.grid(axis="y", alpha=0.2)
            save_figure(fig, output_dir, f"rq3_{factor}_gap.png")

def main():
    """load experimental results and generate all figures"""

    parser = argparse.ArgumentParser(description="Generate set cover experiment figures")
    parser.add_argument("--input", type=Path, default=Path("results/results.csv"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(args.input)
    required_columns = {
        "instance_id", "n", "m", "density", "clustered", "cost_scheme",
        "seed", "d", "algorithm", "cost", "n_selected", "feasible",
        "status", "lower_bound", "time_s", "peak_mem_mb"
    }
    missing = required_columns-set(results.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    results["feasible"] = results["feasible"].astype(str).str.lower().isin(["true", "1", "1.0"])
    plot_approximation(results, args.output)
    plot_optimality_gap(results, args.output)
    plot_redundancy_removal(results, args.output)
    plot_runtime(results, args.output)
    plot_memory(results, args.output)
    plot_speedup(results, args.output)
    plot_instance_factors(results, args.output)
    print(f"Figures saved to {args.output}")

if __name__ == "__main__":
    main()