#!/usr/bin/env python3
"""
plot_scaling.py - generate scaling experiment report plots with statistical analysis.

reads the csv file produced by run_all.sh and generates four scaling
plots plus a rust-vs-python comparison plot, each with:
  - measured speedup curve (from 30 runs per configuration)
  - theoretical maximum (ideal linear scaling)
  - amdahl's or gustafson's law prediction line
  - supporting statistical table (mean, stddev, outliers)

input csv columns:
  experiment, language, threads, depth, bfs_visited, run_number, total_ms, rank_ms, bfs_ms

output (5 png files):
  1. strong_scaling_rust.png    - rust strong scaling speedup (amdahl's law)
  2. strong_scaling_python.png  - python strong scaling speedup (amdahl's law)
  3. weak_scaling_rust.png      - rust weak scaling speedup (gustafson's law)
  4. weak_scaling_python.png    - python weak scaling speedup (gustafson's law)
  5. rust_vs_python.png         - direct rust vs python comparison

usage:
  python plot_scaling.py <csv_file> <output_dir>

example:
  python plot_scaling.py ../experiments/scaling_results.csv ../experiments/plots
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd


# plot style

COLORS = {
    "measured": "#E44D26",   # orange-red
    "ideal": "#2ECC71",      # green
    "amdahl": "#3498DB",     # blue
    "gustafson": "#3498DB",  # blue
    "rust": "#E44D26",       # orange-red for rust
    "python": "#3776AB",     # blue for python
    "gray": "#95A5A6",       # gray for gridlines
}

plt.rcParams.update({
    "figure.figsize": (12, 8),
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 11,
    "figure.dpi": 150,
})


# helper functions

def save_plot(fig, output_dir, filename):
    """save a matplotlib figure to the output directory as png."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def detect_outliers_iqr(values):
    """
    detect outliers using the interquartile range method.

    a value is an outlier if it falls below q1 - 1.5*iqr or above q3 + 1.5*iqr.

    returns:
        (n_outliers, outlier_values)
    """
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = [v for v in values if v < lower or v > upper]
    return len(outliers), outliers


def amdahl_speedup(p, n):
    """
    theoretical speedup according to amdahl's law.

    s(n) = 1 / ((1 - p) + p / n)

    args:
        p: fraction of code that is parallelizable (0 to 1)
        n: number of processors/threads

    example:
        p=0.8, n=4 -> s = 1 / (0.2 + 0.8/4) = 1 / 0.4 = 2.5
    """
    return 1.0 / ((1.0 - p) + p / n)


def gustafson_speedup(p, n):
    """
    theoretical speedup according to gustafson's law (scaled speedup).

    s(n) = n - (1 - p) * (n - 1)
         = (1 - p) + p * n

    this represents the speedup when the problem size grows with the
    number of processors, keeping work per processor constant.

    args:
        p: fraction of code that is parallelizable (0 to 1)
        n: number of processors/threads

    example:
        p=0.8, n=4 -> s = 0.2 + 0.8*4 = 3.4
    """
    return (1.0 - p) + p * n


def estimate_parallel_fraction(df_group, time_col="total_ms"):
    """
    estimate the parallel fraction (p) from measured data.

    uses least-squares fit over all thread counts to find the best p
    that matches amdahl's law predictions.

    if only one thread count is available, falls back to 0.5.
    """
    grouped = df_group.groupby("threads")[time_col].mean()
    if 1 not in grouped.index:
        return 0.5  # fallback

    t1 = grouped[1]
    threads = sorted(grouped.index)
    speedups = [t1 / grouped[t] for t in threads]

    # least-squares fit: minimize sum of (measured_s - amdahl_s(p, n))^2
    best_p = 0.5
    best_err = float("inf")
    for p_try in np.arange(0.01, 1.0, 0.01):
        err = sum((s - amdahl_speedup(p_try, t)) ** 2
                  for t, s in zip(threads, speedups))
        if err < best_err:
            best_err = err
            best_p = p_try

    return best_p


def build_stats_table(df_group, time_col="total_ms"):
    """
    build a statistical summary table for each thread count.

    returns a list of dicts with: threads, n_runs, mean_ms, std_ms,
    min_ms, max_ms, n_outliers, outlier_values.
    """
    rows = []
    for threads, grp in df_group.groupby("threads"):
        vals = grp[time_col].values
        n_out, out_vals = detect_outliers_iqr(vals)
        rows.append({
            "threads": int(threads),
            "n_runs": len(vals),
            "mean_ms": np.mean(vals),
            "std_ms": np.std(vals, ddof=1) if len(vals) > 1 else 0.0,
            "min_ms": np.min(vals),
            "max_ms": np.max(vals),
            "n_outliers": n_out,
            "outlier_values": ", ".join(f"{v:.1f}" for v in sorted(out_vals)) if out_vals else "-",
        })
    return rows


# plot 1 & 2: strong scaling (amdahl's law)

def plot_strong_scaling(df, language, output_dir):
    """
    plot strong scaling speedup for a given language (rust or python).

    strong scaling: fixed problem size, vary number of threads.
    two speedup curves are shown:
      - total speedup (includes sequential i/o, bfs, packing overhead)
      - rank speedup (isolates only the parallelized ppr computation)
    three reference lines: measured, ideal (linear), and amdahl's law.

    a statistical table is included below the plot with mean time, standard
    deviation, and outlier count per thread configuration.
    """
    lang_lower = language.lower()
    data = df[(df["experiment"] == "strong") & (df["language"] == lang_lower)].copy()

    if data.empty:
        print(f"  WARNING: No strong scaling data for {language}.")
        return

    # compute statistics per thread count (for total_ms and rank_ms)
    stats_total = build_stats_table(data, "total_ms")
    stats_rank = build_stats_table(data, "rank_ms")

    # compute speedup from means for both total and rank time
    grouped_total = data.groupby("threads")["total_ms"].mean()
    grouped_rank = data.groupby("threads")["rank_ms"].mean()
    threads = sorted(grouped_total.index)
    t1_total = grouped_total[threads[0]]
    t1_rank = grouped_rank[threads[0]]
    speedup_total = [t1_total / grouped_total[t] for t in threads]
    speedup_rank = [t1_rank / grouped_rank[t] for t in threads]

    # estimate parallel fraction from rank_ms (the parallelized portion)
    p = estimate_parallel_fraction(data, "rank_ms")
    # also compute the parallel fraction relative to total execution
    # sequential overhead = (total - rank) is always sequential (load, bfs, pack)
    mean_total_1t = grouped_total[threads[0]]
    mean_rank_1t = grouped_rank[threads[0]]
    p_total = mean_rank_1t / mean_total_1t  # fraction of total that is parallelizable
    seq_fraction_total = 1.0 - p_total

    # theoretical lines (based on total-time parallel fraction)
    x_fine = np.linspace(1, max(threads), 100)
    amdahl_line = [amdahl_speedup(p_total, n) for n in x_fine]
    ideal_line = x_fine  # s(n) = n

    # create figure: plot on top, table on bottom
    fig = plt.figure(figsize=(13, 10))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3, 2], hspace=0.35)
    ax = fig.add_subplot(gs[0])

    # measured speedup curves
    ax.plot(threads, speedup_total, "o-", color=COLORS["measured"],
            linewidth=2.5, markersize=9, label="Measured speedup (total time)", zorder=3)
    ax.plot(threads, speedup_rank, "s--", color="#9B59B6",
            linewidth=2, markersize=8, label="Measured speedup (rank time only)", zorder=3)

    # ideal (linear) scaling line
    ax.plot(x_fine, ideal_line, "--", color=COLORS["ideal"],
            linewidth=2, label="Ideal (linear) scaling", alpha=0.7)

    # amdahl's law prediction (based on total-time parallel fraction)
    ax.plot(x_fine, amdahl_line, "-.", color=COLORS["amdahl"],
            linewidth=2, label=f"Amdahl's Law (p={p_total:.2f})", alpha=0.8)

    # amdahl's theoretical maximum horizontal line
    amdahl_max = amdahl_speedup(p_total, float("inf"))
    ax.axhline(y=amdahl_max, color=COLORS["amdahl"], linestyle=":",
               linewidth=1.5, alpha=0.5)
    ax.annotate(f"Amdahl max = {amdahl_max:.2f}x",
                xy=(max(threads) * 0.65, amdahl_max + 0.15),
                fontsize=10, color=COLORS["amdahl"], alpha=0.7)

    ax.set_xlabel("Number of Processor Cores")
    ax.set_ylabel("Speedup (T1 / Tn)")
    ax.set_title(f"Strong Scaling - {language} (Amdahl's Law)\n"
                 f"Sequential overhead = {seq_fraction_total:.1%} of total, "
                 f"Parallelizable (PPR rank) = {p_total:.1%} of total")
    ax.set_xticks(threads)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.5, max(threads) + 0.5)
    y_max = max(max(speedup_total), max(speedup_rank), amdahl_max) * 1.2
    ax.set_ylim(0, max(y_max, 2.5))

    # statistical table below the plot (showing both total and rank)
    table_ax = fig.add_subplot(gs[1])
    table_ax.axis("off")

    col_labels = ["Threads", "Runs",
                  "Mean Total (ms)", "Std Total",
                  "Mean Rank (ms)", "Std Rank",
                  "Speedup (total)", "Speedup (rank)", "Outliers"]
    cell_data = []
    for st, sr, su_t, su_r in zip(stats_total, stats_rank, speedup_total, speedup_rank):
        cell_data.append([
            str(st["threads"]),
            str(st["n_runs"]),
            f"{st['mean_ms']:.2f}",
            f"{st['std_ms']:.2f}",
            f"{sr['mean_ms']:.2f}",
            f"{sr['std_ms']:.2f}",
            f"{su_t:.2f}x",
            f"{su_r:.2f}x",
            f"{st['n_outliers']}" if st["n_outliers"] > 0 else "0",
        ])

    table = table_ax.table(
        cellText=cell_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.4)

    # style header row
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#2C3E50")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # alternate row colors
    for i in range(len(cell_data)):
        color = "#F8F9FA" if i % 2 == 0 else "#FFFFFF"
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(color)

    filename = f"strong_scaling_{lang_lower}.png"
    save_plot(fig, output_dir, filename)


# plot 3 & 4: weak scaling (gustafson's law)

def plot_weak_scaling(df, language, output_dir):
    """
    plot weak scaling efficiency for a given language (rust or python).

    weak scaling: problem size grows proportionally with threads.
    the x-axis shows the number of processor cores, the y-axis shows
    gustafson's scaled speedup.

    the work per thread is kept approximately constant by increasing bfs depth
    (which controls the number of candidate nodes) alongside the thread count:
      - depth=3  (~23 nodes)   -> 1 thread
      - depth=5  (~367 nodes)  -> 2 threads
      - depth=8  (~3400 nodes) -> 4 threads
      - depth=12 (~9400 nodes) -> 8 threads

    gustafson's scaled speedup measures how much total work can be done in
    the same wall-clock time when adding more processors:
      s_scaled(n) = (1-p) + p*n

    the measured scaled speedup is computed as:
      s_measured(n) = n * t(1) / t(n)
    this tells us: "with n processors, how much more total work is completed
    compared to 1 processor in the same time?"
    """
    lang_lower = language.lower()
    data = df[(df["experiment"] == "weak") & (df["language"] == lang_lower)].copy()

    if data.empty:
        print(f"  WARNING: No weak scaling data for {language}.")
        return

    # statistics per thread/depth configuration
    stats = build_stats_table(data)

    grouped_mean = data.groupby("threads")["total_ms"].mean()
    grouped_visited = data.groupby("threads")["bfs_visited"].mean()

    threads = sorted(grouped_mean.index)
    if not threads:
        return

    t1 = grouped_mean[threads[0]]

    # weak scaling efficiency: e(n) = t(1) / t(n)
    # perfect weak scaling: e(n) = 1.0 (time stays constant as work grows)
    # gustafson scaled speedup: s(n) = n * e(n)
    # perfect: s(n) = n (linear)
    efficiency = [t1 / grouped_mean[t] for t in threads]
    scaled_speedup = [t * (t1 / grouped_mean[t]) for t in threads]

    # estimate parallel fraction from efficiency
    # using: s(n) = (1-p) + p*n, fit p to measured scaled_speedup
    best_p = 0.5
    best_err = float("inf")
    for p_try in np.arange(0.01, 1.0, 0.01):
        err = sum((s - gustafson_speedup(p_try, t)) ** 2
                  for t, s in zip(threads, scaled_speedup))
        if err < best_err:
            best_err = err
            best_p = p_try
    p = best_p
    seq_fraction = 1.0 - p

    # theoretical lines
    x_fine = np.linspace(1, max(threads), 100)
    gustafson_line = [gustafson_speedup(p, n) for n in x_fine]
    ideal_line = x_fine

    # depth and visited info
    depth_per_thread = data.groupby("threads")["depth"].first()
    visited_per_thread = data.groupby("threads")["bfs_visited"].mean()

    # create figure: 2 plots on top (speedup + efficiency), table on bottom
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 2, height_ratios=[3, 2], hspace=0.35, wspace=0.3)

    # left panel: gustafson scaled speedup
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(threads, scaled_speedup, "o-", color=COLORS["measured"],
             linewidth=2.5, markersize=9, label="Measured scaled speedup", zorder=3)
    ax1.plot(x_fine, ideal_line, "--", color=COLORS["ideal"],
             linewidth=2, label="Ideal (linear) scaling", alpha=0.8)
    ax1.plot(x_fine, gustafson_line, "-.", color=COLORS["gustafson"],
             linewidth=2, label=f"Gustafson's Law (p={p:.2f})", alpha=0.8)

    for i, t in enumerate(threads):
        d = int(depth_per_thread.get(t, 0))
        v = int(visited_per_thread.get(t, 0))
        ax1.annotate(f"d={d} ({v}n)",
                     xy=(t, scaled_speedup[i]),
                     xytext=(8, -18), textcoords="offset points",
                     fontsize=8, alpha=0.7)

    ax1.set_xlabel("Number of Processor Cores")
    ax1.set_ylabel("Scaled Speedup S(n)")
    ax1.set_title("Gustafson Scaled Speedup\nS(n) = n * t(1) / t(n)")
    ax1.set_xticks(threads)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0.5, max(threads) + 0.5)
    ax1.set_ylim(0, max(max(threads), max(scaled_speedup)) * 1.15)

    # right panel: weak scaling efficiency
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(threads, efficiency, "s-", color="#9B59B6",
             linewidth=2.5, markersize=9, label="Measured efficiency", zorder=3)
    ax2.axhline(y=1.0, color=COLORS["ideal"], linestyle="--",
                linewidth=2, label="Ideal efficiency (1.0)", alpha=0.8)

    for i, t in enumerate(threads):
        d = int(depth_per_thread.get(t, 0))
        v = int(visited_per_thread.get(t, 0))
        ax2.annotate(f"d={d}\n{grouped_mean[t]:.1f}ms",
                     xy=(t, efficiency[i]),
                     xytext=(8, -18), textcoords="offset points",
                     fontsize=8, alpha=0.7)

    ax2.set_xlabel("Number of Processor Cores")
    ax2.set_ylabel("Efficiency E(n) = t(1) / t(n)")
    ax2.set_title("Weak Scaling Efficiency\n(should stay near 1.0)")
    ax2.set_xticks(threads)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0.5, max(threads) + 0.5)
    ax2.set_ylim(0, max(max(efficiency) * 1.2, 1.3))

    fig.suptitle(f"Weak Scaling - {language} (Gustafson's Law)\n"
                 f"Sequential fraction = {seq_fraction:.1%}, "
                 f"Parallel fraction = {p:.1%}",
                 fontsize=14, fontweight="bold", y=1.02)

    # statistical table spanning both columns
    table_ax = fig.add_subplot(gs[1, :])
    table_ax.axis("off")

    col_labels = ["Threads", "Depth", "BFS Nodes", "Runs", "Mean (ms)",
                  "Std Dev (ms)", "Efficiency", "Scaled Speedup", "Outliers"]
    cell_data = []
    for j_idx, s in enumerate(stats):
        t = s["threads"]
        d = int(depth_per_thread.get(t, 0))
        v = int(visited_per_thread.get(t, 0))
        cell_data.append([
            str(s["threads"]),
            str(d),
            str(v),
            str(s["n_runs"]),
            f"{s['mean_ms']:.2f}",
            f"{s['std_ms']:.2f}",
            f"{efficiency[j_idx]:.3f}",
            f"{scaled_speedup[j_idx]:.2f}x",
            f"{s['n_outliers']} ({s['outlier_values']})" if s["n_outliers"] > 0 else "0",
        ])

    table = table_ax.table(
        cellText=cell_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.4)

    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#2C3E50")
        table[0, j].set_text_props(color="white", fontweight="bold")

    for i in range(len(cell_data)):
        color = "#F8F9FA" if i % 2 == 0 else "#FFFFFF"
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(color)

    filename = f"weak_scaling_{lang_lower}.png"
    save_plot(fig, output_dir, filename)


# plot 5: rust vs. python comparison

def plot_rust_vs_python(df, output_dir):
    """
    plot rust vs python execution time comparison across thread counts.

    uses the strong scaling data (both languages, same depth) to show
    execution time for each thread count side by side with speedup ratio.
    """
    strong = df[df["experiment"] == "strong"].copy()

    if strong.empty:
        print("  WARNING: No strong scaling data for Rust vs Python comparison.")
        return

    rust = strong[strong["language"] == "rust"].groupby("threads")["total_ms"].mean()
    python = strong[strong["language"] == "python"].groupby("threads")["total_ms"].mean()

    common_threads = sorted(set(rust.index) & set(python.index))
    if not common_threads:
        print("  WARNING: No common thread counts between Rust and Python.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    x = np.arange(len(common_threads))
    bar_width = 0.35

    rust_vals = [rust[t] for t in common_threads]
    python_vals = [python[t] for t in common_threads]

    bars_r = ax1.bar(x - bar_width/2, rust_vals, bar_width,
                     label="Rust", color=COLORS["rust"], alpha=0.9)
    bars_p = ax1.bar(x + bar_width/2, python_vals, bar_width,
                     label="Python", color=COLORS["python"], alpha=0.9)

    # value labels on bars
    for bar in bars_r:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., h + 1,
                 f"{h:.1f}", ha="center", va="bottom", fontsize=9, color=COLORS["rust"])
    for bar in bars_p:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., h + 1,
                 f"{h:.0f}", ha="center", va="bottom", fontsize=9, color=COLORS["python"])

    ax1.set_xlabel("Number of Threads")
    ax1.set_ylabel("Execution Time (ms)")
    ax1.set_title("Rust vs Python - Execution Time")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(t) for t in common_threads])
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis="y")

    # speedup ratio panel
    speedups = [python[t] / rust[t] for t in common_threads]
    ax2.bar(x, speedups, width=0.5, color="#27AE60", alpha=0.85)
    for i, s in enumerate(speedups):
        ax2.text(i, s + 0.2, f"{s:.1f}x", ha="center", fontsize=12, fontweight="bold")

    ax2.set_xlabel("Number of Threads")
    ax2.set_ylabel("Speedup (Python time / Rust time)")
    ax2.set_title("Rust Speedup over Python")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(t) for t in common_threads])
    ax2.grid(True, alpha=0.3, axis="y")
    ax2.set_ylim(0, max(speedups) * 1.25)

    fig.tight_layout()
    save_plot(fig, output_dir, "rust_vs_python.png")


# main

def main():
    if len(sys.argv) < 3:
        print("Usage: python plot_scaling.py <csv_file> <output_dir>")
        print("Example: python plot_scaling.py ../experiments/scaling_results.csv ../experiments/plots")
        sys.exit(1)

    csv_file = sys.argv[1]
    output_dir = sys.argv[2]

    print(f"Reading: {csv_file}")
    df = pd.read_csv(csv_file)
    print(f"  {len(df)} rows loaded.")
    print(f"  Experiments: {df['experiment'].unique()}")
    print(f"  Languages: {df['language'].unique()}")

    print("\nGenerating plots:")

    print("\n1. Strong Scaling - Rust (Amdahl's Law)...")
    plot_strong_scaling(df, "Rust", output_dir)

    print("\n2. Strong Scaling - Python (Amdahl's Law)...")
    plot_strong_scaling(df, "Python", output_dir)

    print("\n3. Weak Scaling - Rust (Gustafson's Law)...")
    plot_weak_scaling(df, "Rust", output_dir)

    print("\n4. Weak Scaling - Python (Gustafson's Law)...")
    plot_weak_scaling(df, "Python", output_dir)

    print("\n5. Rust vs. Python Comparison...")
    plot_rust_vs_python(df, output_dir)

    print(f"\nAll plots saved to: {output_dir}/")


if __name__ == "__main__":
    main()
