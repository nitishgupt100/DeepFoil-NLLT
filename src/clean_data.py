import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.xfoil_runner import run_single_polar

BENCHMARK_CANDIDATES = ["n0012", "naca0012", "naca2412", "naca0009", "n0009", "e387", "mh60"]
REYNOLDS_GRID = [1.0e5, 2.0e5, 3.33e5, 5.0e5, 1.0e6]


def generate_locked_benchmarks(
    in_npz: str = "data/processed/uiuc_normalized.npz",
    out_parquet: str = "data/raw/benchmarks_raw.parquet",
    max_workers: int = 8,
    timeout_sec: int = 45,
) -> pd.DataFrame:
    """Run XFOIL ground-truth polars for the locked unseen benchmark airfoils."""
    data = np.load(in_npz)
    x = data["x_grid"]
    names = list(data["names"])
    y_uppers = data["y_upper"]
    y_lowers = data["y_lower"]

    found = [a for a in BENCHMARK_CANDIDATES if a in names]
    print(f"Found locked benchmark airfoils in UIUC archive: {found}")

    tasks = []
    for aid in found:
        idx = names.index(aid)
        for re_val in REYNOLDS_GRID:
            tasks.append((aid, x, y_uppers[idx], y_lowers[idx], re_val, timeout_sec))

    t0 = time.time()
    all_rows = []
    status_counts = {}
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_single_polar, t) for t in tasks]
        for fut in as_completed(futures):
            aid, re_val, rows, status = fut.result()
            all_rows.extend(rows)
            status_counts[status] = status_counts.get(status, 0) + 1

    df_bench = pd.DataFrame(all_rows).sort_values(["airfoil_id", "Re", "alpha"]).reset_index(drop=True)
    df_bench.to_parquet(out_parquet, index=False)
    print(f"Benchmark sweep finished in {time.time() - t0:.1f}s | Status: {status_counts} | Rows: {len(df_bench):,}")
    return df_bench


def apply_cleaning_rules(df_raw: pd.DataFrame, label: str) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Apply PDF Day 7 cleaning rules and return (cleaned_df, rule_counts, removed_sample)."""
    counts = {"Raw rows": len(df_raw)}

    # Rule 1: Drop NaNs, infs, and exact (airfoil_id, Re, alpha) duplicates
    df1 = df_raw.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["airfoil_id", "Re", "alpha", "CL", "CD", "CM", "Top_Xtr", "Bot_Xtr"]
    )
    df1 = df1.drop_duplicates(subset=["airfoil_id", "Re", "alpha"]).copy()
    counts["After NaN/Dup drop"] = len(df1)

    # Rule 2: Physical bounds filter
    phys_mask = (
        (df1["CD"] > 0.001) & (df1["CD"] <= 0.35)
        & (df1["CL"].abs() <= 2.5)
        & (df1["CM"].abs() <= 0.5)
    )
    removed_phys = df1[~phys_mask].copy()
    removed_phys["drop_reason"] = "physical_bounds"
    df2 = df1[phys_mask].copy()
    counts["After physical bounds"] = len(df2)

    # Rule 3: Spike filter on |dCD / dalpha| within each (airfoil_id, Re) polar
    df2 = df2.sort_values(["airfoil_id", "Re", "alpha"]).reset_index(drop=True)
    dcd = df2.groupby(["airfoil_id", "Re"])["CD"].diff().abs()
    da = df2.groupby(["airfoil_id", "Re"])["alpha"].diff().abs().replace(0, np.nan)
    slope = (dcd / da).fillna(0.0)

    spike_mask = slope <= 0.08
    removed_spikes = df2[~spike_mask].copy()
    removed_spikes["drop_reason"] = "dCD_dalpha_spike"
    df_clean = df2[spike_mask].reset_index(drop=True)
    counts["After |dCD/dalpha| filter"] = len(df_clean)

    removed_all = pd.concat([removed_phys, removed_spikes], ignore_index=True)

    print(f"\n=== Cleaning Summary: {label} ===")
    for k, v in counts.items():
        print(f"  {k:28s}: {v:,}")
    print(f"  Total removed               : {counts['Raw rows'] - counts['After |dCD/dalpha| filter']:,}")
    print(f"  Unique airfoils retained    : {df_clean['airfoil_id'].nunique()}")
    return df_clean, counts, removed_all


def plot_cleaning_audit(counts: dict, out_fig: str = "figures/day7_cleaning_audit.png"):
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    labels = list(counts.keys())
    vals = list(counts.values())
    colors = ["#64748b", "#3b82f6", "#16a34a", "#0f766e"]

    bars = ax.bar(labels, vals, color=colors, width=0.52)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.012, f"{v:,}", ha="center", fontsize=9.5, fontweight="bold")

    ax.set_ylabel("Number of Aerodynamic Rows")
    ax.set_title("Day 7: XFOIL Dataset Cleaning & Outlier Filtering Audit", fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.12)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    print(f"\nSaved cleaning audit chart to : {out_fig}")


def main():
    # 1. Merge all Day 6 shards
    shard_files = sorted(glob.glob("data/raw/shards/part1_shard_*.parquet"))
    assert len(shard_files) > 0, "No Day 6 shard files found in data/raw/shards/!"
    df_pool_raw = pd.concat([pd.read_parquet(f) for f in shard_files], ignore_index=True)
    print(f"Merged {len(shard_files)} Day 6 shards -> {len(df_pool_raw):,} raw rows")

    # 2. Generate locked unseen benchmark polars
    df_bench_raw = generate_locked_benchmarks()

    # 3. Clean pool & benchmarks with identical physical rules
    df_pool_clean, pool_counts, removed_pool = apply_cleaning_rules(df_pool_raw, "Day 6 Training/Val/Test Pool")
    df_bench_clean, _, _ = apply_cleaning_rules(df_bench_raw, "Locked Unseen Benchmarks")

    # 4. Save cleaned Parquet tables
    df_pool_clean.to_parquet("data/processed/xfoil_cleaned.parquet", index=False)
    df_bench_clean.to_parquet("data/processed/xfoil_benchmarks_cleaned.parquet", index=False)
    print("\nSaved cleaned pool to         : data/processed/xfoil_cleaned.parquet")
    print("Saved cleaned benchmarks to   : data/processed/xfoil_benchmarks_cleaned.parquet")

    # 5. Print sample of removed rows to verify valid stall points are not discarded
    if not removed_pool.empty:
        print("\nSample of removed rows (inspect to confirm no valid stall points dropped):")
        cols = ["airfoil_id", "Re", "alpha", "CL", "CD", "CM", "drop_reason"]
        print(removed_pool[cols].head(10).to_string(index=False))

    # 6. Plot audit chart
    plot_cleaning_audit(pool_counts)


if __name__ == "__main__":
    main()