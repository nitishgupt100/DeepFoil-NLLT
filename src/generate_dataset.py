import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.xfoil_runner import run_single_polar


def select_diverse_airfoils(
    manifest_csv: str = "data/processed/uiuc_manifest.csv",
    cst_csv: str = "data/processed/uiuc_cst_weights.csv",
    n_target: int = 350,
    seed: int = 42,
) -> list[str]:
    """
    Select n_target diverse airfoils with CST RMSE < 1e-3 using stratified
    sampling across thickness and camber bins, always including key benchmarks.
    """
    df_man = pd.read_csv(manifest_csv)
    df_cst = pd.read_csv(cst_csv)[["airfoil_id", "rmse"]]
    df = df_man.merge(df_cst, on="airfoil_id", how="inner")

    # Filter out poor CST fits so the surrogate trains on clean shapes
    df = df[df["rmse"] < 1e-3].copy().reset_index(drop=True)

    # Always include key benchmark airfoils if available
    must_have = [
        "naca2412", "n0012", "mh60", "e387", "clarky",
        "naca4412", "sd7037", "ag24", "s1223", "fx63137",
    ]
    selected = [a for a in must_have if a in set(df["airfoil_id"])]

    # Create 4x4 stratified bins on (max_thickness, max_camber)
    remaining = df[~df["airfoil_id"].isin(selected)].copy()
    remaining["t_bin"] = pd.qcut(remaining["max_thickness"], q=4, labels=False, duplicates="drop")
    remaining["c_bin"] = pd.qcut(remaining["max_camber"], q=4, labels=False, duplicates="drop")
    remaining["strata"] = remaining["t_bin"].astype(str) + "_" + remaining["c_bin"].astype(str)

    rng = np.random.default_rng(seed)
    n_needed = max(0, n_target - len(selected))

    # Sample proportionally from each stratum
    strata_groups = list(remaining.groupby("strata"))
    per_stratum = max(1, n_needed // len(strata_groups))

    extra = []
    for _, grp in strata_groups:
        k = min(len(grp), per_stratum)
        picks = rng.choice(grp["airfoil_id"].values, size=k, replace=False)
        extra.extend(picks.tolist())

    # Top up randomly if rounding left us slightly short of n_target
    selected.extend(extra)
    if len(selected) < n_target:
        pool = remaining[~remaining["airfoil_id"].isin(selected)]["airfoil_id"].values
        shortfall = min(len(pool), n_target - len(selected))
        selected.extend(rng.choice(pool, size=shortfall, replace=False).tolist())

    return sorted(selected[:n_target])


def generate_full_dataset(
    n_airfoils: int = 350,
    reynolds_grid: list[float] | None = None,
    in_npz: str = "data/processed/uiuc_normalized.npz",
    out_parquet: str = "data/processed/xfoil_dataset_raw.parquet",
    out_list_csv: str = "data/processed/selected_airfoils_day5.csv",
    max_workers: int | None = None,
    timeout_sec: int = 25,
    checkpoint_every: int = 250,
):
    if reynolds_grid is None:
        # 5 log-spaced Reynolds numbers in [1e5, 1e6], including AS2050 Re = 3.33e5
        reynolds_grid = [1.0e5, 1.8e5, 3.33e5, 5.6e5, 1.0e6]

    selected_ids = select_diverse_airfoils(n_target=n_airfoils)
    pd.DataFrame({"airfoil_id": selected_ids}).to_csv(out_list_csv, index=False)

    data = np.load(in_npz)
    x = data["x_grid"]
    names = list(data["names"])
    y_uppers = data["y_upper"]
    y_lowers = data["y_lower"]

    tasks = []
    for aid in selected_ids:
        idx = names.index(aid)
        for re_val in reynolds_grid:
            tasks.append((aid, x, y_uppers[idx], y_lowers[idx], re_val, timeout_sec))

    if max_workers is None:
        max_workers = max(1, (os.cpu_count() or 2) - 1)

    total_tasks = len(tasks)
    print(f"Selected {len(selected_ids)} diverse airfoils x {len(reynolds_grid)} Re = {total_tasks} polars")
    print(f"Running across {max_workers} CPU workers (checkpointing every {checkpoint_every} polars)...")
    t0 = time.time()

    all_rows = []
    status_counts = {}

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_single_polar, t) for t in tasks]
        for done_idx, fut in enumerate(as_completed(futures), start=1):
            aid, re_val, rows, status = fut.result()
            all_rows.extend(rows)
            status_counts[status] = status_counts.get(status, 0) + 1

            if done_idx % 50 == 0 or done_idx == total_tasks:
                elapsed = time.time() - t0
                rate = elapsed / done_idx
                eta_min = (total_tasks - done_idx) * rate / 60.0
                print(
                    f"  [{done_idx:4d}/{total_tasks}] "
                    f"pts={len(all_rows):6d} | "
                    f"OK={status_counts.get('OK', 0):4d} | "
                    f"elapsed={elapsed/60:5.1f}m | ETA={eta_min:4.1f}m"
                )

            if done_idx % checkpoint_every == 0 and all_rows:
                pd.DataFrame(all_rows).to_parquet(out_parquet, index=False)

    elapsed = time.time() - t0
    df = pd.DataFrame(all_rows)
    if not df.empty:
        df = df.sort_values(["airfoil_id", "Re", "alpha"]).reset_index(drop=True)
        df.to_parquet(out_parquet, index=False)

    print("=" * 65)
    print(f"Finished {total_tasks} polars in {elapsed/60:.2f} min ({elapsed/total_tasks:.2f}s/polar)")
    print(f"Total converged data points : {len(df):,}")
    print(f"Unique airfoils converged   : {df['airfoil_id'].nunique()} / {len(selected_ids)}")
    print(f"Status summary              : {status_counts}")
    print(f"Saved raw dataset to        : {out_parquet}")
    print(f"Saved airfoil list to       : {out_list_csv}")
    return df


def plot_dataset_coverage(
    df: pd.DataFrame,
    out_fig: str = "figures/day5_dataset_coverage.png",
):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    # 1. CL distribution
    axes[0].hist(df["CL"].clip(-1.0, 2.2), bins=50, color="#2563eb", alpha=0.85, edgecolor="white")
    axes[0].set_title(r"$C_L$ Distribution")
    axes[0].set_xlabel(r"$C_L$")
    axes[0].set_ylabel("Count")
    axes[0].grid(True, alpha=0.3)

    # 2. CD distribution (clipped to physical range for visibility)
    axes[1].hist(df["CD"].clip(0.0, 0.15), bins=50, color="#16a34a", alpha=0.85, edgecolor="white")
    axes[1].set_title(r"$C_D$ Distribution (0 to 0.15)")
    axes[1].set_xlabel(r"$C_D$")
    axes[1].grid(True, alpha=0.3)

    # 3. Converged points per Reynolds number
    re_counts = df.groupby("Re").size()
    axes[2].bar([f"{r:.1e}" for r in re_counts.index], re_counts.values, color="#ea580c", alpha=0.85)
    axes[2].set_title("Converged Points per Reynolds Number")
    axes[2].set_xlabel("Re")
    axes[2].tick_params(axis="x", rotation=25)
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        f"Day 5: Multi-Re XFOIL Training Dataset ({len(df):,} pts, {df['airfoil_id'].nunique()} Airfoils)",
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    print(f"Saved coverage plot         : {out_fig}")


if __name__ == "__main__":
    df_full = generate_full_dataset(n_airfoils=350)
    if not df_full.empty:
        plot_dataset_coverage(df_full)