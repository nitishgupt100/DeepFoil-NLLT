import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from src.xfoil_runner import run_single_polar

# Locked unseen test benchmarks (excluded from training/val pool; run separately on Day 7)
LOCKED_BENCHMARKS = {
    "n0012", "naca0012",
    "naca2412",
    "naca0009", "n0009",
    "e387",
    "mh60",
}

REYNOLDS_GRID = [1.0e5, 2.0e5, 3.33e5, 5.0e5, 1.0e6]


def curate_airfoils(
    manifest_csv: str = "data/processed/uiuc_manifest.csv",
    cst_csv: str = "data/processed/uiuc_cst_weights.csv",
    n_target: int = 400,
    seed: int = 42,
) -> list[str]:
    """Stratified selection of n_target clean UIUC airfoils excluding locked benchmarks."""
    df_man = pd.read_csv(manifest_csv)
    df_cst = pd.read_csv(cst_csv)[["airfoil_id", "rmse"]]
    df = df_man.merge(df_cst, on="airfoil_id", how="inner")

    # Keep only clean CST fits and strictly exclude locked test benchmarks
    df = df[(df["rmse"] < 1e-3) & (~df["airfoil_id"].isin(LOCKED_BENCHMARKS))].copy()
    df = df.reset_index(drop=True)

    # 4x4 stratified sampling across max thickness and max camber
    df["t_bin"] = pd.qcut(df["max_thickness"], q=4, labels=False, duplicates="drop")
    df["c_bin"] = pd.qcut(df["max_camber"], q=4, labels=False, duplicates="drop")
    df["strata"] = df["t_bin"].astype(str) + "_" + df["c_bin"].astype(str)

    rng = np.random.default_rng(seed)
    groups = list(df.groupby("strata"))
    per_stratum = max(1, n_target // len(groups))

    selected = []
    for _, grp in groups:
        k = min(len(grp), per_stratum)
        selected.extend(rng.choice(grp["airfoil_id"].values, size=k, replace=False).tolist())

    if len(selected) < n_target:
        remaining = df[~df["airfoil_id"].isin(selected)]["airfoil_id"].values
        shortfall = min(len(remaining), n_target - len(selected))
        selected.extend(rng.choice(remaining, size=shortfall, replace=False).tolist())

    selected = sorted(selected[:n_target])
    assert set(selected).isdisjoint(LOCKED_BENCHMARKS), "Benchmark leaked into training pool!"
    return selected


def load_completed_pairs(shard_dir: str) -> set[tuple[str, float]]:
    """Read existing shards so interrupted sweeps resume without repeating polars."""
    completed = set()
    for fp in sorted(glob.glob(os.path.join(shard_dir, "part1_shard_*.parquet"))):
        sub = pd.read_parquet(fp, columns=["airfoil_id", "Re"]).drop_duplicates()
        for aid, re_val in zip(sub["airfoil_id"], sub["Re"]):
            completed.add((str(aid), float(re_val)))
    return completed


def run_day6_sweep(
    n_airfoils: int = 400,
    max_workers: int = 10,
    timeout_sec: int = 40,
    shard_size: int = 200,
    in_npz: str = "data/processed/uiuc_normalized.npz",
    shard_dir: str = "data/raw/shards",
    out_manifest: str = "data/processed/day6_curated_airfoils.csv",
    out_log: str = "data/raw/day6_convergence_log.csv",
):
    os.makedirs(shard_dir, exist_ok=True)
    selected_ids = curate_airfoils(n_target=n_airfoils)
    pd.DataFrame({"airfoil_id": selected_ids}).to_csv(out_manifest, index=False)

    completed_pairs = load_completed_pairs(shard_dir)
    existing_shards = sorted(glob.glob(os.path.join(shard_dir, "part1_shard_*.parquet")))
    shard_idx = len(existing_shards)

    data = np.load(in_npz)
    x = data["x_grid"]
    names = list(data["names"])
    y_uppers = data["y_upper"]
    y_lowers = data["y_lower"]

    tasks = []
    for aid in selected_ids:
        idx = names.index(aid)
        for re_val in REYNOLDS_GRID:
            if (aid, float(re_val)) not in completed_pairs:
                tasks.append((aid, x, y_uppers[idx], y_lowers[idx], re_val, timeout_sec))

    total_target = len(selected_ids) * len(REYNOLDS_GRID)
    print(f"Curated airfoils : {len(selected_ids)} (locked benchmarks excluded)")
    print(f"Total target     : {total_target} polars | Already done: {len(completed_pairs)} | Remaining: {len(tasks)}")
    if not tasks:
        print("All Part 1 polars are already completed in data/raw/shards/.")
        return

    print(f"Launching {len(tasks)} polars across {max_workers} CPU workers (timeout={timeout_sec}s)...")
    t0 = time.time()
    buffer_rows = []
    log_records = []
    status_counts = {}

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_single_polar, t) for t in tasks]
        for done_idx, fut in enumerate(as_completed(futures), start=1):
            aid, re_val, rows, status = fut.result()
            buffer_rows.extend(rows)
            status_counts[status] = status_counts.get(status, 0) + 1
            log_records.append({
                "airfoil_id": aid,
                "Re": float(re_val),
                "n_pts": len(rows),
                "status": status,
            })

            if done_idx % 50 == 0 or done_idx == len(tasks):
                elapsed = time.time() - t0
                eta_min = ((len(tasks) - done_idx) * (elapsed / done_idx)) / 60.0
                print(
                    f"  [{done_idx:4d}/{len(tasks)}] "
                    f"OK={status_counts.get('OK', 0):4d} | "
                    f"TO={status_counts.get('TIMEOUT', 0):3d} | "
                    f"elapsed={elapsed/60:5.1f}m | ETA={eta_min:4.1f}m"
                )

            if done_idx % shard_size == 0 and buffer_rows:
                shard_idx += 1
                shard_path = os.path.join(shard_dir, f"part1_shard_{shard_idx:03d}.parquet")
                pd.DataFrame(buffer_rows).to_parquet(shard_path, index=False)
                buffer_rows = []

    if buffer_rows:
        shard_idx += 1
        shard_path = os.path.join(shard_dir, f"part1_shard_{shard_idx:03d}.parquet")
        pd.DataFrame(buffer_rows).to_parquet(shard_path, index=False)

    df_log = pd.DataFrame(log_records)
    df_log.to_csv(out_log, index=False)

    elapsed_min = (time.time() - t0) / 60.0
    print("=" * 65)
    print(f"Finished {len(tasks)} polars in {elapsed_min:.2f} min ({(elapsed_min*60)/len(tasks):.2f}s/polar)")
    print(f"Status summary   : {status_counts}")
    print("\nConvergence Yield per Reynolds Number:")
    summary = df_log.groupby("Re").agg(
        attempted=("status", "size"),
        converged=("status", lambda s: (s == "OK").sum()),
        total_pts=("n_pts", "sum"),
    )
    summary["yield_pct"] = (summary["converged"] / summary["attempted"] * 100.0).round(1)
    print(summary.to_string())
    print(f"\nSaved shards to  : {shard_dir}/ ({shard_idx} shard files)")
    print(f"Saved log to     : {out_log}")


if __name__ == "__main__":
    run_day6_sweep()