import os
import time
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


XFOIL_EXE = os.path.abspath("bin/xfoil.exe")


def write_selig_dat(filepath: str, name: str, x: np.ndarray, yu: np.ndarray, yl: np.ndarray):
    """Write normalized upper/lower coordinates in Selig order (TE -> LE -> TE)."""
    x_selig = np.concatenate([x[::-1], x[1:]])
    y_selig = np.concatenate([yu[::-1], yl[1:]])
    with open(filepath, "w", encoding="ascii") as f:
        f.write(f"{name}\n")
        for xi, yi in zip(x_selig, y_selig):
            f.write(f"  {xi:10.6f}  {yi:10.6f}\n")


def parse_polar_file(filepath: str, airfoil_id: str, reynolds: float) -> list[dict]:
    """Parse XFOIL PACC output table into structured rows."""
    rows = []
    if not os.path.exists(filepath):
        return rows

    with open(filepath, "r", encoding="ascii", errors="ignore") as f:
        lines = f.readlines()

    data_started = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("------"):
            data_started = True
            continue
        if not data_started or not stripped:
            continue

        parts = stripped.split()
        if len(parts) >= 7:
            try:
                rows.append({
                    "airfoil_id": airfoil_id,
                    "Re": float(reynolds),
                    "alpha": float(parts[0]),
                    "CL": float(parts[1]),
                    "CD": float(parts[2]),
                    "CDp": float(parts[3]),
                    "CM": float(parts[4]),
                    "Top_Xtr": float(parts[5]),
                    "Bot_Xtr": float(parts[6]),
                })
            except ValueError:
                continue
    return rows


def run_single_polar(task: tuple) -> tuple[str, float, list[dict], str]:
    """
    Worker function: runs one (airfoil, Re) viscous polar in an isolated temp folder.
    Returns (airfoil_id, Re, parsed_rows, status_message).
    """
    airfoil_id, x, yu, yl, reynolds, timeout_sec = task

    with tempfile.TemporaryDirectory() as tmpdir:
        dat_path = os.path.join(tmpdir, "foil.dat")
        polar_path = os.path.join(tmpdir, "polar.txt")
        write_selig_dat(dat_path, airfoil_id, x, yu, yl)

        # Headless XFOIL command script (outward sweep from alpha = 0 deg)
        commands = (
            "PLOP\n"
            "G\n"
            "\n"
            "LOAD foil.dat\n"
            "PANE\n"
            "PPAR\n"
            "N 200\n"
            "\n"
            "\n"
            "OPER\n"
            f"VISC {int(reynolds)}\n"
            "ITER 150\n"
            "PACC\n"
            "polar.txt\n"
            "\n"
            "ASEQ 0 14 0.5\n"
            "ASEQ -0.5 -4 -0.5\n"
            "PACC\n"
            "\n"
            "QUIT\n"
        )

        try:
            subprocess.run(
                [XFOIL_EXE],
                input=commands,
                text=True,
                cwd=tmpdir,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_sec,
            )
            rows = parse_polar_file(polar_path, airfoil_id, reynolds)
            status = "OK" if len(rows) > 0 else "NO_CONVERGENCE"
            return airfoil_id, reynolds, rows, status
        except subprocess.TimeoutExpired:
            return airfoil_id, reynolds, [], "TIMEOUT"
        except Exception as exc:
            return airfoil_id, reynolds, [], f"ERROR: {exc}"


def run_batch(
    airfoil_ids: list[str],
    reynolds_list: list[float],
    in_npz: str = "data/processed/uiuc_normalized.npz",
    out_parquet: str = "data/processed/day4_smoke_test.parquet",
    max_workers: int | None = None,
    timeout_sec: int = 25,
) -> pd.DataFrame:
    data = np.load(in_npz)
    x = data["x_grid"]
    names = list(data["names"])
    y_uppers = data["y_upper"]
    y_lowers = data["y_lower"]

    tasks = []
    for aid in airfoil_ids:
        if aid not in names:
            print(f"[WARN] Airfoil '{aid}' not found in archive, skipping.")
            continue
        idx = names.index(aid)
        for re_val in reynolds_list:
            tasks.append((aid, x, y_uppers[idx], y_lowers[idx], re_val, timeout_sec))

    if max_workers is None:
        max_workers = max(1, (os.cpu_count() or 2) - 1)

    print(f"Launching {len(tasks)} XFOIL polars across {max_workers} CPU workers...")
    t0 = time.time()

    all_rows = []
    status_counts = {}

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_single_polar, t) for t in tasks]
        for done_idx, fut in enumerate(as_completed(futures), start=1):
            aid, re_val, rows, status = fut.result()
            all_rows.extend(rows)
            status_counts[status] = status_counts.get(status, 0) + 1
            print(f"  [{done_idx:02d}/{len(tasks):02d}] {aid:10s} | Re={re_val:8.0f} | pts={len(rows):2d} | {status}")

    elapsed = time.time() - t0
    df = pd.DataFrame(all_rows)
    if not df.empty:
        df = df.sort_values(["airfoil_id", "Re", "alpha"]).reset_index(drop=True)
        df.to_parquet(out_parquet, index=False)

    print("-" * 55)
    print(f"Completed in {elapsed:.1f}s ({elapsed / max(1, len(tasks)):.2f}s / polar effective)")
    print(f"Total converged data points : {len(df)}")
    print(f"Status summary              : {status_counts}")
    print(f"Saved dataset to            : {out_parquet}")
    return df


def plot_smoke_test(df: pd.DataFrame, out_fig: str = "figures/day4_xfoil_batch_check.png"):
    sub = df[df["airfoil_id"] == "naca2412"]
    if sub.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for re_val, grp in sub.groupby("Re"):
        label = f"Re = {re_val:.2e}"
        axes[0].plot(grp["alpha"], grp["CL"], "-o", ms=3, label=label)
        axes[1].plot(grp["CD"], grp["CL"], "-o", ms=3, label=label)

    axes[0].set_xlabel(r"$\alpha$ (deg)")
    axes[0].set_ylabel(r"$C_L$")
    axes[0].set_title("NACA 2412: Lift Curve vs. Reynolds Number")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_xlabel(r"$C_D$")
    axes[1].set_ylabel(r"$C_L$")
    axes[1].set_title("NACA 2412: Drag Polar vs. Reynolds Number")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Day 4: Parallel XFOIL Runner Verification", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    print(f"Saved verification plot     : {out_fig}")


if __name__ == "__main__":
    benchmark_airfoils = ["naca2412", "n0012", "mh60", "e387", "clarky"]
    reynolds_grid = [1e5, 3.33e5, 1e6]
    df_smoke = run_batch(benchmark_airfoils, reynolds_grid)
    plot_smoke_test(df_smoke)