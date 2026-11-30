import glob
import os
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


def cosine_grid(n_points: int = 81) -> np.ndarray:
    """Generate a cosine-spaced x-grid from 0 (LE) to 1 (TE)."""
    theta = np.linspace(0.0, np.pi, n_points)
    return 0.5 * (1.0 - np.cos(theta))


def parse_dat_file(filepath: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Parse a UIUC .dat file (Selig or Lednicer format) into (x, y) arrays."""
    coords = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    for line in lines[1:]:  # Skip header/name line
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                x_val, y_val = float(parts[0]), float(parts[1])
                # Skip Lednicer point-count header lines (e.g., "65.0 65.0")
                if x_val > 1.5 and y_val > 1.5 and len(coords) == 0:
                    continue
                coords.append((x_val, y_val))
            except ValueError:
                continue

    if len(coords) < 20:
        return None

    pts = np.array(coords, dtype=np.float64)
    return pts[:, 0], pts[:, 1]


def split_and_normalize(
    x: np.ndarray, y: np.ndarray, x_grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Normalize chord to [0, 1], align LE to (0, 0), split into upper/lower
    surfaces, and resample onto x_grid using shape-preserving PCHIP interpolation.
    """
    # 1. Normalize x to [0, 1] and shift LE y to 0
    x_min, x_max = np.min(x), np.max(x)
    chord = x_max - x_min
    if chord <= 1e-6:
        return None

    x = (x - x_min) / chord
    y = y / chord

    # Find leading-edge index (minimum x)
    le_idx = int(np.argmin(x))
    y = y - y[le_idx]

    # 2. Split into two branches around LE (handles Selig TE->LE->TE)
    x_part1, y_part1 = x[: le_idx + 1], y[: le_idx + 1]
    x_part2, y_part2 = x[le_idx:], y[le_idx:]

    # Handle Lednicer format (LE->TE, then LE->TE) if le_idx is at the start
    if le_idx < 3:
        # Find where x jumps back toward 0 (start of lower surface)
        jumps = np.where(np.diff(x) < -0.5)[0]
        if len(jumps) == 0:
            return None
        split_idx = jumps[0] + 1
        x_part1, y_part1 = x[:split_idx], y[:split_idx]
        x_part2, y_part2 = x[split_idx:], y[split_idx:]

    if len(x_part1) < 10 or len(x_part2) < 10:
        return None

    # Sort both branches from LE (0) to TE (1) and drop duplicate x values
    def clean_branch(xb, yb):
        order = np.argsort(xb)
        xb, yb = xb[order], yb[order]
        unique_mask = np.concatenate(([True], np.diff(xb) > 1e-7))
        return xb[unique_mask], yb[unique_mask]

    x1, y1 = clean_branch(x_part1, y_part1)
    x2, y2 = clean_branch(x_part2, y_part2)

    if x1[0] > 0.02 or x1[-1] < 0.98 or x2[0] > 0.02 or x2[-1] < 0.98:
        return None

    # 3. Resample onto common cosine grid
    try:
        y1_grid = PchipInterpolator(x1, y1)(x_grid)
        y2_grid = PchipInterpolator(x2, y2)(x_grid)
    except Exception:
        return None

    # Identify which branch is upper vs lower
    if np.mean(y1_grid) >= np.mean(y2_grid):
        y_upper, y_lower = y1_grid, y2_grid
    else:
        y_upper, y_lower = y2_grid, y1_grid

    # 4. Physical sanity checks
    thickness = y_upper - y_lower
    max_thick = np.max(thickness)

    # Reject self-intersecting surfaces (allow tiny numerical tolerance at LE/TE)
    if np.min(thickness[2:-2]) < -1e-4:
        return None
    # Reject ultra-thin (< 3% chord) or extreme blunt bodies (> 35% chord)
    if max_thick < 0.03 or max_thick > 0.35:
        return None
    # Reject huge open trailing edges (> 3% chord)
    if abs(y_upper[-1] - y_lower[-1]) > 0.03:
        return None

    return y_upper, y_lower


def build_uiuc_archive(
    raw_dir: str = "data/raw/uiuc_raw",
    out_npz: str = "data/processed/uiuc_normalized.npz",
    out_csv: str = "data/processed/uiuc_manifest.csv",
    n_points: int = 81,
):
    x_grid = cosine_grid(n_points)
    dat_files = sorted(glob.glob(os.path.join(raw_dir, "*.dat")))

    names, y_uppers, y_lowers, records = [], [], [], []
    rejected = 0

    for fp in dat_files:
        name = os.path.splitext(os.path.basename(fp))[0].lower()
        parsed = parse_dat_file(fp)
        if parsed is None:
            rejected += 1
            continue

        res = split_and_normalize(parsed[0], parsed[1], x_grid)
        if res is None:
            rejected += 1
            continue

        yu, yl = res
        thickness = yu - yl
        camber = 0.5 * (yu + yl)

        names.append(name)
        y_uppers.append(yu)
        y_lowers.append(yl)
        records.append({
            "airfoil_id": name,
            "max_thickness": float(np.max(thickness)),
            "x_max_thickness": float(x_grid[np.argmax(thickness)]),
            "max_camber": float(np.max(np.abs(camber))),
            "te_thickness": float(yu[-1] - yl[-1]),
        })

    np.savez_compressed(
        out_npz,
        x_grid=x_grid,
        names=np.array(names),
        y_upper=np.array(y_uppers, dtype=np.float64),
        y_lower=np.array(y_lowers, dtype=np.float64),
    )
    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)

    print(f"Total .dat files scanned : {len(dat_files)}")
    print(f"Valid normalized airfoils: {len(names)}")
    print(f"Rejected / malformed     : {rejected}")
    print(f"Saved archive to         : {out_npz}")
    print(f"Saved manifest to        : {out_csv}")


if __name__ == "__main__":
    build_uiuc_archive()