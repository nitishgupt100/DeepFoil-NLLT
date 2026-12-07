import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = (
    [f"wu_{i}" for i in range(8)]
    + [f"wl_{i}" for i in range(8)]
    + ["dz_upper", "dz_lower", "alpha", "sin_alpha", "cos_alpha", "log10_Re"]
)
TARGET_COLS = ["CL", "log10_CD", "CM", "Top_Xtr", "Bot_Xtr"]


def engineer_features_and_merge(df: pd.DataFrame, df_cst: pd.DataFrame) -> pd.DataFrame:
    """Add physical transforms (sin/cos alpha, log10 Re, log10 CD) and merge 18 CST params."""
    out = df.copy()
    alpha_rad = np.deg2rad(out["alpha"].values)
    out["sin_alpha"] = np.sin(alpha_rad)
    out["cos_alpha"] = np.cos(alpha_rad)
    out["log10_Re"] = np.log10(out["Re"].values)
    out["log10_CD"] = np.log10(out["CD"].values)

    cst_cols = (
        ["airfoil_id", "dz_upper", "dz_lower"]
        + [f"wu_{i}" for i in range(8)]
        + [f"wl_{i}" for i in range(8)]
    )
    out = out.merge(df_cst[cst_cols], on="airfoil_id", how="inner")
    return out


def run_preprocessing(
    clean_parquet: str = "data/processed/xfoil_cleaned.parquet",
    bench_parquet: str = "data/processed/xfoil_benchmarks_cleaned.parquet",
    cst_csv: str = "data/processed/uiuc_cst_weights.csv",
    val_frac: float = 0.15,
    test_frac: float = 0.10,
    seed: int = 42,
):
    df_pool_raw = pd.read_parquet(clean_parquet)
    df_bench_raw = pd.read_parquet(bench_parquet)
    df_cst = pd.read_csv(cst_csv)

    df_pool = engineer_features_and_merge(df_pool_raw, df_cst)
    df_bench = engineer_features_and_merge(df_bench_raw, df_cst)

    # Strict airfoil-grouped split (75% train / 15% val / 10% test) on the 365-airfoil pool
    pool_airfoils = sorted(df_pool["airfoil_id"].unique().tolist())
    bench_ids = sorted(df_bench["airfoil_id"].unique().tolist())

    rng = np.random.default_rng(seed)
    shuffled = pool_airfoils.copy()
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_test = int(round(n_total * test_frac))
    n_val = int(round(n_total * val_frac))

    test_ids = sorted(shuffled[:n_test])
    val_ids = sorted(shuffled[n_test : n_test + n_val])
    train_ids = sorted(shuffled[n_test + n_val :])

    # Hard zero-leakage assertions across all 4 sets
    assert set(train_ids).isdisjoint(val_ids), "Leakage: train & val overlap!"
    assert set(train_ids).isdisjoint(test_ids), "Leakage: train & test overlap!"
    assert set(val_ids).isdisjoint(test_ids), "Leakage: val & test overlap!"
    assert set(train_ids).isdisjoint(bench_ids), "Leakage: train & locked benchmarks overlap!"
    assert set(val_ids).isdisjoint(bench_ids), "Leakage: val & locked benchmarks overlap!"
    assert set(test_ids).isdisjoint(bench_ids), "Leakage: test & locked benchmarks overlap!"

    df_train = df_pool[df_pool["airfoil_id"].isin(train_ids)].reset_index(drop=True)
    df_val = df_pool[df_pool["airfoil_id"].isin(val_ids)].reset_index(drop=True)
    df_test = df_pool[df_pool["airfoil_id"].isin(test_ids)].reset_index(drop=True)
    df_bench = df_bench.reset_index(drop=True)

    # Save processed splits
    df_train.to_parquet("data/processed/train.parquet", index=False)
    df_val.to_parquet("data/processed/val.parquet", index=False)
    df_test.to_parquet("data/processed/test.parquet", index=False)
    df_bench.to_parquet("data/processed/benchmarks_test.parquet", index=False)

    # Save reproducible airfoil split manifest (tracked in Git)
    split_rows = (
        [{"airfoil_id": a, "split": "train"} for a in train_ids]
        + [{"airfoil_id": a, "split": "val"} for a in val_ids]
        + [{"airfoil_id": a, "split": "test"} for a in test_ids]
        + [{"airfoil_id": a, "split": "locked_benchmark"} for a in bench_ids]
    )
    pd.DataFrame(split_rows).to_csv("data/processed/split_airfoils.csv", index=False)

    # Fit StandardScalers strictly on TRAIN split only
    os.makedirs("models", exist_ok=True)
    x_scaler = StandardScaler().fit(df_train[FEATURE_COLS].values.astype(np.float32))
    y_scaler = StandardScaler().fit(df_train[TARGET_COLS].values.astype(np.float32))

    with open("models/scalers.pkl", "wb") as f:
        pickle.dump(
            {
                "feature_cols": FEATURE_COLS,
                "target_cols": TARGET_COLS,
                "x_scaler": x_scaler,
                "y_scaler": y_scaler,
            },
            f,
        )

    print("=" * 62)
    print("Day 9 Leakage-Free Split & Preprocessing Summary")
    print("=" * 62)
    print(f"  Train            : {len(train_ids):3d} airfoils | {len(df_train):6,} rows")
    print(f"  Val              : {len(val_ids):3d} airfoils | {len(df_val):6,} rows")
    print(f"  Test (unseen)    : {len(test_ids):3d} airfoils | {len(df_test):6,} rows")
    print(f"  Locked Benchmarks: {len(bench_ids):3d} airfoils | {len(df_bench):6,} rows ({bench_ids})")
    print(f"  Features ({len(FEATURE_COLS)})     : 18 CST + alpha, sin_alpha, cos_alpha, log10_Re")
    print(f"  Targets  ({len(TARGET_COLS)})      : {TARGET_COLS}")
    print("  Zero-leakage assertions: PASSED")
    print("  Saved scalers to : models/scalers.pkl")
    print("  Saved manifest to: data/processed/split_airfoils.csv")

    # Verification density plot across Train, Val, Test
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    specs = [("CL", r"$C_L$"), ("log10_CD", r"$\log_{10}(C_D)$"), ("CM", r"$C_M$")]
    for ax, (col, tex) in zip(axes, specs):
        for lbl, sub, color in [
            ("Train", df_train, "#2563eb"),
            ("Val", df_val, "#16a34a"),
            ("Test", df_test, "#dc2626"),
        ]:
            ax.hist(
                sub[col],
                bins=40,
                density=True,
                histtype="step",
                lw=2.0,
                color=color,
                label=f"{lbl} ({len(sub):,})",
            )
        ax.set_title(f"{tex} Density Across Splits", fontweight="bold")
        ax.set_xlabel(tex)
        ax.set_ylabel("Density")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.suptitle(
        "Day 9: Leakage-Free Airfoil-Grouped Split Verification (75/15/10)",
        fontweight="bold",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig("figures/day9_split_verification.png", dpi=200)
    print("  Saved plot to    : figures/day9_split_verification.png")


if __name__ == "__main__":
    run_preprocessing()