import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


FEATURE_COLS = (
    [f"wu_{i}" for i in range(8)]
    + [f"wl_{i}" for i in range(8)]
    + ["dz_upper", "dz_lower", "alpha", "log10_Re"]
)
TARGET_COLS = ["CL", "CD", "CM"]


def clean_and_merge(
    raw_parquet: str = "data/processed/xfoil_dataset_raw.parquet",
    cst_csv: str = "data/processed/uiuc_cst_weights.csv",
) -> pd.DataFrame:
    df_raw = pd.read_parquet(raw_parquet)
    df_cst = pd.read_csv(cst_csv)

    n_start = len(df_raw)

    # 1. Drop NaNs, infs, and exact duplicates
    df = df_raw.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["airfoil_id", "Re", "alpha", "CL", "CD", "CM"]
    )
    df = df.drop_duplicates(subset=["airfoil_id", "Re", "alpha"]).copy()

    # 2. Physical & numerical outlier filters
    mask = (
        (df["CD"] >= 0.002) & (df["CD"] <= 0.12)
        & (df["CL"] >= -1.5) & (df["CL"] <= 2.3)
        & (df["CM"] >= -0.5) & (df["CM"] <= 0.5)
    )
    df = df[mask].copy()

    # 3. Feature engineering: log10(Re) scales [1e5, 1e6] cleanly to [5.0, 6.0]
    df["log10_Re"] = np.log10(df["Re"])

    # 4. Merge 18 CST geometry parameters onto every aerodynamic row
    cst_cols = ["airfoil_id", "dz_upper", "dz_lower"] + [f"wu_{i}" for i in range(8)] + [f"wl_{i}" for i in range(8)]
    df = df.merge(df_cst[cst_cols], on="airfoil_id", how="inner")

    n_clean = len(df)
    print(f"Raw rows loaded          : {n_start:,}")
    print(f"Rows after cleaning      : {n_clean:,} (removed {n_start - n_clean:,} outliers/dups)")
    print(f"Unique airfoils retained : {df['airfoil_id'].nunique()}")
    return df


def split_by_airfoil(
    df: pd.DataFrame,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
):
    """
    Split dataset strictly by airfoil_id (no airfoil appears in more than one split).
    Locks key benchmark airfoils into the test set for zero-shot evaluation.
    """
    all_airfoils = sorted(df["airfoil_id"].unique().tolist())
    n_total = len(all_airfoils)

    # Hold out key benchmarks in the test set if present
    locked_test = [a for a in ["naca2412", "mh60", "n0012"] if a in all_airfoils]
    pool = [a for a in all_airfoils if a not in locked_test]

    rng = np.random.default_rng(seed)
    rng.shuffle(pool)

    n_test = max(len(locked_test), int(round(n_total * test_frac)))
    n_val = int(round(n_total * val_frac))

    extra_test = pool[: n_test - len(locked_test)]
    test_ids = sorted(locked_test + extra_test)
    val_ids = sorted(pool[len(extra_test) : len(extra_test) + n_val])
    train_ids = sorted(pool[len(extra_test) + n_val :])

    # Hard assertion: zero data leakage across splits
    assert len(set(train_ids) & set(val_ids)) == 0, "Leakage between train and val!"
    assert len(set(train_ids) & set(test_ids)) == 0, "Leakage between train and test!"
    assert len(set(val_ids) & set(test_ids)) == 0, "Leakage between val and test!"

    df_train = df[df["airfoil_id"].isin(train_ids)].reset_index(drop=True)
    df_val = df[df["airfoil_id"].isin(val_ids)].reset_index(drop=True)
    df_test = df[df["airfoil_id"].isin(test_ids)].reset_index(drop=True)

    print("-" * 55)
    print(f"Train split : {len(train_ids):3d} airfoils | {len(df_train):6,} rows")
    print(f"Val split   : {len(val_ids):3d} airfoils | {len(df_val):6,} rows")
    print(f"Test split  : {len(test_ids):3d} airfoils | {len(df_test):6,} rows")
    print(f"Locked test benchmarks: {locked_test}")

    return df_train, df_val, df_test, train_ids, val_ids, test_ids


def save_outputs_and_stats(df_train, df_val, df_test, train_ids, val_ids, test_ids):
    df_train.to_parquet("data/processed/train.parquet", index=False)
    df_val.to_parquet("data/processed/val.parquet", index=False)
    df_test.to_parquet("data/processed/test.parquet", index=False)

    # Save airfoil split manifest (small CSV, tracked in Git for reproducibility)
    split_rows = (
        [{"airfoil_id": a, "split": "train"} for a in train_ids]
        + [{"airfoil_id": a, "split": "val"} for a in val_ids]
        + [{"airfoil_id": a, "split": "test"} for a in test_ids]
    )
    pd.DataFrame(split_rows).to_csv("data/processed/split_airfoils.csv", index=False)

    # Fit normalization stats on TRAIN SET ONLY
    X_train = df_train[FEATURE_COLS].values.astype(np.float32)
    y_train = df_train[TARGET_COLS].values.astype(np.float32)

    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0)
    x_std[x_std < 1e-8] = 1.0  # guard against zero-variance columns

    y_mean = y_train.mean(axis=0)
    y_std = y_train.std(axis=0)
    y_std[y_std < 1e-8] = 1.0

    np.savez(
        "data/processed/normalization_stats.npz",
        feature_cols=np.array(FEATURE_COLS),
        target_cols=np.array(TARGET_COLS),
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
    )
    print("-" * 55)
    print("Saved splits  : data/processed/{train,val,test}.parquet")
    print("Saved manifest: data/processed/split_airfoils.csv")
    print("Saved scalers : data/processed/normalization_stats.npz")


def plot_split_distributions(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    out_fig: str = "figures/day6_clean_splits.png",
):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    splits = [("Train", df_train, "#2563eb"), ("Val", df_val, "#16a34a"), ("Test", df_test, "#dc2626")]

    for ax, col in zip(axes, TARGET_COLS):
        for label, sub_df, color in splits:
            ax.hist(
                sub_df[col],
                bins=45,
                density=True,
                histtype="step",
                lw=2.0,
                color=color,
                label=f"{label} (n={len(sub_df):,})",
            )
        ax.set_title(f"{col} Density Across Splits")
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Day 6: Cleaned Dataset & Airfoil-Grouped Split Verification", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    print(f"Saved plot    : {out_fig}")


if __name__ == "__main__":
    df_clean = clean_and_merge()
    df_train, df_val, df_test, train_ids, val_ids, test_ids = split_by_airfoil(df_clean)
    save_outputs_and_stats(df_train, df_val, df_test, train_ids, val_ids, test_ids)
    plot_split_distributions(df_train, df_val, df_test)