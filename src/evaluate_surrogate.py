import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.model import DeepFoilMLP


def load_pinn_and_test_data(
    checkpoint_path: str = "models/pinn_surrogate.pt",
    stats_path: str = "data/processed/pinn_norm_stats.npz",
    test_parquet: str = "data/processed/test.parquet",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = np.load(stats_path, allow_pickle=True)
    feature_cols = list(stats["feature_cols"])
    x_mean = stats["x_mean"].astype(np.float32)
    x_std = stats["x_std"].astype(np.float32)
    y_mean = stats["y_mean"].astype(np.float32)
    y_std = stats["y_std"].astype(np.float32)

    model = DeepFoilMLP(
        in_dim=len(feature_cols),
        out_dim=3,
        hidden_dim=128,
        num_blocks=3,
        dropout=0.15,
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    df_test = pd.read_parquet(test_parquet)
    X_norm = (df_test[feature_cols].values.astype(np.float32) - x_mean) / x_std

    with torch.no_grad():
        y_pred_norm = model(torch.tensor(X_norm, device=device)).cpu().numpy()

    y_pred_trans = y_pred_norm * y_std + y_mean
    df_test = df_test.copy()
    df_test["CL_pred"] = y_pred_trans[:, 0]
    df_test["CD_pred"] = 10.0 ** y_pred_trans[:, 1]
    df_test["CM_pred"] = y_pred_trans[:, 2]

    return model, device, df_test, feature_cols


def compute_regime_metrics(df: pd.DataFrame, label: str):
    print(f"\n[{label}] (n={len(df):,} pts)")
    for col in ["CL", "CD", "CM"]:
        err = df[f"{col}_pred"].values - df[col].values
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((df[col].values - np.mean(df[col].values)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        print(f"  {col:2s} -> MAE: {mae:.5f} | RMSE: {rmse:.5f} | R^2: {r2:.4f}")


def analyze_per_airfoil_errors(
    df_test: pd.DataFrame,
    out_csv: str = "data/processed/day9_per_airfoil_errors.csv",
) -> pd.DataFrame:
    rows = []
    for aid, grp in df_test.groupby("airfoil_id"):
        cl_mae = float(np.mean(np.abs(grp["CL_pred"] - grp["CL"])))
        cd_mae = float(np.mean(np.abs(grp["CD_pred"] - grp["CD"])))
        cm_mae = float(np.mean(np.abs(grp["CM_pred"] - grp["CM"])))
        rows.append({
            "airfoil_id": aid,
            "n_pts": len(grp),
            "CL_MAE": cl_mae,
            "CD_MAE": cd_mae,
            "CM_MAE": cm_mae,
        })
    df_err = pd.DataFrame(rows).sort_values("CL_MAE").reset_index(drop=True)
    df_err.to_csv(out_csv, index=False)

    print("\nTop 5 Best Unseen Airfoils (by CL MAE):")
    print(df_err.head(5).to_string(index=False))
    print("\nTop 5 Hardest Unseen Airfoils (by CL MAE):")
    print(df_err.tail(5).to_string(index=False))
    print(f"\nSaved per-airfoil error table to: {out_csv}")
    return df_err


def benchmark_inference_speed(
    model: torch.nn.Module,
    device: torch.device,
    n_polars: int = 1000,
    pts_per_polar: int = 37,
    xfoil_sec_per_polar: float = 0.92,
):
    """Benchmark batched PyTorch inference vs. Day 5 parallel XFOIL speed."""
    total_pts = n_polars * pts_per_polar
    dummy_in = torch.randn(total_pts, 20, device=device)

    # Warm-up pass
    with torch.no_grad():
        _ = model(dummy_in[:1024])

    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model(dummy_in)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    ms_per_polar = (elapsed / n_polars) * 1000.0
    us_per_point = (elapsed / total_pts) * 1e6
    speedup = xfoil_sec_per_polar / (elapsed / n_polars)

    print("\n" + "=" * 65)
    print(f"Inference Speed Benchmark ({n_polars:,} polars = {total_pts:,} pts on {device}):")
    print(f"  Total wall time       : {elapsed:.4f} s")
    print(f"  Time per polar (37pt) : {ms_per_polar:.3f} ms/polar")
    print(f"  Time per single point : {us_per_point:.2f} us/pt")
    print(f"  Speedup vs. XFOIL     : {speedup:,.0f}x faster (vs. {xfoil_sec_per_polar:.2f}s/polar parallel XFOIL)")
    print("=" * 65)


def plot_parity(df_test: pd.DataFrame, out_fig: str = "figures/day9_parity_and_errors.png"):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    specs = [
        ("CL", r"$C_L$", "#2563eb"),
        ("CD", r"$C_D$", "#16a34a"),
        ("CM", r"$C_M$", "#ea580c"),
    ]

    for ax, (col, tex, color) in zip(axes, specs):
        y_t = df_test[col].values
        y_p = df_test[f"{col}_pred"].values
        mae = np.mean(np.abs(y_p - y_t))
        r2 = 1.0 - np.sum((y_p - y_t) ** 2) / np.sum((y_t - np.mean(y_t)) ** 2)

        ax.scatter(y_t, y_p, s=6, alpha=0.25, color=color, edgecolors="none")
        lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
        ax.plot(lims, lims, "k--", lw=1.5, label="Ideal (y = x)")
        ax.set_xlabel(f"XFOIL {tex}")
        ax.set_ylabel(f"DeepFoil PINN {tex}")
        ax.set_title(f"{tex} Parity | $R^2$={r2:.4f}, MAE={mae:.4f}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Day 9: Zero-Shot Parity Across All 38 Unseen Test Airfoils (4,254 pts)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    print(f"Saved parity plot to            : {out_fig}")


def plot_multire_benchmarks(
    df_test: pd.DataFrame,
    out_fig: str = "figures/day9_multire_benchmarks.png",
):
    benchmarks = [a for a in ["naca2412", "n0012"] if a in set(df_test["airfoil_id"])]
    if not benchmarks:
        benchmarks = sorted(df_test["airfoil_id"].unique())[:2]

    fig, axes = plt.subplots(len(benchmarks), 2, figsize=(12, 4.5 * len(benchmarks)))
    if len(benchmarks) == 1:
        axes = np.array([axes])

    colors = plt.cm.viridis(np.linspace(0.1, 0.85, 5))

    for row_idx, aid in enumerate(benchmarks):
        sub_foil = df_test[df_test["airfoil_id"] == aid]
        res = sorted(sub_foil["Re"].unique())

        for c_idx, re_val in enumerate(res):
            grp = sub_foil[sub_foil["Re"] == re_val].sort_values("alpha")
            color = colors[c_idx % len(colors)]
            lbl = f"Re={re_val:.1e}"

            # Lift curve
            axes[row_idx, 0].plot(grp["alpha"], grp["CL"], "o", ms=3.5, color=color, alpha=0.75)
            axes[row_idx, 0].plot(grp["alpha"], grp["CL_pred"], "-", lw=1.8, color=color, label=lbl)

            # Drag polar
            axes[row_idx, 1].plot(grp["CD"], grp["CL"], "o", ms=3.5, color=color, alpha=0.75)
            axes[row_idx, 1].plot(grp["CD_pred"], grp["CL_pred"], "-", lw=1.8, color=color, label=lbl)

        axes[row_idx, 0].set_title(f"Unseen {aid.upper()} — Multi-Re Lift (Dots: XFOIL, Lines: PINN)")
        axes[row_idx, 0].set_xlabel(r"$\alpha$ (deg)")
        axes[row_idx, 0].set_ylabel(r"$C_L$")
        axes[row_idx, 0].grid(True, alpha=0.3)
        axes[row_idx, 0].legend(fontsize=8)

        axes[row_idx, 1].set_title(f"Unseen {aid.upper()} — Multi-Re Drag Polar")
        axes[row_idx, 1].set_xlabel(r"$C_D$")
        axes[row_idx, 1].set_ylabel(r"$C_L$")
        axes[row_idx, 1].grid(True, alpha=0.3)
        axes[row_idx, 1].legend(fontsize=8)

    fig.suptitle("Day 9: Zero-Shot Multi-Reynolds Benchmark Verification", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    print(f"Saved multi-Re benchmark plot to: {out_fig}")


if __name__ == "__main__":
    model, device, df_test, _ = load_pinn_and_test_data()
    compute_regime_metrics(df_test, "Overall Test Set (38 Unseen Airfoils)")
    compute_regime_metrics(df_test[df_test["alpha"] <= 8.0], "Attached-Flow Regime (alpha <= 8 deg)")
    compute_regime_metrics(df_test[df_test["alpha"] > 8.0], "High-Alpha / Near-Stall (alpha > 8 deg)")
    analyze_per_airfoil_errors(df_test)
    benchmark_inference_speed(model, device)
    plot_parity(df_test)
    plot_multire_benchmarks(df_test)