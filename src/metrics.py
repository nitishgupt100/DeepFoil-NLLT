import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance


def to_physical_preds(y_pred: np.ndarray) -> dict[str, np.ndarray]:
    """Convert raw model outputs [CL, log10_CD, CM, Top_Xtr, Bot_Xtr] to physical units."""
    return {
        "CL": y_pred[:, 0],
        "CD": 10.0 ** np.clip(y_pred[:, 1], -4.0, 0.5),
        "CM": y_pred[:, 2],
        "Top_Xtr": np.clip(y_pred[:, 3], 0.0, 1.0),
        "Bot_Xtr": np.clip(y_pred[:, 4], 0.0, 1.0),
    }


def compute_regime_metrics(
    df_true: pd.DataFrame,
    preds: dict[str, np.ndarray],
    model_name: str = "HistGBDT_Tuned",
) -> pd.DataFrame:
    """Compute MAE, RMSE, MAPE (for CD), and R^2 across 4 aerodynamic regimes + Overall."""
    regimes = {
        "Overall": np.ones(len(df_true), dtype=bool),
        "Attached_Cruise (|alpha|<=6)": df_true["alpha"].abs().values <= 6.0,
        "Near_Stall (alpha>10)": df_true["alpha"].values > 10.0,
        "Low_Re (Re<=1e5)": df_true["Re"].values <= 1.0e5 + 1.0,
        "High_Re (Re>=3e5)": df_true["Re"].values >= 3.0e5 - 1.0,
    }

    rows = []
    for reg_name, mask in regimes.items():
        n_pts = int(mask.sum())
        if n_pts == 0:
            continue
        for col in ["CL", "CD", "CM", "Top_Xtr", "Bot_Xtr"]:
            y_t = df_true[col].values[mask]
            y_p = preds[col][mask]
            err = y_p - y_t
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err ** 2)))
            ss_res = float(np.sum(err ** 2))
            ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            mape = float(np.mean(np.abs(err) / np.maximum(np.abs(y_t), 1e-6)) * 100.0) if col == "CD" else np.nan
            rows.append({
                "model": model_name,
                "regime": reg_name,
                "n_pts": n_pts,
                "target": col,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
                "CD_MAPE_pct": mape,
            })
    return pd.DataFrame(rows)


def analyze_airfoil_errors(
    df_test: pd.DataFrame,
    preds: dict[str, np.ndarray],
    out_csv: str = "data/processed/day12_gbdt_airfoil_errors.csv",
) -> pd.DataFrame:
    """Rank unseen test airfoils by CL and CD MAE."""
    df_eval = df_test.copy()
    for col in ["CL", "CD", "CM"]:
        df_eval[f"{col}_err"] = np.abs(preds[col] - df_eval[col].values)

    df_af = (
        df_eval.groupby("airfoil_id")
        .agg(
            n_pts=("CL", "size"),
            CL_MAE=("CL_err", "mean"),
            CD_MAE=("CD_err", "mean"),
            CM_MAE=("CM_err", "mean"),
        )
        .sort_values("CL_MAE")
        .reset_index()
    )
    df_af.to_csv(out_csv, index=False)
    print("\nTop 5 Best Unseen Airfoils (GBDT by CL MAE):")
    print(df_af.head(5).to_string(index=False))
    print("\nTop 5 Hardest Unseen Airfoils (GBDT by CL MAE):")
    print(df_af.tail(5).to_string(index=False))
    print(f"Saved per-airfoil errors to: {out_csv}")
    return df_af


def plot_naca2412_jagged_artifacts(
    model,
    feature_cols: list[str],
    df_bench: pd.DataFrame,
    out_fig: str = "figures/day12_naca2412_jagged_tree.png",
):
    """Evaluate GBDT on unseen NACA 2412 at Re=3.33e5 on a fine 0.05-deg grid to expose step artifacts."""
    sub = df_bench[(df_bench["airfoil_id"] == "naca2412") & (np.isclose(df_bench["Re"], 3.33e5))].sort_values("alpha")
    assert not sub.empty, "NACA 2412 at Re=3.33e5 not found in benchmarks_test.parquet!"

    # Build a dense 0.05-deg alpha sweep using NACA 2412's exact CST weights
    alpha_fine = np.linspace(-4.0, 14.0, 361)
    base_row = sub.iloc[0]
    df_fine = pd.DataFrame({col: np.full(len(alpha_fine), base_row[col]) for col in feature_cols})
    df_fine["alpha"] = alpha_fine
    df_fine["sin_alpha"] = np.sin(np.deg2rad(alpha_fine))
    df_fine["cos_alpha"] = np.cos(np.deg2rad(alpha_fine))
    df_fine["log10_Re"] = np.log10(3.33e5)

    preds_fine = to_physical_preds(model.predict(df_fine[feature_cols].values.astype(np.float32)))
    dcl_dalpha = np.gradient(preds_fine["CL"], alpha_fine)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # Panel 1: Lift Curve
    axes[0].plot(sub["alpha"], sub["CL"], "ko", ms=4, label="XFOIL Ground Truth")
    axes[0].plot(alpha_fine, preds_fine["CL"], "r-", lw=1.6, label="GBDT (0.05° sweep)")
    axes[0].set_title(r"Unseen NACA 2412 Lift ($Re=3.33\times10^5$)", fontweight="bold")
    axes[0].set_xlabel(r"$\alpha$ (deg)")
    axes[0].set_ylabel(r"$C_L$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Panel 2: Drag Polar
    axes[1].plot(sub["CD"], sub["CL"], "ko", ms=4, label="XFOIL Ground Truth")
    axes[1].plot(preds_fine["CD"], preds_fine["CL"], "r-", lw=1.6, label="GBDT (0.05° sweep)")
    axes[1].set_title("Unseen NACA 2412 Drag Polar (Jagged Steps)", fontweight="bold")
    axes[1].set_xlabel(r"$C_D$")
    axes[1].set_ylabel(r"$C_L$")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    # Panel 3: Numerical Derivative dCL/dalpha (Exposes Zero / Spiky Gradients)
    axes[2].plot(alpha_fine, dcl_dalpha, "b-", lw=1.2)
    axes[2].axhline(0.11, color="k", ls="--", lw=1.0, label=r"Thin-airfoil $2\pi\approx0.11$/deg")
    axes[2].set_title(r"GBDT Finite-Diff $\partial C_L/\partial \alpha$ (Non-Differentiable)", fontweight="bold")
    axes[2].set_xlabel(r"$\alpha$ (deg)")
    axes[2].set_ylabel(r"$\partial C_L / \partial \alpha$ (per deg)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8.5)

    fig.suptitle("Day 12: Why Tree Models Fail Inverse Design — Piecewise-Constant Artifacts on NACA 2412", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved NACA 2412 polar plot : {out_fig}")


def plot_diagnostics(
    model,
    feature_cols: list[str],
    df_test: pd.DataFrame,
    preds: dict[str, np.ndarray],
    out_fig: str = "figures/day12_gbdt_diagnostics.png",
):
    """Plot (1) CL MAE heatmap across (Re, alpha_bin) and (2) Permutation importance for CL."""
    df_err = df_test[["Re", "alpha"]].copy()
    df_err["abs_cl_err"] = np.abs(preds["CL"] - df_test["CL"].values)
    df_err["alpha_bin"] = pd.cut(df_err["alpha"], bins=[-5, 0, 4, 8, 11, 15], labels=["-4..0", "0..4", "4..8", "8..11", "11..14"])
    pivot = df_err.pivot_table(index="Re", columns="alpha_bin", values="abs_cl_err", aggfunc="mean", observed=False)

    # Permutation importance on the CL estimator (estimators_[0]) using unseen test set
    X_test = df_test[feature_cols].values.astype(np.float32)
    y_cl = df_test["CL"].values.astype(np.float32)
    perm = permutation_importance(model.estimators_[0], X_test, y_cl, n_repeats=5, random_state=42, n_jobs=-1)
    top_idx = np.argsort(perm.importances_mean)[-10:]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    # Panel 1: Residual Heatmap
    im = axes[0].imshow(pivot.values, aspect="auto", cmap="magma_r")
    axes[0].set_yticks(range(len(pivot.index)))
    axes[0].set_yticklabels([f"{r:.1e}" for r in pivot.index])
    axes[0].set_xticks(range(len(pivot.columns)))
    axes[0].set_xticklabels(pivot.columns)
    axes[0].set_xlabel(r"Angle of Attack Bin $\alpha$ (deg)")
    axes[0].set_ylabel("Reynolds Number")
    axes[0].set_title(r"Mean $|C_L|$ Error Across ($Re$, $\alpha$) Regimes", fontweight="bold")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if not np.isnan(val):
                axes[0].text(j, i, f"{val:.3f}", ha="center", va="center", color="white" if val > 0.08 else "black", fontsize=8.5)
    plt.colorbar(im, ax=axes[0], label=r"$C_L$ MAE")

    # Panel 2: Top-10 Permutation Feature Importance
    axes[1].barh([feature_cols[i] for i in top_idx], perm.importances_mean[top_idx], color="#2563eb", alpha=0.85)
    axes[1].set_xlabel(r"Permutation Importance ($\Delta R^2$ on $C_L$)")
    axes[1].set_title("Top-10 Feature Importance (GBDT $C_L$)", fontweight="bold")
    axes[1].grid(True, axis="x", alpha=0.3)

    fig.suptitle("Day 12: GBDT Regime Error Heatmap & Feature Importance (36 Unseen Airfoils)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved diagnostics plot     : {out_fig}")


def main():
    with open("models/scalers.pkl", "rb") as f:
        feature_cols = pickle.load(f)["feature_cols"]
    with open("models/gbdt_baseline.pkl", "rb") as f:
        gbdt_model = pickle.load(f)["model"]

    df_test = pd.read_parquet("data/processed/test.parquet")
    df_bench = pd.read_parquet("data/processed/benchmarks_test.parquet")

    X_test = df_test[feature_cols].values.astype(np.float32)
    preds_test = to_physical_preds(gbdt_model.predict(X_test))

    df_reg = compute_regime_metrics(df_test, preds_test, model_name="HistGBDT_Tuned")
    df_reg.to_csv("data/processed/day12_regime_metrics.csv", index=False)

    print("=" * 72)
    print("Day 12: GBDT Regime-Stratified Error Breakdown (36 Unseen Test Airfoils)")
    print("=" * 72)
    piv = df_reg[df_reg["target"].isin(["CL", "CD", "CM"])].pivot(index="regime", columns="target", values=["MAE", "R2"])
    print(piv.round(5).to_string())
    print("\nSaved regime metrics to    : data/processed/day12_regime_metrics.csv")

    analyze_airfoil_errors(df_test, preds_test)
    plot_naca2412_jagged_artifacts(gbdt_model, feature_cols, df_bench)
    plot_diagnostics(gbdt_model, feature_cols, df_test, preds_test)


if __name__ == "__main__":
    main()