import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from src.predict import EnsembleSurrogate
from src.metrics import compute_regime_metrics


def plot_parity_with_uncertainty(
    df_test: pd.DataFrame,
    mu: dict[str, np.ndarray],
    sigma: dict[str, np.ndarray],
    out_fig: str = "figures/day19_ensemble_parity.png",
):
    """3-panel parity plot (CL, CD, CM) on unseen test set, colored by epistemic sigma."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    specs = [
        ("CL", r"$C_L$"),
        ("CD", r"$C_D$"),
        ("CM", r"$C_M$"),
    ]

    for ax, (col, tex) in zip(axes, specs):
        y_t = df_test[col].values
        y_p = mu[col]
        sig = sigma[col]

        mae = float(np.mean(np.abs(y_p - y_t)))
        r2 = 1.0 - float(np.sum((y_p - y_t) ** 2)) / float(np.sum((y_t - np.mean(y_t)) ** 2))

        sc = ax.scatter(
            y_t,
            y_p,
            c=sig,
            cmap="viridis",
            s=8,
            alpha=0.55,
            edgecolors="none",
            vmin=np.percentile(sig, 5),
            vmax=np.percentile(sig, 95),
        )
        lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
        ax.plot(lims, lims, "k--", lw=1.3, label="Ideal (y = x)")
        ax.set_xlabel(f"XFOIL {tex}")
        ax.set_ylabel(f"Deep Ensemble {tex}")
        ax.set_title(f"{tex} | $R^2$={r2:.4f}, MAE={mae:.4f}", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper left")
        plt.colorbar(sc, ax=ax, label=rf"Epistemic $\sigma$ ({tex})")

    fig.suptitle("Day 19: 5-Model Deep Ensemble Parity & Uncertainty (36 Unseen Test Airfoils)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved parity plot to          : {out_fig}")


def plot_benchmark_polars(
    surrogate: EnsembleSurrogate,
    df_bench: pd.DataFrame,
    out_fig: str = "figures/day19_benchmark_polars_sigma.png",
):
    """
    2x2 polar plots with +/- 2*sigma shaded bands on locked unseen benchmarks:
      (1) NACA 2412 (Re=3.33e5) — AS2050 root wing
      (2) NACA 0012 (Re=3.33e5) — AS2050 symmetric baseline
      (3) E387      (Re=1.00e5) — Low-Re UAV benchmark
      (4) MH 60     (Re=3.33e5) — Reflex flying-wing benchmark
    """
    cases = [
        ("naca2412", 3.33e5, r"NACA 2412 ($Re=3.33\times10^5$, AS2050 Root)"),
        ("n0012", 3.33e5, r"NACA 0012 ($Re=3.33\times10^5$, Symmetric)"),
        ("e387", 1.00e5, r"Eppler 387 ($Re=1.00\times10^5$, Low-$Re$ UAV)"),
        ("mh60", 3.33e5, r"MH 60 ($Re=3.33\times10^5$, Reflex Flying Wing)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    alpha_fine = np.linspace(-4.0, 14.0, 181)

    for ax, (aid, re_val, title) in zip(axes.flat, cases):
        sub = df_bench[
            (df_bench["airfoil_id"] == aid) & (np.isclose(df_bench["Re"], re_val))
        ].sort_values("alpha")
        if sub.empty:
            ax.set_title(f"{aid} not found")
            continue

        base = sub.iloc[0]
        df_fine = pd.DataFrame({c: np.full(len(alpha_fine), base[c]) for c in surrogate.feature_cols})
        df_fine["alpha"] = alpha_fine
        df_fine["sin_alpha"] = np.sin(np.deg2rad(alpha_fine))
        df_fine["cos_alpha"] = np.cos(np.deg2rad(alpha_fine))
        df_fine["log10_Re"] = np.log10(re_val)

        mu_f, sig_f = surrogate.predict_dataframe(df_fine)

        # Left y-axis: Lift curve CL(alpha) with +/- 2*sigma band
        ax.plot(sub["alpha"], sub["CL"], "ko", ms=4.0, label=r"XFOIL $C_L$")
        ax.plot(alpha_fine, mu_f["CL"], color="#2563eb", lw=2.0, label=r"Ensemble $\mu(C_L)$")
        ax.fill_between(
            alpha_fine,
            mu_f["CL"] - 2.0 * sig_f["CL"],
            mu_f["CL"] + 2.0 * sig_f["CL"],
            color="#2563eb",
            alpha=0.22,
            label=r"$\pm 2\sigma(C_L)$",
        )
        ax.set_xlabel(r"Angle of Attack $\alpha$ (deg)")
        ax.set_ylabel(r"Lift Coefficient $C_L$", color="#2563eb")
        ax.tick_params(axis="y", labelcolor="#2563eb")
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.grid(True, alpha=0.3)

        # Right y-axis: Drag curve CD(alpha) with +/- 2*sigma band
        ax2 = ax.twinx()
        ax2.plot(sub["alpha"], sub["CD"], "s", color="#15803d", ms=3.5, alpha=0.85, label=r"XFOIL $C_D$")
        ax2.plot(alpha_fine, mu_f["CD"], color="#16a34a", lw=1.8, ls="--", label=r"Ensemble $\mu(C_D)$")
        ax2.fill_between(
            alpha_fine,
            np.maximum(0.0, mu_f["CD"] - 2.0 * sig_f["CD"]),
            mu_f["CD"] + 2.0 * sig_f["CD"],
            color="#16a34a",
            alpha=0.18,
        )
        ax2.set_ylabel(r"Drag Coefficient $C_D$", color="#15803d")
        ax2.tick_params(axis="y", labelcolor="#15803d")

        # Combined legend
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, framealpha=0.9)

    fig.suptitle(r"Day 19: Locked Unseen Benchmark Polars with $\pm 2\sigma$ Deep Ensemble Uncertainty", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved benchmark polars to     : {out_fig}")


def plot_uncertainty_calibration(
    df_test: pd.DataFrame,
    mu: dict[str, np.ndarray],
    sigma: dict[str, np.ndarray],
    out_fig: str = "figures/day19_uncertainty_calibration.png",
):
    """
    2-panel uncertainty calibration diagnostic:
      Left : Binned Mean |CL_pred - CL_true| vs. Mean predicted sigma(CL)
      Right: Mean epistemic sigma(CL) across angle-of-attack bins (verifies stall growth)
    """
    abs_err_cl = np.abs(mu["CL"] - df_test["CL"].values)
    sig_cl = sigma["CL"]

    rho_cl, _ = spearmanr(sig_cl, abs_err_cl)
    rho_cd, _ = spearmanr(sigma["CD"], np.abs(mu["CD"] - df_test["CD"].values))

    cov_1s = float(np.mean(abs_err_cl <= 1.0 * sig_cl) * 100.0)
    cov_2s = float(np.mean(abs_err_cl <= 2.0 * sig_cl) * 100.0)

    # 10 quantile bins of predicted sigma(CL)
    df_cal = pd.DataFrame({"sig": sig_cl, "err": abs_err_cl, "alpha": df_test["alpha"].values})
    df_cal["sig_bin"] = pd.qcut(df_cal["sig"], q=10, duplicates="drop")
    binned = df_cal.groupby("sig_bin", observed=False).agg(mean_sig=("sig", "mean"), mean_err=("err", "mean"))

    df_cal["alpha_bin"] = pd.cut(
        df_cal["alpha"],
        bins=[-5, 0, 4, 8, 11, 15],
        labels=["-4..0°", "0..4°", "4..8°", "8..11°", "11..14° (Stall)"],
    )
    alpha_sig = df_cal.groupby("alpha_bin", observed=False)["sig"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))

    # Left panel: Reliability / Calibration Curve
    axes[0].plot(binned["mean_sig"], binned["mean_err"], "o-", color="#2563eb", lw=2.0, ms=6, label="Empirical Binned Error")
    max_v = max(binned["mean_sig"].max(), binned["mean_err"].max()) * 1.08
    axes[0].plot([0, max_v], [0, max_v], "k--", lw=1.2, label="1:1 Reference")
    axes[0].set_xlabel(r"Predicted Epistemic Uncertainty $\sigma(C_L)$")
    axes[0].set_ylabel(r"Observed Mean Absolute Error $|C_L - \hat{C}_L|$")
    axes[0].set_title(
        rf"Calibration Curve (Spearman $\rho$={rho_cl:.3f} | $2\sigma$ Cov={cov_2s:.1f}%)",
        fontweight="bold",
        fontsize=10,
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Right panel: Epistemic Uncertainty vs. Angle of Attack
    colors = ["#60a5fa", "#3b82f6", "#2563eb", "#f59e0b", "#dc2626"]
    bars = axes[1].bar(alpha_sig.index.astype(str), alpha_sig.values, color=colors, width=0.55)
    for b, v in zip(bars, alpha_sig.values):
        axes[1].text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_xlabel(r"Angle of Attack Regime $\alpha$")
    axes[1].set_ylabel(r"Mean Epistemic $\sigma(C_L)$")
    axes[1].set_title(r"Epistemic Uncertainty Growth Near Stall", fontweight="bold", fontsize=10)
    axes[1].set_ylim(0, alpha_sig.max() * 1.18)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Day 19: Deep Ensemble Uncertainty Calibration & Stall Sensitivity (36 Unseen Airfoils)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved calibration plot to     : {out_fig}")

    return rho_cl, rho_cd, cov_1s, cov_2s, alpha_sig


def main():
    surrogate = EnsembleSurrogate()
    df_test = pd.read_parquet("data/processed/test.parquet")
    df_bench = pd.read_parquet("data/processed/benchmarks_test.parquet")

    mu_test, sig_test = surrogate.predict_dataframe(df_test)
    mu_bench, sig_bench = surrogate.predict_dataframe(df_bench)

    # 1. Regime-stratified metrics (reusing Day 12 src/metrics.py)
    df_reg_ens = compute_regime_metrics(df_test, mu_test, model_name="DeepEnsemble_5x")
    df_reg_ens.to_csv("data/processed/day19_ensemble_regime_metrics.csv", index=False)

    print("=" * 76)
    print("Day 19: 5-Model Deep Ensemble Regime-Stratified Breakdown (36 Unseen Airfoils)")
    print("=" * 76)
    piv = df_reg_ens[df_reg_ens["target"].isin(["CL", "CD", "CM"])].pivot(index="regime", columns="target", values=["MAE", "R2"])
    print(piv.round(5).to_string())

    # 2. Direct Regime Comparison vs. Day 12 GBDT
    df_reg_gbdt = pd.read_csv("data/processed/day12_regime_metrics.csv")
    print("\n" + "=" * 76)
    print("Head-to-Head Regime Comparison: Day 12 GBDT vs. Day 19 Deep Ensemble (CL & CD MAE)")
    print("=" * 76)
    for reg in df_reg_ens["regime"].unique():
        g_cl = df_reg_gbdt[(df_reg_gbdt["regime"] == reg) & (df_reg_gbdt["target"] == "CL")]["MAE"].values[0]
        e_cl = df_reg_ens[(df_reg_ens["regime"] == reg) & (df_reg_ens["target"] == "CL")]["MAE"].values[0]
        g_cd = df_reg_gbdt[(df_reg_gbdt["regime"] == reg) & (df_reg_gbdt["target"] == "CD")]["MAE"].values[0]
        e_cd = df_reg_ens[(df_reg_ens["regime"] == reg) & (df_reg_ens["target"] == "CD")]["MAE"].values[0]
        print(
            f"  {reg:30s} | CL: {g_cl:.4f} -> {e_cl:.4f} ({(g_cl-e_cl)/g_cl*100:+5.1f}%) | "
            f"CD: {g_cd:.5f} -> {e_cd:.5f} ({(g_cd-e_cd)/g_cd*100:+5.1f}%)"
        )

    # 3. Locked Unseen Benchmark Summary
    print("\n" + "=" * 76)
    print("Locked Unseen Benchmark Performance (naca2412, n0012, e387, mh60)")
    print("=" * 76)
    bench_rows = []
    for aid, grp in df_bench.groupby("airfoil_id"):
        idx = grp.index.values
        cl_mae = float(np.mean(np.abs(mu_bench["CL"][idx] - grp["CL"].values)))
        cd_mae = float(np.mean(np.abs(mu_bench["CD"][idx] - grp["CD"].values)))
        cm_mae = float(np.mean(np.abs(mu_bench["CM"][idx] - grp["CM"].values)))
        mean_sig_cl = float(np.mean(sig_bench["CL"][idx]))
        bench_rows.append({"airfoil_id": aid, "n_pts": len(grp), "CL_MAE": cl_mae, "CD_MAE": cd_mae, "CM_MAE": cm_mae, "mean_sigma_CL": mean_sig_cl})
        print(f"  {aid:10s} (n={len(grp):3d}) | CL MAE={cl_mae:.5f} | CD MAE={cd_mae:.5f} | CM MAE={cm_mae:.5f} | mean sig(CL)={mean_sig_cl:.4f}")
    pd.DataFrame(bench_rows).to_csv("data/processed/day19_benchmark_metrics.csv", index=False)

    # 4. Generate all 3 Day 19 Figures
    print("\n" + "=" * 76)
    plot_parity_with_uncertainty(df_test, mu_test, sig_test)
    plot_benchmark_polars(surrogate, df_bench)
    rho_cl, rho_cd, cov_1s, cov_2s, alpha_sig = plot_uncertainty_calibration(df_test, mu_test, sig_test)

    print("-" * 76)
    print(f"  Uncertainty Calibration (CL) : Spearman rho = {rho_cl:.4f} | 1-sigma cov = {cov_1s:.1f}% | 2-sigma cov = {cov_2s:.1f}%")
    print(f"  Uncertainty Calibration (CD) : Spearman rho = {rho_cd:.4f}")
    print(f"  Stall Sensitivity (sigma_CL) : 0..4 deg = {alpha_sig.iloc[1]:.4f} -> 11..14 deg = {alpha_sig.iloc[-1]:.4f} ({alpha_sig.iloc[-1]/alpha_sig.iloc[1]:.2f}x)")
    print("=" * 76)


if __name__ == "__main__":
    main()