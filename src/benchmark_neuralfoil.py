import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import neuralfoil as nf

from src.predict import EnsembleSurrogate
from src.xfoil_runner import run_single_polar


def load_uiuc_selig_coords(npz_path: str = "data/processed/uiuc_normalized.npz") -> dict[str, np.ndarray]:
    """Build a dict mapping airfoil_id -> (161, 2) Selig-ordered coordinates (TE -> LE -> TE)."""
    d = np.load(npz_path)
    x = d["x_grid"]
    names = d["names"]
    y_uppers = d["y_upper"]
    y_lowers = d["y_lower"]

    coords_map = {}
    for idx, name in enumerate(names):
        x_selig = np.concatenate([x[::-1], x[1:]])
        y_selig = np.concatenate([y_uppers[idx][::-1], y_lowers[idx][1:]])
        coords_map[str(name)] = np.column_stack([x_selig, y_selig])
    return coords_map, x, names, y_uppers, y_lowers


def predict_neuralfoil_dataframe(
    df: pd.DataFrame,
    coords_map: dict[str, np.ndarray],
    model_size: str = "xlarge",
) -> dict[str, np.ndarray]:
    """Run NeuralFoil over a DataFrame grouped by airfoil_id (preserving exact row order)."""
    n = len(df)
    out = {k: np.full(n, np.nan, dtype=np.float64) for k in ["CL", "CD", "CM", "Top_Xtr", "Bot_Xtr"]}

    for aid, grp in df.groupby("airfoil_id", sort=False):
        idx = grp.index.values
        coords = coords_map[aid]
        aero = nf.get_aero_from_coordinates(
            coordinates=coords,
            alpha=grp["alpha"].values,
            Re=grp["Re"].values,
            n_crit=9.0,
            model_size=model_size,
        )
        for k in out:
            out[k][idx] = np.asarray(aero[k], dtype=np.float64)

    return out


def compute_metrics(df_true: pd.DataFrame, preds: dict[str, np.ndarray], label: str) -> dict:
    """Compute MAE, RMSE, and R^2 on CL, CD, CM, Top_Xtr, Bot_Xtr."""
    row = {"model": label}
    for col in ["CL", "CD", "CM", "Top_Xtr", "Bot_Xtr"]:
        y_t = df_true[col].values
        y_p = preds[col]
        valid = np.isfinite(y_t) & np.isfinite(y_p)
        err = y_p[valid] - y_t[valid]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_t[valid] - np.mean(y_t[valid])) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        row[f"{col}_MAE"] = mae
        row[f"{col}_R2"] = r2
        if col == "CD":
            row["CD_MAPE_pct"] = float(np.mean(np.abs(err) / np.maximum(np.abs(y_t[valid]), 1e-6)) * 100.0)
    return row


def run_speed_benchmark(
    surrogate: EnsembleSurrogate,
    df_bench: pd.DataFrame,
    coords_2412: np.ndarray,
    x_grid: np.ndarray,
    yu_2412: np.ndarray,
    yl_2412: np.ndarray,
    n_evals: int = 1000,
) -> pd.DataFrame:
    """
    Benchmark wall-clock time for 1,000 aerodynamic evaluations on NACA 2412:
      1. Standalone XFOIL (measured on real polar sweep, scaled to 1,000 points)
      2. DeepFoil-NLLT (5-Model PyTorch Ensemble, float32 batched CPU inference)
      3. MIT NeuralFoil ('xlarge' and 'small', vectorized NumPy inference)
    """
    alphas_1k = np.linspace(-4.0, 14.0, n_evals, dtype=np.float64)
    res_1k = np.full(n_evals, 3.33e5, dtype=np.float64)

    # Build (1000, 22) tensor for DeepFoil-NLLT
    base_row = df_bench[df_bench["airfoil_id"] == "naca2412"].iloc[0]
    cst_cols = [f"wu_{i}" for i in range(8)] + [f"wl_{i}" for i in range(8)] + ["dz_upper", "dz_lower"]
    cst_18 = torch.tensor(base_row[cst_cols].values.astype(np.float32), device=surrogate.device).unsqueeze(0).expand(n_evals, -1)
    a_t = torch.tensor(alphas_1k.astype(np.float32), device=surrogate.device)
    re_t = torch.tensor(res_1k.astype(np.float32), device=surrogate.device)

    # 1. Measure Standalone XFOIL (1 real viscous sweep at Re=3.33e5, ~36 pts -> scale to 1,000 pts)
    t0 = time.perf_counter()
    _, _, xf_rows, _ = run_single_polar(("naca2412_speed", x_grid, yu_2412, yl_2412, 3.33e5, 35))
    t_xf_polar = time.perf_counter() - t0
    n_xf_pts = max(1, len(xf_rows))
    t_xf_1k_ms = (t_xf_polar / n_xf_pts) * n_evals * 1000.0

    # 2. Measure DeepFoil-NLLT (5-Model PyTorch Ensemble, warm-up + 15 timed runs)
    with torch.no_grad():
        for _ in range(3):
            x_raw = surrogate.build_features_tensor(cst_18, a_t, re_t)
            _ = surrogate.forward_physical(x_raw)
        t_runs = []
        for _ in range(15):
            t1 = time.perf_counter()
            x_raw = surrogate.build_features_tensor(cst_18, a_t, re_t)
            _ = surrogate.forward_physical(x_raw)
            t_runs.append((time.perf_counter() - t1) * 1000.0)
    t_ens_1k_ms = float(np.median(t_runs))

    # 3. Measure DeepFoil-NLLT Single Model (1x ResMLP, warm-up + 15 timed runs)
    m0 = surrogate.models[0]
    with torch.no_grad():
        x_s = (surrogate.build_features_tensor(cst_18, a_t, re_t) - surrogate.x_mean) / surrogate.x_scale
        _ = m0(x_s)
        t_runs_1x = []
        for _ in range(15):
            t1 = time.perf_counter()
            x_raw = surrogate.build_features_tensor(cst_18, a_t, re_t)
            x_s = (x_raw - surrogate.x_mean) / surrogate.x_scale
            _ = m0(x_s)
            t_runs_1x.append((time.perf_counter() - t1) * 1000.0)
    t_single_1k_ms = float(np.median(t_runs_1x))

    # 4. Measure MIT NeuralFoil ('xlarge' and 'small', warm-up + 15 timed runs)
    nf_times = {}
    for sz in ["xlarge", "small"]:
        _ = nf.get_aero_from_coordinates(coords_2412, alpha=alphas_1k, Re=res_1k, n_crit=9.0, model_size=sz)
        runs_nf = []
        for _ in range(15):
            t1 = time.perf_counter()
            _ = nf.get_aero_from_coordinates(coords_2412, alpha=alphas_1k, Re=res_1k, n_crit=9.0, model_size=sz)
            runs_nf.append((time.perf_counter() - t1) * 1000.0)
        nf_times[sz] = float(np.median(runs_nf))

    rows = [
        {"solver": "XFOIL 6.99 (Single-Core CLI)", "time_1000_ms": t_xf_1k_ms, "speedup_vs_xfoil": 1.0},
        {"solver": "DeepFoil-NLLT (5x Ensemble)", "time_1000_ms": t_ens_1k_ms, "speedup_vs_xfoil": t_xf_1k_ms / t_ens_1k_ms},
        {"solver": "DeepFoil-NLLT (1x ResMLP)", "time_1000_ms": t_single_1k_ms, "speedup_vs_xfoil": t_xf_1k_ms / t_single_1k_ms},
        {"solver": "MIT NeuralFoil (xlarge)", "time_1000_ms": nf_times["xlarge"], "speedup_vs_xfoil": t_xf_1k_ms / nf_times["xlarge"]},
        {"solver": "MIT NeuralFoil (small)", "time_1000_ms": nf_times["small"], "speedup_vs_xfoil": t_xf_1k_ms / nf_times["small"]},
    ]
    return pd.DataFrame(rows)


def plot_benchmark_suite(
    df_acc: pd.DataFrame,
    df_speed: pd.DataFrame,
    df_bench: pd.DataFrame,
    surrogate: EnsembleSurrogate,
    coords_2412: np.ndarray,
    out_fig: str = "figures/day30_neuralfoil_benchmark.png",
):
    """3-panel Day 30 figure: Accuracy Comparison, 1,000-Point Speedup, and NACA 2412 Polar Overlay."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel 1: Normalized Accuracy Comparison (CL MAE & CD MAE*10 across all models)
    models = df_acc["model"].tolist()
    x_pos = np.arange(len(models))
    w = 0.36
    cl_maes = df_acc["CL_MAE"].values
    cd_maes_x10 = df_acc["CD_MAE"].values * 10.0

    b1 = axes[0].bar(x_pos - w / 2, cl_maes, w, color="#2563eb", label=r"$C_L$ MAE")
    b2 = axes[0].bar(x_pos + w / 2, cd_maes_x10, w, color="#16a34a", label=r"$10 \times C_D$ MAE")
    for b, v in zip(b1, cl_maes):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.0015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for b, v in zip(b2, df_acc["CD_MAE"].values):
        axes[0].text(b.get_x() + b.get_width() / 2, v * 10.0 + 0.0015, f"{v:.4f}", ha="center", va="bottom", fontsize=7.2)

    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(models, rotation=22, ha="right", fontsize=8.0)
    axes[0].set_ylabel("Mean Absolute Error (Lower is Better)")
    axes[0].set_title("Unseen Test Accuracy (36 Airfoils / 4,069 pts)", fontweight="bold", fontsize=9.8)
    axes[0].set_ylim(0, max(cl_maes.max(), cd_maes_x10.max()) * 1.22)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.2)

    # Panel 2: Wall-Clock Time for 1,000 Evaluations (Log Scale)
    s_labels = df_speed["solver"].tolist()
    s_times = df_speed["time_1000_ms"].values
    s_speedups = df_speed["speedup_vs_xfoil"].values
    s_colors = ["#64748b", "#2563eb", "#60a5fa", "#ea580c", "#f59e0b"]

    bars_s = axes[1].barh(range(len(s_labels)), s_times, color=s_colors, height=0.55)
    axes[1].set_xscale("log")
    axes[1].set_yticks(range(len(s_labels)))
    axes[1].set_yticklabels(s_labels, fontsize=8.2)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Wall-Clock Time for 1,000 Evaluations (ms, log scale)")
    axes[1].set_title("Inference Throughput vs. XFOIL (1,000 pts)", fontweight="bold", fontsize=9.8)
    axes[1].set_xlim(min(s_times) * 0.4, max(s_times) * 8.0)
    axes[1].grid(True, axis="x", alpha=0.3)
    for b, t_ms, sp in zip(bars_s, s_times, s_speedups):
        tag = f"{t_ms:.1f} ms ({sp:.0f}x)" if sp > 1.5 else f"{t_ms/1000:.1f} s (1x)"
        axes[1].text(t_ms * 1.2, b.get_y() + b.get_height() / 2, tag, va="center", fontsize=8.0, fontweight="bold")

    # Panel 3: NACA 2412 Polar Overlay (Re = 3.33e5) — XFOIL vs. DeepFoil-NLLT vs. NeuralFoil
    sub = df_bench[(df_bench["airfoil_id"] == "naca2412") & (np.isclose(df_bench["Re"], 3.33e5))].sort_values("alpha")
    alpha_fine = np.linspace(-4.0, 14.0, 181)
    base = sub.iloc[0]
    df_fine = pd.DataFrame({c: np.full(len(alpha_fine), base[c]) for c in surrogate.feature_cols})
    df_fine["alpha"] = alpha_fine
    df_fine["sin_alpha"] = np.sin(np.deg2rad(alpha_fine))
    df_fine["cos_alpha"] = np.cos(np.deg2rad(alpha_fine))
    df_fine["log10_Re"] = np.log10(3.33e5)

    mu_f, sig_f = surrogate.predict_dataframe(df_fine)
    nf_f = nf.get_aero_from_coordinates(coords_2412, alpha=alpha_fine, Re=3.33e5, n_crit=9.0, model_size="xlarge")

    axes[2].plot(sub["alpha"], sub["CL"], "ko", ms=4.2, label="XFOIL Ground Truth")
    axes[2].plot(alpha_fine, mu_f["CL"], "b-", lw=2.1, label=r"DeepFoil-NLLT ($\mu \pm 2\sigma$)")
    axes[2].fill_between(alpha_fine, mu_f["CL"] - 2.0 * sig_f["CL"], mu_f["CL"] + 2.0 * sig_f["CL"], color="#2563eb", alpha=0.20)
    axes[2].plot(alpha_fine, nf_f["CL"], color="#ea580c", ls="--", lw=1.9, label="MIT NeuralFoil (xlarge)")
    axes[2].set_xlabel(r"Angle of Attack $\alpha$ (deg)")
    axes[2].set_ylabel(r"Lift Coefficient $C_L$")
    axes[2].set_title(r"NACA 2412 Overlay ($Re=3.33\times10^5$)", fontweight="bold", fontsize=9.8)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8.0, loc="upper left")

    fig.suptitle(
        "Day 30: Head-to-Head Benchmark — DeepFoil-NLLT (46k pts) vs. MIT NeuralFoil (8M pts) & XFOIL",
        fontweight="bold",
        fontsize=11.5,
    )
    plt.tight_layout()
    plt.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Saved benchmark figure to         : {out_fig}")


def main():
    df_test = pd.read_parquet("data/processed/test.parquet").reset_index(drop=True)
    df_bench = pd.read_parquet("data/processed/benchmarks_test.parquet").reset_index(drop=True)
    coords_map, x_grid, names, y_uppers, y_lowers = load_uiuc_selig_coords()

    surrogate = EnsembleSurrogate()

    # 1. Load Phase 3 classical baselines (Test Set) from saved CSVs for the unified table
    df_ridge = pd.read_csv("data/processed/day10_ridge_results.csv")
    df_gbdt = pd.read_csv("data/processed/day11_gbdt_results.csv")

    def _extract_saved(df_m: pd.DataFrame, model_key: str, display_name: str) -> dict:
        sub = df_m[(df_m["model"] == model_key) & (df_m["split"] == "Test")].set_index("target")
        row = {"model": display_name}
        for col in ["CL", "CD", "CM", "Top_Xtr", "Bot_Xtr"]:
            row[f"{col}_MAE"] = float(sub.loc[col, "MAE"])
            row[f"{col}_R2"] = float(sub.loc[col, "R2"])
        row["CD_MAPE_pct"] = np.nan
        return row

    acc_rows = [
        _extract_saved(df_ridge, "Ridge_Linear", "Linear Ridge"),
        _extract_saved(df_ridge, "Ridge_Poly2", "Poly-2 Ridge"),
        _extract_saved(df_gbdt, "HistGBDT_Tuned", "Tuned HistGBDT"),
    ]

    # 2. Evaluate DeepFoil-NLLT 5-Model Deep Ensemble on Test & Locked Benchmarks
    mu_test, _ = surrogate.predict_dataframe(df_test)
    acc_rows.append(compute_metrics(df_test, mu_test, "DeepFoil-NLLT (5x)"))

    # 3. Evaluate MIT NeuralFoil ('small' and 'xlarge') on the exact same 36 unseen test airfoils
    for sz in ["small", "xlarge"]:
        nf_preds = predict_neuralfoil_dataframe(df_test, coords_map, model_size=sz)
        acc_rows.append(compute_metrics(df_test, nf_preds, f"NeuralFoil ({sz})"))

    df_acc = pd.DataFrame(acc_rows)
    out_acc = "data/processed/day30_head_to_head_benchmark.csv"
    df_acc.to_csv(out_acc, index=False)

    # 4. Locked NACA 2412 (Re = 3.33e5) direct comparison
    sub_2412 = df_bench[(df_bench["airfoil_id"] == "naca2412") & (np.isclose(df_bench["Re"], 3.33e5))].reset_index(drop=True)
    mu_2412, _ = surrogate.predict_dataframe(sub_2412)
    nf_2412 = predict_neuralfoil_dataframe(sub_2412, coords_map, model_size="xlarge")
    m_df_2412 = compute_metrics(sub_2412, mu_2412, "DeepFoil-NLLT (5x)")
    m_nf_2412 = compute_metrics(sub_2412, nf_2412, "NeuralFoil (xlarge)")

    # 5. Speed Benchmark (1,000 evaluations on NACA 2412)
    idx_2412 = list(names).index("naca2412")
    df_speed = run_speed_benchmark(
        surrogate=surrogate,
        df_bench=df_bench,
        coords_2412=coords_map["naca2412"],
        x_grid=x_grid,
        yu_2412=y_uppers[idx_2412],
        yl_2412=y_lowers[idx_2412],
        n_evals=1000,
    )
    out_spd = "data/processed/day30_speed_benchmark.csv"
    df_speed.to_csv(out_spd, index=False)

    print("=" * 94)
    print("Day 30 (1/3): Head-to-Head Accuracy Benchmark (36 Unseen Test Airfoils / 4,069 Rows)")
    print("=" * 94)
    cols_show = ["model", "CL_MAE", "CL_R2", "CD_MAE", "CD_R2", "CM_MAE", "CM_R2", "Top_Xtr_R2"]
    print(df_acc[cols_show].round(5).to_string(index=False))

    print("\n" + "=" * 94)
    print("Day 30 (2/3): Locked NACA 2412 (Re = 3.33e5) — DeepFoil-NLLT vs. MIT NeuralFoil (xlarge)")
    print("=" * 94)
    print(pd.DataFrame([m_df_2412, m_nf_2412])[cols_show].round(5).to_string(index=False))

    print("\n" + "=" * 94)
    print("Day 30 (3/3): Wall-Clock Speed Benchmark (1,000 Polar Evaluations on NACA 2412)")
    print("=" * 94)
    print(df_speed.round(2).to_string(index=False))
    print(f"\n  Saved accuracy table to         : {out_acc}")
    print(f"  Saved speed table to            : {out_spd}")
    print("=" * 94)

    plot_benchmark_suite(df_acc, df_speed, df_bench, surrogate, coords_map["naca2412"])


if __name__ == "__main__":
    main()