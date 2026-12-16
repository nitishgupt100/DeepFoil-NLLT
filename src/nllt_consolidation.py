import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from src.nllt_solver import WingPlanform
from src.nonlinear_llt import NonlinearLLTSolver
from src.predict import EnsembleSurrogate
from src.coupled_nllt import load_airfoil_cst, make_surrogate_aero, query_full_spanwise_outputs


def make_xfoil_ground_truth_aero(
    bench_parquet: str = "data/processed/benchmarks_test.parquet",
    airfoil_id: str = "naca2412",
):
    """
    Build a 2D (alpha, log10_Re) interpolator directly from the locked XFOIL
    ground-truth polars for NACA 2412 to serve as an exact 3D XFOIL-NLLT reference.
    """
    df = pd.read_parquet(bench_parquet)
    sub = df[df["airfoil_id"] == airfoil_id.lower()].copy()
    if sub.empty:
        raise ValueError(f"'{airfoil_id}' not found in {bench_parquet}")

    pts = np.column_stack([sub["alpha"].values, np.log10(sub["Re"].values)])
    lin_cl = LinearNDInterpolator(pts, sub["CL"].values)
    lin_cd = LinearNDInterpolator(pts, np.log10(sub["CD"].values))
    lin_cm = LinearNDInterpolator(pts, sub["CM"].values)

    nn_cl = NearestNDInterpolator(pts, sub["CL"].values)
    nn_cd = NearestNDInterpolator(pts, np.log10(sub["CD"].values))
    nn_cm = NearestNDInterpolator(pts, sub["CM"].values)

    def _xfoil_2d(alpha_eff_deg: np.ndarray, reynolds: np.ndarray):
        q = np.column_stack([
            np.clip(alpha_eff_deg, -4.0, 14.0),
            np.log10(np.clip(reynolds, 1.0e5, 1.0e6)),
        ])
        cl = lin_cl(q)
        log_cd = lin_cd(q)
        cm = lin_cm(q)

        # Fallback to nearest only if a query falls slightly outside the convex hull
        nan_mask = np.isnan(cl) | np.isnan(log_cd) | np.isnan(cm)
        if np.any(nan_mask):
            cl[nan_mask] = nn_cl(q[nan_mask])
            log_cd[nan_mask] = nn_cd(q[nan_mask])
            cm[nan_mask] = nn_cm(q[nan_mask])

        return cl.astype(np.float64), (10.0 ** log_cd).astype(np.float64), cm.astype(np.float64)

    return _xfoil_2d


def run_grid_convergence(surrogate: EnsembleSurrogate, cst_2412: np.ndarray) -> pd.DataFrame:
    """Test NLLT sensitivity to spanwise station count M in {20, 35, 50}."""
    station_counts = [20, 35, 50]
    test_alphas = [0.0, 2.5, 4.0, 8.0, 12.0]
    rows = []

    for M in station_counts:
        wing = WingPlanform(
            name=f"AS2050_M{M}",
            aspect_ratio=8.50,
            taper_ratio=0.30,
            c_root=0.2500,
            v_inf=20.0,
            n_stations=M,
        )
        solver = NonlinearLLTSolver(wing)
        aero_mean = make_surrogate_aero(surrogate, cst_2412, wing.reynolds, member_idx=None)

        t0 = time.perf_counter()
        gamma_prev = None
        for a_deg in test_alphas:
            st = solver.solve_alpha(a_deg, aero_mean, omega=0.25, tol=1e-6, max_iter=300, gamma_init=gamma_prev)
            gamma_prev = st["gamma"]
            rows.append({
                "M_stations": M,
                "alpha_deg": a_deg,
                "CL": st["CL"],
                "CDi": st["CDi"],
                "CDv": st["CDv"],
                "CD_total": st["CD_total"],
                "L_over_D": st["CL"] / st["CD_total"],
                "e_oswald": st["e_oswald"],
                "iterations": st["iterations"],
            })
        elapsed = time.perf_counter() - t0
        for r in rows[-len(test_alphas):]:
            r["sweep_5pt_sec"] = round(elapsed, 3)

    df_grid = pd.DataFrame(rows)

    # Compute % deviation relative to finest grid M=50
    ref50 = df_grid[df_grid["M_stations"] == 50].set_index("alpha_deg")
    df_grid["CL_diff_vs_M50_pct"] = [
        abs(r["CL"] - ref50.loc[r["alpha_deg"], "CL"]) / max(abs(ref50.loc[r["alpha_deg"], "CL"]), 1e-6) * 100.0
        for _, r in df_grid.iterrows()
    ]
    df_grid["CD_diff_vs_M50_pct"] = [
        abs(r["CD_total"] - ref50.loc[r["alpha_deg"], "CD_total"]) / ref50.loc[r["alpha_deg"], "CD_total"] * 100.0
        for _, r in df_grid.iterrows()
    ]
    return df_grid


def run_xfoil_and_uncertainty_audit(surrogate: EnsembleSurrogate, cst_2412: np.ndarray):
    """
    1. Cross-check 3D Surrogate-NLLT (mean +/- 2*sigma) against exact 3D XFOIL-NLLT at alpha=0,4,8,12 deg.
    2. Compare coupled 5-member 3D sigma against naive uncorrelated station-wise Gaussian noise.
    """
    wing = WingPlanform(
        name="AS2050_Tapered_NACA2412",
        aspect_ratio=8.50,
        taper_ratio=0.30,
        c_root=0.2500,
        v_inf=20.0,
        n_stations=35,
    )
    solver = NonlinearLLTSolver(wing)
    aero_mean = make_surrogate_aero(surrogate, cst_2412, wing.reynolds, member_idx=None)
    aero_xfoil = make_xfoil_ground_truth_aero()
    member_fns = [make_surrogate_aero(surrogate, cst_2412, wing.reynolds, member_idx=m) for m in range(len(surrogate.models))]

    check_alphas = [0.0, 4.0, 8.0, 12.0]
    rng = np.random.default_rng(42)

    rows = []
    member_curves = {m: [] for m in range(len(surrogate.models))}

    for a_deg in check_alphas:
        st_surr = solver.solve_alpha(a_deg, aero_mean, omega=0.25, tol=1e-6, max_iter=300)
        st_xf = solver.solve_alpha(a_deg, aero_xfoil, omega=0.25, tol=1e-6, max_iter=300)

        # Coupled 5-member propagation (preserves spanwise correlation)
        m_cls, m_cds = [], []
        for m_idx, m_fn in enumerate(member_fns):
            st_m = solver.solve_alpha(a_deg, m_fn, omega=0.25, tol=1e-6, max_iter=200, gamma_init=st_surr["gamma"])
            m_cls.append(st_m["CL"])
            m_cds.append(st_m["CD_total"])
            member_curves[m_idx].append((a_deg, st_m["CL"], st_m["CD_total"]))

        sig_cl_coupled = float(np.std(m_cls, ddof=0))
        sig_cd_coupled = float(np.std(m_cds, ddof=0))

        # Naive uncorrelated station-wise noise (200 MC draws on converged 2D sigma_i)
        _, sig_2d = query_full_spanwise_outputs(surrogate, cst_2412, st_surr["alpha_eff_deg"], wing.reynolds)
        # Integral of cl_i * c_i * dy / S with independent noise at each station
        w_cl = (wing.chord * wing.dy) / wing.area  # (M,)
        mc_cl_noise = rng.normal(0.0, sig_2d["CL"][None, :], size=(500, wing.n_stations)) @ w_cl
        mc_cd_noise = rng.normal(0.0, sig_2d["CD"][None, :], size=(500, wing.n_stations)) @ w_cl
        sig_cl_uncorr = float(np.std(mc_cl_noise))
        sig_cd_uncorr = float(np.std(mc_cd_noise))

        rows.append({
            "alpha_deg": a_deg,
            "CL_XFOIL_NLLT": st_xf["CL"],
            "CL_Surr_NLLT": st_surr["CL"],
            "CL_err": st_surr["CL"] - st_xf["CL"],
            "CL_sigma_coupled": sig_cl_coupled,
            "CL_sigma_uncorr": sig_cl_uncorr,
            "CD_XFOIL_NLLT": st_xf["CD_total"],
            "CD_Surr_NLLT": st_surr["CD_total"],
            "CD_err_pct": (st_surr["CD_total"] - st_xf["CD_total"]) / st_xf["CD_total"] * 100.0,
            "CD_sigma_coupled": sig_cd_coupled,
            "CD_sigma_uncorr": sig_cd_uncorr,
        })

    return pd.DataFrame(rows), member_curves


def plot_consolidation(
    df_grid: pd.DataFrame,
    df_check: pd.DataFrame,
    member_curves: dict,
    out_fig: str = "figures/day24_phase5_consolidation.png",
):
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))

    # Panel 1: Grid Convergence (M = 20, 35, 50) at alpha = 4 deg and 12 deg
    for a_val, col, mk in [(4.0, "#2563eb", "o"), (12.0, "#dc2626", "s")]:
        sub = df_grid[df_grid["alpha_deg"] == a_val].sort_values("M_stations")
        axes[0].plot(sub["M_stations"], sub["CL"], f"-{mk}", color=col, lw=2.0, ms=6, label=rf"$C_L$ ($\alpha={a_val:.0f}^\circ$)")
        for _, r in sub.iterrows():
            axes[0].annotate(f"{r['CL']:.4f}", (r["M_stations"], r["CL"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    axes[0].set_xticks([20, 35, 50])
    axes[0].set_xlabel("Spanwise Cosine Stations $M$")
    axes[0].set_ylabel(r"3D Wing Lift Coefficient $C_L$")
    axes[0].set_title(r"NLLT Grid Convergence ($M=20, 35, 50$)", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Panel 2: 3D Surrogate-NLLT (5 Members + Mean +/- 2*sigma) vs. Exact 3D XFOIL-NLLT
    for m_idx, pts in member_curves.items():
        am = [p[0] for p in pts]
        clm = [p[1] for p in pts]
        lbl = "5 Individual Ensemble Members" if m_idx == 0 else None
        axes[1].plot(am, clm, color="#93c5fd", lw=1.2, alpha=0.85, label=lbl)

    a = df_check["alpha_deg"].values
    cl_s = df_check["CL_Surr_NLLT"].values
    sig = df_check["CL_sigma_coupled"].values
    axes[1].plot(a, cl_s, "b-", lw=2.2, label=r"Surrogate-NLLT Mean $\mu$")
    axes[1].fill_between(a, cl_s - 2.0 * sig, cl_s + 2.0 * sig, color="#2563eb", alpha=0.20, label=r"Coupled $\pm 2\sigma_{3D}$")
    axes[1].plot(a, df_check["CL_XFOIL_NLLT"], "ko", ms=6.0, label="Exact XFOIL-NLLT Ground Truth")
    axes[1].set_xlabel(r"Wing Angle of Attack $\alpha$ (deg)")
    axes[1].set_ylabel(r"3D Wing Lift Coefficient $C_L$")
    axes[1].set_title(r"3D Cross-Check: Surrogate vs. XFOIL-NLLT", fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.0, loc="upper left")

    # Panel 3: Coupled 5-Member sigma_3D vs. Naive Uncorrelated Station Noise
    x_pos = np.arange(len(a))
    width = 0.36
    axes[2].bar(x_pos - width / 2, df_check["CL_sigma_coupled"], width, color="#2563eb", label="Coupled 5-Member NLLT (Correlated)")
    axes[2].bar(x_pos + width / 2, df_check["CL_sigma_uncorr"], width, color="#94a3b8", label=r"Naive Station Noise (Uncorrelated, $1/\sqrt{M}$)")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels([f"{v:.0f}°" for v in a])
    axes[2].set_xlabel(r"Wing Angle of Attack $\alpha$")
    axes[2].set_ylabel(r"3D Lift Uncertainty $\sigma_{3D}(C_L)$")
    axes[2].set_title(r"Why Coupled Member Propagation Matters", fontweight="bold")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=8.0)

    fig.suptitle("Day 24: Phase 5 Consolidation — Grid Convergence, XFOIL Cross-Check & 3D Uncertainty", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Saved consolidation figure to   : {out_fig}")


def main():
    surrogate = EnsembleSurrogate()
    cst_2412 = load_airfoil_cst("naca2412")

    # 1. Grid Convergence Study
    df_grid = run_grid_convergence(surrogate, cst_2412)
    out_grid = "data/processed/day24_grid_convergence.csv"
    df_grid.to_csv(out_grid, index=False)

    print("=" * 84)
    print("Day 24 (1/3): NLLT Spanwise Grid-Convergence Study (M = 20, 35, 50)")
    print("=" * 84)
    sub_show = df_grid[df_grid["alpha_deg"].isin([4.0, 12.0])][
        ["M_stations", "alpha_deg", "CL", "CD_total", "L_over_D", "CL_diff_vs_M50_pct", "CD_diff_vs_M50_pct", "sweep_5pt_sec"]
    ]
    print(sub_show.round(5).to_string(index=False))

    max_m35_cl_err = float(df_grid[df_grid["M_stations"] == 35]["CL_diff_vs_M50_pct"].max())
    max_m35_cd_err = float(df_grid[df_grid["M_stations"] == 35]["CD_diff_vs_M50_pct"].max())
    print(f"\n  Max M=35 vs. M=50 deviation : CL = {max_m35_cl_err:.4f}% | CD = {max_m35_cd_err:.4f}%")
    print(f"  Saved grid-convergence CSV  : {out_grid}")

    # 2. XFOIL-NLLT Ground-Truth Cross-Check & Correlated vs. Uncorrelated Uncertainty
    df_check, member_curves = run_xfoil_and_uncertainty_audit(surrogate, cst_2412)
    out_check = "data/processed/day24_xfoil_nllt_crosscheck.csv"
    df_check.to_csv(out_check, index=False)

    print("\n" + "=" * 84)
    print("Day 24 (2/3): 3D Surrogate-NLLT vs. Exact XFOIL-NLLT Ground-Truth Cross-Check")
    print("=" * 84)
    print(df_check[[
        "alpha_deg", "CL_XFOIL_NLLT", "CL_Surr_NLLT", "CL_err", "CL_sigma_coupled",
        "CD_XFOIL_NLLT", "CD_Surr_NLLT", "CD_err_pct"
    ]].round(5).to_string(index=False))

    ratio = (df_check["CL_sigma_coupled"] / df_check["CL_sigma_uncorr"]).mean()
    print("\n" + "=" * 84)
    print("Day 24 (3/3): Coupled 5-Member vs. Naive Uncorrelated Station-Wise Uncertainty")
    print("=" * 84)
    print(df_check[["alpha_deg", "CL_sigma_coupled", "CL_sigma_uncorr", "CD_sigma_coupled", "CD_sigma_uncorr"]].round(5).to_string(index=False))
    print(f"\n  Mean ratio (Coupled / Uncorrelated sigma_CL): {ratio:.2f}x")
    print("  (Uncorrelated station noise artificially cancels by ~1/sqrt(M), underestimating 3D uncertainty!)")
    print(f"  Saved cross-check CSV       : {out_check}")

    plot_consolidation(df_grid, df_check, member_curves)


if __name__ == "__main__":
    main()