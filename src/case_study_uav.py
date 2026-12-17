import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import torch

from src.predict import EnsembleSurrogate
from src.coupled_nllt import load_airfoil_cst
from src.geometry_io import cosine_grid
from src.cst import cst_basis_matrix, cst_decode
from src.xfoil_runner import run_single_polar, write_selig_dat
from src.inverse_design import get_training_cst_bounds


def analyze_geometry(x: np.ndarray, yu: np.ndarray, yl: np.ndarray) -> dict[str, float]:
    """Extract max thickness, max thickness location, max camber, and camber location."""
    thick = yu - yl
    camber = 0.5 * (yu + yl)
    i_t = int(np.argmax(thick))
    i_c = int(np.argmax(np.abs(camber)))
    return {
        "max_t_pct": float(thick[i_t] * 100.0),
        "x_max_t": float(x[i_t]),
        "max_camber_pct": float(camber[i_c] * 100.0),
        "x_max_camber": float(x[i_c]),
    }


def optimize_uav_cruise_airfoil(
    surrogate: EnsembleSurrogate,
    cst_init_18: np.ndarray,
    alpha_init_deg: float = 4.0,
    reynolds: float = 3.33e5,
    cl_min: float = 0.60,
    t_min: float = 0.12,
    lambda_unc: float = 3.0,
    lambda_smooth_w: float = 8.0,
    maxiter: int = 80,
) -> dict:
    """
    Jointly optimize 16 CST shape weights + angle of attack alpha (17 design variables)
    to maximize L/D at Re = 3.33e5 subject to:
      - CL >= cl_min (0.60)
      - t(x/c=0.30) >= t_min (12%) -> guarantees max(t/c) >= 12%
      - Non-crossing interior surfaces: y_u - y_l >= 0.001
      - Training-distribution CST box bounds + alpha in [0.0, 8.0] deg
      - Epistemic uncertainty penalty (+ lambda_unc * sigma(L/D))
    """
    dtype = torch.float64
    device = surrogate.device

    x_grid = cosine_grid(81)
    A = cst_basis_matrix(x_grid, n_weights=8)  # (81, 8)
    dz_fixed = cst_init_18[16:18].astype(np.float64)
    z0 = np.concatenate([cst_init_18[:16].astype(np.float64), [float(alpha_init_deg)]])  # (17,)

    bounds = get_training_cst_bounds(low_pct=1.0, high_pct=99.0) + [(0.0, 8.0)]

    int_idx = np.arange(3, len(x_grid) - 3)
    A_int = A[int_idx]
    dz_diff_int = x_grid[int_idx] * (dz_fixed[0] - dz_fixed[1])
    J_noncross = np.hstack([A_int, -A_int, np.zeros((len(int_idx), 1))])  # (len(int_idx), 17)

    spar_idx = int(np.argmin(np.abs(x_grid - 0.30)))
    J_spar = np.concatenate([A[spar_idx], -A[spar_idx], [0.0]])  # (17,)
    dz_spar = float(x_grid[spar_idx] * (dz_fixed[0] - dz_fixed[1]))

    cache = {"z": None, "res": None}
    n_evals = [0]
    history = []

    def _eval_z(z17: np.ndarray) -> dict:
        if cache["z"] is not None and np.array_equal(z17, cache["z"]):
            return cache["res"]

        n_evals[0] += 1
        z_t = torch.tensor(z17, dtype=dtype, device=device, requires_grad=True)  # (17,)
        w16_t = z_t[:16]
        alpha_t = z_t[16:17]  # (1,)
        dz_t = torch.tensor(dz_fixed, dtype=dtype, device=device)
        cst_18_t = torch.cat([w16_t, dz_t], dim=0).unsqueeze(0)  # (1, 18)
        re_t = torch.tensor([reynolds], dtype=dtype, device=device)

        x_raw = surrogate.build_features_tensor(cst_18_t, alpha_t, re_t)
        mu, sigma = surrogate.forward_physical(x_raw)

        cl = mu["CL"].squeeze()
        cd = mu["CD"].squeeze()
        cm = mu["CM"].squeeze()
        top_xtr = mu["Top_Xtr"].squeeze()
        sig_cl = sigma["CL"].squeeze()
        sig_cd = sigma["CD"].squeeze()

        ld = cl / cd
        rel_var = (sig_cl / (cl.abs() + 1e-4)) ** 2 + (sig_cd / (cd + 1e-6)) ** 2
        sig_ld = ld.abs() * torch.sqrt(rel_var + 1e-12)

        wu, wl = w16_t[:8], w16_t[8:16]
        d2_u = wu[2:] - 2.0 * wu[1:-1] + wu[:-2]
        d2_l = wl[2:] - 2.0 * wl[1:-1] + wl[:-2]
        w_rough = (d2_u ** 2).sum() + (d2_l ** 2).sum()

        loss = -ld + lambda_unc * sig_ld + lambda_smooth_w * w_rough

        grad_loss = torch.autograd.grad(loss, z_t, retain_graph=True)[0]
        grad_cl = torch.autograd.grad(cl, z_t, retain_graph=False)[0]

        out = {
            "loss": float(loss.item()),
            "grad_loss": grad_loss.detach().cpu().numpy().astype(np.float64),
            "CL": float(cl.item()),
            "grad_CL": grad_cl.detach().cpu().numpy().astype(np.float64),
            "CD": float(cd.item()),
            "CM": float(cm.item()),
            "Top_Xtr": float(top_xtr.item()),
            "L_over_D": float(ld.item()),
            "LD_sigma": float(sig_ld.item()),
            "alpha_deg": float(z17[16]),
        }
        cache["z"] = z17.copy()
        cache["res"] = out
        return out

    constraints = [
        {"type": "ineq", "fun": lambda z: J_noncross @ z + dz_diff_int - 0.001, "jac": lambda _: J_noncross},
        {"type": "ineq", "fun": lambda z: float(J_spar @ z + dz_spar - t_min), "jac": lambda _: J_spar},
        {"type": "ineq", "fun": lambda z: _eval_z(z)["CL"] - cl_min, "jac": lambda z: _eval_z(z)["grad_CL"]},
    ]

    def _record(zk: np.ndarray, step: int):
        r = _eval_z(zk)
        history.append({
            "iter": step,
            "alpha_deg": r["alpha_deg"],
            "CL": r["CL"],
            "CD": r["CD"],
            "L_over_D": r["L_over_D"],
            "LD_sigma": r["LD_sigma"],
        })

    _record(z0, 0)
    step_i = [0]

    def _cb(zk: np.ndarray):
        step_i[0] += 1
        _record(zk, step_i[0])

    t0 = time.perf_counter()
    res = minimize(
        lambda z: (_eval_z(z)["loss"], _eval_z(z)["grad_loss"]),
        z0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraints,
        callback=_cb,
        options={"maxiter": maxiter, "ftol": 1e-6, "disp": False},
    )
    elapsed = time.perf_counter() - t0

    z_opt = res.x.astype(np.float64)
    w_opt = z_opt[:16]
    alpha_opt = float(z_opt[16])
    yu_opt, yl_opt = cst_decode(x_grid, w_opt[:8], w_opt[8:16], float(dz_fixed[0]), float(dz_fixed[1]))

    return {
        "success": bool(res.success),
        "message": str(res.message),
        "nit": int(res.nit),
        "n_evals": n_evals[0],
        "elapsed_sec": elapsed,
        "alpha_opt_deg": alpha_opt,
        "cst_opt_18": np.concatenate([w_opt, dz_fixed]),
        "x_grid": x_grid,
        "y_upper": yu_opt,
        "y_lower": yl_opt,
        "geo": analyze_geometry(x_grid, yu_opt, yl_opt),
        "min_int_t": float(np.min((yu_opt - yl_opt)[int_idx])),
        "final": _eval_z(z_opt),
        "history": pd.DataFrame(history),
    }


def run_xfoil_polar_df(name: str, x: np.ndarray, yu: np.ndarray, yl: np.ndarray, reynolds: float = 3.33e5) -> pd.DataFrame:
    """Run full viscous XFOIL polar sweep and return sorted DataFrame with L/D."""
    _, _, rows, status = run_single_polar((name, x, yu, yl, reynolds, 40))
    if not rows:
        raise RuntimeError(f"XFOIL failed for {name}: {status}")
    df = pd.DataFrame(rows).sort_values("alpha").reset_index(drop=True)
    df["L_over_D"] = df["CL"] / df["CD"]
    return df


def interp_polar_at_alpha(df: pd.DataFrame, alpha_deg: float) -> dict[str, float]:
    """Interpolate XFOIL polar smoothly at a target angle of attack."""
    a = df["alpha"].values
    cl = float(np.interp(alpha_deg, a, df["CL"].values))
    cd = float(np.interp(alpha_deg, a, df["CD"].values))
    cm = float(np.interp(alpha_deg, a, df["CM"].values))
    xtr = float(np.interp(alpha_deg, a, df["Top_Xtr"].values))
    return {"CL": cl, "CD": cd, "CM": cm, "Top_Xtr": xtr, "L_over_D": cl / cd}


def plot_case1_results(
    x: np.ndarray,
    yu_b: np.ndarray,
    yl_b: np.ndarray,
    opt: dict,
    df_xf_base: pd.DataFrame,
    df_xf_opt: pd.DataFrame,
    xf_base_dp: dict,
    xf_opt_dp: dict,
    out_fig: str = "figures/day27_case1_uav_cruise.png",
):
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))

    # Panel 1: Geometry & Mean Camber Line Overlay
    cam_b = 0.5 * (yu_b + yl_b)
    cam_o = 0.5 * (opt["y_upper"] + opt["y_lower"])
    axes[0].plot(x, yu_b, "k-", lw=1.9, label="Baseline NACA 2412")
    axes[0].plot(x, yl_b, "k-", lw=1.9)
    axes[0].plot(x, cam_b, "k:", lw=1.2, alpha=0.7, label="NACA 2412 Camber")
    axes[0].plot(x, opt["y_upper"], "b-", lw=2.2, label="Optimized UAV Cruise Foil")
    axes[0].plot(x, opt["y_lower"], "b-", lw=2.2)
    axes[0].plot(x, cam_o, "b--", lw=1.4, alpha=0.85, label="Optimized Camber")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_ylim(-0.12, 0.20)
    axes[0].set_xlabel("$x / c$")
    axes[0].set_ylabel("$y / c$")
    axes[0].set_title(
        rf"Airfoil Shape ($t/c={opt['geo']['max_t_pct']:.1f}\%$, $x_{{t,\max}}={opt['geo']['x_max_t']:.2f}c$)",
        fontweight="bold",
        fontsize=9.8,
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.8, loc="upper right")

    # Panel 2: Independent Viscous XFOIL L/D vs. alpha Polar Overlay
    axes[1].plot(df_xf_base["alpha"], df_xf_base["L_over_D"], "k-o", ms=3.2, lw=1.8, label="XFOIL: NACA 2412")
    axes[1].plot(df_xf_opt["alpha"], df_xf_opt["L_over_D"], "b-s", ms=3.4, lw=2.2, label="XFOIL: Optimized UAV Foil")
    axes[1].axvline(opt["alpha_opt_deg"], color="#16a34a", ls="--", lw=1.4, label=rf"Design $\alpha^* = {opt['alpha_opt_deg']:.2f}^\circ$")
    axes[1].plot(opt["alpha_opt_deg"], xf_opt_dp["L_over_D"], "go", ms=7.5, zorder=5)
    axes[1].set_xlabel(r"Angle of Attack $\alpha$ (deg)")
    axes[1].set_ylabel(r"Lift-to-Drag Ratio $C_L / C_D$")
    axes[1].set_title(r"Independent XFOIL Polar ($Re=3.33\times10^5$)", fontweight="bold", fontsize=9.8)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.0, loc="lower right")

    # Panel 3: Drag Polar (CL vs. CD) in Real XFOIL
    axes[2].plot(df_xf_base["CD"], df_xf_base["CL"], "k-o", ms=3.2, lw=1.8, label="XFOIL: NACA 2412")
    axes[2].plot(df_xf_opt["CD"], df_xf_opt["CL"], "b-s", ms=3.4, lw=2.2, label="XFOIL: Optimized UAV Foil")
    axes[2].scatter([xf_base_dp["CD"]], [xf_base_dp["CL"]], color="black", s=65, zorder=5)
    axes[2].scatter([xf_opt_dp["CD"]], [xf_opt_dp["CL"]], color="#16a34a", s=75, zorder=6, label=rf"Opt Design Pt ($L/D={xf_opt_dp['L_over_D']:.1f}$)")
    axes[2].axhline(0.60, color="#dc2626", ls=":", lw=1.2, label=r"Constraint $C_L \geq 0.60$")
    axes[2].set_xlabel(r"Viscous Drag Coefficient $C_D$")
    axes[2].set_ylabel(r"Lift Coefficient $C_L$")
    axes[2].set_title(r"Independent XFOIL Drag Polar", fontweight="bold", fontsize=9.8)
    axes[2].set_xlim(0.0, min(0.05, max(df_xf_base["CD"].max(), df_xf_opt["CD"].max())))
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8.0, loc="lower right")

    fig.suptitle(
        r"Day 27 Case Study 1: Maximum $L/D$ UAV Cruise Airfoil ($Re=3.33\times10^5$, $C_L\geq0.60$, $t/c\geq12\%$)",
        fontweight="bold",
        fontsize=11.5,
    )
    plt.tight_layout()
    plt.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Saved Case Study 1 figure to      : {out_fig}")


def main():
    surrogate = EnsembleSurrogate().double()
    cst_2412 = load_airfoil_cst("naca2412").astype(np.float64)
    x_grid = cosine_grid(81)
    yu_b, yl_b = cst_decode(x_grid, cst_2412[:8], cst_2412[8:16], float(cst_2412[16]), float(cst_2412[17]))
    geo_b = analyze_geometry(x_grid, yu_b, yl_b)

    # 1. Run Joint 17-Variable Constrained Optimization (16 CST + alpha)
    opt = optimize_uav_cruise_airfoil(
        surrogate=surrogate,
        cst_init_18=cst_2412,
        alpha_init_deg=4.0,
        reynolds=3.33e5,
        cl_min=0.60,
        t_min=0.12,
        lambda_unc=3.0,
        lambda_smooth_w=8.0,
        maxiter=80,
    )

    # 2. Export Optimized Airfoil to Selig .dat file
    out_dat = "data/processed/day27_uav_cruise_opt.dat"
    write_selig_dat(out_dat, "DeepFoil_UAV_Cruise_Opt", x_grid, opt["y_upper"], opt["y_lower"])

    # 3. Run Independent Viscous XFOIL Verification Sweeps (Baseline vs. Optimized)
    df_xf_base = run_xfoil_polar_df("naca2412_cst", x_grid, yu_b, yl_b, reynolds=3.33e5)
    df_xf_opt = run_xfoil_polar_df("uav_cruise_opt", x_grid, opt["y_upper"], opt["y_lower"], reynolds=3.33e5)

    # Evaluate Baseline at its own peak L/D and at alpha = 4.0 deg; Optimized at alpha_opt and peak L/D
    xf_base_a4 = interp_polar_at_alpha(df_xf_base, 4.0)
    idx_b_pk = int(df_xf_base["L_over_D"].idxmax())
    idx_o_pk = int(df_xf_opt["L_over_D"].idxmax())
    xf_opt_dp = interp_polar_at_alpha(df_xf_opt, opt["alpha_opt_deg"])

    # Estimate wall-clock time for equivalent finite-difference XFOIL SLSQP (~18 polars/eval * 1.0s)
    est_xfoil_fd_sec = opt["n_evals"] * 18.0 * 1.0
    speedup = est_xfoil_fd_sec / max(opt["elapsed_sec"], 1e-6)

    # 4. Build Verification Table
    rows = [
        {
            "case": "Baseline NACA 2412 (XFOIL @ alpha=4.0)",
            "alpha_deg": 4.0,
            "t_c_pct": geo_b["max_t_pct"],
            "x_max_t": geo_b["x_max_t"],
            "camber_pct": geo_b["max_camber_pct"],
            "CL": xf_base_a4["CL"],
            "CD": xf_base_a4["CD"],
            "CM": xf_base_a4["CM"],
            "Top_Xtr": xf_base_a4["Top_Xtr"],
            "L_over_D": xf_base_a4["L_over_D"],
        },
        {
            "case": "Baseline NACA 2412 (XFOIL Peak L/D)",
            "alpha_deg": float(df_xf_base.loc[idx_b_pk, "alpha"]),
            "t_c_pct": geo_b["max_t_pct"],
            "x_max_t": geo_b["x_max_t"],
            "camber_pct": geo_b["max_camber_pct"],
            "CL": float(df_xf_base.loc[idx_b_pk, "CL"]),
            "CD": float(df_xf_base.loc[idx_b_pk, "CD"]),
            "CM": float(df_xf_base.loc[idx_b_pk, "CM"]),
            "Top_Xtr": float(df_xf_base.loc[idx_b_pk, "Top_Xtr"]),
            "L_over_D": float(df_xf_base.loc[idx_b_pk, "L_over_D"]),
        },
        {
            "case": "Optimized UAV Foil (Surrogate @ alpha*)",
            "alpha_deg": opt["alpha_opt_deg"],
            "t_c_pct": opt["geo"]["max_t_pct"],
            "x_max_t": opt["geo"]["x_max_t"],
            "camber_pct": opt["geo"]["max_camber_pct"],
            "CL": opt["final"]["CL"],
            "CD": opt["final"]["CD"],
            "CM": opt["final"]["CM"],
            "Top_Xtr": opt["final"]["Top_Xtr"],
            "L_over_D": opt["final"]["L_over_D"],
        },
        {
            "case": "Optimized UAV Foil (XFOIL @ alpha*)",
            "alpha_deg": opt["alpha_opt_deg"],
            "t_c_pct": opt["geo"]["max_t_pct"],
            "x_max_t": opt["geo"]["x_max_t"],
            "camber_pct": opt["geo"]["max_camber_pct"],
            "CL": xf_opt_dp["CL"],
            "CD": xf_opt_dp["CD"],
            "CM": xf_opt_dp["CM"],
            "Top_Xtr": xf_opt_dp["Top_Xtr"],
            "L_over_D": xf_opt_dp["L_over_D"],
        },
        {
            "case": "Optimized UAV Foil (XFOIL Peak L/D)",
            "alpha_deg": float(df_xf_opt.loc[idx_o_pk, "alpha"]),
            "t_c_pct": opt["geo"]["max_t_pct"],
            "x_max_t": opt["geo"]["x_max_t"],
            "camber_pct": opt["geo"]["max_camber_pct"],
            "CL": float(df_xf_opt.loc[idx_o_pk, "CL"]),
            "CD": float(df_xf_opt.loc[idx_o_pk, "CD"]),
            "CM": float(df_xf_opt.loc[idx_o_pk, "CM"]),
            "Top_Xtr": float(df_xf_opt.loc[idx_o_pk, "Top_Xtr"]),
            "L_over_D": float(df_xf_opt.loc[idx_o_pk, "L_over_D"]),
        },
    ]

    df_ver = pd.DataFrame(rows)
    out_csv = "data/processed/day27_uav_verification.csv"
    df_ver.to_csv(out_csv, index=False)

    ld_gain_dp = (xf_opt_dp["L_over_D"] - xf_base_a4["L_over_D"]) / xf_base_a4["L_over_D"] * 100.0
    ld_gain_pk = (df_xf_opt.loc[idx_o_pk, "L_over_D"] - df_xf_base.loc[idx_b_pk, "L_over_D"]) / df_xf_base.loc[idx_b_pk, "L_over_D"] * 100.0

    print("=" * 88)
    print("Day 27 Case Study 1: Maximum L/D UAV Cruise Airfoil (Re = 3.33e5, CL >= 0.60, t/c >= 12%)")
    print("=" * 88)
    print(f"  SLSQP Status             : {opt['message']} ({opt['nit']} iters, {opt['n_evals']} surrogate evals)")
    print(f"  Wall-Clock Opt Runtime   : {opt['elapsed_sec']:.2f} s  (Est. direct XFOIL FD: ~{est_xfoil_fd_sec/60:.1f} min -> {speedup:.0f}x faster)")
    print(f"  Optimal Cruise Alpha     : {opt['alpha_opt_deg']:.2f} deg | Epistemic sigma(L/D) = {opt['final']['LD_sigma']:.2f}")
    print(f"  Geometry Shift           : t/c {geo_b['max_t_pct']:.2f}% (@ {geo_b['x_max_t']:.2f}c) -> {opt['geo']['max_t_pct']:.2f}% (@ {opt['geo']['x_max_t']:.2f}c) | "
          f"camber {geo_b['max_camber_pct']:.2f}% -> {opt['geo']['max_camber_pct']:.2f}%")
    print(f"  XFOIL L/D Gain (Design)  : {xf_base_a4['L_over_D']:.2f} -> {xf_opt_dp['L_over_D']:.2f} ({ld_gain_dp:+.1f}%)")
    print(f"  XFOIL L/D Gain (Peak)    : {df_xf_base.loc[idx_b_pk, 'L_over_D']:.2f} -> {df_xf_opt.loc[idx_o_pk, 'L_over_D']:.2f} ({ld_gain_pk:+.1f}%)")
    print("-" * 88)
    print(df_ver[["case", "alpha_deg", "t_c_pct", "CL", "CD", "CM", "Top_Xtr", "L_over_D"]].round(4).to_string(index=False))
    print(f"\n  Exported optimized .dat  : {out_dat}")
    print(f"  Saved verification CSV   : {out_csv}")
    print("=" * 88)

    plot_case1_results(x_grid, yu_b, yl_b, opt, df_xf_base, df_xf_opt, xf_base_a4, xf_opt_dp)


if __name__ == "__main__":
    main()