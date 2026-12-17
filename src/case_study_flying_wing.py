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
from src.xfoil_runner import write_selig_dat
from src.inverse_design import get_training_cst_bounds
from src.case_study_uav import analyze_geometry, run_xfoil_polar_df, interp_polar_at_alpha


def compute_reflex_metrics(x: np.ndarray, yu: np.ndarray, yl: np.ndarray) -> dict[str, float]:
    """
    Quantify trailing-edge reflex camber from the mean camber line y_c(x) = 0.5*(y_u + y_l):
      - te_slope_deg : camber-line slope atan(dy_c/dx) over the aft 20% chord (x in [0.80, 0.98])
                       Positive slope (or upward bend) indicates reflex camber.
      - aft_min_camber_pct : minimum camber value in x >= 0.65 (negative/dipping before TE = reflex)
    """
    camber = 0.5 * (yu + yl)
    aft_mask = (x >= 0.80) & (x <= 0.98)
    slope_te = float(np.polyfit(x[aft_mask], camber[aft_mask], 1)[0])
    # Second derivative d2y_c/dx2 in aft region (positive curvature = concave-up reflex)
    aft_curv_mask = (x >= 0.65) & (x <= 0.98)
    quad_coeff = float(np.polyfit(x[aft_curv_mask], camber[aft_curv_mask], 2)[0])
    return {
        "te_camber_slope": slope_te,
        "te_camber_angle_deg": float(np.rad2deg(np.arctan(slope_te))),
        "aft_curvature_d2y": 2.0 * quad_coeff,
        "camber_at_85c_pct": float(np.interp(0.85, x, camber) * 100.0),
    }


def optimize_flying_wing_airfoil(
    surrogate: EnsembleSurrogate,
    cst_init_18: np.ndarray,
    alpha_init_deg: float = 4.0,
    reynolds: float = 3.33e5,
    cm_min: float = 0.02,
    cl_min: float = 0.45,
    t_min: float = 0.10,
    lambda_unc: float = 3.0,
    lambda_smooth_w: float = 8.0,
    maxiter: int = 100,
) -> dict:
    """
    Jointly optimize 16 CST shape weights + cruise alpha (17 variables) initialized from
    NACA 2412 to maximize L/D at Re = 3.33e5 subject to:
      - CM >= +0.02  (self-trimming positive pitching moment for tailless flying wing)
      - CL >= 0.45   (cruise lift requirement)
      - t(0.30) >= 10% (structural thickness constraint)
      - Non-crossing surfaces: y_u - y_l >= 0.001
      - Training-distribution CST bounds + alpha in [0.0, 8.0] deg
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
        alpha_t = z_t[16:17]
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
        sig_cm = sigma["CM"].squeeze()

        ld = cl / cd
        rel_var = (sig_cl / (cl.abs() + 1e-4)) ** 2 + (sig_cd / (cd + 1e-6)) ** 2
        sig_ld = ld.abs() * torch.sqrt(rel_var + 1e-12)

        wu, wl = w16_t[:8], w16_t[8:16]
        d2_u = wu[2:] - 2.0 * wu[1:-1] + wu[:-2]
        d2_l = wl[2:] - 2.0 * wl[1:-1] + wl[:-2]
        w_rough = (d2_u ** 2).sum() + (d2_l ** 2).sum()

        loss = -ld + lambda_unc * sig_ld + lambda_smooth_w * w_rough

        grad_loss = torch.autograd.grad(loss, z_t, retain_graph=True)[0]
        grad_cl = torch.autograd.grad(cl, z_t, retain_graph=True)[0]
        grad_cm = torch.autograd.grad(cm, z_t, retain_graph=False)[0]

        out = {
            "loss": float(loss.item()),
            "grad_loss": grad_loss.detach().cpu().numpy().astype(np.float64),
            "CL": float(cl.item()),
            "grad_CL": grad_cl.detach().cpu().numpy().astype(np.float64),
            "CD": float(cd.item()),
            "CM": float(cm.item()),
            "grad_CM": grad_cm.detach().cpu().numpy().astype(np.float64),
            "CM_sigma": float(sig_cm.item()),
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
        {"type": "ineq", "fun": lambda z: _eval_z(z)["CM"] - cm_min, "jac": lambda z: _eval_z(z)["grad_CM"]},
    ]

    def _record(zk: np.ndarray, step: int):
        r = _eval_z(zk)
        history.append({
            "iter": step,
            "alpha_deg": r["alpha_deg"],
            "CL": r["CL"],
            "CD": r["CD"],
            "CM": r["CM"],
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
        "reflex": compute_reflex_metrics(x_grid, yu_opt, yl_opt),
        "min_int_t": float(np.min((yu_opt - yl_opt)[int_idx])),
        "final": _eval_z(z_opt),
        "history": pd.DataFrame(history),
    }


def plot_case2_results(
    x: np.ndarray,
    n2412_geo: tuple[np.ndarray, np.ndarray],
    mh60_geo: tuple[np.ndarray, np.ndarray],
    opt: dict,
    df_xf_n2412: pd.DataFrame,
    df_xf_mh60: pd.DataFrame,
    df_xf_opt: pd.DataFrame,
    xf_opt_dp: dict,
    out_fig: str = "figures/day28_case2_flying_wing.png",
):
    """
    2x2 Publication Figure for Case Study 2 (Tailless Flying Wing):
      (1) Full Airfoil Geometry Overlay (NACA 2412 vs. MH 60 vs. Optimized Reflex Foil)
      (2) Magnified Mean Camber Line Comparison highlighting upward trailing-edge reflex
      (3) Independent XFOIL Pitching Moment Cm(alpha) proving self-trimming Cm > 0
      (4) Independent XFOIL L/D vs. alpha showing efficiency vs. stability trade-off
    """
    yu_n, yl_n = n2412_geo
    yu_m, yl_m = mh60_geo
    yu_o, yl_o = opt["y_upper"], opt["y_lower"]

    cam_n = 0.5 * (yu_n + yl_n) * 100.0
    cam_m = 0.5 * (yu_m + yl_m) * 100.0
    cam_o = 0.5 * (yu_o + yl_o) * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.8))

    # Panel 1: Airfoil Geometry Overlay
    axes[0, 0].plot(x, yu_n, "k--", lw=1.6, alpha=0.8, label="NACA 2412 (Seed, Standard Camber)")
    axes[0, 0].plot(x, yl_n, "k--", lw=1.6, alpha=0.8)
    axes[0, 0].plot(x, yu_m, color="#16a34a", lw=1.8, label="MH 60 (Benchmark Reflex Foil)")
    axes[0, 0].plot(x, yl_m, color="#16a34a", lw=1.8)
    axes[0, 0].plot(x, yu_o, color="#2563eb", lw=2.3, label=rf"Optimized Reflex Foil ($t/c={opt['geo']['max_t_pct']:.1f}\%$)")
    axes[0, 0].plot(x, yl_o, color="#2563eb", lw=2.3)
    axes[0, 0].axvspan(0.70, 1.00, color="#fef3c7", alpha=0.45, label="Reflex Trailing-Edge Zone")
    axes[0, 0].set_aspect("equal", adjustable="box")
    axes[0, 0].set_ylim(-0.10, 0.16)
    axes[0, 0].set_xlabel("$x / c$")
    axes[0, 0].set_ylabel("$y / c$")
    axes[0, 0].set_title("Airfoil Geometry Comparison (Autonomous Reflex Discovery)", fontweight="bold")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8.0, loc="upper right")

    # Panel 2: Mean Camber Line Comparison (% chord)
    axes[0, 1].plot(x, cam_n, "k--", lw=1.8, label="NACA 2412 (Downward TE -> $C_m < 0$)")
    axes[0, 1].plot(x, cam_m, color="#16a34a", lw=2.0, label="MH 60 (Reflex TE -> $C_m > 0$)")
    axes[0, 1].plot(x, cam_o, color="#2563eb", lw=2.4, label="Optimized Reflex Foil (Upward TE Bend)")
    axes[0, 1].axhline(0.0, color="k", lw=0.8, ls=":")
    axes[0, 1].axvspan(0.70, 1.00, color="#fef3c7", alpha=0.45)
    axes[0, 1].annotate(
        "Upward Reflex\nTrailing Edge",
        xy=(0.86, np.interp(0.86, x, cam_o)),
        xytext=(0.56, min(cam_o.min(), -0.5) - 0.6),
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.4},
        fontsize=8.8,
        fontweight="bold",
        color="#dc2626",
    )
    axes[0, 1].set_xlabel("Chordwise Position $x / c$")
    axes[0, 1].set_ylabel("Mean Camber Line $y_c / c$ (%)")
    axes[0, 1].set_title("Mean Camber Line: Standard vs. Reflexed Trailing Edge", fontweight="bold")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8.2, loc="upper left")

    # Panel 3: Independent XFOIL Pitching Moment Cm(alpha)
    axes[1, 0].plot(df_xf_n2412["alpha"], df_xf_n2412["CM"], "k--o", ms=3.0, lw=1.7, label="XFOIL: NACA 2412 (Unstable/Untrimmable)")
    axes[1, 0].plot(df_xf_mh60["alpha"], df_xf_mh60["CM"], color="#16a34a", marker="^", ms=3.5, lw=1.9, label="XFOIL: MH 60 (Benchmark)")
    axes[1, 0].plot(df_xf_opt["alpha"], df_xf_opt["CM"], color="#2563eb", marker="s", ms=3.5, lw=2.3, label="XFOIL: Optimized Reflex Foil")
    axes[1, 0].axhline(0.0, color="#dc2626", ls="-", lw=1.2, label="Tailless Self-Trim Threshold ($C_m = 0$)")
    axes[1, 0].axhline(0.02, color="#f59e0b", ls="--", lw=1.2, label=r"Optimizer Constraint ($C_m \geq +0.02$)")
    axes[1, 0].plot(opt["alpha_opt_deg"], xf_opt_dp["CM"], "ro", ms=7.5, zorder=6, label=rf"Design $\alpha^*={opt['alpha_opt_deg']:.2f}^\circ$ ($C_m={xf_opt_dp['CM']:+.4f}$)")
    axes[1, 0].set_xlabel(r"Angle of Attack $\alpha$ (deg)")
    axes[1, 0].set_ylabel(r"Quarter-Chord Pitching Moment $C_m$")
    axes[1, 0].set_title(r"Independent XFOIL $C_m(\alpha)$ Verification ($Re=3.33\times10^5$)", fontweight="bold")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=7.8, loc="lower left")

    # Panel 4: Independent XFOIL L/D vs. alpha
    axes[1, 1].plot(df_xf_n2412["alpha"], df_xf_n2412["L_over_D"], "k--o", ms=3.0, lw=1.7, label="XFOIL: NACA 2412")
    axes[1, 1].plot(df_xf_mh60["alpha"], df_xf_mh60["L_over_D"], color="#16a34a", marker="^", ms=3.5, lw=1.9, label="XFOIL: MH 60")
    axes[1, 1].plot(df_xf_opt["alpha"], df_xf_opt["L_over_D"], color="#2563eb", marker="s", ms=3.5, lw=2.3, label="XFOIL: Optimized Reflex Foil")
    axes[1, 1].axvline(opt["alpha_opt_deg"], color="#dc2626", ls="--", lw=1.2, label=rf"Design $\alpha^*={opt['alpha_opt_deg']:.2f}^\circ$ ($L/D={xf_opt_dp['L_over_D']:.1f}$)")
    axes[1, 1].plot(opt["alpha_opt_deg"], xf_opt_dp["L_over_D"], "ro", ms=7.5, zorder=6)
    axes[1, 1].set_xlabel(r"Angle of Attack $\alpha$ (deg)")
    axes[1, 1].set_ylabel(r"Lift-to-Drag Ratio $C_L / C_D$")
    axes[1, 1].set_title(r"Independent XFOIL Efficiency ($L/D$) Comparison", fontweight="bold")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8.0, loc="lower right")

    fig.suptitle(
        r"Day 28 Case Study 2: Self-Trimming Reflex-Camber Tailless Flying Wing ($Re=3.33\times10^5$, $C_m\geq+0.02$, $C_L\geq0.45$, $t/c\geq10\%$)",
        fontweight="bold",
        fontsize=11.5,
    )
    plt.tight_layout()
    plt.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Saved Case Study 2 figure to      : {out_fig}")


def main():
    surrogate = EnsembleSurrogate().double()
    x_grid = cosine_grid(81)

    cst_2412 = load_airfoil_cst("naca2412").astype(np.float64)
    cst_mh60 = load_airfoil_cst("mh60").astype(np.float64)

    yu_n, yl_n = cst_decode(x_grid, cst_2412[:8], cst_2412[8:16], float(cst_2412[16]), float(cst_2412[17]))
    yu_m, yl_m = cst_decode(x_grid, cst_mh60[:8], cst_mh60[8:16], float(cst_mh60[16]), float(cst_mh60[17]))

    geo_n = analyze_geometry(x_grid, yu_n, yl_n)
    geo_m = analyze_geometry(x_grid, yu_m, yl_m)
    ref_n = compute_reflex_metrics(x_grid, yu_n, yl_n)
    ref_m = compute_reflex_metrics(x_grid, yu_m, yl_m)

    # 1. Run Reflex Flying-Wing Optimization initialized from NACA 2412
    opt = optimize_flying_wing_airfoil(
        surrogate=surrogate,
        cst_init_18=cst_2412,
        alpha_init_deg=4.0,
        reynolds=3.33e5,
        cm_min=0.02,
        cl_min=0.45,
        t_min=0.10,
        lambda_unc=3.0,
        lambda_smooth_w=8.0,
        maxiter=100,
    )

    # 2. Export Optimized Airfoil to Selig .dat file
    out_dat = "data/processed/day28_flying_wing_opt.dat"
    write_selig_dat(out_dat, "DeepFoil_FlyingWing_Reflex", x_grid, opt["y_upper"], opt["y_lower"])

    # 3. Run Independent Viscous XFOIL Verification Sweeps (NACA 2412, MH 60, Optimized Reflex)
    df_xf_n = run_xfoil_polar_df("naca2412_cst", x_grid, yu_n, yl_n, reynolds=3.33e5)
    df_xf_m = run_xfoil_polar_df("mh60_cst", x_grid, yu_m, yl_m, reynolds=3.33e5)
    df_xf_o = run_xfoil_polar_df("flying_wing_opt", x_grid, opt["y_upper"], opt["y_lower"], reynolds=3.33e5)

    xf_n_a4 = interp_polar_at_alpha(df_xf_n, 4.0)
    xf_m_a4 = interp_polar_at_alpha(df_xf_m, 4.0)
    xf_m_dp = interp_polar_at_alpha(df_xf_m, opt["alpha_opt_deg"])
    xf_o_dp = interp_polar_at_alpha(df_xf_o, opt["alpha_opt_deg"])

    idx_m_pk = int(df_xf_m["L_over_D"].idxmax())
    idx_o_pk = int(df_xf_o["L_over_D"].idxmax())

    # 4. Build Verification Table
    rows = [
        {
            "case": "NACA 2412 Seed (XFOIL @ alpha=4.0)",
            "alpha_deg": 4.0,
            "t_c_pct": geo_n["max_t_pct"],
            "te_slope_deg": ref_n["te_camber_angle_deg"],
            "CL": xf_n_a4["CL"],
            "CD": xf_n_a4["CD"],
            "CM": xf_n_a4["CM"],
            "L_over_D": xf_n_a4["L_over_D"],
            "self_trim_Cm_pos": xf_n_a4["CM"] > 0.0,
        },
        {
            "case": "MH 60 Benchmark (XFOIL @ alpha=4.0)",
            "alpha_deg": 4.0,
            "t_c_pct": geo_m["max_t_pct"],
            "te_slope_deg": ref_m["te_camber_angle_deg"],
            "CL": xf_m_a4["CL"],
            "CD": xf_m_a4["CD"],
            "CM": xf_m_a4["CM"],
            "L_over_D": xf_m_a4["L_over_D"],
            "self_trim_Cm_pos": xf_m_a4["CM"] > 0.0,
        },
        {
            "case": "MH 60 Benchmark (XFOIL Peak L/D)",
            "alpha_deg": float(df_xf_m.loc[idx_m_pk, "alpha"]),
            "t_c_pct": geo_m["max_t_pct"],
            "te_slope_deg": ref_m["te_camber_angle_deg"],
            "CL": float(df_xf_m.loc[idx_m_pk, "CL"]),
            "CD": float(df_xf_m.loc[idx_m_pk, "CD"]),
            "CM": float(df_xf_m.loc[idx_m_pk, "CM"]),
            "L_over_D": float(df_xf_m.loc[idx_m_pk, "L_over_D"]),
            "self_trim_Cm_pos": float(df_xf_m.loc[idx_m_pk, "CM"]) > 0.0,
        },
        {
            "case": "Optimized Reflex (Surrogate @ alpha*)",
            "alpha_deg": opt["alpha_opt_deg"],
            "t_c_pct": opt["geo"]["max_t_pct"],
            "te_slope_deg": opt["reflex"]["te_camber_angle_deg"],
            "CL": opt["final"]["CL"],
            "CD": opt["final"]["CD"],
            "CM": opt["final"]["CM"],
            "L_over_D": opt["final"]["L_over_D"],
            "self_trim_Cm_pos": opt["final"]["CM"] > 0.0,
        },
        {
            "case": "Optimized Reflex (XFOIL @ alpha*)",
            "alpha_deg": opt["alpha_opt_deg"],
            "t_c_pct": opt["geo"]["max_t_pct"],
            "te_slope_deg": opt["reflex"]["te_camber_angle_deg"],
            "CL": xf_o_dp["CL"],
            "CD": xf_o_dp["CD"],
            "CM": xf_o_dp["CM"],
            "L_over_D": xf_o_dp["L_over_D"],
            "self_trim_Cm_pos": xf_o_dp["CM"] > 0.0,
        },
        {
            "case": "Optimized Reflex (XFOIL Peak L/D)",
            "alpha_deg": float(df_xf_o.loc[idx_o_pk, "alpha"]),
            "t_c_pct": opt["geo"]["max_t_pct"],
            "te_slope_deg": opt["reflex"]["te_camber_angle_deg"],
            "CL": float(df_xf_o.loc[idx_o_pk, "CL"]),
            "CD": float(df_xf_o.loc[idx_o_pk, "CD"]),
            "CM": float(df_xf_o.loc[idx_o_pk, "CM"]),
            "L_over_D": float(df_xf_o.loc[idx_o_pk, "L_over_D"]),
            "self_trim_Cm_pos": float(df_xf_o.loc[idx_o_pk, "CM"]) > 0.0,
        },
    ]

    df_ver = pd.DataFrame(rows)
    out_csv = "data/processed/day28_flying_wing_verification.csv"
    df_ver.to_csv(out_csv, index=False)

    print("=" * 92)
    print("Day 28 Case Study 2: Self-Trimming Reflex-Camber Tailless Flying Wing (Re = 3.33e5)")
    print("                     Seed: NACA 2412 | Constraints: CM >= +0.02, CL >= 0.45, t/c >= 10%")
    print("=" * 92)
    print(f"  SLSQP Status             : {opt['message']} ({opt['nit']} iters, {opt['n_evals']} evals in {opt['elapsed_sec']:.2f} s)")
    print(f"  Optimal Cruise Alpha     : {opt['alpha_opt_deg']:.2f} deg | sigma(L/D) = {opt['final']['LD_sigma']:.2f} | sigma(CM) = {opt['final']['CM_sigma']:.4f}")
    print(f"  Autonomous Reflex Check  : TE camber angle {ref_n['te_camber_angle_deg']:+.2f} deg (NACA 2412) -> {opt['reflex']['te_camber_angle_deg']:+.2f} deg (Opt) | MH 60 = {ref_m['te_camber_angle_deg']:+.2f} deg")
    print(f"  XFOIL Pitching Moment    : NACA 2412 = {xf_n_a4['CM']:+.4f} -> Opt = {xf_o_dp['CM']:+.4f} (MH 60 @ alpha* = {xf_m_dp['CM']:+.4f})")
    print(f"  XFOIL L/D @ alpha*       : Opt = {xf_o_dp['L_over_D']:.2f} (vs. MH 60 @ alpha* = {xf_m_dp['L_over_D']:.2f} | Peak MH 60 = {df_xf_m.loc[idx_m_pk, 'L_over_D']:.2f})")
    print("-" * 92)
    print(df_ver.round(4).to_string(index=False))
    print(f"\n  Exported optimized .dat  : {out_dat}")
    print(f"  Saved verification CSV   : {out_csv}")
    print("=" * 92)

    plot_case2_results(x_grid, (yu_n, yl_n), (yu_m, yl_m), opt, df_xf_n, df_xf_m, df_xf_o, xf_o_dp)


if __name__ == "__main__":
    main()