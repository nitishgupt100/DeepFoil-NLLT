from typing import Callable
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.nllt_solver import WingPlanform, build_downwash_matrix, integrate_wing_forces


# Type alias for any 2D section aerodynamics callable:
#   aero_2d_fn(alpha_eff_deg: (M,), reynolds: (M,)) -> (cl: (M,), cd: (M,), cm: (M,))
Aero2DFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


class NonlinearLLTSolver:
    """
    General 3D Nonlinear Lifting-Line Theory (NLLT) solver using a Fourier-Multhopp
    downwash matrix and preconditioned under-relaxed fixed-point iteration.

    Works identically with:
      - Linear 2D lift-slope models (Day 21 verification)
      - Batched PyTorch Deep Ensemble surrogate queries (Day 22 viscous coupling)
    """

    def __init__(self, wing: WingPlanform, a_ref: float = 2.0 * np.pi):
        self.wing = wing
        self.D = build_downwash_matrix(wing.n_stations, wing.span)  # (M, M)

        # Precompute linear Jacobian preconditioner P = I + 0.5 * a_ref * diag(c) * D
        P = np.eye(wing.n_stations) + 0.5 * a_ref * (wing.chord[:, None] * self.D)
        self.P_inv = np.linalg.inv(P)

    def solve_alpha(
        self,
        alpha_root_deg: float,
        aero_2d_fn: Aero2DFn,
        omega: float = 0.50,
        tol: float = 1e-8,
        max_iter: int = 500,
        gamma_init: np.ndarray | None = None,
    ) -> dict:
        """Solve spanwise circulation Gamma(y) at a single geometric root AoA (deg)."""
        wing = self.wing
        alpha_geom_deg = alpha_root_deg + wing.twist_deg  # (M,)

        gamma = (
            np.zeros(wing.n_stations, dtype=np.float64)
            if gamma_init is None
            else gamma_init.astype(np.float64).copy()
        )

        converged = False
        max_res = np.inf
        n_iter = 0

        for it in range(1, max_iter + 1):
            n_iter = it
            w_down = self.D @ gamma                                  # (M,) m/s
            alpha_i_deg = np.rad2deg(w_down / wing.v_inf)            # (M,) deg
            alpha_eff_deg = alpha_geom_deg - alpha_i_deg             # (M,) deg

            cl_2d, cd_2d, cm_2d = aero_2d_fn(alpha_eff_deg, wing.reynolds)
            gamma_target = 0.5 * wing.v_inf * wing.chord * cl_2d     # (M,) m^2/s

            res = gamma - gamma_target
            max_res = float(np.max(np.abs(res)))
            gamma = gamma - omega * (self.P_inv @ res)

            if max_res < tol:
                converged = True
                break

        # Final synchronized spanwise evaluation
        w_down = self.D @ gamma
        alpha_i_deg = np.rad2deg(w_down / wing.v_inf)
        alpha_eff_deg = alpha_geom_deg - alpha_i_deg
        cl_2d, cd_2d, cm_2d = aero_2d_fn(alpha_eff_deg, wing.reynolds)
        forces = integrate_wing_forces(wing, gamma, w_down, cd_section=cd_2d)

        return {
            "alpha_deg": float(alpha_root_deg),
            "converged": converged,
            "iterations": n_iter,
            "max_residual": max_res,
            **forces,
            "gamma": gamma,
            "w_downwash": w_down,
            "alpha_i_deg": alpha_i_deg,
            "alpha_eff_deg": alpha_eff_deg,
            "cl_2d": cl_2d,
            "cd_2d": cd_2d,
            "cm_2d": cm_2d,
        }

    def solve_sweep(
        self,
        alphas_deg: np.ndarray,
        aero_2d_fn: Aero2DFn,
        omega: float = 0.50,
        tol: float = 1e-8,
        max_iter: int = 500,
    ) -> tuple[pd.DataFrame, list[dict]]:
        """Run a warm-started angle-of-attack sweep and return (summary_df, full_states)."""
        states = []
        rows = []
        gamma_prev = None

        for a_deg in alphas_deg:
            st = self.solve_alpha(
                alpha_root_deg=float(a_deg),
                aero_2d_fn=aero_2d_fn,
                omega=omega,
                tol=tol,
                max_iter=max_iter,
                gamma_init=gamma_prev,
            )
            gamma_prev = st["gamma"] if st["converged"] else None
            states.append(st)
            rows.append({
                "alpha_deg": st["alpha_deg"],
                "CL": st["CL"],
                "CDi": st["CDi"],
                "CDv": st["CDv"],
                "CD_total": st["CD_total"],
                "e_oswald": st["e_oswald"],
                "iterations": st["iterations"],
                "converged": st["converged"],
            })

        return pd.DataFrame(rows), states


def exact_glauert_linear_llt(wing: WingPlanform, alpha_deg: float, a0: float = 2.0 * np.pi) -> dict[str, float]:
    """
    Analytical Fourier-series (Glauert) Prandtl Lifting-Line solution for a straight
    untwisted wing with constant 2D lift slope a0 (rad^-1).
    """
    M = wing.n_stations
    n = np.arange(1, M + 1, dtype=np.float64)
    theta = wing.theta
    mu = a0 * wing.chord / (4.0 * wing.span)  # (M,)

    S_mat = np.sin(np.outer(theta, n))
    lhs = S_mat * (mu[:, None] * n[None, :] + np.sin(theta)[:, None])
    rhs = mu * np.deg2rad(alpha_deg) * np.sin(theta)
    A = np.linalg.solve(lhs, rhs)

    cl_3d = float(np.pi * wing.aspect_ratio * A[0])
    delta = float(np.sum(n[1:] * (A[1:] / A[0]) ** 2)) if abs(A[0]) > 1e-12 else 0.0
    e_oswald = 1.0 / (1.0 + delta) if abs(A[0]) > 1e-12 else np.nan
    cdi_3d = float((cl_3d ** 2) / (np.pi * wing.aspect_ratio * e_oswald)) if abs(A[0]) > 1e-12 else 0.0
    return {"CL": cl_3d, "CDi": cdi_3d, "e_oswald": e_oswald}


def make_linear_aero(a0: float = 2.0 * np.pi, alpha_L0_deg: float = 0.0) -> Aero2DFn:
    """Factory for a linear inviscid 2D section model: c_l = a0 * (alpha - alpha_L0)."""
    def _aero(alpha_eff_deg: np.ndarray, reynolds: np.ndarray):
        cl = a0 * np.deg2rad(alpha_eff_deg - alpha_L0_deg)
        cd = np.zeros_like(cl)
        cm = np.zeros_like(cl)
        return cl, cd, cm
    return _aero


def run_day21_verification():
    """
    Verify NonlinearLLTSolver against Analytical Glauert Prandtl LLT on
    AS2050 Assignment 3 Part A Rectangular NACA 0012 Wing (AR=8.50, lambda=1.0).
    """
    part_a_wing = WingPlanform(
        name="AS2050_PartA_Rect_NACA0012",
        aspect_ratio=8.50,
        taper_ratio=1.00,
        c_root=0.2500,
        v_inf=20.0,
        n_stations=35,
    )
    solver = NonlinearLLTSolver(part_a_wing)
    alphas = np.linspace(-4.0, 12.0, 17)

    # Case 1: Classical thin-airfoil slope a0 = 2*pi
    df_2pi, states_2pi = solver.solve_sweep(alphas, make_linear_aero(a0=2.0 * np.pi))
    glauert_2pi = [exact_glauert_linear_llt(part_a_wing, a, a0=2.0 * np.pi) for a in alphas]
    cl_g_2pi = np.array([g["CL"] for g in glauert_2pi])
    cdi_g_2pi = np.array([g["CDi"] for g in glauert_2pi])

    a_nllt_2pi = float(np.polyfit(np.deg2rad(alphas), df_2pi["CL"].values, 1)[0])
    a_glauert_2pi = float(np.polyfit(np.deg2rad(alphas), cl_g_2pi, 1)[0])
    err_2pi_pct = abs(a_nllt_2pi - a_glauert_2pi) / a_glauert_2pi * 100.0

    # Case 2: Thick NACA 0012 inviscid 2D slope (a0 = 6.901 rad^-1 -> AS2050 a_LLT = 5.277 rad^-1)
    a0_naca0012 = 6.901
    df_n12, states_n12 = solver.solve_sweep(alphas, make_linear_aero(a0=a0_naca0012))
    a_nllt_n12 = float(np.polyfit(np.deg2rad(alphas), df_n12["CL"].values, 1)[0])
    a_as2050_ref = 5.277
    err_as2050_pct = abs(a_nllt_n12 - a_as2050_ref) / a_as2050_ref * 100.0

    # Extract alpha = 8 deg state for spanwise loading plot
    idx_8 = int(np.argmin(np.abs(alphas - 8.0)))
    st_8 = states_2pi[idx_8]
    e_num = st_8["e_oswald"]
    e_exact = glauert_2pi[idx_8]["e_oswald"]

    assert df_2pi["converged"].all() and df_n12["converged"].all(), "Some alphas failed to converge!"
    assert err_2pi_pct < 0.01, f"Thin-airfoil LLT mismatch: {err_2pi_pct:.4f}%"
    assert err_as2050_pct < 0.5, f"AS2050 a_LLT mismatch: {err_as2050_pct:.4f}%"
    assert a_nllt_2pi < 2.0 * np.pi, "3D lift slope must be strictly lower than 2D lift slope!"

    print("=" * 74)
    print("Day 21 Verification: Linear NLLT vs. Analytical Prandtl / AS2050 Part A")
    print("=" * 74)
    print(part_a_wing.summary())
    print("-" * 74)
    print(f"  [Thin-Airfoil a0 = 2*pi = 6.2832 rad^-1]")
    print(f"    NLLT 3D lift slope (a_LLT)   : {a_nllt_2pi:.6f} rad^-1")
    print(f"    Exact Glauert LLT (a_LLT)    : {a_glauert_2pi:.6f} rad^-1 (rel err = {err_2pi_pct:.4e}%)")
    print(f"    Oswald Efficiency e (a=8deg) : {e_num:.6f} vs. Exact {e_exact:.6f}")
    print(f"    Mean iterations per alpha    : {df_2pi['iterations'].mean():.1f}")
    print(f"  [AS2050 NACA 0012 Inviscid a0 = {a0_naca0012:.3f} rad^-1]")
    print(f"    NLLT 3D lift slope (a_LLT)   : {a_nllt_n12:.4f} rad^-1 (AS2050 ref = {a_as2050_ref:.3f}, err = {err_as2050_pct:.3f}%)")
    print("  All Day 21 Linear Prandtl LLT Assertions: PASSED (<0.5% target met!)")

    df_2pi.to_csv("data/processed/day21_linear_llt_verification.csv", index=False)

    # --- 3-Panel Verification Plot ---
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

    # Panel 1: 3D Lift Curve vs. 2D Strip & Exact Glauert
    axes[0].plot(alphas, 2.0 * np.pi * np.deg2rad(alphas), "k:", lw=1.4, label=r"2D Strip ($a_0 = 2\pi$)")
    axes[0].plot(alphas, cl_g_2pi, "r-", lw=2.2, label=rf"Exact Glauert ($a_{{LLT}}={a_glauert_2pi:.3f}$)")
    axes[0].plot(alphas, df_2pi["CL"], "bo", ms=4.5, fillstyle="none", label=rf"NLLT Solver ($a_{{LLT}}={a_nllt_2pi:.3f}$)")
    axes[0].plot(alphas, df_n12["CL"], "g--", lw=1.8, label=rf"NLLT NACA 0012 ($a_{{LLT}}={a_nllt_n12:.3f}$)")
    axes[0].set_xlabel(r"Angle of Attack $\alpha$ (deg)")
    axes[0].set_ylabel(r"3D Wing Lift Coefficient $C_L$")
    axes[0].set_title(r"3D Lift Curve Verification ($AR=8.5, \lambda=1.0$)", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.0)

    # Panel 2: Induced Drag Polar
    axes[1].plot(cdi_g_2pi, cl_g_2pi, "r-", lw=2.2, label=rf"Exact Glauert ($e={e_exact:.4f}$)")
    axes[1].plot(df_2pi["CDi"], df_2pi["CL"], "bo", ms=4.5, fillstyle="none", label=rf"NLLT Solver ($e={e_num:.4f}$)")
    axes[1].set_xlabel(r"Induced Drag Coefficient $C_{Di}$")
    axes[1].set_ylabel(r"3D Wing Lift Coefficient $C_L$")
    axes[1].set_title("Induced Drag Polar (NLLT vs. Glauert)", fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    # Panel 3: Spanwise Normalized Loading at alpha = 8 deg vs. Elliptical
    y_norm = 2.0 * part_a_wing.y / part_a_wing.span
    ell_norm = (4.0 / np.pi) * np.sqrt(np.maximum(0.0, 1.0 - y_norm ** 2))
    cl_norm = st_8["cl_2d"] / st_8["CL"]

    axes[2].plot(y_norm, ell_norm, "k--", lw=1.5, label=r"Elliptical Loading ($e=1.000$)")
    axes[2].plot(y_norm, cl_norm, "b-o", ms=3.5, lw=1.8, label=rf"Rectangular Wing ($e={e_num:.4f}$)")
    axes[2].set_xlabel(r"Normalized Spanwise Station $2y/b$")
    axes[2].set_ylabel(r"Normalized Section Lift $c_l(y) / C_L$")
    axes[2].set_title(r"Spanwise Loading at $\alpha=8^\circ$", fontweight="bold")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8.5)

    fig.suptitle("Day 21: Iterative NLLT Solver Verification Against Analytical Prandtl LLT (AS2050 Part A)", fontweight="bold")
    plt.tight_layout()
    out_fig = "figures/day21_linear_llt_verification.png"
    plt.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved verification figure to     : {out_fig}")


if __name__ == "__main__":
    run_day21_verification()