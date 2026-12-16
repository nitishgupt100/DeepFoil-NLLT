import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.nllt_solver import WingPlanform
from src.nonlinear_llt import NonlinearLLTSolver
from src.predict import EnsembleSurrogate


CST_COLS = [f"wu_{i}" for i in range(8)] + [f"wl_{i}" for i in range(8)] + ["dz_upper", "dz_lower"]


def load_airfoil_cst(airfoil_id: str = "naca2412", cst_csv: str = "data/processed/uiuc_cst_weights.csv") -> np.ndarray:
    """Return the 18 Kulfan CST parameters [wu_0..7, wl_0..7, dz_u, dz_l] for an airfoil."""
    df = pd.read_csv(cst_csv)
    sub = df[df["airfoil_id"] == airfoil_id.lower()]
    if sub.empty:
        raise ValueError(f"Airfoil '{airfoil_id}' not found in {cst_csv}")
    return sub.iloc[0][CST_COLS].values.astype(np.float32)


def make_surrogate_aero(
    surrogate: EnsembleSurrogate,
    cst_18: np.ndarray,
    reynolds_span: np.ndarray,
    member_idx: int | None = None,
):
    """
    Create a fast, batched 2D aerodynamic callable for NonlinearLLTSolver.
      - member_idx=None : queries the 5-Model Deep Ensemble Mean
      - member_idx=0..4 : queries a single ensemble member (for 3D uncertainty propagation)
    """
    M = len(reynolds_span)
    cst_t = torch.tensor(cst_18, dtype=torch.float32, device=surrogate.device).unsqueeze(0).expand(M, -1)  # (M, 18)
    re_clamped = np.clip(reynolds_span, 1.0e5, 1.0e6).astype(np.float32)
    re_t = torch.tensor(re_clamped, dtype=torch.float32, device=surrogate.device)  # (M,)

    @torch.no_grad()
    def _aero_2d(alpha_eff_deg: np.ndarray, _reynolds: np.ndarray):
        # Soft clamp alpha_eff to slightly around the training envelope [-4, 14] deg
        a_clamped = np.clip(alpha_eff_deg, -4.5, 14.5).astype(np.float32)
        alpha_t = torch.tensor(a_clamped, dtype=torch.float32, device=surrogate.device)
        x_raw = surrogate.build_features_tensor(cst_t, alpha_t, re_t)  # (M, 22)

        if member_idx is None:
            mu, _ = surrogate.forward_physical(x_raw)
            return (
                mu["CL"].cpu().numpy().astype(np.float64),
                mu["CD"].cpu().numpy().astype(np.float64),
                mu["CM"].cpu().numpy().astype(np.float64),
            )
        else:
            x_scaled = (x_raw - surrogate.x_mean) / surrogate.x_scale
            y_s = surrogate.models[member_idx](x_scaled)
            y_u = y_s * surrogate.y_scale + surrogate.y_mean
            cl = y_u[:, 0].cpu().numpy().astype(np.float64)
            cd = (10.0 ** torch.clamp(y_u[:, 1], -4.0, 0.5)).cpu().numpy().astype(np.float64)
            cm = y_u[:, 2].cpu().numpy().astype(np.float64)
            return cl, cd, cm

    return _aero_2d


@torch.no_grad()
def query_full_spanwise_outputs(
    surrogate: EnsembleSurrogate,
    cst_18: np.ndarray,
    alpha_eff_deg: np.ndarray,
    reynolds_span: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Query full mu and sigma (including Top_Xtr, Bot_Xtr) at converged spanwise alpha_eff."""
    M = len(reynolds_span)
    cst_t = torch.tensor(cst_18, dtype=torch.float32, device=surrogate.device).unsqueeze(0).expand(M, -1)
    alpha_t = torch.tensor(np.clip(alpha_eff_deg, -4.5, 14.5).astype(np.float32), device=surrogate.device)
    re_t = torch.tensor(np.clip(reynolds_span, 1.0e5, 1.0e6).astype(np.float32), device=surrogate.device)

    x_raw = surrogate.build_features_tensor(cst_t, alpha_t, re_t)
    mu_t, sig_t = surrogate.forward_physical(x_raw)
    mu = {k: v.cpu().numpy() for k, v in mu_t.items()}
    sig = {k: v.cpu().numpy() for k, v in sig_t.items()}
    return mu, sig


def run_outward_sweep(
    solver: NonlinearLLTSolver,
    aero_fn,
    alphas_pos: np.ndarray,
    alphas_neg: np.ndarray,
    omega: float = 0.25,
    tol: float = 1e-5,
    max_iter: int = 300,
) -> tuple[pd.DataFrame, list[dict]]:
    """Sweep outward from 0 deg (0 -> +16, then -0.5 -> -4) and sort ascending by alpha."""
    df_pos, st_pos = solver.solve_sweep(alphas_pos, aero_fn, omega=omega, tol=tol, max_iter=max_iter)
    df_neg, st_neg = solver.solve_sweep(alphas_neg, aero_fn, omega=omega, tol=tol, max_iter=max_iter)

    df_all = pd.concat([df_neg.iloc[::-1], df_pos], ignore_index=True)
    st_all = list(reversed(st_neg)) + st_pos
    return df_all, st_all


def plot_day22_viscous_sweep(
    wing: WingPlanform,
    df_polar: pd.DataFrame,
    states: list[dict],
    out_fig: str = "figures/day22_viscous_3d_sweep.png",
):
    """3-panel Day 22 verification plot: 3D CL(alpha) +/- 2*sigma, Drag Breakdown, Spanwise cl(y)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    a = df_polar["alpha_deg"].values

    # Panel 1: 3D Lift Curve with +/- 2*sigma epistemic uncertainty band
    cl_mu = df_polar["CL"].values
    cl_sig = df_polar["CL_sigma"].values
    axes[0].plot(a, cl_mu, "b-o", ms=3.2, lw=2.0, label=r"Surrogate-NLLT $\mu(C_L)$")
    axes[0].fill_between(a, cl_mu - 2.0 * cl_sig, cl_mu + 2.0 * cl_sig, color="#2563eb", alpha=0.22, label=r"$\pm 2\sigma_{3D}$")
    idx_max = int(np.argmax(cl_mu))
    axes[0].axvline(a[idx_max], color="#dc2626", ls="--", lw=1.2, label=rf"$C_{{L,\max}}={cl_mu[idx_max]:.3f}$ @ ${a[idx_max]:.1f}^\circ$")
    axes[0].set_xlabel(r"Wing Angle of Attack $\alpha$ (deg)")
    axes[0].set_ylabel(r"3D Wing Lift Coefficient $C_L$")
    axes[0].set_title(r"3D Viscous Lift Curve ($AR=8.5, \lambda=0.30$)", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.2)

    # Panel 2: 3D Drag Breakdown (Induced CDi vs. Viscous Profile CDv vs. Total CD)
    axes[1].plot(a, df_polar["CDi"], "g--", lw=1.8, label=r"Induced Drag $C_{Di}$")
    axes[1].plot(a, df_polar["CDv"], "m-.", lw=1.8, label=r"Viscous Profile Drag $C_{Dv}$")
    axes[1].plot(a, df_polar["CD_total"], "k-", lw=2.2, label=r"Total Drag $C_D = C_{Di} + C_{Dv}$")
    axes[1].fill_between(
        a,
        np.maximum(0.0, df_polar["CD_total"] - 2.0 * df_polar["CD_total_sigma"]),
        df_polar["CD_total"] + 2.0 * df_polar["CD_total_sigma"],
        color="#64748b",
        alpha=0.20,
    )
    axes[1].set_xlabel(r"Wing Angle of Attack $\alpha$ (deg)")
    axes[1].set_ylabel(r"3D Drag Coefficient")
    axes[1].set_title(r"3D Viscous Drag Breakdown", fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.2)

    # Panel 3: Spanwise Section Lift cl(y) Progression Toward Stall
    y_norm = 2.0 * wing.y / wing.span
    target_alphas = [4.0, 8.0, 12.0, 15.0]
    colors = ["#2563eb", "#16a34a", "#f59e0b", "#dc2626"]
    for ta, col in zip(target_alphas, colors):
        idx = int(np.argmin(np.abs(a - ta)))
        st = states[idx]
        axes[2].plot(y_norm, st["cl_2d"], "-o", ms=2.8, lw=1.8, color=col, label=rf"$\alpha={st['alpha_deg']:.0f}^\circ$ ($C_L={st['CL']:.2f}$)")
    axes[2].set_xlabel(r"Normalized Spanwise Station $2y/b$")
    axes[2].set_ylabel(r"Local Section Lift $c_l(y)$")
    axes[2].set_title(r"Spanwise $c_l(y)$ Progression & Tip Stall", fontweight="bold")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8.2)

    fig.suptitle("Day 22: Surrogate-Coupled 3D Nonlinear Lifting-Line Sweep (AS2050 Tapered NACA 2412 Wing)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved Day 22 3D viscous plot to : {out_fig}")


def main():
    wing = WingPlanform(
        name="AS2050_Tapered_NACA2412",
        aspect_ratio=8.50,
        taper_ratio=0.30,
        c_root=0.2500,
        v_inf=20.0,
        n_stations=35,
    )
    solver = NonlinearLLTSolver(wing)
    surrogate = EnsembleSurrogate()
    cst_2412 = load_airfoil_cst("naca2412")

    alphas_pos = np.arange(0.0, 16.5, 0.5)   # 0.0 -> 16.0 deg (33 angles)
    alphas_neg = np.arange(-0.5, -4.5, -0.5) # -0.5 -> -4.0 deg (8 angles)

    # 1. Timed Ensemble-Mean 3D Viscous Sweep
    aero_mean = make_surrogate_aero(surrogate, cst_2412, wing.reynolds, member_idx=None)
    t0 = time.perf_counter()
    df_polar, states = run_outward_sweep(solver, aero_mean, alphas_pos, alphas_neg, omega=0.25, tol=1e-5, max_iter=300)
    t_sweep = time.perf_counter() - t0

    # 2. Propagate 3D Epistemic Uncertainty by solving all 5 individual ensemble members
    n_members = len(surrogate.models)
    member_CL = np.zeros((n_members, len(df_polar)))
    member_CDi = np.zeros((n_members, len(df_polar)))
    member_CDv = np.zeros((n_members, len(df_polar)))
    member_CDtot = np.zeros((n_members, len(df_polar)))

    t1 = time.perf_counter()
    for m_idx in range(n_members):
        aero_m = make_surrogate_aero(surrogate, cst_2412, wing.reynolds, member_idx=m_idx)
        for i, st in enumerate(states):
            res_m = solver.solve_alpha(
                alpha_root_deg=st["alpha_deg"],
                aero_2d_fn=aero_m,
                omega=0.25,
                tol=1e-5,
                max_iter=200,
                gamma_init=st["gamma"],  # Warm-start directly from converged ensemble-mean Gamma
            )
            member_CL[m_idx, i] = res_m["CL"]
            member_CDi[m_idx, i] = res_m["CDi"]
            member_CDv[m_idx, i] = res_m["CDv"]
            member_CDtot[m_idx, i] = res_m["CD_total"]
    t_unc = time.perf_counter() - t1

    df_polar["CL_sigma"] = member_CL.std(axis=0, ddof=0)
    df_polar["CDi_sigma"] = member_CDi.std(axis=0, ddof=0)
    df_polar["CDv_sigma"] = member_CDv.std(axis=0, ddof=0)
    df_polar["CD_total_sigma"] = member_CDtot.std(axis=0, ddof=0)
    df_polar["L_over_D"] = df_polar["CL"] / df_polar["CD_total"]

    # 3. Extract spanwise transition locations (Top_Xtr, Bot_Xtr) & section sigma at converged alpha_eff
    n_a = len(states)
    M = wing.n_stations
    cl_span = np.zeros((n_a, M))
    cd_span = np.zeros((n_a, M))
    alpha_eff_span = np.zeros((n_a, M))
    top_xtr_span = np.zeros((n_a, M))
    bot_xtr_span = np.zeros((n_a, M))
    cl_sig_span = np.zeros((n_a, M))

    for i, st in enumerate(states):
        cl_span[i] = st["cl_2d"]
        cd_span[i] = st["cd_2d"]
        alpha_eff_span[i] = st["alpha_eff_deg"]
        mu_s, sig_s = query_full_spanwise_outputs(surrogate, cst_2412, st["alpha_eff_deg"], wing.reynolds)
        top_xtr_span[i] = mu_s["Top_Xtr"]
        bot_xtr_span[i] = mu_s["Bot_Xtr"]
        cl_sig_span[i] = sig_s["CL"]

    # 4. Save polar CSV and spanwise NPZ for Day 23 comparison plots
    out_csv = "data/processed/day22_surrogate_nllt_polar.csv"
    out_npz = "data/processed/day22_spanwise_states.npz"
    df_polar.to_csv(out_csv, index=False)
    np.savez_compressed(
        out_npz,
        alphas_deg=df_polar["alpha_deg"].values,
        y=wing.y,
        y_norm=2.0 * wing.y / wing.span,
        chord=wing.chord,
        reynolds=wing.reynolds,
        cl_span=cl_span,
        cd_span=cd_span,
        alpha_eff_span=alpha_eff_span,
        top_xtr_span=top_xtr_span,
        bot_xtr_span=bot_xtr_span,
        cl_sig_span=cl_sig_span,
    )

    # 5. Compute linear-regime 3D lift slope (0 <= alpha <= 6 deg) and summary stats
    lin = df_polar[(df_polar["alpha_deg"] >= 0.0) & (df_polar["alpha_deg"] <= 6.0)]
    a_3d_visc = float(np.polyfit(np.deg2rad(lin["alpha_deg"].values), lin["CL"].values, 1)[0])
    idx_clmax = int(df_polar["CL"].idxmax())
    idx_ldmax = int(df_polar["L_over_D"].idxmax())
    total_2d_evals = int(df_polar["iterations"].sum() * M)

    print("=" * 76)
    print("Day 22: Surrogate-Coupled 3D Viscous NLLT Sweep (AS2050 Tapered NACA 2412)")
    print("=" * 76)
    print(wing.summary())
    print("-" * 76)
    print(f"  Angles converged              : {int(df_polar['converged'].sum())}/{len(df_polar)} (alpha in [-4.0, +16.0] deg)")
    print(f"  Ensemble-Mean sweep runtime   : {t_sweep:.3f} s ({total_2d_evals:,} batched 2D evaluations)")
    print(f"  5-Member uncertainty runtime  : {t_unc:.3f} s")
    print(f"  Mean iterations per angle     : {df_polar['iterations'].mean():.1f}")
    print(f"  Viscous 3D lift slope (0..6d) : {a_3d_visc:.4f} rad^-1")
    print(f"  3D CL_max                     : {df_polar.loc[idx_clmax, 'CL']:.4f} +/- {2*df_polar.loc[idx_clmax, 'CL_sigma']:.4f} (2-sig) at alpha = {df_polar.loc[idx_clmax, 'alpha_deg']:.1f} deg")
    print(f"  Max 3D (L/D)                  : {df_polar.loc[idx_ldmax, 'L_over_D']:.2f} at alpha = {df_polar.loc[idx_ldmax, 'alpha_deg']:.1f} deg (CL={df_polar.loc[idx_ldmax, 'CL']:.3f}, CD={df_polar.loc[idx_ldmax, 'CD_total']:.5f})")
    print(f"  Saved 3D polar CSV to         : {out_csv}")
    print(f"  Saved spanwise states NPZ to  : {out_npz}")
    print("=" * 76)

    plot_day22_viscous_sweep(wing, df_polar, states)


if __name__ == "__main__":
    main()