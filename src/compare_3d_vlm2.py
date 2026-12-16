import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.nllt_solver import WingPlanform
from src.nonlinear_llt import NonlinearLLTSolver, make_linear_aero


def load_xflr5_vlm2_polar(filepath: str) -> pd.DataFrame | None:
    """
    Parse an XFLR5 3D wing polar text file (e.g., AE25B107_wing_alone_polar_VLM2_inviscid.txt).
    Automatically locates the column header line containing 'alpha' and 'CL'.
    Returns a DataFrame with columns ['alpha_deg', 'CL', 'CDi'] or None if file is absent.
    """
    if not os.path.exists(filepath):
        return None

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    header_idx = None
    col_names = []
    for i, line in enumerate(lines):
        tokens = line.strip().split()
        if len(tokens) >= 4 and "alpha" in [t.lower() for t in tokens] and "CL" in tokens:
            header_idx = i
            col_names = tokens
            break

    if header_idx is None:
        return None

    # Find indices for alpha, CL, and induced drag (ICd or CDi or CD)
    lower_cols = [c.lower() for c in col_names]
    i_alpha = lower_cols.index("alpha")
    i_cl = col_names.index("CL")
    i_cd = None
    for cand in ["ICd", "CDi", "CD"]:
        if cand in col_names:
            i_cd = col_names.index(cand)
            break

    rows = []
    for line in lines[header_idx + 1 :]:
        parts = line.strip().split()
        if len(parts) < max(i_alpha, i_cl, i_cd or 0) + 1:
            continue
        try:
            a_val = float(parts[i_alpha])
            cl_val = float(parts[i_cl])
            cd_val = float(parts[i_cd]) if i_cd is not None else np.nan
            rows.append({"alpha_deg": a_val, "CL": cl_val, "CDi": cd_val})
        except ValueError:
            continue

    if not rows:
        return None
    return pd.DataFrame(rows).sort_values("alpha_deg").reset_index(drop=True)


def compute_inviscid_linear_llt(
    alphas_deg: np.ndarray,
    a0_2d: float = 6.901,
    alpha_L0_deg: float = -2.10,
) -> pd.DataFrame:
    """
    Compute exact inviscid linear Prandtl LLT polar for the AS2050 tapered NACA 2412 wing
    (AR=8.50, lambda=0.30, c_r=0.25m, V=20m/s) using thick NACA 2412 inviscid section parameters.
    """
    wing = WingPlanform(
        name="AS2050_Tapered_NACA2412_Inviscid",
        aspect_ratio=8.50,
        taper_ratio=0.30,
        c_root=0.2500,
        v_inf=20.0,
        n_stations=35,
    )
    solver = NonlinearLLTSolver(wing)
    df_inv, _ = solver.solve_sweep(
        alphas_deg,
        make_linear_aero(a0=a0_2d, alpha_L0_deg=alpha_L0_deg),
        omega=0.50,
        tol=1e-8,
    )
    return df_inv


def plot_viscous_vs_inviscid(
    df_visc: pd.DataFrame,
    df_inv: pd.DataFrame,
    df_vlm2: pd.DataFrame | None,
    out_fig: str = "figures/day23_3d_viscous_vs_inviscid.png",
):
    """
    3-panel publication figure comparing 3D Surrogate-NLLT (viscous +/- 2*sigma)
    against Inviscid Linear LLT and (if present) AS2050 XFLR5 VLM2.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    a_v = df_visc["alpha_deg"].values
    cl_v = df_visc["CL"].values
    cl_s = df_visc["CL_sigma"].values

    # Panel 1: 3D Lift Curve CL(alpha)
    axes[0].plot(df_inv["alpha_deg"], df_inv["CL"], "k--", lw=1.7, label="Inviscid Linear LLT (No Stall)")
    if df_vlm2 is not None:
        axes[0].plot(df_vlm2["alpha_deg"], df_vlm2["CL"], "rs", ms=4.2, alpha=0.85, label="AS2050 XFLR5 VLM2 (Inviscid)")
    axes[0].plot(a_v, cl_v, "b-", lw=2.2, label=r"Surrogate-NLLT Viscous $\mu(C_L)$")
    axes[0].fill_between(a_v, cl_v - 2.0 * cl_s, cl_v + 2.0 * cl_s, color="#2563eb", alpha=0.22, label=r"$\pm 2\sigma_{3D}$ Band")

    idx_max = int(np.argmax(cl_v))
    axes[0].annotate(
        rf"Stall Rollover" + "\n" + rf"$C_{{L,\max}}={cl_v[idx_max]:.2f}$",
        xy=(a_v[idx_max], cl_v[idx_max]),
        xytext=(a_v[idx_max] - 5.5, cl_v[idx_max] - 0.32),
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.3},
        fontsize=8.5,
        fontweight="bold",
        color="#dc2626",
    )
    axes[0].set_xlabel(r"Wing Angle of Attack $\alpha$ (deg)")
    axes[0].set_ylabel(r"3D Wing Lift Coefficient $C_L$")
    axes[0].set_title(r"3D Lift Curve: Viscous Stall vs. Inviscid", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.0, loc="upper left")

    # Panel 2: 3D Drag Polar (CL vs. CD)
    axes[1].plot(df_inv["CDi"], df_inv["CL"], "k--", lw=1.7, label=r"Inviscid LLT ($C_{Di}$ only)")
    if df_vlm2 is not None and not df_vlm2["CDi"].isna().all():
        axes[1].plot(df_vlm2["CDi"], df_vlm2["CL"], "rs", ms=4.0, alpha=0.85, label=r"AS2050 VLM2 ($C_{Di}$ only)")
    axes[1].plot(df_visc["CDi"], cl_v, color="#16a34a", ls=":", lw=1.8, label=r"Surrogate-NLLT $C_{Di}$")
    axes[1].plot(df_visc["CD_total"], cl_v, "b-", lw=2.2, label=r"Surrogate-NLLT $C_D = C_{Di} + C_{Dv}$")
    axes[1].fill_betweenx(
        cl_v,
        np.maximum(0.0, df_visc["CD_total"] - 2.0 * df_visc["CD_total_sigma"]),
        df_visc["CD_total"] + 2.0 * df_visc["CD_total_sigma"],
        color="#2563eb",
        alpha=0.18,
    )
    axes[1].set_xlabel(r"3D Drag Coefficient $C_D$")
    axes[1].set_ylabel(r"3D Wing Lift Coefficient $C_L$")
    axes[1].set_title(r"3D Drag Polar: Profile Drag Shift ($C_{Dv}$)", fontweight="bold")
    axes[1].set_xlim(0.0, max(0.115, df_visc["CD_total"].max() * 1.05))
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.0, loc="lower right")

    # Panel 3: 3D Aerodynamic Efficiency L/D vs. alpha
    axes[2].plot(a_v, df_visc["L_over_D"], "b-", lw=2.2, label=r"Surrogate-NLLT Viscous $L/D$")
    ld_upper = cl_v / np.maximum(1e-5, df_visc["CD_total"] - 2.0 * df_visc["CD_total_sigma"])
    ld_lower = cl_v / (df_visc["CD_total"] + 2.0 * df_visc["CD_total_sigma"])
    axes[2].fill_between(a_v, ld_lower, ld_upper, color="#2563eb", alpha=0.18, label=r"$\pm 2\sigma$ Drag Uncertainty")

    idx_ld = int(df_visc["L_over_D"].idxmax())
    axes[2].plot(a_v[idx_ld], df_visc.loc[idx_ld, "L_over_D"], "ro", ms=6)
    axes[2].annotate(
        rf"Max $(L/D)={df_visc.loc[idx_ld, 'L_over_D']:.1f}$ @ ${a_v[idx_ld]:.1f}^\circ$",
        xy=(a_v[idx_ld], df_visc.loc[idx_ld, "L_over_D"]),
        xytext=(a_v[idx_ld] + 2.2, df_visc.loc[idx_ld, "L_over_D"] - 3.5),
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
        fontsize=8.5,
        fontweight="bold",
        color="#dc2626",
    )
    axes[2].axhline(0.0, color="k", lw=0.8)
    axes[2].set_xlabel(r"Wing Angle of Attack $\alpha$ (deg)")
    axes[2].set_ylabel(r"3D Lift-to-Drag Ratio $C_L / C_D$")
    axes[2].set_title(r"3D Viscous Aerodynamic Efficiency ($L/D$)", fontweight="bold")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8.0, loc="upper right")

    fig.suptitle(
        r"Day 23: 3D Viscous Surrogate-NLLT vs. Inviscid Wing Polar (AS2050 Tapered NACA 2412, $AR=8.5, \lambda=0.30$)",
        fontweight="bold",
        fontsize=11.5,
    )
    plt.tight_layout()
    plt.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Saved 3D polar overlay figure to      : {out_fig}")


def plot_spanwise_stall_and_transition(
    span_data: dict,
    out_fig: str = "figures/day23_spanwise_stall_transition.png",
):
    """
    3-panel spanwise physics figure at alpha = 0, 4, 8, 12, 15 deg:
      (1) Section lift cl(y) with +/- 2*sigma epistemic bands
      (2) Effective angle of attack alpha_eff(y) showing outboard loading & downwash relief
      (3) Upper-surface boundary-layer transition x_tr,top(y)/c marching forward toward stall
    """
    alphas = span_data["alphas_deg"]
    y_norm = span_data["y_norm"]
    cl_span = span_data["cl_span"]
    cl_sig = span_data["cl_sig_span"]
    alpha_eff = span_data["alpha_eff_span"]
    top_xtr = span_data["top_xtr_span"]

    target_alphas = [0.0, 4.0, 8.0, 12.0, 15.0]
    colors = ["#64748b", "#2563eb", "#16a34a", "#f59e0b", "#dc2626"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))

    for ta, col in zip(target_alphas, colors):
        idx = int(np.argmin(np.abs(alphas - ta)))
        lbl = rf"$\alpha={alphas[idx]:.0f}^\circ$"

        # Panel 1: Spanwise cl(y) +/- 2*sigma
        axes[0].plot(y_norm, cl_span[idx], lw=1.9, color=col, label=lbl)
        if ta in (4.0, 15.0):
            axes[0].fill_between(
                y_norm,
                cl_span[idx] - 2.0 * cl_sig[idx],
                cl_span[idx] + 2.0 * cl_sig[idx],
                color=col,
                alpha=0.16,
            )

        # Panel 2: Effective angle of attack alpha_eff(y)
        axes[1].plot(y_norm, alpha_eff[idx], lw=1.9, color=col, label=lbl)

        # Panel 3: Upper-surface transition location Top_Xtr(y)
        axes[2].plot(y_norm, top_xtr[idx], lw=1.9, color=col, label=lbl)

    axes[0].set_xlabel(r"Normalized Spanwise Station $2y/b$")
    axes[0].set_ylabel(r"Section Lift Coefficient $c_l(y)$")
    axes[0].set_title(r"Spanwise Lift $c_l(y)$ & Outboard Stall Shift", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.2, ncol=2)

    axes[1].axhline(12.5, color="#dc2626", ls="--", lw=1.1, label=r"2D Stall $\alpha_{\mathrm{eff}}\approx12.5^\circ$")
    axes[1].set_xlabel(r"Normalized Spanwise Station $2y/b$")
    axes[1].set_ylabel(r"Effective Angle of Attack $\alpha_{\mathrm{eff}}(y)$ (deg)")
    axes[1].set_title(r"Spanwise $\alpha_{\mathrm{eff}}(y) = \alpha - \alpha_i(y)$", fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.8, ncol=2, loc="lower center")

    axes[2].set_xlabel(r"Normalized Spanwise Station $2y/b$")
    axes[2].set_ylabel(r"Upper Transition Location $x_{tr,\mathrm{top}} / c$")
    axes[2].set_title(r"Spanwise Transition March Toward Leading Edge", fontweight="bold")
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8.2, ncol=2, loc="center right")

    fig.suptitle(
        r"Day 23: Spanwise Aerodynamic & Boundary-Layer Transition Progression (AS2050 Tapered Wing)",
        fontweight="bold",
        fontsize=11.5,
    )
    plt.tight_layout()
    plt.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Saved spanwise transition figure to   : {out_fig}")


def main():
    df_visc = pd.read_csv("data/processed/day22_surrogate_nllt_polar.csv")
    span_data = dict(np.load("data/processed/day22_spanwise_states.npz"))

    # Load AS2050 XFLR5 VLM2 file if available in data/raw/
    vlm2_path = "data/raw/AE25B107_wing_alone_polar_VLM2_inviscid.txt"
    df_vlm2 = load_xflr5_vlm2_polar(vlm2_path)
    if df_vlm2 is not None:
        print(f"Loaded AS2050 XFLR5 VLM2 polar ({len(df_vlm2)} angles) from: {vlm2_path}")
    else:
        print(f"[Info] {vlm2_path} not found; overlaying exact Inviscid Linear LLT baseline.")

    # Compute exact Inviscid Linear Prandtl LLT on the identical alpha grid
    df_inv = compute_inviscid_linear_llt(df_visc["alpha_deg"].values)

    # Quantitative Viscous vs. Inviscid Comparison Table
    lin_v = df_visc[(df_visc["alpha_deg"] >= 0.0) & (df_visc["alpha_deg"] <= 6.0)]
    lin_i = df_inv[(df_inv["alpha_deg"] >= 0.0) & (df_inv["alpha_deg"] <= 6.0)]
    a_visc = float(np.polyfit(np.deg2rad(lin_v["alpha_deg"]), lin_v["CL"], 1)[0])
    a_inv = float(np.polyfit(np.deg2rad(lin_i["alpha_deg"]), lin_i["CL"], 1)[0])
    slope_drop_pct = (a_inv - a_visc) / a_inv * 100.0

    key_alphas = [0.0, 2.5, 4.0, 8.0, 12.0, 15.0]
    rows = []
    for ka in key_alphas:
        rv = df_visc[np.isclose(df_visc["alpha_deg"], ka)].iloc[0]
        ri = df_inv[np.isclose(df_inv["alpha_deg"], ka)].iloc[0]
        rows.append({
            "alpha_deg": ka,
            "CL_inviscid": ri["CL"],
            "CL_viscous": rv["CL"],
            "dCL_visc": rv["CL"] - ri["CL"],
            "CDi_inviscid": ri["CDi"],
            "CDi_viscous": rv["CDi"],
            "CDv_viscous": rv["CDv"],
            "CD_total_visc": rv["CD_total"],
            "CDv_share_pct": rv["CDv"] / rv["CD_total"] * 100.0,
            "L_over_D_visc": rv["L_over_D"],
        })

    df_summary = pd.DataFrame(rows)
    out_csv = "data/processed/day23_viscous_vs_inviscid_summary.csv"
    df_summary.to_csv(out_csv, index=False)

    print("\n" + "=" * 86)
    print("Day 23: Quantitative 3D Viscous (Surrogate-NLLT) vs. Inviscid Comparison")
    print("=" * 86)
    print(f"  Inviscid 3D Lift Slope (0..6 deg) : {a_inv:.4f} rad^-1")
    print(f"  Viscous  3D Lift Slope (0..6 deg) : {a_visc:.4f} rad^-1  (Viscous Drop: -{slope_drop_pct:.2f}%)")
    if df_vlm2 is not None:
        lin_vlm = df_vlm2[(df_vlm2["alpha_deg"] >= 0.0) & (df_vlm2["alpha_deg"] <= 6.0)]
        if len(lin_vlm) >= 2:
            a_vlm = float(np.polyfit(np.deg2rad(lin_vlm["alpha_deg"]), lin_vlm["CL"], 1)[0])
            print(f"  AS2050 VLM2 Lift Slope (0..6 deg) : {a_vlm:.4f} rad^-1")
    print("-" * 86)
    print(df_summary.round(4).to_string(index=False))
    print(f"\nSaved comparison table to             : {out_csv}")

    plot_viscous_vs_inviscid(df_visc, df_inv, df_vlm2)
    plot_spanwise_stall_and_transition(span_data)


if __name__ == "__main__":
    main()