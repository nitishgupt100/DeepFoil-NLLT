import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.predict import EnsembleSurrogate
from src.coupled_nllt import load_airfoil_cst
from src.geometry_io import cosine_grid
from src.cst import cst_decode
from src.case_study_uav import (
    optimize_uav_cruise_airfoil,
    run_xfoil_polar_df,
    interp_polar_at_alpha,
)
from src.case_study_flying_wing import (
    optimize_flying_wing_airfoil,
)


def safe_xfoil_spotcheck(
    name: str,
    x: np.ndarray,
    yu: np.ndarray,
    yl: np.ndarray,
    alpha_target: float,
    reynolds: float = 3.33e5,
) -> dict:
    """Run viscous XFOIL safely and return design-point + peak L/D metrics."""
    try:
        df_p = run_xfoil_polar_df(name, x, yu, yl, reynolds=reynolds)
        dp = interp_polar_at_alpha(df_p, alpha_target)
        idx_pk = int(df_p["L_over_D"].idxmax())
        return {
            "xfoil_ok": True,
            "xfoil_CL": dp["CL"],
            "xfoil_CD": dp["CD"],
            "xfoil_CM": dp["CM"],
            "xfoil_LD": dp["L_over_D"],
            "xfoil_LD_peak": float(df_p.loc[idx_pk, "L_over_D"]),
            "xfoil_alpha_peak": float(df_p.loc[idx_pk, "alpha"]),
        }
    except Exception:
        return {
            "xfoil_ok": False,
            "xfoil_CL": np.nan,
            "xfoil_CD": np.nan,
            "xfoil_CM": np.nan,
            "xfoil_LD": np.nan,
            "xfoil_LD_peak": np.nan,
            "xfoil_alpha_peak": np.nan,
        }


def run_thickness_pareto(
    surrogate: EnsembleSurrogate,
    cst_seed: np.ndarray,
    reynolds: float = 3.33e5,
) -> tuple[pd.DataFrame, dict[float, dict]]:
    """
    Pareto Front 1: Structural Thickness vs. Aerodynamic Efficiency
    Sweep t/c_min from 8% to 18% (11 points), spot-checking 5 points in XFOIL.
    """
    t_grid = [0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18]
    spot_set = {0.08, 0.10, 0.12, 0.15, 0.18}

    rows = []
    shapes = {}

    print("=" * 88)
    print("Day 29 (1/2): Structural vs. Aero Pareto Front — Max L/D vs. t/c (8% to 18%)")
    print("=" * 88)

    for t_min in t_grid:
        opt = optimize_uav_cruise_airfoil(
            surrogate=surrogate,
            cst_init_18=cst_seed,
            alpha_init_deg=4.0,
            reynolds=reynolds,
            cl_min=0.60,
            t_min=t_min,
            lambda_unc=3.0,
            lambda_smooth_w=8.0,
            maxiter=80,
        )
        is_spot = t_min in spot_set
        xf = (
            safe_xfoil_spotcheck(
                f"pareto_t{int(round(t_min * 100))}",
                opt["x_grid"],
                opt["y_upper"],
                opt["y_lower"],
                opt["alpha_opt_deg"],
                reynolds=reynolds,
            )
            if is_spot
            else {
                "xfoil_ok": False,
                "xfoil_CL": np.nan,
                "xfoil_CD": np.nan,
                "xfoil_CM": np.nan,
                "xfoil_LD": np.nan,
                "xfoil_LD_peak": np.nan,
                "xfoil_alpha_peak": np.nan,
            }
        )

        if is_spot:
            shapes[t_min] = {
                "x": opt["x_grid"],
                "yu": opt["y_upper"],
                "yl": opt["y_lower"],
                "t_c_pct": opt["geo"]["max_t_pct"],
                "xfoil_LD": xf["xfoil_LD"],
            }

        row = {
            "t_min_target_pct": t_min * 100.0,
            "t_c_actual_pct": opt["geo"]["max_t_pct"],
            "camber_pct": opt["geo"]["max_camber_pct"],
            "alpha_opt_deg": opt["alpha_opt_deg"],
            "surr_CL": opt["final"]["CL"],
            "surr_CD": opt["final"]["CD"],
            "surr_CM": opt["final"]["CM"],
            "surr_LD": opt["final"]["L_over_D"],
            "surr_LD_sigma": opt["final"]["LD_sigma"],
            "spot_checked": is_spot,
            **xf,
        }
        rows.append(row)

        xf_str = f"XFOIL L/D={xf['xfoil_LD']:6.2f} (Peak {xf['xfoil_LD_peak']:6.2f})" if is_spot else "(surrogate)"
        print(
            f"  t/c >= {t_min*100:4.1f}% -> actual {opt['geo']['max_t_pct']:5.2f}% | "
            f"alpha*={opt['alpha_opt_deg']:4.2f} deg | Surr L/D={opt['final']['L_over_D']:6.2f} "
            f"(+/- {opt['final']['LD_sigma']:4.2f}) | {xf_str}"
        )

    return pd.DataFrame(rows), shapes


def run_stability_pareto(
    surrogate: EnsembleSurrogate,
    cst_seed: np.ndarray,
    reynolds: float = 3.33e5,
) -> tuple[pd.DataFrame, dict[float, dict]]:
    """
    Pareto Front 2: Longitudinal Pitch Stability vs. Aerodynamic Efficiency
    Sweep Cm_min from -0.08 to +0.04 (9 points), spot-checking 5 points in XFOIL.
    """
    cm_grid = [-0.08, -0.06, -0.04, -0.02, 0.00, 0.01, 0.02, 0.03, 0.04]
    spot_set = {-0.08, -0.04, 0.00, 0.02, 0.04}

    rows = []
    shapes = {}

    print("\n" + "=" * 88)
    print("Day 29 (2/2): Stability vs. Efficiency Pareto Front — Max L/D vs. Cm (-0.08 to +0.04)")
    print("=" * 88)

    for cm_min in cm_grid:
        opt = optimize_flying_wing_airfoil(
            surrogate=surrogate,
            cst_init_18=cst_seed,
            alpha_init_deg=4.0,
            reynolds=reynolds,
            cm_min=cm_min,
            cl_min=0.45,
            t_min=0.10,
            lambda_unc=3.0,
            lambda_smooth_w=8.0,
            maxiter=100,
        )
        is_spot = cm_min in spot_set
        xf = (
            safe_xfoil_spotcheck(
                f"pareto_cm_{int(round(cm_min * 100)):+03d}".replace("+", "p").replace("-", "m"),
                opt["x_grid"],
                opt["y_upper"],
                opt["y_lower"],
                opt["alpha_opt_deg"],
                reynolds=reynolds,
            )
            if is_spot
            else {
                "xfoil_ok": False,
                "xfoil_CL": np.nan,
                "xfoil_CD": np.nan,
                "xfoil_CM": np.nan,
                "xfoil_LD": np.nan,
                "xfoil_LD_peak": np.nan,
                "xfoil_alpha_peak": np.nan,
            }
        )

        if is_spot:
            shapes[cm_min] = {
                "x": opt["x_grid"],
                "yu": opt["y_upper"],
                "yl": opt["y_lower"],
                "te_slope_deg": opt["reflex"]["te_camber_angle_deg"],
                "xfoil_CM": xf["xfoil_CM"],
                "xfoil_LD": xf["xfoil_LD"],
            }

        row = {
            "cm_min_target": cm_min,
            "surr_CM": opt["final"]["CM"],
            "te_slope_deg": opt["reflex"]["te_camber_angle_deg"],
            "t_c_actual_pct": opt["geo"]["max_t_pct"],
            "alpha_opt_deg": opt["alpha_opt_deg"],
            "surr_CL": opt["final"]["CL"],
            "surr_CD": opt["final"]["CD"],
            "surr_LD": opt["final"]["L_over_D"],
            "surr_LD_sigma": opt["final"]["LD_sigma"],
            "spot_checked": is_spot,
            **xf,
        }
        rows.append(row)

        xf_str = (
            f"XFOIL Cm={xf['xfoil_CM']:+.4f}, L/D={xf['xfoil_LD']:6.2f} (Peak {xf['xfoil_LD_peak']:6.2f})"
            if is_spot
            else "(surrogate)"
        )
        print(
            f"  Cm >= {cm_min:+5.2f} -> Surr Cm={opt['final']['CM']:+.4f} (TE {opt['reflex']['te_camber_angle_deg']:+5.2f} deg) | "
            f"Surr L/D={opt['final']['L_over_D']:6.2f} | {xf_str}"
        )

    return pd.DataFrame(rows), shapes


def plot_thickness_pareto(
    df_t: pd.DataFrame,
    shapes_t: dict[float, dict],
    out_fig: str = "figures/day29_pareto_thickness_vs_ld.png",
):
    """2-panel figure: Structural Thickness vs. Max L/D Pareto Front + Geometry Family."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))

    # Left: Pareto Front (Surrogate +/- 2*sigma + 5 XFOIL Spot-Checks)
    tc = df_t["t_c_actual_pct"].values
    ld_s = df_t["surr_LD"].values
    sig = df_t["surr_LD_sigma"].values

    axes[0].plot(tc, ld_s, "b-o", ms=4.5, lw=2.0, label=r"Surrogate Pareto Front $\mu(L/D)$")
    axes[0].fill_between(tc, ld_s - 2.0 * sig, ld_s + 2.0 * sig, color="#2563eb", alpha=0.18, label=r"$\pm 2\sigma$ Epistemic Band")

    spot = df_t[df_t["spot_checked"] & df_t["xfoil_ok"]]
    axes[0].plot(spot["t_c_actual_pct"], spot["xfoil_LD"], "rs-", ms=6.5, lw=2.0, label=r"XFOIL Verified $L/D$ (at $\alpha^*$)")
    axes[0].plot(spot["t_c_actual_pct"], spot["xfoil_LD_peak"], "g^--", ms=6.5, lw=1.8, label=r"XFOIL Verified Peak $L/D$")

    axes[0].set_xlabel(r"Airfoil Maximum Thickness $t/c$ (%)")
    axes[0].set_ylabel(r"Lift-to-Drag Ratio $L/D$")
    axes[0].set_title(r"Pareto Front 1: Structural Thickness vs. Cruise $L/D$", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.2, loc="upper right")

    # Right: Airfoil Geometry Family across t/c
    colors = ["#0284c7", "#16a34a", "#f59e0b", "#ea580c", "#dc2626"]
    for (t_val, info), col in zip(sorted(shapes_t.items()), colors):
        x = info["x"]
        lbl = rf"$t/c={info['t_c_pct']:.1f}\%$ (XFOIL $L/D={info['xfoil_LD']:.1f}$)"
        axes[1].plot(x, info["yu"], color=col, lw=2.0, label=lbl)
        axes[1].plot(x, info["yl"], color=col, lw=2.0)

    axes[1].set_aspect("equal", adjustable="box")
    axes[1].set_ylim(-0.14, 0.22)
    axes[1].set_xlabel(r"Chordwise Position $x / c$")
    axes[1].set_ylabel(r"$y / c$")
    axes[1].set_title(r"Pareto-Optimal Airfoil Family ($8\%$ to $18\%$ $t/c$)", fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.0, loc="upper right")

    fig.suptitle(
        r"Day 29: Structural vs. Aerodynamic Pareto Front ($Re = 3.33 \times 10^5$, $C_L \geq 0.60$)",
        fontweight="bold",
        fontsize=11.5,
    )
    plt.tight_layout()
    plt.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Saved Thickness Pareto figure to  : {out_fig}")


def plot_stability_pareto(
    df_cm: pd.DataFrame,
    shapes_cm: dict[float, dict],
    out_fig: str = "figures/day29_pareto_stability_vs_ld.png",
):
    """2-panel figure: Pitching Moment Stability vs. Max L/D Pareto Front + Camber Line Evolution."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))

    # Left: Pareto Front (Surrogate +/- 2*sigma + 5 XFOIL Spot-Checks)
    cm_s = df_cm["surr_CM"].values
    ld_s = df_cm["surr_LD"].values
    sig = df_cm["surr_LD_sigma"].values

    axes[0].plot(cm_s, ld_s, "b-o", ms=4.5, lw=2.0, label=r"Surrogate Pareto Front $\mu(L/D)$")
    axes[0].fill_between(cm_s, ld_s - 2.0 * sig, ld_s + 2.0 * sig, color="#2563eb", alpha=0.18, label=r"$\pm 2\sigma$ Epistemic Band")

    spot = df_cm[df_cm["spot_checked"] & df_cm["xfoil_ok"]]
    axes[0].plot(spot["xfoil_CM"], spot["xfoil_LD"], "rs-", ms=6.5, lw=2.0, label=r"XFOIL Verified $L/D$ (at $\alpha^*$)")
    axes[0].plot(spot["xfoil_CM"], spot["xfoil_LD_peak"], "g^--", ms=6.5, lw=1.8, label=r"XFOIL Verified Peak $L/D$")

    # Reference benchmarks (from Day 28 XFOIL runs at Re=3.33e5)
    axes[0].scatter([-0.0547], [75.92], color="black", marker="D", s=55, zorder=6, label="NACA 2412 (XFOIL @ 4°)")
    axes[0].scatter([-0.0089], [71.69], color="#7c3aed", marker="P", s=70, zorder=6, label="MH 60 (XFOIL Peak)")
    axes[0].axvline(0.0, color="#dc2626", ls="--", lw=1.3, label=r"Tailless Self-Trim ($C_m = 0$)")
    axes[0].axvspan(0.0, max(0.055, spot["xfoil_CM"].max() + 0.008), color="#dcfce7", alpha=0.35)

    axes[0].set_xlabel(r"Quarter-Chord Pitching Moment $C_m$")
    axes[0].set_ylabel(r"Lift-to-Drag Ratio $L/D$")
    axes[0].set_title(r"Pareto Front 2: Pitch Stability ($C_m$) vs. Efficiency ($L/D$)", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.8, loc="lower left")

    # Right: Mean Camber Line Evolution (Aft-Loaded Camber -> Reflex Trailing Edge)
    colors = ["#1e3a8a", "#2563eb", "#0d9488", "#f59e0b", "#dc2626"]
    for (cm_val, info), col in zip(sorted(shapes_cm.items()), colors):
        x = info["x"]
        camber_pct = 0.5 * (info["yu"] + info["yl"]) * 100.0
        lbl = rf"$C_m \geq {cm_val:+.2f}$ (XFOIL $C_m={info['xfoil_CM']:+.3f}$, $L/D={info['xfoil_LD']:.1f}$)"
        axes[1].plot(x, camber_pct, color=col, lw=2.1, label=lbl)

    axes[1].axhline(0.0, color="k", lw=0.8, ls=":")
    axes[1].axvspan(0.70, 1.00, color="#fef3c7", alpha=0.45, label="Reflex Trailing-Edge Zone")
    axes[1].set_xlabel(r"Chordwise Position $x / c$")
    axes[1].set_ylabel(r"Mean Camber Line $y_c / c$ (%)")
    axes[1].set_title(r"Camber-Line Transition: Aft Camber $\rightarrow$ Reflex TE", fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.8, loc="upper right")

    fig.suptitle(
        r"Day 29: Pitch Stability vs. Efficiency Pareto Front ($Re = 3.33 \times 10^5$, $C_L \geq 0.45$, $t/c \geq 10\%$)",
        fontweight="bold",
        fontsize=11.5,
    )
    plt.tight_layout()
    plt.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Saved Stability Pareto figure to  : {out_fig}")


def main():
    t0 = time.perf_counter()
    surrogate = EnsembleSurrogate().double()
    cst_2412 = load_airfoil_cst("naca2412").astype(np.float64)

    # 1. Structural vs. Aero Pareto Front (t/c: 8% -> 18%)
    df_t, shapes_t = run_thickness_pareto(surrogate, cst_2412)
    out_t_csv = "data/processed/day29_pareto_thickness.csv"
    df_t.to_csv(out_t_csv, index=False)

    # 2. Stability vs. Efficiency Pareto Front (Cm: -0.08 -> +0.04)
    df_cm, shapes_cm = run_stability_pareto(surrogate, cst_2412)
    out_cm_csv = "data/processed/day29_pareto_stability.csv"
    df_cm.to_csv(out_cm_csv, index=False)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 88)
    print(f"Day 29 Complete in {elapsed:.1f} s | 20 constrained optimizations + 10 XFOIL spot-checks")
    print(f"  Saved thickness Pareto CSV      : {out_t_csv}")
    print(f"  Saved stability Pareto CSV      : {out_cm_csv}")
    print("=" * 88)

    plot_thickness_pareto(df_t, shapes_t)
    plot_stability_pareto(df_cm, shapes_cm)


if __name__ == "__main__":
    main()