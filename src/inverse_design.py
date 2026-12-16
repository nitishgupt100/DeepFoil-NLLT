import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import torch

from src.predict import EnsembleSurrogate
from src.coupled_nllt import load_airfoil_cst, CST_COLS
from src.geometry_io import cosine_grid
from src.cst import cst_basis_matrix, cst_decode
from src.xfoil_runner import run_single_polar


def get_training_cst_bounds(
    train_parquet: str = "data/processed/train.parquet",
    low_pct: float = 1.0,
    high_pct: float = 99.0,
) -> list[tuple[float, float]]:
    """Compute [low_pct, high_pct] CST weight box bounds from the 274 training airfoils."""
    df_tr = pd.read_parquet(train_parquet, columns=["airfoil_id"] + CST_COLS[:16]).drop_duplicates("airfoil_id")
    bounds = []
    for col in CST_COLS[:16]:
        vals = df_tr[col].values
        lo = float(np.percentile(vals, low_pct))
        hi = float(np.percentile(vals, high_pct))
        bounds.append((lo, hi))
    return bounds


def _eval_surrogate_and_grad(
    surrogate: EnsembleSurrogate,
    w16_np: np.ndarray,
    dz_fixed: np.ndarray,
    alpha_deg: float,
    reynolds: float,
    objective_mode: str = "L_over_D",
    lambda_unc: float = 0.0,
    lambda_smooth_w: float = 0.0,
) -> dict:
    """
    Evaluate aerodynamic outputs, uncertainty-penalized objective J, and exact
    PyTorch Autograd gradients wrt the 16 CST shape weights [wu_0..7, wl_0..7].
    """
    dtype = torch.float64
    device = surrogate.device

    w16_t = torch.tensor(w16_np, dtype=dtype, device=device, requires_grad=True)  # (16,)
    dz_t = torch.tensor(dz_fixed, dtype=dtype, device=device)                     # (2,)
    cst_18_t = torch.cat([w16_t, dz_t], dim=0).unsqueeze(0)                       # (1, 18)

    alpha_t = torch.tensor([alpha_deg], dtype=dtype, device=device)
    re_t = torch.tensor([reynolds], dtype=dtype, device=device)

    x_raw = surrogate.build_features_tensor(cst_18_t, alpha_t, re_t)
    mu, sigma = surrogate.forward_physical(x_raw)

    cl = mu["CL"].squeeze()
    cd = mu["CD"].squeeze()
    cm = mu["CM"].squeeze()
    sig_cl = sigma["CL"].squeeze()
    sig_cd = sigma["CD"].squeeze()

    ld = cl / cd
    endurance = torch.pow(torch.clamp(cl, min=1e-4), 1.5) / cd

    # Propagated epistemic uncertainty on L/D (same physical units as L/D)
    rel_var = (sig_cl / (cl.abs() + 1e-4)) ** 2 + (sig_cd / (cd + 1e-6)) ** 2
    sig_ld = ld.abs() * torch.sqrt(rel_var + 1e-12)

    # Optional second-difference smoothness penalty on CST weights to prevent wavy surfaces
    wu, wl = w16_t[:8], w16_t[8:16]
    d2_u = wu[2:] - 2.0 * wu[1:-1] + wu[:-2]
    d2_l = wl[2:] - 2.0 * wl[1:-1] + wl[:-2]
    w_rough = (d2_u ** 2).sum() + (d2_l ** 2).sum()

    perf = endurance if objective_mode == "endurance" else ld
    # SLSQP minimizes loss = -perf + lambda_unc * sig_ld + lambda_smooth_w * w_rough
    loss = -perf + lambda_unc * sig_ld + lambda_smooth_w * w_rough

    grad_loss = torch.autograd.grad(loss, w16_t, retain_graph=True)[0]
    grad_cm = torch.autograd.grad(cm, w16_t, retain_graph=False)[0]

    return {
        "loss": float(loss.item()),
        "grad_loss": grad_loss.detach().cpu().numpy().astype(np.float64),
        "CL": float(cl.item()),
        "CD": float(cd.item()),
        "CM": float(cm.item()),
        "grad_CM": grad_cm.detach().cpu().numpy().astype(np.float64),
        "L_over_D": float(ld.item()),
        "endurance": float(endurance.item()),
        "CL_sigma": float(sig_cl.item()),
        "CD_sigma": float(sig_cd.item()),
        "LD_sigma": float(sig_ld.item()),
    }


def optimize_airfoil(
    surrogate: EnsembleSurrogate,
    cst_init_18: np.ndarray,
    alpha_deg: float = 4.0,
    reynolds: float = 3.33e5,
    objective_mode: str = "L_over_D",
    t_min: float = 0.12,
    cm_min: float | None = None,
    lambda_unc: float = 3.0,
    lambda_smooth_w: float = 5.0,
    bounds: list[tuple[float, float]] | None = None,
    maxiter: int = 80,
    label: str = "Optimized",
) -> dict:
    """
    Constrained gradient-based airfoil optimizer in 16-D CST space via SciPy SLSQP
    driven by exact PyTorch Autograd gradients.
    """
    x_grid = cosine_grid(81)
    A = cst_basis_matrix(x_grid, n_weights=8)  # (81, 8)
    dz_fixed = cst_init_18[16:18].astype(np.float64)
    w0 = cst_init_18[:16].astype(np.float64).copy()

    # Interior chord indices for non-crossing thickness check (exclude exact LE/TE)
    int_idx = np.arange(3, len(x_grid) - 3)
    A_int = A[int_idx]
    dz_diff_int = x_grid[int_idx] * (dz_fixed[0] - dz_fixed[1])

    # Cache last surrogate evaluation so objective & CM constraint share one forward/backward pass
    cache = {"w": None, "res": None}
    history = []

    def _get_eval(w16: np.ndarray) -> dict:
        if cache["w"] is None or not np.array_equal(w16, cache["w"]):
            cache["w"] = w16.copy()
            cache["res"] = _eval_surrogate_and_grad(
                surrogate=surrogate,
                w16_np=w16,
                dz_fixed=dz_fixed,
                alpha_deg=alpha_deg,
                reynolds=reynolds,
                objective_mode=objective_mode,
                lambda_unc=lambda_unc,
                lambda_smooth_w=lambda_smooth_w,
            )
        return cache["res"]

    def obj_and_grad(w16: np.ndarray):
        r = _get_eval(w16)
        return r["loss"], r["grad_loss"]

    # Constraint 1: Non-crossing surfaces y_u(x) - y_l(x) >= 0.001 at interior stations
    # Linear in w16: t(x) = A_int @ w_u - A_int @ w_l + dz_diff_int
    J_noncross = np.hstack([A_int, -A_int])  # (len(int_idx), 16)

    def con_noncross(w16: np.ndarray) -> np.ndarray:
        return J_noncross @ w16 + dz_diff_int - 0.001

    def jac_noncross(_w16: np.ndarray) -> np.ndarray:
        return J_noncross

    # Constraint 2: Exact minimum thickness at structural spar location (x/c ~ 0.30)
    # Guarantees max(t) >= t(0.30) >= t_min with zero LogSumExp bias
    spar_idx = int(np.argmin(np.abs(x_grid - 0.30)))
    J_spar = np.hstack([A[spar_idx], -A[spar_idx]])  # (16,)
    dz_spar = float(x_grid[spar_idx] * (dz_fixed[0] - dz_fixed[1]))

    def con_min_thick(w16: np.ndarray) -> float:
        return float(J_spar @ w16 + dz_spar - t_min)

    def jac_min_thick(_w16: np.ndarray) -> np.ndarray:
        return J_spar

    constraints = [
        {"type": "ineq", "fun": con_noncross, "jac": jac_noncross},
        {"type": "ineq", "fun": con_min_thick, "jac": jac_min_thick},
    ]

    # Optional Constraint 3: Pitching moment CM >= cm_min (for Day 28 reflex flying wing)
    if cm_min is not None:
        constraints.append({
            "type": "ineq",
            "fun": lambda w16: _get_eval(w16)["CM"] - cm_min,
            "jac": lambda w16: _get_eval(w16)["grad_CM"],
        })

    # Record iteration 0 (seed)
    def _record(w16: np.ndarray, step: int):
        r = _get_eval(w16)
        yu, yl = cst_decode(x_grid, w16[:8], w16[8:16], float(dz_fixed[0]), float(dz_fixed[1]))
        t_max = float(np.max(yu - yl))
        history.append({
            "iter": step,
            "loss": r["loss"],
            "CL": r["CL"],
            "CD": r["CD"],
            "CM": r["CM"],
            "L_over_D": r["L_over_D"],
            "endurance": r["endurance"],
            "LD_sigma": r["LD_sigma"],
            "CL_sigma": r["CL_sigma"],
            "CD_sigma": r["CD_sigma"],
            "max_thickness": t_max,
        })

    _record(w0, 0)
    step_counter = [0]

    def _callback(wk: np.ndarray):
        step_counter[0] += 1
        _record(wk, step_counter[0])

    t0 = time.perf_counter()
    res = minimize(
        obj_and_grad,
        w0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraints,
        callback=_callback,
        options={"maxiter": maxiter, "ftol": 1e-6, "disp": False},
    )
    elapsed = time.perf_counter() - t0

    w_opt = res.x.astype(np.float64)
    cst_opt_18 = np.concatenate([w_opt, dz_fixed])
    final_eval = _get_eval(w_opt)
    yu_opt, yl_opt = cst_decode(x_grid, w_opt[:8], w_opt[8:16], float(dz_fixed[0]), float(dz_fixed[1]))

    return {
        "label": label,
        "success": bool(res.success),
        "message": str(res.message),
        "nit": int(res.nit),
        "elapsed_sec": elapsed,
        "cst_opt_18": cst_opt_18,
        "x_grid": x_grid,
        "y_upper": yu_opt,
        "y_lower": yl_opt,
        "max_thickness": float(np.max(yu_opt - yl_opt)),
        "min_interior_thickness": float(np.min((yu_opt - yl_opt)[int_idx])),
        "final": final_eval,
        "history": pd.DataFrame(history),
    }


def verify_airfoil_in_xfoil(
    name: str,
    x_grid: np.ndarray,
    yu: np.ndarray,
    yl: np.ndarray,
    alpha_target: float = 4.0,
    reynolds: float = 3.33e5,
) -> dict:
    """Run real viscous XFOIL via Day 4's runner and extract exact performance at alpha_target."""
    _, _, rows, status = run_single_polar((name, x_grid, yu, yl, reynolds, 35))
    if not rows:
        return {"status": status, "CL": np.nan, "CD": np.nan, "CM": np.nan, "L_over_D": np.nan}
    df_p = pd.DataFrame(rows)
    sub = df_p[np.isclose(df_p["alpha"], alpha_target, atol=0.15)]
    if sub.empty:
        return {"status": "ALPHA_MISSING", "CL": np.nan, "CD": np.nan, "CM": np.nan, "L_over_D": np.nan}
    r = sub.iloc[0]
    return {
        "status": "OK",
        "CL": float(r["CL"]),
        "CD": float(r["CD"]),
        "CM": float(r["CM"]),
        "L_over_D": float(r["CL"] / r["CD"]),
    }


def plot_adversarial_demo(
    base_geo: tuple[np.ndarray, np.ndarray, np.ndarray],
    res_naive: dict,
    res_reg: dict,
    xf_base: dict,
    xf_naive: dict,
    xf_reg: dict,
    out_fig: str = "figures/day26_adversarial_drift_demo.png",
):
    """3-panel Day 26 figure: Airfoil Geometry Comparison, Optimization History, Surrogate vs. XFOIL Bar Check."""
    x, yu_b, yl_b = base_geo
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # Panel 1: Airfoil Shapes (Baseline vs. Naive Unregularized vs. Uncertainty-Regularized)
    axes[0].plot(x, yu_b, "k-", lw=1.8, label="Baseline NACA 2412")
    axes[0].plot(x, yl_b, "k-", lw=1.8)
    axes[0].plot(x, res_naive["y_upper"], "r--", lw=1.9, label=r"Naive ($\lambda_{\mathrm{unc}}=0$, Wide Bounds)")
    axes[0].plot(x, res_naive["y_lower"], "r--", lw=1.9)
    axes[0].plot(x, res_reg["y_upper"], "b-", lw=2.2, label=r"Regularized ($\lambda_{\mathrm{unc}}>0$ + Train Bounds)")
    axes[0].plot(x, res_reg["y_lower"], "b-", lw=2.2)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_ylim(-0.14, 0.22)
    axes[0].set_xlabel("$x / c$")
    axes[0].set_ylabel("$y / c$")
    axes[0].set_title("Geometry: Adversarial Drift vs. Regularized", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.8, loc="upper right")

    # Panel 2: Optimization Trajectory — Surrogate L/D and Epistemic sigma(L/D)
    h_n = res_naive["history"]
    h_r = res_reg["history"]
    axes[1].plot(h_n["iter"], h_n["L_over_D"], "r--", lw=2.0, label=r"Naive Surrogate $L/D$")
    axes[1].plot(h_r["iter"], h_r["L_over_D"], "b-", lw=2.2, label=r"Regularized Surrogate $L/D$")
    axes[1].set_xlabel("SLSQP Iteration")
    axes[1].set_ylabel(r"Surrogate Predicted $L/D$")
    axes[1].set_title(r"Optimization History & Epistemic $\sigma(L/D)$", fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    ax1r = axes[1].twinx()
    ax1r.plot(h_n["iter"], h_n["LD_sigma"], "r:", lw=1.8, label=r"Naive $\sigma(L/D)$ (OOD Drift!)")
    ax1r.plot(h_r["iter"], h_r["LD_sigma"], "c-.", lw=1.8, label=r"Regularized $\sigma(L/D)$ (Bounded)")
    ax1r.set_ylabel(r"Epistemic Uncertainty $\sigma(L/D)$", color="#0e7490")
    ax1r.tick_params(axis="y", labelcolor="#0e7490")
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, fontsize=7.6, loc="center right")

    # Panel 3: Reality Check — Surrogate Predicted L/D vs. Real XFOIL L/D
    labels = ["NACA 2412\n(Baseline)", "Naive\n(No Unc. Pen.)", "Regularized\n(With Unc. Pen.)"]
    surr_lds = [h_r["L_over_D"].iloc[0], res_naive["final"]["L_over_D"], res_reg["final"]["L_over_D"]]
    xf_lds = [
        xf_base["L_over_D"] if np.isfinite(xf_base["L_over_D"]) else 0.0,
        xf_naive["L_over_D"] if np.isfinite(xf_naive["L_over_D"]) else 0.0,
        xf_reg["L_over_D"] if np.isfinite(xf_reg["L_over_D"]) else 0.0,
    ]

    x_pos = np.arange(len(labels))
    w = 0.35
    b1 = axes[2].bar(x_pos - w / 2, surr_lds, w, color="#60a5fa", label="Surrogate Predicted $L/D$")
    b2 = axes[2].bar(x_pos + w / 2, xf_lds, w, color="#16a34a", label="Real XFOIL Verified $L/D$")

    for b, v in zip(b1, surr_lds):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for idx_b, (b, v) in enumerate(zip(b2, xf_lds)):
        txt = f"{v:.1f}" if v > 0 else "FAIL"
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                     color="#dc2626" if v == 0 else "#15803d")

    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(labels, fontsize=8.5)
    axes[2].set_ylabel(r"Lift-to-Drag Ratio $L/D$ ($\alpha=4^\circ, Re=3.33\times10^5$)")
    axes[2].set_title("XFOIL Reality Check: Hallucination vs. Real Gain", fontweight="bold")
    axes[2].set_ylim(0, max(max(surr_lds), max(xf_lds)) * 1.18)
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=8.0, loc="upper left")

    fig.suptitle("Day 26: Constrained Inverse Design & Adversarial Uncertainty Guardrail Demonstration", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Saved adversarial-drift figure to : {out_fig}")


def main():
    surrogate = EnsembleSurrogate().double()
    cst_2412 = load_airfoil_cst("naca2412").astype(np.float64)
    x_grid = cosine_grid(81)
    yu_b, yl_b = cst_decode(x_grid, cst_2412[:8], cst_2412[8:16], float(cst_2412[16]), float(cst_2412[17]))

    train_bounds = get_training_cst_bounds(low_pct=1.0, high_pct=99.0)
    wide_bounds = [(-0.80, 0.80)] * 16  # Deliberately wide OOD bounds for naive demo

    print("=" * 80)
    print("Day 26: Constrained Inverse Design — WITH vs. WITHOUT Uncertainty Penalty")
    print("        Seed: Unseen NACA 2412 | alpha = 4.0 deg | Re = 3.33e5 | t/c >= 12%")
    print("=" * 80)

    # 1. Naive Unregularized Optimization (lambda_unc = 0, wide OOD bounds)
    res_naive = optimize_airfoil(
        surrogate=surrogate,
        cst_init_18=cst_2412,
        alpha_deg=4.0,
        reynolds=3.33e5,
        objective_mode="L_over_D",
        t_min=0.12,
        lambda_unc=0.0,
        lambda_smooth_w=0.0,
        bounds=wide_bounds,
        maxiter=60,
        label="Naive_Unregularized",
    )

    # 2. Uncertainty-Regularized Optimization (lambda_unc = 3.0 + training bounds + CST smoothness)
    res_reg = optimize_airfoil(
        surrogate=surrogate,
        cst_init_18=cst_2412,
        alpha_deg=4.0,
        reynolds=3.33e5,
        objective_mode="L_over_D",
        t_min=0.12,
        lambda_unc=3.0,
        lambda_smooth_w=8.0,
        bounds=train_bounds,
        maxiter=60,
        label="Uncertainty_Regularized",
    )

    # 3. Real XFOIL Physics Verification on Baseline, Naive, and Regularized Shapes
    xf_base = verify_airfoil_in_xfoil("naca2412_base", x_grid, yu_b, yl_b)
    xf_naive = verify_airfoil_in_xfoil("day26_naive", x_grid, res_naive["y_upper"], res_naive["y_lower"])
    xf_reg = verify_airfoil_in_xfoil("day26_reg", x_grid, res_reg["y_upper"], res_reg["y_lower"])

    base_s = res_reg["history"].iloc[0]
    rows = [
        {
            "variant": "Baseline NACA 2412",
            "t_c_pct": float(np.max(yu_b - yl_b) * 100.0),
            "Surr_CL": base_s["CL"],
            "Surr_CD": base_s["CD"],
            "Surr_LD": base_s["L_over_D"],
            "Surr_LD_sigma": base_s["LD_sigma"],
            "XFOIL_status": xf_base["status"],
            "XFOIL_CL": xf_base["CL"],
            "XFOIL_CD": xf_base["CD"],
            "XFOIL_LD": xf_base["L_over_D"],
        },
        {
            "variant": "Naive (lambda_unc=0)",
            "t_c_pct": res_naive["max_thickness"] * 100.0,
            "Surr_CL": res_naive["final"]["CL"],
            "Surr_CD": res_naive["final"]["CD"],
            "Surr_LD": res_naive["final"]["L_over_D"],
            "Surr_LD_sigma": res_naive["final"]["LD_sigma"],
            "XFOIL_status": xf_naive["status"],
            "XFOIL_CL": xf_naive["CL"],
            "XFOIL_CD": xf_naive["CD"],
            "XFOIL_LD": xf_naive["L_over_D"],
        },
        {
            "variant": "Regularized (lambda_unc=3)",
            "t_c_pct": res_reg["max_thickness"] * 100.0,
            "Surr_CL": res_reg["final"]["CL"],
            "Surr_CD": res_reg["final"]["CD"],
            "Surr_LD": res_reg["final"]["L_over_D"],
            "Surr_LD_sigma": res_reg["final"]["LD_sigma"],
            "XFOIL_status": xf_reg["status"],
            "XFOIL_CL": xf_reg["CL"],
            "XFOIL_CD": xf_reg["CD"],
            "XFOIL_LD": xf_reg["L_over_D"],
        },
    ]

    df_comp = pd.DataFrame(rows)
    out_csv = "data/processed/day26_adversarial_demo.csv"
    df_comp.to_csv(out_csv, index=False)

    print(f"  Naive run       : {res_naive['nit']} iters in {res_naive['elapsed_sec']:.2f}s | min_t = {res_naive['min_interior_thickness']:.4f} | status = {res_naive['message']}")
    print(f"  Regularized run : {res_reg['nit']} iters in {res_reg['elapsed_sec']:.2f}s | min_t = {res_reg['min_interior_thickness']:.4f} | status = {res_reg['message']}")
    print("-" * 80)
    print(df_comp.round(4).to_string(index=False))
    print(f"\nSaved comparison table to         : {out_csv}")
    print("=" * 80)

    plot_adversarial_demo((x_grid, yu_b, yl_b), res_naive, res_reg, xf_base, xf_naive, xf_reg)


if __name__ == "__main__":
    main()