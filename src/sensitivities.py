import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.predict import EnsembleSurrogate
from src.coupled_nllt import load_airfoil_cst, CST_COLS
from src.geometry_io import cosine_grid
from src.cst import cst_basis_matrix, cst_decode


def compute_autograd_gradients(
    surrogate: EnsembleSurrogate,
    cst_18_np: np.ndarray,
    alpha_deg: float = 4.0,
    reynolds: float = 3.33e5,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """
    Compute exact analytical gradients of [CL, CD, CM, L_over_D] with respect to
    all 18 CST parameters via PyTorch reverse-mode Autograd (float64 precision).
    """
    dtype = torch.float64
    device = surrogate.device

    cst_t = torch.tensor(cst_18_np, dtype=dtype, device=device).unsqueeze(0).requires_grad_(True)  # (1, 18)
    alpha_t = torch.tensor([alpha_deg], dtype=dtype, device=device)
    re_t = torch.tensor([reynolds], dtype=dtype, device=device)

    x_raw = surrogate.build_features_tensor(cst_t, alpha_t, re_t)  # (1, 22)
    mu, sigma = surrogate.forward_physical(x_raw)

    outputs = {
        "CL": mu["CL"].squeeze(),
        "CD": mu["CD"].squeeze(),
        "CM": mu["CM"].squeeze(),
        "L_over_D": (mu["CL"] / mu["CD"]).squeeze(),
    }

    vals = {k: float(v.item()) for k, v in outputs.items()}
    vals["CL_sigma"] = float(sigma["CL"].item())
    vals["CD_sigma"] = float(sigma["CD"].item())

    grads = {}
    keys = list(outputs.keys())
    for idx, k in enumerate(keys):
        g = torch.autograd.grad(
            outputs[k],
            cst_t,
            retain_graph=(idx < len(keys) - 1),
        )[0].squeeze(0)  # (18,)
        grads[k] = g.detach().cpu().numpy()

    return vals, grads


@torch.no_grad()
def compute_central_fd_gradients(
    surrogate: EnsembleSurrogate,
    cst_18_np: np.ndarray,
    alpha_deg: float = 4.0,
    reynolds: float = 3.33e5,
    eps: float = 1e-4,
) -> dict[str, np.ndarray]:
    """Compute central finite-difference gradients: (f(w + eps) - f(w - eps)) / (2 * eps)."""
    dtype = torch.float64
    device = surrogate.device
    alpha_t = torch.tensor([alpha_deg], dtype=dtype, device=device)
    re_t = torch.tensor([reynolds], dtype=dtype, device=device)

    def _eval(w_vec: np.ndarray) -> dict[str, float]:
        cst_t = torch.tensor(w_vec, dtype=dtype, device=device).unsqueeze(0)
        x_raw = surrogate.build_features_tensor(cst_t, alpha_t, re_t)
        mu, _ = surrogate.forward_physical(x_raw)
        cl = float(mu["CL"].item())
        cd = float(mu["CD"].item())
        cm = float(mu["CM"].item())
        return {"CL": cl, "CD": cd, "CM": cm, "L_over_D": cl / cd}

    n_params = len(cst_18_np)
    fd_grads = {k: np.zeros(n_params, dtype=np.float64) for k in ["CL", "CD", "CM", "L_over_D"]}

    for i in range(n_params):
        w_plus = cst_18_np.astype(np.float64).copy()
        w_minus = cst_18_np.astype(np.float64).copy()
        w_plus[i] += eps
        w_minus[i] -= eps

        f_plus = _eval(w_plus)
        f_minus = _eval(w_minus)
        for k in fd_grads:
            fd_grads[k][i] = (f_plus[k] - f_minus[k]) / (2.0 * eps)

    return fd_grads


def plot_chordwise_sensitivities(
    cst_18: np.ndarray,
    grads: dict[str, np.ndarray],
    out_fig: str = "figures/day25_chordwise_sensitivities.png",
):
    """
    Project CST shape gradients onto the chord x in [0, 1] using the CST basis matrix A(x):
      dy_u(x) = A(x) @ (dJ / dw_upper),   dy_l(x) = A(x) @ (dJ / dw_lower)
    Positive values mean moving that surface UPWARD (+y) increases J.
    """
    x = cosine_grid(81)
    A = cst_basis_matrix(x, n_weights=8)  # (81, 8)
    yu, yl = cst_decode(x, cst_18[:8], cst_18[8:16], float(cst_18[16]), float(cst_18[17]))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.2))

    # Panels 1-3: Chordwise surface sensitivity profiles for CL, -CD (drag reduction), CM
    specs = [
        ("CL", r"Lift Sensitivity $\delta y \propto A \nabla_w C_L$ (Increase $C_L$)", +1.0, "#2563eb"),
        ("CD", r"Drag-Reduction Sensitivity $\delta y \propto -A \nabla_w C_D$ (Decrease $C_D$)", -1.0, "#16a34a"),
        ("CM", r"Pitching-Moment Sensitivity $\delta y \propto A \nabla_w C_M$ (Increase $C_M$, Reflex)", +1.0, "#ea580c"),
    ]

    for ax, (key, title, sign, col) in zip(axes.flat[:3], specs):
        g_u = sign * grads[key][:8]
        g_l = sign * grads[key][8:16]
        sens_u = A @ g_u
        sens_l = A @ g_l

        ax.plot(x, sens_u, color=col, lw=2.2, label="Upper Surface (+y moves up)")
        ax.plot(x, sens_l, color="#1e293b", lw=2.0, ls="--", label="Lower Surface (+y moves up)")
        ax.axhline(0.0, color="k", lw=0.8, alpha=0.6)
        ax.fill_between(x, 0.0, sens_u, color=col, alpha=0.14)
        ax.set_xlabel("Chordwise Position $x / c$")
        ax.set_ylabel("Projected CST Sensitivity")
        ax.set_title(title, fontweight="bold", fontsize=9.8)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.2)

    # Panel 4: Steepest-Ascent Shape Perturbation Overlay for L/D on NACA 2412
    ax4 = axes.flat[3]
    g_ld_u = grads["L_over_D"][:8]
    g_ld_l = grads["L_over_D"][8:16]
    dy_u = A @ g_ld_u
    dy_l = A @ g_ld_l
    # Scale perturbation purely for clear visual inspection (max ~2.5% chord)
    scale = 0.025 / max(np.max(np.abs(dy_u)), np.max(np.abs(dy_l)), 1e-12)

    ax4.plot(x, yu, "k-", lw=2.0, label="Baseline NACA 2412")
    ax4.plot(x, yl, "k-", lw=2.0)
    ax4.plot(x, yu + scale * dy_u, "r--", lw=2.0, label=r"NACA 2412 + $\eta\,\nabla_w (L/D)$")
    ax4.plot(x, yl + scale * dy_l, "r--", lw=2.0)

    # Quiver arrows every 6th point showing steepest-ascent surface push direction
    idx_q = np.arange(4, len(x) - 4, 6)
    ax4.quiver(x[idx_q], yu[idx_q], np.zeros_like(idx_q), scale * dy_u[idx_q],
               angles="xy", scale_units="xy", scale=1.0, color="#dc2626", width=0.004, alpha=0.85)
    ax4.quiver(x[idx_q], yl[idx_q], np.zeros_like(idx_q), scale * dy_l[idx_q],
               angles="xy", scale_units="xy", scale=1.0, color="#2563eb", width=0.004, alpha=0.85)

    ax4.set_xlabel("Chordwise Position $x / c$")
    ax4.set_ylabel("$y / c$")
    ax4.set_title(r"Steepest-Ascent Shape Push for Max $L/D$ ($\alpha=4^\circ, Re=3.33\times10^5$)", fontweight="bold", fontsize=9.8)
    ax4.set_aspect("equal", adjustable="box")
    ax4.set_ylim(-0.12, 0.18)
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8.2, loc="upper right")

    fig.suptitle("Day 25: PyTorch Autograd Shape Sensitivities on Unseen NACA 2412 (5-Model Deep Ensemble)", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Saved chordwise sensitivity plot to : {out_fig}")


def main():
    surrogate = EnsembleSurrogate().double()  # Promote to float64 for exact FD verification
    cst_2412 = load_airfoil_cst("naca2412").astype(np.float64)
    alpha_deg = 4.0
    reynolds = 3.33e5
    eps = 1e-4

    # 1. Timed Reverse-Mode Autograd vs. Central Finite Differences (16 CST shape weights)
    t0 = time.perf_counter()
    vals, auto_grads = compute_autograd_gradients(surrogate, cst_2412, alpha_deg, reynolds)
    t_auto_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    fd_grads = compute_central_fd_gradients(surrogate, cst_2412, alpha_deg, reynolds, eps=eps)
    t_fd_ms = (time.perf_counter() - t1) * 1000.0

    # 2. Build Verification Table across all 16 CST weights (wu_0..7, wl_0..7)
    rows = []
    summary = {}
    for target in ["CL", "CD", "CM", "L_over_D"]:
        g_a = auto_grads[target][:16]
        g_f = fd_grads[target][:16]
        abs_err = np.abs(g_a - g_f)
        # Global vector relative L2 error and per-element max relative error
        vec_rel_err = float(np.linalg.norm(g_a - g_f) / max(np.linalg.norm(g_f), 1e-12))
        max_abs_err = float(np.max(abs_err))
        summary[target] = (vec_rel_err, max_abs_err)

        for i in range(16):
            rows.append({
                "target": target,
                "param": CST_COLS[i],
                "autograd": g_a[i],
                "central_fd": g_f[i],
                "abs_err": abs_err[i],
                "rel_err": abs_err[i] / max(abs(g_f[i]), 1e-12),
            })

    df_ver = pd.DataFrame(rows)
    out_csv = "data/processed/day25_gradient_verification.csv"
    df_ver.to_csv(out_csv, index=False)

    print("=" * 78)
    print(f"Day 25: PyTorch Autograd vs. Central Finite Differences (eps={eps:.0e}, float64)")
    print(f"        Unseen NACA 2412 | alpha = {alpha_deg:.1f} deg | Re = {reynolds:.2e}")
    print("=" * 78)
    print(f"  Baseline Ensemble Prediction : CL={vals['CL']:.4f} (+/- {vals['CL_sigma']:.4f}) | "
          f"CD={vals['CD']:.5f} (+/- {vals['CD_sigma']:.5f}) | CM={vals['CM']:+.4f} | L/D={vals['L_over_D']:.2f}")
    print(f"  Timing (all 4 objectives)    : Autograd = {t_auto_ms:.2f} ms | Central FD = {t_fd_ms:.2f} ms "
          f"(Speedup: {t_fd_ms / max(t_auto_ms, 1e-6):.1f}x)")
    print("-" * 78)
    print(f"  {'Target':10s} | {'L2 Rel Error':>14s} | {'Max Abs Error':>14s} | {'Status':>10s}")
    print("-" * 78)
    for target, (rel_e, abs_e) in summary.items():
        status = "PASS" if rel_e < 1e-5 else "CHECK"
        print(f"  {target:10s} | {rel_e:14.3e} | {abs_e:14.3e} | {status:>10s}")
        assert rel_e < 1e-5, f"Gradient mismatch for {target}: rel_err={rel_e:.3e}"

    print("-" * 78)
    print("  Top 5 Most Influential CST Weights for L/D (|d(L/D)/dw_i|):")
    sub_ld = df_ver[df_ver["target"] == "L_over_D"].copy()
    sub_ld["abs_grad"] = sub_ld["autograd"].abs()
    print(sub_ld.sort_values("abs_grad", ascending=False).head(5)[["param", "autograd", "central_fd", "rel_err"]].to_string(index=False))
    print(f"\n  All Day 25 Autograd Assertions (< 1e-5) : PASSED")
    print(f"  Saved verification table to             : {out_csv}")
    print("=" * 78)

    plot_chordwise_sensitivities(cst_2412, auto_grads)


if __name__ == "__main__":
    main()