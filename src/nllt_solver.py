from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt


@dataclass
class WingPlanform:
    """
    Straight, untwisted or linearly twisted tapered wing planform on M cosine-spaced stations.
    Default parameters match Nitish's AS2050 Assignment 3 Tapered NACA 2412 Wing.
    """
    name: str = "AS2050_Tapered_NACA2412"
    aspect_ratio: float = 8.50
    taper_ratio: float = 0.30
    c_root: float = 0.2500          # m
    v_inf: float = 20.0             # m/s
    nu: float = 1.5e-5              # m^2/s (standard air kinematic viscosity)
    twist_tip_deg: float = 0.0      # linear geometric washout at tip (deg)
    n_stations: int = 35            # M cosine-spaced interior stations

    def __post_init__(self):
        self.c_tip = self.taper_ratio * self.c_root
        self.c_avg = 0.5 * (self.c_root + self.c_tip)
        self.span = self.aspect_ratio * self.c_avg          # b (m)
        self.area = self.span * self.c_avg                  # S (m^2)

        # Interior cosine-spaced stations: theta in (0, pi), y in (-b/2, +b/2)
        idx = np.arange(1, self.n_stations + 1, dtype=np.float64)
        self.theta = idx * np.pi / (self.n_stations + 1)    # (M,)
        self.y = -0.5 * self.span * np.cos(self.theta)      # (M,)
        self.eta = 2.0 * np.abs(self.y) / self.span         # |2y/b| in [0, 1]

        # Local chord, twist, Reynolds number, and cosine quadrature weights dy
        self.chord = self.c_root * (1.0 - (1.0 - self.taper_ratio) * self.eta)
        self.twist_deg = self.twist_tip_deg * self.eta
        self.reynolds = self.v_inf * self.chord / self.nu

        dtheta = np.pi / (self.n_stations + 1)
        self.dy = 0.5 * self.span * np.sin(self.theta) * dtheta  # (M,)

    def summary(self) -> str:
        return (
            f"Wing: {self.name}\n"
            f"  AR = {self.aspect_ratio:.2f} | lambda = {self.taper_ratio:.2f} | "
            f"c_r = {self.c_root:.4f} m | c_t = {self.c_tip:.4f} m\n"
            f"  b  = {self.span:.4f} m | S = {self.area:.4f} m^2 | V_inf = {self.v_inf:.1f} m/s\n"
            f"  Re_root = {self.reynolds.max():.2e} -> Re_tip = {self.reynolds.min():.2e} "
            f"(M = {self.n_stations} cosine stations)"
        )


def build_downwash_matrix(n_stations: int, span: float) -> np.ndarray:
    """
    Build the spectrally exact (M, M) Fourier-Sine / Multhopp Lifting-Line
    downwash influence matrix D such that:
        w_downwash = D @ Gamma     (m/s)
        alpha_i    = w_downwash / V_inf   (rad)
    """
    i = np.arange(1, n_stations + 1, dtype=np.float64)
    n = np.arange(1, n_stations + 1, dtype=np.float64)
    theta = i * np.pi / (n_stations + 1)                     # (M,)

    S_mat = np.sin(np.outer(theta, n))                       # (M, M): sin(n * theta_i)
    W_mat = (n[None, :] * S_mat) / np.sin(theta)[:, None]    # (M, M): n * sin(n * theta_i) / sin(theta_i)

    # D = (1 / (2b)) * W @ S^{-1}
    D = (1.0 / (2.0 * span)) * (W_mat @ np.linalg.inv(S_mat))
    return D


def integrate_wing_forces(
    wing: WingPlanform,
    gamma: np.ndarray,
    w_downwash: np.ndarray,
    cd_section: np.ndarray | None = None,
) -> dict[str, float]:
    """Integrate spanwise circulation and section drag into 3D CL, CDi, CDv, CD, and e."""
    cl_3d = float((2.0 / (wing.v_inf * wing.area)) * np.sum(gamma * wing.dy))
    cdi_3d = float((2.0 / (wing.v_inf ** 2 * wing.area)) * np.sum(gamma * w_downwash * wing.dy))
    cdv_3d = (
        float((1.0 / wing.area) * np.sum(cd_section * wing.chord * wing.dy))
        if cd_section is not None
        else 0.0
    )
    e_oswald = (cl_3d ** 2) / (np.pi * wing.aspect_ratio * cdi_3d) if cdi_3d > 1e-12 else np.nan
    return {
        "CL": cl_3d,
        "CDi": cdi_3d,
        "CDv": cdv_3d,
        "CD_total": cdi_3d + cdv_3d,
        "e_oswald": float(e_oswald),
    }


def verify_elliptical_wing(
    wing: WingPlanform,
    out_fig: str = "figures/day20_elliptical_verification.png",
):
    """
    Day 20 Verification: Analytic Elliptical Circulation Distribution
      Gamma(y) = Gamma_0 * sqrt(1 - (2y/b)^2)
    Exact analytical result:
      w_i(y) = Gamma_0 / (2 * b) = constant across entire span
      Oswald efficiency e = 1.000000
    """
    D = build_downwash_matrix(wing.n_stations, wing.span)
    gamma_0 = 1.0
    gamma_ell = gamma_0 * np.sqrt(np.maximum(0.0, 1.0 - (2.0 * wing.y / wing.span) ** 2))

    w_num = D @ gamma_ell
    w_exact = gamma_0 / (2.0 * wing.span)
    max_rel_err = float(np.max(np.abs(w_num - w_exact)) / w_exact)

    forces = integrate_wing_forces(wing, gamma_ell, w_num)

    assert max_rel_err < 1e-10, f"Downwash error too large: {max_rel_err:.2e}"
    assert abs(forces["e_oswald"] - 1.0) < 1e-10, f"Oswald e != 1.0: {forces['e_oswald']}"

    print("=" * 72)
    print("Day 20 Verification: Discrete NLLT Matrix & AS2050 Wing Planform")
    print("=" * 72)
    print(wing.summary())
    print("-" * 72)
    print(f"  Analytic Elliptical Downwash (w_exact) : {w_exact:.8f} m/s")
    print(f"  Numerical Downwash (mean across span)  : {np.mean(w_num):.8f} m/s")
    print(f"  Max Relative Downwash Error            : {max_rel_err:.3e}")
    print(f"  Computed 3D CL / CDi                   : {forces['CL']:.5f} / {forces['CDi']:.6f}")
    print(f"  Oswald Span Efficiency (e)             : {forces['e_oswald']:.10f} (Exact = 1.0)")
    print("  All Day 20 Elliptical LLT Assertions   : PASSED")

    # 2-panel verification plot: Elliptical downwash + AS2050 spanwise chord/Re profile
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
    y_norm = 2.0 * wing.y / wing.span

    # Left: Elliptical Gamma(y) & constant downwash w_i(y)
    axes[0].plot(y_norm, gamma_ell, "b-o", ms=3.5, lw=1.8, label=r"Elliptical $\Gamma(y)/\Gamma_0$")
    axes[0].set_xlabel(r"Normalized Spanwise Station $2y/b$")
    axes[0].set_ylabel(r"Circulation $\Gamma(y)$ (m$^2$/s)", color="#2563eb")
    axes[0].tick_params(axis="y", labelcolor="#2563eb")
    axes[0].set_title(rf"Elliptical Verification ($e={forces['e_oswald']:.6f}$, err={max_rel_err:.1e})", fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    ax0r = axes[0].twinx()
    ax0r.plot(y_norm, w_num, "r-", lw=2.2, label=r"Numerical $w_i(y) = D\Gamma$")
    ax0r.axhline(w_exact, color="k", ls="--", lw=1.2, label=r"Exact $w_i = \Gamma_0/(2b)$")
    ax0r.set_ylabel(r"Induced Downwash $w_i$ (m/s)", color="#dc2626")
    ax0r.tick_params(axis="y", labelcolor="#dc2626")
    ax0r.set_ylim(0.0, w_exact * 1.5)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax0r.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, loc="lower center", fontsize=8.2)

    # Right: AS2050 Tapered Wing Spanwise Chord & Local Re(y)
    axes[1].plot(y_norm, wing.chord * 100.0, "g-o", ms=3.5, lw=1.8, label=r"Local Chord $c(y)$ (cm)")
    axes[1].set_xlabel(r"Normalized Spanwise Station $2y/b$")
    axes[1].set_ylabel("Local Chord (cm)", color="#15803d")
    axes[1].tick_params(axis="y", labelcolor="#15803d")
    axes[1].set_title(r"AS2050 Tapered Wing ($AR=8.5, \lambda=0.30$): $c(y)$ & $Re(y)$", fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    ax1r = axes[1].twinx()
    ax1r.plot(y_norm, wing.reynolds / 1e5, "m--", lw=2.0, label=r"Local $Re(y) \times 10^{-5}$")
    ax1r.set_ylabel(r"Local Reynolds Number ($\times 10^5$)", color="#9333ea")
    ax1r.tick_params(axis="y", labelcolor="#9333ea")
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="lower center", fontsize=8.2)

    fig.suptitle("Day 20: Discrete NLLT Influence Matrix Verification & AS2050 Planform Discretization", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved verification figure to           : {out_fig}")


if __name__ == "__main__":
    as2050_wing = WingPlanform()
    verify_elliptical_wing(as2050_wing)