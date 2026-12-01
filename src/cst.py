import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def class_function(x: np.ndarray, n1: float = 0.5, n2: float = 1.0) -> np.ndarray:
    """Kulfan class function C(x) = x^n1 * (1 - x)^n2."""
    return (x ** n1) * ((1.0 - x) ** n2)


def cst_basis_matrix(x: np.ndarray, n_weights: int = 8) -> np.ndarray:
    """
    Build the (len(x), n_weights) design matrix A where:
        A[:, i] = C(x) * Binomial(N, i) * x^i * (1 - x)^(N - i)
    with polynomial order N = n_weights - 1.
    """
    order = n_weights - 1
    c_x = class_function(x)
    basis = np.zeros((len(x), n_weights), dtype=np.float64)
    for i in range(n_weights):
        k_i = math.comb(order, i)
        basis[:, i] = c_x * k_i * (x ** i) * ((1.0 - x) ** (order - i))
    return basis


def cst_encode(
    x: np.ndarray,
    y_upper: np.ndarray,
    y_lower: np.ndarray,
    n_weights: int = 8,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit upper and lower CST weights via linear least squares."""
    dz_upper = float(y_upper[-1])
    dz_lower = float(y_lower[-1])

    # Subtract trailing-edge offset before solving A * w = y_adj
    y_u_adj = y_upper - x * dz_upper
    y_l_adj = y_lower - x * dz_lower

    A = cst_basis_matrix(x, n_weights=n_weights)
    w_upper, _, _, _ = np.linalg.lstsq(A, y_u_adj, rcond=None)
    w_lower, _, _, _ = np.linalg.lstsq(A, y_l_adj, rcond=None)

    return w_upper, w_lower, dz_upper, dz_lower


def cst_decode(
    x: np.ndarray,
    w_upper: np.ndarray,
    w_lower: np.ndarray,
    dz_upper: float = 0.0,
    dz_lower: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct (y_upper, y_lower) from CST weights and TE offsets."""
    n_weights = len(w_upper)
    A = cst_basis_matrix(x, n_weights=n_weights)
    y_upper = A @ w_upper + x * dz_upper
    y_lower = A @ w_lower + x * dz_lower
    return y_upper, y_lower


def fit_uiuc_database(
    in_npz: str = "data/processed/uiuc_normalized.npz",
    out_csv: str = "data/processed/uiuc_cst_weights.csv",
    n_weights: int = 8,
):
    data = np.load(in_npz)
    x = data["x_grid"]
    names = data["names"]
    y_uppers = data["y_upper"]
    y_lowers = data["y_lower"]

    records = []
    rmses = []

    for idx, name in enumerate(names):
        yu, yl = y_uppers[idx], y_lowers[idx]
        wu, wl, dzu, dzl = cst_encode(x, yu, yl, n_weights=n_weights)
        yu_rec, yl_rec = cst_decode(x, wu, wl, dzu, dzl)

        err = np.concatenate([yu - yu_rec, yl - yl_rec])
        rmse = float(np.sqrt(np.mean(err ** 2)))
        max_err = float(np.max(np.abs(err)))
        rmses.append(rmse)

        row = {
            "airfoil_id": str(name),
            "rmse": rmse,
            "max_err": max_err,
            "dz_upper": dzu,
            "dz_lower": dzl,
        }
        for i in range(n_weights):
            row[f"wu_{i}"] = float(wu[i])
        for i in range(n_weights):
            row[f"wl_{i}"] = float(wl[i])
        records.append(row)

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)

    rmses = np.array(rmses)
    print(f"Encoded airfoils          : {len(df)}")
    print(f"Median reconstruction RMSE: {np.median(rmses):.2e} chord")
    print(f"95th pct RMSE             : {np.percentile(rmses, 95):.2e} chord")
    print(f"Airfoils with RMSE < 1e-3 : {np.sum(rmses < 1e-3)} / {len(df)}")
    print(f"Saved CST table to        : {out_csv}")

    # Plot original vs reconstructed for 3 benchmark airfoils
    plot_targets = ["naca2412", "n0012", "mh60"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    name_list = list(names)

    for ax, target in zip(axes, plot_targets):
        if target not in name_list:
            continue
        i = name_list.index(target)
        yu, yl = y_uppers[i], y_lowers[i]
        wu, wl, dzu, dzl = cst_encode(x, yu, yl, n_weights=n_weights)
        yu_rec, yl_rec = cst_decode(x, wu, wl, dzu, dzl)
        rmse = np.sqrt(np.mean(np.concatenate([yu - yu_rec, yl - yl_rec]) ** 2))

        ax.plot(x, yu, "k-", lw=2.0, label="Original UIUC")
        ax.plot(x, yl, "k-", lw=2.0)
        ax.plot(x, yu_rec, "r--", lw=1.4, label=f"CST (N={n_weights}, RMSE={rmse:.2e})")
        ax.plot(x, yl_rec, "r--", lw=1.4)
        ax.set_title(target.upper(), fontsize=10, fontweight="bold")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("x / c")
    fig.suptitle(
        "Day 3: Kulfan CST Reconstruction Accuracy (8 Weights/Surface)",
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig("figures/day3_cst_reconstruction.png", dpi=200)
    print("Saved verification plot   : figures/day3_cst_reconstruction.png")


if __name__ == "__main__":
    fit_uiuc_database()