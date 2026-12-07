import pickle
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures


def load_data_and_scalers():
    with open("models/scalers.pkl", "rb") as f:
        bundle = pickle.load(f)

    feature_cols = bundle["feature_cols"]
    target_cols = bundle["target_cols"]
    x_scaler = bundle["x_scaler"]
    y_scaler = bundle["y_scaler"]

    df_train = pd.read_parquet("data/processed/train.parquet")
    df_val = pd.read_parquet("data/processed/val.parquet")
    df_test = pd.read_parquet("data/processed/test.parquet")

    X_train = x_scaler.transform(df_train[feature_cols].values.astype(np.float32))
    y_train = y_scaler.transform(df_train[target_cols].values.astype(np.float32))

    X_val = x_scaler.transform(df_val[feature_cols].values.astype(np.float32))
    X_test = x_scaler.transform(df_test[feature_cols].values.astype(np.float32))

    return (
        X_train, y_train, X_val, X_test,
        df_val, df_test, y_scaler, target_cols
    )


def evaluate_in_physical_units(
    y_pred_scaled: np.ndarray,
    df_true: pd.DataFrame,
    y_scaler,
    model_name: str,
    split_name: str,
) -> list[dict]:
    """Invert target scaling and convert log10_CD back to physical CD."""
    y_pred = y_scaler.inverse_transform(y_pred_scaled)

    # Clip log10_CD slightly before 10**x to prevent numerical overflow from linear extrapolation
    cd_pred = 10.0 ** np.clip(y_pred[:, 1], -4.0, 0.5)
    preds = {
        "CL": y_pred[:, 0],
        "CD": cd_pred,
        "CM": y_pred[:, 2],
        "Top_Xtr": np.clip(y_pred[:, 3], 0.0, 1.0),
        "Bot_Xtr": np.clip(y_pred[:, 4], 0.0, 1.0),
    }

    rows = []
    print(f"\n[{model_name} | {split_name} Set (n={len(df_true):,})]")
    for col, y_p in preds.items():
        y_t = df_true[col].values
        err = y_p - y_t
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        print(f"  {col:7s} -> MAE: {mae:.5f} | RMSE: {rmse:.5f} | R^2: {r2:.4f}")
        rows.append({
            "model": model_name,
            "split": split_name,
            "target": col,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })
    return rows


def plot_ridge_comparison(
    y_pred_lin_scaled: np.ndarray,
    y_pred_poly_scaled: np.ndarray,
    df_test: pd.DataFrame,
    y_scaler,
    out_fig: str = "figures/day10_ridge_baseline.png",
):
    y_lin = y_scaler.inverse_transform(y_pred_lin_scaled)
    y_poly = y_scaler.inverse_transform(y_pred_poly_scaled)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    specs = [
        ("CL", r"$C_L$", y_lin[:, 0], y_poly[:, 0]),
        ("CD", r"$C_D$", 10.0 ** np.clip(y_lin[:, 1], -4.0, 0.5), 10.0 ** np.clip(y_poly[:, 1], -4.0, 0.5)),
        ("CM", r"$C_M$", y_lin[:, 2], y_poly[:, 2]),
    ]

    for ax, (col, tex, p_lin, p_poly) in zip(axes, specs):
        y_t = df_test[col].values
        ax.scatter(y_t, p_lin, s=5, alpha=0.20, color="#94a3b8", label="Linear Ridge")
        ax.scatter(y_t, p_poly, s=6, alpha=0.30, color="#2563eb", label="Poly-2 Ridge")
        lims = [min(y_t.min(), p_poly.min()), max(y_t.max(), p_poly.max())]
        ax.plot(lims, lims, "k--", lw=1.4, label="Ideal (y = x)")
        ax.set_xlabel(f"XFOIL {tex}")
        ax.set_ylabel(f"Predicted {tex}")
        ax.set_title(f"{tex} Parity (Unseen Test Set)", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Day 10: Linear vs. Degree-2 Polynomial Ridge Baselines (36 Unseen Test Airfoils)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    print(f"\nSaved parity plot to : {out_fig}")


def main():
    X_train, y_train, X_val, X_test, df_val, df_test, y_scaler, _ = load_data_and_scalers()
    all_metrics = []

    # 1. Linear Ridge Baseline
    t0 = time.perf_counter()
    ridge_lin = Ridge(alpha=1.0)
    ridge_lin.fit(X_train, y_train)
    print(f"Linear Ridge trained in {time.perf_counter() - t0:.2f}s")

    all_metrics.extend(evaluate_in_physical_units(ridge_lin.predict(X_val), df_val, y_scaler, "Ridge_Linear", "Val"))
    y_test_lin = ridge_lin.predict(X_test)
    all_metrics.extend(evaluate_in_physical_units(y_test_lin, df_test, y_scaler, "Ridge_Linear", "Test"))

    # 2. Degree-2 Polynomial Ridge Baseline (captures quadratic drag & alpha*camber interactions)
    t0 = time.perf_counter()
    ridge_poly = Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("ridge", Ridge(alpha=10.0)),
    ])
    ridge_poly.fit(X_train, y_train)
    print(f"\nPoly-2 Ridge trained in {time.perf_counter() - t0:.2f}s")

    all_metrics.extend(evaluate_in_physical_units(ridge_poly.predict(X_val), df_val, y_scaler, "Ridge_Poly2", "Val"))
    y_test_poly = ridge_poly.predict(X_test)
    all_metrics.extend(evaluate_in_physical_units(y_test_poly, df_test, y_scaler, "Ridge_Poly2", "Test"))

    # Save artifacts
    with open("models/ridge_linear.pkl", "wb") as f:
        pickle.dump(ridge_lin, f)
    with open("models/ridge_poly2.pkl", "wb") as f:
        pickle.dump(ridge_poly, f)

    df_res = pd.DataFrame(all_metrics)
    df_res.to_csv("data/processed/day10_ridge_results.csv", index=False)
    print("Saved metrics table to: data/processed/day10_ridge_results.csv")

    plot_ridge_comparison(y_test_lin, y_test_poly, df_test, y_scaler)


if __name__ == "__main__":
    main()