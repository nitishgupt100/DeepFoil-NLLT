import pickle
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor


def load_splits():
    with open("models/scalers.pkl", "rb") as f:
        bundle = pickle.load(f)

    feature_cols = bundle["feature_cols"]
    target_cols = bundle["target_cols"]

    df_train = pd.read_parquet("data/processed/train.parquet")
    df_val = pd.read_parquet("data/processed/val.parquet")
    df_test = pd.read_parquet("data/processed/test.parquet")

    X_train = df_train[feature_cols].values.astype(np.float32)
    y_train = df_train[target_cols].values.astype(np.float32)
    X_val = df_val[feature_cols].values.astype(np.float32)
    X_test = df_test[feature_cols].values.astype(np.float32)

    return X_train, y_train, X_val, X_test, df_val, df_test, feature_cols, target_cols


def to_physical_preds(y_pred: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "CL": y_pred[:, 0],
        "CD": 10.0 ** np.clip(y_pred[:, 1], -4.0, 0.5),
        "CM": y_pred[:, 2],
        "Top_Xtr": np.clip(y_pred[:, 3], 0.0, 1.0),
        "Bot_Xtr": np.clip(y_pred[:, 4], 0.0, 1.0),
    }


def evaluate_physical(
    y_pred: np.ndarray,
    df_true: pd.DataFrame,
    model_name: str,
    split_name: str,
    verbose: bool = True,
) -> list[dict]:
    preds = to_physical_preds(y_pred)
    rows = []
    if verbose:
        print(f"\n[{model_name} | {split_name} Set (n={len(df_true):,})]")
    for col, y_p in preds.items():
        y_t = df_true[col].values
        err = y_p - y_t
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        if verbose:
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


def plot_gbdt_parity(
    y_pred_test: np.ndarray,
    df_test: pd.DataFrame,
    best_cfg: dict,
    out_fig: str = "figures/day11_gbdt_baseline.png",
):
    preds = to_physical_preds(y_pred_test)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    specs = [
        ("CL", r"$C_L$", "#2563eb"),
        ("CD", r"$C_D$", "#16a34a"),
        ("CM", r"$C_M$", "#ea580c"),
    ]
    for ax, (col, tex, color) in zip(axes, specs):
        y_t = df_test[col].values
        y_p = preds[col]
        mae = np.mean(np.abs(y_p - y_t))
        r2 = 1.0 - np.sum((y_p - y_t) ** 2) / np.sum((y_t - np.mean(y_t)) ** 2)
        ax.scatter(y_t, y_p, s=6, alpha=0.25, color=color, edgecolors="none")
        lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
        ax.plot(lims, lims, "k--", lw=1.4, label="Ideal (y = x)")
        ax.set_xlabel(f"XFOIL {tex}")
        ax.set_ylabel(f"GBDT {tex}")
        ax.set_title(f"{tex} Parity | $R^2$={r2:.4f}, MAE={mae:.4f}", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        f"Day 11: Tuned HistGradientBoosting (max_iter={best_cfg['max_iter']}, "
        f"max_depth={best_cfg['max_depth']}) — 36 Unseen Test Airfoils",
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    print(f"Saved parity plot to  : {out_fig}")


def main():
    X_train, y_train, X_val, X_test, df_val, df_test, _, _ = load_splits()

    # Hyperparameter grid on Validation airfoil split
    grid = [
        {"max_iter": 200, "max_depth": 6},
        {"max_iter": 200, "max_depth": 10},
        {"max_iter": 200, "max_depth": None},
        {"max_iter": 400, "max_depth": 6},
        {"max_iter": 400, "max_depth": 10},
        {"max_iter": 400, "max_depth": None},
    ]

    print("=" * 68)
    print("Day 11: Tuning HistGradientBoostingRegressor on Validation Split")
    print("=" * 68)

    best_score = float("inf")
    best_model = None
    best_cfg = None
    tuning_rows = []

    for cfg in grid:
        t0 = time.perf_counter()
        base = HistGradientBoostingRegressor(
            max_iter=cfg["max_iter"],
            max_depth=cfg["max_depth"],
            learning_rate=0.06,
            l2_regularization=1.0,
            random_state=42,
        )
        model = MultiOutputRegressor(base, n_jobs=-1)
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        y_val_pred = model.predict(X_val)
        val_metrics = evaluate_physical(y_val_pred, df_val, "GBDT", "Val", verbose=False)
        m_map = {r["target"]: r for r in val_metrics}

        # Combined selection score: CL MAE + 10 * CD MAE + 5 * CM MAE (balanced physical scale)
        score = m_map["CL"]["MAE"] + 10.0 * m_map["CD"]["MAE"] + 5.0 * m_map["CM"]["MAE"]
        print(
            f"  max_iter={cfg['max_iter']:3d}, max_depth={str(cfg['max_depth']):4s} | "
            f"time={elapsed:5.1f}s | Val CL MAE={m_map['CL']['MAE']:.5f} (R2={m_map['CL']['R2']:.4f}) | "
            f"CD MAE={m_map['CD']['MAE']:.5f} (R2={m_map['CD']['R2']:.4f}) | CM MAE={m_map['CM']['MAE']:.5f}"
        )
        tuning_rows.append({
            "max_iter": cfg["max_iter"],
            "max_depth": str(cfg["max_depth"]),
            "train_sec": round(elapsed, 2),
            "val_CL_MAE": m_map["CL"]["MAE"],
            "val_CD_MAE": m_map["CD"]["MAE"],
            "val_CM_MAE": m_map["CM"]["MAE"],
            "val_CL_R2": m_map["CL"]["R2"],
            "val_CD_R2": m_map["CD"]["R2"],
            "selection_score": score,
        })

        if score < best_score:
            best_score = score
            best_model = model
            best_cfg = cfg

    print("-" * 68)
    print(f"Best GBDT Config: max_iter={best_cfg['max_iter']}, max_depth={best_cfg['max_depth']}")

    # Evaluate best model on Val and Test
    y_val_best = best_model.predict(X_val)
    y_test_best = best_model.predict(X_test)

    all_metrics = []
    all_metrics.extend(evaluate_physical(y_val_best, df_val, "HistGBDT_Tuned", "Val"))
    all_metrics.extend(evaluate_physical(y_test_best, df_test, "HistGBDT_Tuned", "Test"))

    # Save trained model and results
    with open("models/gbdt_baseline.pkl", "wb") as f:
        pickle.dump({"model": best_model, "best_cfg": best_cfg}, f)
    print("\nSaved best model to   : models/gbdt_baseline.pkl")

    pd.DataFrame(tuning_rows).to_csv("data/processed/day11_gbdt_tuning.csv", index=False)
    pd.DataFrame(all_metrics).to_csv("data/processed/day11_gbdt_results.csv", index=False)
    print("Saved tuning log to   : data/processed/day11_gbdt_tuning.csv")
    print("Saved metrics table to: data/processed/day11_gbdt_results.csv")

    plot_gbdt_parity(y_test_best, df_test, best_cfg)


if __name__ == "__main__":
    main()