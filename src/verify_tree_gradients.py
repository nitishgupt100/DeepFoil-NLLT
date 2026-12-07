import pickle
import numpy as np
import pandas as pd


def main():
    with open("models/scalers.pkl", "rb") as f:
        feature_cols = pickle.load(f)["feature_cols"]
    with open("models/gbdt_baseline.pkl", "rb") as f:
        gbdt_model = pickle.load(f)["model"]

    df_bench = pd.read_parquet("data/processed/benchmarks_test.parquet")
    row = df_bench[
        (df_bench["airfoil_id"] == "naca2412")
        & (np.isclose(df_bench["Re"], 3.33e5))
        & (np.isclose(df_bench["alpha"], 4.0))
    ].iloc[0]

    x_base = row[feature_cols].values.astype(np.float32).reshape(1, -1)
    y_base = gbdt_model.predict(x_base)[0]  # [CL, log10_CD, CM, Top_Xtr, Bot_Xtr]

    cst_indices = [i for i, c in enumerate(feature_cols) if c.startswith(("wu_", "wl_"))]

    print("=" * 68)
    print("Day 13: GBDT Finite-Difference Shape Gradients on NACA 2412")
    print("        (Re = 3.33e5, alpha = 4.0 deg | 16 CST shape weights)")
    print("=" * 68)

    for eps in [1e-4, 1e-3, 1e-2]:
        zero_cl = 0
        zero_cd = 0
        grads_cl = []
        for idx in cst_indices:
            x_pert = x_base.copy()
            x_pert[0, idx] += eps
            y_pert = gbdt_model.predict(x_pert)[0]

            dcl = (y_pert[0] - y_base[0]) / eps
            dcd = (10.0 ** y_pert[1] - 10.0 ** y_base[1]) / eps
            grads_cl.append(dcl)
            if abs(dcl) < 1e-12:
                zero_cl += 1
            if abs(dcd) < 1e-12:
                zero_cd += 1

        print(
            f"  eps = {eps:<6.0e} | "
            f"dCL/dw == 0: {zero_cl:2d}/16 ({zero_cl/16*100:5.1f}%) | "
            f"dCD/dw == 0: {zero_cd:2d}/16 ({zero_cd/16*100:5.1f}%) | "
            f"max |dCL/dw| = {np.max(np.abs(grads_cl)):.4f}"
        )

    print("-" * 68)
    print("Conclusion: Piecewise-constant tree splits produce exact zero shape")
    print("gradients for small perturbations, breaking gradient-based optimizers")
    print("(SLSQP / Adam / L-BFGS) and motivating smooth SiLU MLPs in Phase 4.")


if __name__ == "__main__":
    main()