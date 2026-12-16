import os
import shutil
import time
import pickle
import numpy as np
import pandas as pd
import torch

from src.dataset import create_dataloaders
from src.model import AirfoilResMLP
from src.train_mlp import train_single_model, predict_loader, evaluate_physical


ENSEMBLE_SEEDS = [42, 101, 202, 303, 404]


def train_deep_ensemble(
    seeds: list[int] = ENSEMBLE_SEEDS,
    out_dir: str = "models/ensemble",
    epochs: int = 120,
    patience: int = 25,
    reuse_day16_seed42: bool = True,
):
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open("models/scalers.pkl", "rb") as f:
        y_scaler = pickle.load(f)["y_scaler"]

    _, val_loader, test_loader = create_dataloaders(batch_size=256, augment_train=False)
    df_val = pd.read_parquet("data/processed/val.parquet")
    df_test = pd.read_parquet("data/processed/test.parquet")

    t_all = time.perf_counter()
    member_paths = []

    for idx, seed in enumerate(seeds):
        ckpt_path = os.path.join(out_dir, f"member_{idx}.pt")
        member_paths.append(ckpt_path)

        print("\n" + "=" * 72)
        print(f"Ensemble Member {idx + 1}/{len(seeds)} | seed={seed} -> {ckpt_path}")
        print("=" * 72)

        if os.path.exists(ckpt_path):
            print(f"  Already exists, skipping training: {ckpt_path}")
        elif reuse_day16_seed42 and seed == 42 and os.path.exists("models/mlp_model1.pt"):
            shutil.copy2("models/mlp_model1.pt", ckpt_path)
            print("  Copied verified Day 16 seed=42 checkpoint -> member_0.pt")
        else:
            train_single_model(
                save_path=ckpt_path,
                seed=seed,
                epochs=epochs,
                batch_size=256,
                lr=1e-3,
                weight_decay=1e-4,
                patience=patience,
                activation="silu",
                use_residual=True,
                augment_train=True,
                lambda_sym=0.15,
                lambda_smooth=0.05,
                verbose=True,
            )

    # --- Evaluate every individual member vs. 5-Model Ensemble Mean ---
    val_preds_phys_list = []
    test_preds_phys_list = []
    summary_rows = []

    def to_phys_array(y_scaled: np.ndarray) -> np.ndarray:
        y_raw = y_scaler.inverse_transform(y_scaled)
        return np.column_stack([
            y_raw[:, 0],                                # CL
            10.0 ** np.clip(y_raw[:, 1], -4.0, 0.5),   # CD
            y_raw[:, 2],                                # CM
            np.clip(y_raw[:, 3], 0.0, 1.0),            # Top_Xtr
            np.clip(y_raw[:, 4], 0.0, 1.0),            # Bot_Xtr
        ])

    def score_phys_array(y_phys: np.ndarray, df_true: pd.DataFrame) -> dict[str, dict[str, float]]:
        cols = ["CL", "CD", "CM", "Top_Xtr", "Bot_Xtr"]
        out = {}
        for j, col in enumerate(cols):
            y_t = df_true[col].values
            err = y_phys[:, j] - y_t
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err ** 2)))
            r2 = 1.0 - float(np.sum(err ** 2)) / max(float(np.sum((y_t - np.mean(y_t)) ** 2)), 1e-12)
            out[col] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        return out

    for idx, ckpt_path in enumerate(member_paths):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = AirfoilResMLP(**ckpt["config"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        y_val_phys = to_phys_array(predict_loader(model, val_loader, device))
        y_test_phys = to_phys_array(predict_loader(model, test_loader, device))
        val_preds_phys_list.append(y_val_phys)
        test_preds_phys_list.append(y_test_phys)

        m_test = score_phys_array(y_test_phys, df_test)
        summary_rows.append({
            "model": f"member_{idx} (seed={seeds[idx]})",
            "best_epoch": ckpt.get("best_epoch", -1),
            "CL_MAE": m_test["CL"]["MAE"],
            "CD_MAE": m_test["CD"]["MAE"],
            "CM_MAE": m_test["CM"]["MAE"],
            "CL_R2": m_test["CL"]["R2"],
            "CD_R2": m_test["CD"]["R2"],
            "CM_R2": m_test["CM"]["R2"],
        })

    # Ensemble mean across the 5 members: shape (5, N, 5) -> mean over axis=0
    ens_val_mean = np.mean(np.stack(val_preds_phys_list, axis=0), axis=0)
    ens_test_mean = np.mean(np.stack(test_preds_phys_list, axis=0), axis=0)

    m_ens_val = score_phys_array(ens_val_mean, df_val)
    m_ens_test = score_phys_array(ens_test_mean, df_test)

    summary_rows.append({
        "model": "ENSEMBLE_MEAN (5x)",
        "best_epoch": -1,
        "CL_MAE": m_ens_test["CL"]["MAE"],
        "CD_MAE": m_ens_test["CD"]["MAE"],
        "CM_MAE": m_ens_test["CM"]["MAE"],
        "CL_R2": m_ens_test["CL"]["R2"],
        "CD_R2": m_ens_test["CD"]["R2"],
        "CM_R2": m_ens_test["CM"]["R2"],
    })

    df_sum = pd.DataFrame(summary_rows)
    out_csv = "data/processed/day18_ensemble_members.csv"
    df_sum.to_csv(out_csv, index=False)

    print("\n" + "=" * 78)
    print(f"Day 18 Deep Ensemble Summary — Unseen Test Set (finished in {(time.perf_counter()-t_all)/60:.1f} min)")
    print("=" * 78)
    print(df_sum.round(5).to_string(index=False))

    print("\n[Ensemble Mean — Unseen Val Set (55 airfoils)]")
    for col in ["CL", "CD", "CM", "Top_Xtr", "Bot_Xtr"]:
        r = m_ens_val[col]
        print(f"  {col:7s} -> MAE: {r['MAE']:.5f} | RMSE: {r['RMSE']:.5f} | R^2: {r['R2']:.4f}")

    # Verify ensemble beats every individual member on Test CL, CD, CM
    indiv = df_sum.iloc[:-1]
    print("\n[Verification: Ensemble Mean vs. Best Single Member (Test Set)]")
    for col in ["CL_MAE", "CD_MAE", "CM_MAE"]:
        best_single = indiv[col].min()
        ens_val = df_sum.iloc[-1][col]
        gain = (best_single - ens_val) / best_single * 100.0
        tag = "BEATS ALL MEMBERS" if ens_val < best_single else "COMPETITIVE"
        print(f"  {col:6s} | Best Single: {best_single:.5f} -> Ensemble: {ens_val:.5f} ({gain:+5.1f}%) [{tag}]")

    print(f"\nSaved member comparison table to: {out_csv}")


if __name__ == "__main__":
    train_deep_ensemble()