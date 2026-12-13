import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.dataset import create_dataloaders, flip_airfoil_physical
from src.model import AirfoilResMLP
from src.train_mlp import train_single_model, predict_loader, evaluate_physical


@torch.no_grad()
def compute_symmetry_violation(
    model: torch.nn.Module,
    df_test: pd.DataFrame,
    scalers: dict,
    device: torch.device,
) -> tuple[float, float]:
    """
    Measure physical upside-down reflection violation on the unseen test set:
      Sym_CL_MAE = mean |CL(flip(x)) + CL(x)|
      Sym_CD_MAE = mean |CD(flip(x)) - CD(x)|
    """
    model.eval()
    f_cols = scalers["feature_cols"]
    x_scaler = scalers["x_scaler"]
    y_scaler = scalers["y_scaler"]

    x_raw = df_test[f_cols].values.astype(np.float32)
    x_flip_raw, _ = flip_airfoil_physical(x_raw, None)

    x_orig_s = torch.from_numpy(x_scaler.transform(x_raw).astype(np.float32)).to(device)
    x_flip_s = torch.from_numpy(x_scaler.transform(x_flip_raw).astype(np.float32)).to(device)

    y_orig = y_scaler.inverse_transform(model(x_orig_s).cpu().numpy())
    y_flip = y_scaler.inverse_transform(model(x_flip_s).cpu().numpy())

    cl_orig, cl_flip = y_orig[:, 0], y_flip[:, 0]
    cd_orig = 10.0 ** np.clip(y_orig[:, 1], -4.0, 0.5)
    cd_flip = 10.0 ** np.clip(y_flip[:, 1], -4.0, 0.5)

    sym_cl_mae = float(np.mean(np.abs(cl_flip + cl_orig)))
    sym_cd_mae = float(np.mean(np.abs(cd_flip - cd_orig)))
    return sym_cl_mae, sym_cd_mae


def evaluate_checkpoint(ckpt_path: str, df_test: pd.DataFrame, test_loader, scalers: dict, device: torch.device):
    """Load a saved checkpoint and return Test physical metrics + symmetry violations."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = AirfoilResMLP(**cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    y_pred_s = predict_loader(model, test_loader, device)
    metrics = evaluate_physical(y_pred_s, df_test, scalers["y_scaler"], split_name="Test", verbose=False)
    sym_cl, sym_cd = compute_symmetry_violation(model, df_test, scalers, device)
    return metrics, sym_cl, sym_cd, ckpt.get("best_epoch", -1)


def plot_ablation(df_res: pd.DataFrame, out_fig: str = "figures/day17_ablation_comparison.png"):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    labels = df_res["variant"].tolist()
    colors = ["#94a3b8", "#60a5fa", "#f59e0b", "#16a34a"]

    specs = [
        ("CL_MAE", r"Test $C_L$ MAE (Lower is Better)"),
        ("CD_MAE", r"Test $C_D$ MAE (Lower is Better)"),
        ("Sym_CL_MAE", r"Symmetry Violation $|C_L(\mathrm{flip}) + C_L|$"),
    ]

    for ax, (col, title) in zip(axes, specs):
        vals = df_res[col].values
        bars = ax.bar(range(len(labels)), vals, color=colors, width=0.55)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.18)

    fig.suptitle("Day 17: Architecture & Physics-Informed Ablation Study (36 Unseen Test Airfoils)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved ablation figure to : {out_fig}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open("models/scalers.pkl", "rb") as f:
        scalers = pickle.load(f)

    _, _, test_loader = create_dataloaders(batch_size=256, augment_train=False)
    df_test = pd.read_parquet("data/processed/test.parquet")

    os.makedirs("models/ablation", exist_ok=True)

    configs = [
        {
            "variant": "ReLU + No Physics",
            "ckpt": "models/ablation/relu_nophys.pt",
            "activation": "relu",
            "use_residual": True,
            "augment_train": False,
            "lambda_sym": 0.0,
            "lambda_smooth": 0.0,
        },
        {
            "variant": "SiLU + No Physics",
            "ckpt": "models/ablation/silu_nophys.pt",
            "activation": "silu",
            "use_residual": True,
            "augment_train": False,
            "lambda_sym": 0.0,
            "lambda_smooth": 0.0,
        },
        {
            "variant": "SiLU PlainMLP + Phys",
            "ckpt": "models/ablation/silu_plain_phys.pt",
            "activation": "silu",
            "use_residual": False,
            "augment_train": True,
            "lambda_sym": 0.15,
            "lambda_smooth": 0.05,
        },
        {
            "variant": "SiLU ResMLP + Phys",
            "ckpt": "models/mlp_model1.pt",  # Reuse Day 16 Model #1 directly
            "activation": "silu",
            "use_residual": True,
            "augment_train": True,
            "lambda_sym": 0.15,
            "lambda_smooth": 0.05,
        },
    ]

    rows = []
    for cfg in configs:
        print("\n" + "=" * 68)
        print(f"Ablation Variant: {cfg['variant']}")
        print("=" * 68)

        if not os.path.exists(cfg["ckpt"]):
            train_single_model(
                save_path=cfg["ckpt"],
                seed=42,
                epochs=80,
                batch_size=256,
                lr=1e-3,
                patience=18,
                activation=cfg["activation"],
                use_residual=cfg["use_residual"],
                augment_train=cfg["augment_train"],
                lambda_sym=cfg["lambda_sym"],
                lambda_smooth=cfg["lambda_smooth"],
                verbose=True,
            )
        else:
            print(f"  Reusing existing checkpoint: {cfg['ckpt']}")

        m, sym_cl, sym_cd, best_ep = evaluate_checkpoint(cfg["ckpt"], df_test, test_loader, scalers, device)
        rows.append({
            "variant": cfg["variant"],
            "best_epoch": best_ep,
            "CL_MAE": m["CL"]["MAE"],
            "CD_MAE": m["CD"]["MAE"],
            "CM_MAE": m["CM"]["MAE"],
            "CL_R2": m["CL"]["R2"],
            "CD_R2": m["CD"]["R2"],
            "CM_R2": m["CM"]["R2"],
            "Sym_CL_MAE": sym_cl,
            "Sym_CD_MAE": sym_cd,
        })

    df_res = pd.DataFrame(rows)
    out_csv = "data/processed/day17_ablation_results.csv"
    df_res.to_csv(out_csv, index=False)

    print("\n" + "=" * 78)
    print("Day 17 Final Ablation Comparison Table (36 Unseen Test Airfoils)")
    print("=" * 78)
    print(df_res.round(5).to_string(index=False))
    print(f"\nSaved ablation table to  : {out_csv}")

    plot_ablation(df_res)


if __name__ == "__main__":
    main()