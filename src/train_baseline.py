import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.model import DeepFoilMLP


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_splits_and_stats():
    stats = np.load("data/processed/normalization_stats.npz", allow_pickle=True)
    feature_cols = list(stats["feature_cols"])
    target_cols = list(stats["target_cols"])
    x_mean, x_std = stats["x_mean"], stats["x_std"]
    y_mean, y_std = stats["y_mean"], stats["y_std"]

    df_train = pd.read_parquet("data/processed/train.parquet")
    df_val = pd.read_parquet("data/processed/val.parquet")
    df_test = pd.read_parquet("data/processed/test.parquet")

    def to_tensors(df):
        X = (df[feature_cols].values.astype(np.float32) - x_mean) / x_std
        y = (df[target_cols].values.astype(np.float32) - y_mean) / y_std
        return torch.tensor(X), torch.tensor(y)

    train_ds = TensorDataset(*to_tensors(df_train))
    val_ds = TensorDataset(*to_tensors(df_val))
    test_ds = TensorDataset(*to_tensors(df_test))

    return train_ds, val_ds, test_ds, df_test, feature_cols, target_cols, x_mean, x_std, y_mean, y_std


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, target_cols: list[str]) -> dict:
    metrics = {}
    for i, col in enumerate(target_cols):
        err = y_pred[:, i] - y_true[:, i]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_true[:, i] - np.mean(y_true[:, i])) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        metrics[col] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    return metrics


def train_baseline(
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    checkpoint_path: str = "models/baseline_mlp.pt",
):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training DeepFoilMLP baseline on: {device}")

    (
        train_ds, val_ds, test_ds, df_test,
        feature_cols, target_cols, x_mean, x_std, y_mean, y_std
    ) = load_splits_and_stats()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = DeepFoilMLP(in_dim=len(feature_cols), out_dim=len(target_cols)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters : {n_params:,}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    train_losses, val_losses = [], []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_train = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            running_train += loss.item() * len(xb)

        scheduler.step()
        train_loss = running_train / len(train_ds)

        model.eval()
        running_val = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                running_val += criterion(model(xb), yb).item() * len(xb)
        val_loss = running_val / len(val_ds)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"Train MSE: {train_loss:.5f} | "
                f"Val MSE: {val_loss:.5f} | "
                f"LR: {scheduler.get_last_lr()[0]:.2e}"
            )

    elapsed = time.time() - t0
    print("-" * 60)
    print(f"Finished {epochs} epochs in {elapsed:.1f}s | Best Val MSE: {best_val_loss:.5f}")

    # Load best weights and evaluate on held-out Test set in physical units
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    X_test_norm = test_ds.tensors[0].to(device)
    with torch.no_grad():
        y_pred_norm = model(X_test_norm).cpu().numpy()

    y_pred = y_pred_norm * y_std + y_mean
    y_true = df_test[target_cols].values.astype(np.float32)

    metrics = compute_metrics(y_true, y_pred, target_cols)
    print("Zero-Shot Test Set Performance (38 Unseen Airfoils, Physical Units):")
    for col, m in metrics.items():
        print(f"  {col:2s} -> MAE: {m['MAE']:.5f} | RMSE: {m['RMSE']:.5f} | R^2: {m['R2']:.4f}")
    print(f"Saved best model to : {checkpoint_path}")

    # Plot 1: Loss curves + Plot 2: Zero-shot NACA 2412 polar
    plot_baseline_results(
        train_losses, val_losses, df_test, y_pred,
        out_fig="figures/day7_baseline_training.png"
    )


def plot_baseline_results(train_losses, val_losses, df_test, y_pred, out_fig):
    df_eval = df_test.copy()
    df_eval["CL_pred"] = y_pred[:, 0]
    df_eval["CD_pred"] = y_pred[:, 1]
    df_eval["CM_pred"] = y_pred[:, 2]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel 1: Training & Validation Loss
    axes[0].plot(train_losses, label="Train MSE", lw=2)
    axes[0].plot(val_losses, label="Val MSE", lw=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Normalized MSE (log)")
    axes[0].set_title("Training & Validation Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Pick held-out naca2412 (or first test airfoil if unavailable) at middle Re
    target_foil = "naca2412" if "naca2412" in set(df_eval["airfoil_id"]) else df_eval["airfoil_id"].iloc[0]
    sub_foil = df_eval[df_eval["airfoil_id"] == target_foil]
    available_res = sorted(sub_foil["Re"].unique())
    chosen_re = available_res[len(available_res) // 2]
    sub = sub_foil[sub_foil["Re"] == chosen_re].sort_values("alpha")

    # Panel 2: Zero-Shot Lift Curve
    axes[1].plot(sub["alpha"], sub["CL"], "ko-", ms=4, lw=1.5, label="XFOIL Ground Truth")
    axes[1].plot(sub["alpha"], sub["CL_pred"], "r--", lw=2.0, label="DeepFoilMLP (Zero-Shot)")
    axes[1].set_xlabel(r"$\alpha$ (deg)")
    axes[1].set_ylabel(r"$C_L$")
    axes[1].set_title(f"Unseen {target_foil.upper()} Lift (Re={chosen_re:.2e})")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # Panel 3: Zero-Shot Drag Polar
    axes[2].plot(sub["CD"], sub["CL"], "ko-", ms=4, lw=1.5, label="XFOIL Ground Truth")
    axes[2].plot(sub["CD_pred"], sub["CL_pred"], "r--", lw=2.0, label="DeepFoilMLP (Zero-Shot)")
    axes[2].set_xlabel(r"$C_D$")
    axes[2].set_ylabel(r"$C_L$")
    axes[2].set_title(f"Unseen {target_foil.upper()} Drag Polar (Re={chosen_re:.2e})")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.suptitle("Day 7: Baseline PyTorch Surrogate Training & Zero-Shot Verification", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    print(f"Saved results plot  : {out_fig}")


if __name__ == "__main__":
    train_baseline()