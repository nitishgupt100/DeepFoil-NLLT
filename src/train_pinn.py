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


def load_data_log_cd():
    stats = np.load("data/processed/normalization_stats.npz", allow_pickle=True)
    feature_cols = list(stats["feature_cols"])
    x_mean, x_std = stats["x_mean"].astype(np.float32), stats["x_std"].astype(np.float32)

    df_train = pd.read_parquet("data/processed/train.parquet")
    df_val = pd.read_parquet("data/processed/val.parquet")
    df_test = pd.read_parquet("data/processed/test.parquet")

    # Transform targets to [CL, log10(CD), CM]
    def extract_targets(df):
        return np.column_stack([
            df["CL"].values,
            np.log10(df["CD"].values),
            df["CM"].values,
        ]).astype(np.float32)

    y_train_raw = extract_targets(df_train)
    y_val_raw = extract_targets(df_val)
    y_test_raw = extract_targets(df_test)

    # Fit target normalization on TRAIN SET ONLY
    y_mean = y_train_raw.mean(axis=0)
    y_std = y_train_raw.std(axis=0)

    def to_tensors(df, y_raw):
        X = (df[feature_cols].values.astype(np.float32) - x_mean) / x_std
        y = (y_raw - y_mean) / y_std
        return torch.tensor(X), torch.tensor(y)

    train_ds = TensorDataset(*to_tensors(df_train, y_train_raw))
    val_ds = TensorDataset(*to_tensors(df_val, y_val_raw))
    test_ds = TensorDataset(*to_tensors(df_test, y_test_raw))

    return (
        train_ds, val_ds, test_ds, df_test,
        feature_cols, x_mean, x_std, y_mean, y_std
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cols = ["CL", "CD", "CM"]
    metrics = {}
    for i, col in enumerate(cols):
        err = y_pred[:, i] - y_true[:, i]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_true[:, i] - np.mean(y_true[:, i])) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        metrics[col] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    return metrics


def train_pinn(
    epochs: int = 160,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    lambda_phys: float = 0.05,
    cst_noise_std: float = 0.015,
    checkpoint_path: str = "models/pinn_surrogate.pt",
):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training upgraded DeepFoil PINN on: {device}")

    (
        train_ds, val_ds, test_ds, df_test,
        feature_cols, x_mean, x_std, y_mean, y_std
    ) = load_data_log_cd()

    alpha_idx = feature_cols.index("alpha")
    alpha_mean = float(x_mean[alpha_idx])
    alpha_std = float(x_std[alpha_idx])
    cl_std = float(y_std[0])

    # Save log-CD normalization stats for inference & Phase 3 NLLT
    np.savez(
        "data/processed/pinn_norm_stats.npz",
        feature_cols=np.array(feature_cols),
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    # Leaner, better-regularized architecture to prevent memorizing 176 airfoils
    model = DeepFoilMLP(
        in_dim=len(feature_cols),
        out_dim=3,
        hidden_dim=128,
        num_blocks=3,
        dropout=0.15,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters : {n_params:,} (down from 537,091)")

    # Huber loss handles noisy post-stall XFOIL points much better than raw MSE
    # Weight [CL, log10(CD), CM] slightly toward drag precision
    target_weights = torch.tensor([1.0, 1.5, 1.0], device=device)
    huber = nn.SmoothL1Loss(reduction="none", beta=0.5)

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

            # Slight Gaussian jitter on CST geometry columns (0..17) for generalization
            if cst_noise_std > 0:
                noise = torch.zeros_like(xb)
                noise[:, :18] = torch.randn_like(xb[:, :18]) * cst_noise_std
                xb = xb + noise

            xb.requires_grad_(True)
            optimizer.zero_grad()

            pred = model(xb)
            data_loss = (huber(pred, yb) * target_weights).mean()

            # Physics penalty: in attached regime (-2 <= alpha <= 8 deg), dCL/dalpha > 0.04 / deg
            alpha_deg = xb[:, alpha_idx] * alpha_std + alpha_mean
            attached_mask = (alpha_deg >= -2.0) & (alpha_deg <= 8.0)

            grad_cl = torch.autograd.grad(
                outputs=pred[:, 0].sum(),
                inputs=xb,
                create_graph=True,
            )[0][:, alpha_idx]

            # Convert normalized derivative to physical dCL/dalpha (per degree)
            dcl_dalpha = grad_cl * (cl_std / alpha_std)

            if attached_mask.any():
                # Penalize any unphysical negative or overly flat lift slope in attached flow
                slope_violation = torch.relu(0.04 - dcl_dalpha[attached_mask])
                phys_loss = (slope_violation ** 2).mean()
            else:
                phys_loss = torch.tensor(0.0, device=device)

            loss = data_loss + lambda_phys * phys_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_train += data_loss.item() * len(xb)

        scheduler.step()
        train_loss = running_train / len(train_ds)

        model.eval()
        running_val = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_batch_loss = (huber(model(xb), yb) * target_weights).mean()
                running_val += val_batch_loss.item() * len(xb)
        val_loss = running_val / len(val_ds)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_loss:.5f} | "
                f"Val Loss: {val_loss:.5f} | "
                f"LR: {scheduler.get_last_lr()[0]:.2e}"
            )

    elapsed = time.time() - t0
    print("-" * 65)
    print(f"Finished {epochs} epochs in {elapsed:.1f}s | Best Val Loss: {best_val_loss:.5f}")

    # Load best weights and evaluate on held-out Test set in physical units
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    X_test_norm = test_ds.tensors[0].to(device)
    with torch.no_grad():
        y_pred_norm = model(X_test_norm).cpu().numpy()

    y_pred_trans = y_pred_norm * y_std + y_mean
    # Invert log10(CD) back to physical CD
    y_pred_phys = np.column_stack([
        y_pred_trans[:, 0],
        10.0 ** y_pred_trans[:, 1],
        y_pred_trans[:, 2],
    ])
    y_true_phys = df_test[["CL", "CD", "CM"]].values.astype(np.float32)

    metrics = compute_metrics(y_true_phys, y_pred_phys)
    print("Upgraded PINN Zero-Shot Test Set Performance (38 Unseen Airfoils):")
    for col, m in metrics.items():
        print(f"  {col:2s} -> MAE: {m['MAE']:.5f} | RMSE: {m['RMSE']:.5f} | R^2: {m['R2']:.4f}")
    print(f"Saved best model to : {checkpoint_path}")

    plot_pinn_results(
        train_losses, val_losses, df_test, y_pred_phys,
        out_fig="figures/day8_pinn_improved.png"
    )


def plot_pinn_results(train_losses, val_losses, df_test, y_pred_phys, out_fig):
    df_eval = df_test.copy()
    df_eval["CL_pred"] = y_pred_phys[:, 0]
    df_eval["CD_pred"] = y_pred_phys[:, 1]
    df_eval["CM_pred"] = y_pred_phys[:, 2]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel 1: Loss curves
    axes[0].plot(train_losses, label="Train Huber", lw=2)
    axes[0].plot(val_losses, label="Val Huber", lw=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Huber Loss (log)")
    axes[0].set_title("Training & Validation Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    target_foil = "naca2412" if "naca2412" in set(df_eval["airfoil_id"]) else df_eval["airfoil_id"].iloc[0]
    sub_foil = df_eval[df_eval["airfoil_id"] == target_foil]
    available_res = sorted(sub_foil["Re"].unique())
    chosen_re = available_res[len(available_res) // 2]
    sub = sub_foil[sub_foil["Re"] == chosen_re].sort_values("alpha")

    # Panel 2: Lift curve
    axes[1].plot(sub["alpha"], sub["CL"], "ko-", ms=4, lw=1.5, label="XFOIL Ground Truth")
    axes[1].plot(sub["alpha"], sub["CL_pred"], "b--", lw=2.0, label="DeepFoil PINN (Zero-Shot)")
    axes[1].set_xlabel(r"$\alpha$ (deg)")
    axes[1].set_ylabel(r"$C_L$")
    axes[1].set_title(f"Unseen {target_foil.upper()} Lift (Re={chosen_re:.2e})")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # Panel 3: Drag polar
    axes[2].plot(sub["CD"], sub["CL"], "ko-", ms=4, lw=1.5, label="XFOIL Ground Truth")
    axes[2].plot(sub["CD_pred"], sub["CL_pred"], "b--", lw=2.0, label="DeepFoil PINN (Zero-Shot)")
    axes[2].set_xlabel(r"$C_D$")
    axes[2].set_ylabel(r"$C_L$")
    axes[2].set_title(f"Unseen {target_foil.upper()} Drag Polar (Re={chosen_re:.2e})")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.suptitle("Day 8: Physics-Informed Surrogate (log10 CD + Regularization)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    print(f"Saved results plot  : {out_fig}")


if __name__ == "__main__":
    train_pinn()