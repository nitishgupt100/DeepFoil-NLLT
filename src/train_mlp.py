import os
import pickle
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.dataset import create_dataloaders
from src.model import AirfoilResMLP
from src.losses import AeroPhysicsLoss


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_loader(model: torch.nn.Module, loader, device: torch.device) -> np.ndarray:
    """Run inference over a DataLoader and return scaled predictions (N, 5)."""
    model.eval()
    preds = []
    for xb, _ in loader:
        xb = xb.to(device)
        preds.append(model(xb).cpu().numpy())
    return np.vstack(preds)


def evaluate_physical(
    y_pred_scaled: np.ndarray,
    df_true: pd.DataFrame,
    y_scaler,
    split_name: str = "Val",
    verbose: bool = True,
) -> dict[str, dict[str, float]]:
    """Invert standardization and evaluate MAE, RMSE, and R^2 in physical units."""
    y_raw = y_scaler.inverse_transform(y_pred_scaled)
    preds = {
        "CL": y_raw[:, 0],
        "CD": 10.0 ** np.clip(y_raw[:, 1], -4.0, 0.5),
        "CM": y_raw[:, 2],
        "Top_Xtr": np.clip(y_raw[:, 3], 0.0, 1.0),
        "Bot_Xtr": np.clip(y_raw[:, 4], 0.0, 1.0),
    }

    results = {}
    if verbose:
        print(f"\n[AirfoilResMLP | {split_name} Set (n={len(df_true):,})]")
    for col, y_p in preds.items():
        y_t = df_true[col].values
        err = y_p - y_t
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        results[col] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        if verbose:
            print(f"  {col:7s} -> MAE: {mae:.5f} | RMSE: {rmse:.5f} | R^2: {r2:.4f}")
    return results


def train_single_model(
    save_path: str = "models/mlp_model1.pt",
    seed: int = 42,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 25,
    activation: str = "silu",
    use_residual: bool = True,
    augment_train: bool = True,
    lambda_sym: float = 0.15,
    lambda_smooth: float = 0.05,
    verbose: bool = True,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=batch_size,
        augment_train=augment_train,
        num_workers=0,
    )

    model = AirfoilResMLP(
        in_dim=22,
        out_dim=5,
        hidden_dim=256,
        num_blocks=4,
        activation=activation,
        use_residual=use_residual,
    ).to(device)

    criterion = AeroPhysicsLoss(
        scalers_path="models/scalers.pkl",
        lambda_sym=lambda_sym,
        lambda_smooth=lambda_smooth,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history = []

    if verbose:
        print("=" * 72)
        print(f"Training AirfoilResMLP (seed={seed}, act={activation}, aug={augment_train}, device={device})")
        print("=" * 72)

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        # --- Train ---
        model.train()
        tr_total, tr_data, tr_sym, tr_smooth = 0.0, 0.0, 0.0, 0.0
        n_batches = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)

            y_pred = model(xb)
            loss, parts = criterion(model, xb, y_pred, yb, sym_fraction=0.25, smooth_fraction=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tr_total += parts["total"]
            tr_data += parts["data"]
            tr_sym += parts["sym"]
            tr_smooth += parts["smooth"]
            n_batches += 1

        scheduler.step()
        tr_total /= n_batches
        tr_data /= n_batches
        tr_sym /= n_batches
        tr_smooth /= n_batches

        # --- Validate (pure weighted Huber data loss) ---
        model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += float(criterion.data_loss(model(xb), yb).item())
                n_val += 1
        val_loss /= n_val

        cur_lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            "train_total": tr_total,
            "train_data": tr_data,
            "train_sym": tr_sym,
            "train_smooth": tr_smooth,
            "val_data": val_loss,
            "lr": cur_lr,
        })

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "config": {
                        "in_dim": 22,
                        "out_dim": 5,
                        "hidden_dim": 256,
                        "num_blocks": 4,
                        "activation": activation,
                        "use_residual": use_residual,
                    },
                },
                save_path,
            )
        else:
            epochs_no_improve += 1

        if verbose and (epoch == 1 or epoch % 10 == 0 or epochs_no_improve == 0 and epoch == best_epoch and epoch > 100):
            print(
                f"  Epoch {epoch:3d}/{epochs} | Train Data={tr_data:.5f} | Sym={tr_sym:.5f} | "
                f"Val Data={val_loss:.5f} | LR={cur_lr:.2e} | Best={best_val_loss:.5f} (@{best_epoch})"
            )

        if epochs_no_improve >= patience:
            if verbose:
                print(f"  Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
            break

    elapsed = time.perf_counter() - t_start
    if verbose:
        print(f"\nFinished in {elapsed:.1f}s | Best Val Loss: {best_val_loss:.5f} at Epoch {best_epoch}")
        print(f"Saved best checkpoint to: {save_path}")

    # Reload best weights and evaluate in physical units
    ckpt = torch.load(save_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    with open("models/scalers.pkl", "rb") as f:
        y_scaler = pickle.load(f)["y_scaler"]

    df_val = pd.read_parquet("data/processed/val.parquet")
    df_test = pd.read_parquet("data/processed/test.parquet")

    val_metrics = evaluate_physical(predict_loader(model, val_loader, device), df_val, y_scaler, "Val", verbose=verbose)
    test_metrics = evaluate_physical(predict_loader(model, test_loader, device), df_test, y_scaler, "Test", verbose=verbose)

    return pd.DataFrame(history), val_metrics, test_metrics


def plot_training_curves(
    df_hist: pd.DataFrame,
    out_fig: str = "figures/day16_mlp_training_curves.png",
):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

    axes[0].plot(df_hist["epoch"], df_hist["train_data"], lw=1.8, color="#2563eb", label="Train Data Loss (Huber)")
    axes[0].plot(df_hist["epoch"], df_hist["val_data"], lw=1.8, color="#dc2626", label="Val Data Loss (Huber)")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Huber Loss (log scale)")
    axes[0].set_title("Model #1 Convergence (Train vs. Unseen Val Airfoils)", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(df_hist["epoch"], df_hist["train_sym"], lw=1.8, color="#16a34a", label="Symmetry Consistency Penalty")
    axes[1].plot(df_hist["epoch"], df_hist["train_smooth"], lw=1.8, color="#ea580c", label=r"$dC_L/d\alpha$ Smoothness Penalty")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Physics Penalty (log scale)")
    axes[1].set_title("Physics-Informed Regularization Decay", fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Day 16: Physics-Informed AirfoilResMLP Training Curves (Model #1)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved training curves to : {out_fig}")


def main():
    df_hist, val_metrics, test_metrics = train_single_model(
        save_path="models/mlp_model1.pt",
        seed=42,
        epochs=120,
        batch_size=256,
        lr=1e-3,
        patience=25,
    )

    df_hist.to_csv("data/processed/day16_mlp_history.csv", index=False)
    plot_training_curves(df_hist)

    # Direct comparison against Day 11 GBDT Val Baseline
    gbdt_val = {"CL": 0.06468, "CD": 0.00371, "CM": 0.01488}
    print("\n" + "=" * 62)
    print("Day 16 Benchmark Check: Model #1 vs. Day 11 GBDT (Val Set)")
    print("=" * 62)
    for col, g_mae in gbdt_val.items():
        m_mae = val_metrics[col]["MAE"]
        imp = (g_mae - m_mae) / g_mae * 100.0
        status = "BEATS GBDT" if m_mae < g_mae else "NEEDS TUNING"
        print(f"  {col:3s} MAE | GBDT: {g_mae:.5f} -> MLP #1: {m_mae:.5f} ({imp:+5.1f}%) [{status}]")


if __name__ == "__main__":
    main()