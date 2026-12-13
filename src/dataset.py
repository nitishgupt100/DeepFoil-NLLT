import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


def flip_airfoil_physical(
    x_raw: np.ndarray,
    y_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Apply exact upside-down reflection (y -> -y) in UNSCALED physical space.

    Feature order (22):
      [0:8]   wu_0..wu_7   -> -wl_0..-wl_7
      [8:16]  wl_0..wl_7   -> -wu_0..-wu_7
      [16]    dz_upper     -> -dz_lower
      [17]    dz_lower     -> -dz_upper
      [18]    alpha        -> -alpha
      [19]    sin_alpha    -> -sin_alpha
      [20]    cos_alpha    ->  cos_alpha  (unchanged)
      [21]    log10_Re     ->  log10_Re   (unchanged)

    Target order (5):
      [0] CL       -> -CL
      [1] log10_CD ->  log10_CD (unchanged)
      [2] CM       -> -CM
      [3] Top_Xtr  ->  Bot_Xtr
      [4] Bot_Xtr  ->  Top_Xtr
    """
    x_f = x_raw.copy()
    wu = x_raw[..., 0:8].copy()
    wl = x_raw[..., 8:16].copy()
    dzu = x_raw[..., 16].copy()
    dzl = x_raw[..., 17].copy()

    x_f[..., 0:8] = -wl
    x_f[..., 8:16] = -wu
    x_f[..., 16] = -dzl
    x_f[..., 17] = -dzu
    x_f[..., 18] = -x_raw[..., 18]  # alpha
    x_f[..., 19] = -x_raw[..., 19]  # sin_alpha

    if y_raw is None:
        return x_f, None

    y_f = y_raw.copy()
    y_f[..., 0] = -y_raw[..., 0]  # CL
    # y_f[..., 1] = log10_CD unchanged
    y_f[..., 2] = -y_raw[..., 2]  # CM
    y_f[..., 3] = y_raw[..., 4]   # Top_Xtr <- Bot_Xtr
    y_f[..., 4] = y_raw[..., 3]   # Bot_Xtr <- Top_Xtr
    return x_f, y_f


class AirfoilDataset(Dataset):
    """PyTorch Dataset for scaled aerodynamic polars with optional on-the-fly flip augmentation."""

    def __init__(
        self,
        parquet_path: str,
        scalers_path: str = "models/scalers.pkl",
        augment_symmetry: bool = False,
    ):
        with open(scalers_path, "rb") as f:
            bundle = pickle.load(f)

        self.feature_cols = bundle["feature_cols"]
        self.target_cols = bundle["target_cols"]
        self.x_mean = bundle["x_scaler"].mean_.astype(np.float32)
        self.x_scale = bundle["x_scaler"].scale_.astype(np.float32)
        self.y_mean = bundle["y_scaler"].mean_.astype(np.float32)
        self.y_scale = bundle["y_scaler"].scale_.astype(np.float32)
        self.augment_symmetry = augment_symmetry

        df = pd.read_parquet(parquet_path)
        self.X_raw = df[self.feature_cols].values.astype(np.float32)  # (N, 22)
        self.y_raw = df[self.target_cols].values.astype(np.float32)   # (N, 5)

    def __len__(self) -> int:
        return len(self.X_raw)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.X_raw[idx]  # (22,)
        y = self.y_raw[idx]  # (5,)

        if self.augment_symmetry and np.random.rand() < 0.5:
            x, y = flip_airfoil_physical(x, y)

        x_scaled = (x - self.x_mean) / self.x_scale
        y_scaled = (y - self.y_mean) / self.y_scale
        return torch.from_numpy(x_scaled), torch.from_numpy(y_scaled)


def create_dataloaders(
    batch_size: int = 256,
    augment_train: bool = True,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train_loader, val_loader, test_loader)."""
    train_ds = AirfoilDataset("data/processed/train.parquet", augment_symmetry=augment_train)
    val_ds = AirfoilDataset("data/processed/val.parquet", augment_symmetry=False)
    test_ds = AirfoilDataset("data/processed/test.parquet", augment_symmetry=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


def _unit_test_symmetry():
    """Verify upside-down reflection invariants on unseen NACA 2412 (Re=3.33e5, alpha=4 deg)."""
    with open("models/scalers.pkl", "rb") as f:
        bundle = pickle.load(f)
    f_cols, t_cols = bundle["feature_cols"], bundle["target_cols"]

    df_b = pd.read_parquet("data/processed/benchmarks_test.parquet")
    row = df_b[
        (df_b["airfoil_id"] == "naca2412")
        & (np.isclose(df_b["Re"], 3.33e5))
        & (np.isclose(df_b["alpha"], 4.0))
    ].iloc[0]

    x0 = row[f_cols].values.astype(np.float32)
    y0 = row[t_cols].values.astype(np.float32)
    xf, yf = flip_airfoil_physical(x0, y0)

    # Hard physics assertions
    assert np.allclose(xf[0:8], -x0[8:16]), "Upper CST weights did not swap/negate!"
    assert np.allclose(xf[8:16], -x0[0:8]), "Lower CST weights did not swap/negate!"
    assert np.isclose(xf[18], -x0[18]), "alpha not negated!"
    assert np.isclose(xf[19], -x0[19]), "sin_alpha not negated!"
    assert np.isclose(xf[20], x0[20]), "cos_alpha changed!"
    assert np.isclose(yf[0], -y0[0]), "CL not negated!"
    assert np.isclose(yf[1], y0[1]), "log10_CD changed!"
    assert np.isclose(yf[2], -y0[2]), "CM not negated!"
    assert np.isclose(yf[3], y0[4]) and np.isclose(yf[4], y0[3]), "Transition locations not swapped!"

    # Double-flip must recover original exactly
    x_back, y_back = flip_airfoil_physical(xf, yf)
    assert np.allclose(x_back, x0) and np.allclose(y_back, y0), "Double-flip involution failed!"

    train_loader, val_loader, _ = create_dataloaders(batch_size=256)
    xb, yb = next(iter(train_loader))

    print("=" * 64)
    print("Day 14 Unit Test 1: AirfoilDataset & Symmetry Augmentation")
    print("=" * 64)
    print(f"  NACA 2412 Original : alpha={x0[18]:+5.1f} | CL={y0[0]:+.4f} | CD={10**y0[1]:.5f} | CM={y0[2]:+.4f} | Xtr=({y0[3]:.3f}, {y0[4]:.3f})")
    print(f"  NACA 2412 Flipped  : alpha={xf[18]:+5.1f} | CL={yf[0]:+.4f} | CD={10**yf[1]:.5f} | CM={yf[2]:+.4f} | Xtr=({yf[3]:.3f}, {yf[4]:.3f})")
    print(f"  Train batch shapes : X={tuple(xb.shape)}, y={tuple(yb.shape)}")
    print(f"  Val dataset size   : {len(val_loader.dataset):,} rows")
    print("  All symmetry & DataLoader assertions: PASSED")


if __name__ == "__main__":
    _unit_test_symmetry()