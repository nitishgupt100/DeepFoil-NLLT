import glob
import math
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.model import AirfoilResMLP


class EnsembleSurrogate(nn.Module):
    """
    5-Model Physics-Informed Deep Ensemble Surrogate API.
    Returns predictive mean (mu) and epistemic standard deviation (sigma)
    in physical units for [CL, CD, CM, Top_Xtr, Bot_Xtr].
    """

    def __init__(
        self,
        ensemble_glob: str = "models/ensemble/member_*.pt",
        scalers_path: str = "models/scalers.pkl",
        device: str | torch.device | None = None,
    ):
        super().__init__()
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        with open(scalers_path, "rb") as f:
            bundle = pickle.load(f)

        self.feature_cols = bundle["feature_cols"]
        self.target_cols = bundle["target_cols"]

        self.register_buffer("x_mean", torch.tensor(bundle["x_scaler"].mean_, dtype=torch.float32))
        self.register_buffer("x_scale", torch.tensor(bundle["x_scaler"].scale_, dtype=torch.float32))
        self.register_buffer("y_mean", torch.tensor(bundle["y_scaler"].mean_, dtype=torch.float32))
        self.register_buffer("y_scale", torch.tensor(bundle["y_scaler"].scale_, dtype=torch.float32))

        ckpt_paths = sorted(glob.glob(ensemble_glob))
        if not ckpt_paths:
            raise FileNotFoundError(f"No ensemble checkpoints found matching: {ensemble_glob}")

        models = []
        for path in ckpt_paths:
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
            m = AirfoilResMLP(**ckpt["config"])
            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            models.append(m)

        self.models = nn.ModuleList(models)
        self.to(self.device)
        self.eval()

    def build_features_tensor(
        self,
        cst_18: torch.Tensor,
        alpha_deg: torch.Tensor,
        reynolds: torch.Tensor,
    ) -> torch.Tensor:
        """
        Differentiable helper for Phase 5 NLLT & Phase 6 Inverse Design.
        Args:
          cst_18    : (B, 18) [wu_0..7, wl_0..7, dz_upper, dz_lower]
          alpha_deg : (B,) or (B, 1) angle of attack in degrees
          reynolds  : (B,) or (B, 1) Reynolds number
        Returns:
          x_raw     : (B, 22) unscaled feature tensor
        """
        if alpha_deg.ndim == 1:
            alpha_deg = alpha_deg.unsqueeze(-1)
        if reynolds.ndim == 1:
            reynolds = reynolds.unsqueeze(-1)

        alpha_rad = alpha_deg * (math.pi / 180.0)
        log10_re = torch.log10(torch.clamp(reynolds, min=1e4))
        return torch.cat(
            [cst_18, alpha_deg, torch.sin(alpha_rad), torch.cos(alpha_rad), log10_re],
            dim=-1,
        )

    def forward_physical(self, x_raw: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """
        Differentiable forward pass through all ensemble members.
        Args:
          x_raw : (B, 22) unscaled physical features
        Returns:
          (mu_dict, sigma_dict) with tensors of shape (B,) for CL, CD, CM, Top_Xtr, Bot_Xtr.
        """
        x_scaled = (x_raw - self.x_mean) / self.x_scale  # (B, 22)

        member_outputs = []
        for m in self.models:
            y_s = m(x_scaled)                          # (B, 5)
            y_u = y_s * self.y_scale + self.y_mean     # (B, 5) unscaled
            cl = y_u[:, 0]
            cd = torch.pow(10.0, torch.clamp(y_u[:, 1], -4.0, 0.5))
            cm = y_u[:, 2]
            top_xtr = torch.clamp(y_u[:, 3], 0.0, 1.0)
            bot_xtr = torch.clamp(y_u[:, 4], 0.0, 1.0)
            member_outputs.append(torch.stack([cl, cd, cm, top_xtr, bot_xtr], dim=-1))

        # stacked: (M, B, 5)
        stacked = torch.stack(member_outputs, dim=0)
        mean = stacked.mean(dim=0)                       # (B, 5)
        std = stacked.std(dim=0, unbiased=False)         # (B, 5) Lakshminarayanan et al. (2017)

        names = ["CL", "CD", "CM", "Top_Xtr", "Bot_Xtr"]
        mu = {name: mean[:, i] for i, name in enumerate(names)}
        sigma = {name: std[:, i] for i, name in enumerate(names)}
        return mu, sigma

    @torch.no_grad()
    def predict_dataframe(self, df: pd.DataFrame, batch_size: int = 1024) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Fast batched NumPy inference directly from a preprocessed DataFrame."""
        x_np = df[self.feature_cols].values.astype(np.float32)
        names = ["CL", "CD", "CM", "Top_Xtr", "Bot_Xtr"]
        mu_chunks = {n: [] for n in names}
        sig_chunks = {n: [] for n in names}

        for start in range(0, len(x_np), batch_size):
            xb = torch.from_numpy(x_np[start : start + batch_size]).to(self.device)
            mu_b, sig_b = self.forward_physical(xb)
            for n in names:
                mu_chunks[n].append(mu_b[n].cpu().numpy())
                sig_chunks[n].append(sig_b[n].cpu().numpy())

        mu = {n: np.concatenate(mu_chunks[n]) for n in names}
        sigma = {n: np.concatenate(sig_chunks[n]) for n in names}
        return mu, sigma


def _smoke_test_predict():
    """Verify EnsembleSurrogate inference, uncertainty output, and Autograd d(L/D)/dCST."""
    surrogate = EnsembleSurrogate()
    df_bench = pd.read_parquet("data/processed/benchmarks_test.parquet")
    sub = df_bench[
        (df_bench["airfoil_id"] == "naca2412")
        & (np.isclose(df_bench["Re"], 3.33e5))
        & (df_bench["alpha"].isin([0.0, 4.0, 12.0]))
    ].sort_values("alpha")

    mu, sigma = surrogate.predict_dataframe(sub)

    print("=" * 72)
    print(f"Day 18 Unit Test: EnsembleSurrogate ({len(surrogate.models)} Members) on Unseen NACA 2412")
    print("=" * 72)
    for i, (_, row) in enumerate(sub.iterrows()):
        print(
            f"  alpha={row['alpha']:4.1f} deg | "
            f"CL={mu['CL'][i]:+.4f} +/- {sigma['CL'][i]:.4f} (true {row['CL']:+.4f}) | "
            f"CD={mu['CD'][i]:.5f} +/- {sigma['CD'][i]:.5f} (true {row['CD']:.5f})"
        )

    # Differentiability check on alpha=4 deg (for Phase 6 Inverse Design)
    row4 = sub[np.isclose(sub["alpha"], 4.0)].iloc[0]
    cst_cols = [f"wu_{i}" for i in range(8)] + [f"wl_{i}" for i in range(8)] + ["dz_upper", "dz_lower"]
    cst_t = torch.tensor(row4[cst_cols].values.astype(np.float32), device=surrogate.device).unsqueeze(0).requires_grad_(True)
    alpha_t = torch.tensor([4.0], dtype=torch.float32, device=surrogate.device)
    re_t = torch.tensor([3.33e5], dtype=torch.float32, device=surrogate.device)

    x_raw = surrogate.build_features_tensor(cst_t, alpha_t, re_t)
    mu_t, sig_t = surrogate.forward_physical(x_raw)
    ld_ratio = mu_t["CL"] / mu_t["CD"]
    grad_cst = torch.autograd.grad(ld_ratio.sum(), cst_t)[0]

    nonzero = int((grad_cst[0, :16].abs() > 1e-12).sum().item())
    assert nonzero == 16 and torch.isfinite(grad_cst).all(), "Ensemble Autograd check failed!"
    print("-" * 72)
    print(f"  Phase 6 Readiness: d(L/D)/dw_CST non-zero = {nonzero}/16 | max |grad| = {grad_cst[0, :16].abs().max().item():.2f}")
    print("  EnsembleSurrogate API & Autograd check   : PASSED")


if __name__ == "__main__":
    _smoke_test_predict()