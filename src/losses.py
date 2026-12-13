import math
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F


class AeroPhysicsLoss(nn.Module):
    """
    Physics-Informed Multi-Task Loss for 2D Airfoil Aerodynamics:
      1. Weighted Huber Loss on [CL, log10_CD, CM, Top_Xtr, Bot_Xtr]
      2. Differentiable Upside-Down Symmetry Consistency Penalty
      3. Attached-Regime (|alpha| <= 6 deg) dCL/dalpha Smoothness Regularization
    """

    def __init__(
        self,
        scalers_path: str = "models/scalers.pkl",
        target_weights: tuple[float, ...] = (2.0, 2.5, 1.5, 0.5, 0.5),
        huber_delta: float = 1.0,
        lambda_sym: float = 0.15,
        lambda_smooth: float = 0.05,
    ):
        super().__init__()
        with open(scalers_path, "rb") as f:
            bundle = pickle.load(f)

        # Non-trainable scaler buffers (automatically move with .to(device))
        self.register_buffer("x_mean", torch.tensor(bundle["x_scaler"].mean_, dtype=torch.float32))
        self.register_buffer("x_scale", torch.tensor(bundle["x_scaler"].scale_, dtype=torch.float32))
        self.register_buffer("y_mean", torch.tensor(bundle["y_scaler"].mean_, dtype=torch.float32))
        self.register_buffer("y_scale", torch.tensor(bundle["y_scaler"].scale_, dtype=torch.float32))
        self.register_buffer("target_weights", torch.tensor(target_weights, dtype=torch.float32))

        self.huber_delta = huber_delta
        self.lambda_sym = lambda_sym
        self.lambda_smooth = lambda_smooth

    def flip_x_scaled(self, x_scaled: torch.Tensor) -> torch.Tensor:
        """Differentiable upside-down airfoil reflection on a scaled input batch (B, 22)."""
        x_raw = x_scaled * self.x_scale + self.x_mean  # (B, 22)

        wu = x_raw[:, 0:8]
        wl = x_raw[:, 8:16]
        dzu = x_raw[:, 16:17]
        dzl = x_raw[:, 17:18]
        alpha = x_raw[:, 18:19]
        sin_a = x_raw[:, 19:20]
        cos_a = x_raw[:, 20:21]
        log_re = x_raw[:, 21:22]

        x_flip_raw = torch.cat(
            [-wl, -wu, -dzl, -dzu, -alpha, -sin_a, cos_a, log_re],
            dim=-1,
        )  # (B, 22)
        return (x_flip_raw - self.x_mean) / self.x_scale

    def flip_y_scaled(self, y_scaled: torch.Tensor) -> torch.Tensor:
        """Expected upside-down reflection of a scaled target/prediction batch (B, 5)."""
        y_raw = y_scaled * self.y_scale + self.y_mean  # (B, 5)

        y_flip_raw = torch.stack(
            [
                -y_raw[:, 0],  # -CL
                y_raw[:, 1],   #  log10_CD (invariant)
                -y_raw[:, 2],  # -CM
                y_raw[:, 4],   #  Bot_Xtr -> Top_Xtr
                y_raw[:, 3],   #  Top_Xtr -> Bot_Xtr
            ],
            dim=-1,
        )  # (B, 5)
        return (y_flip_raw - self.y_mean) / self.y_scale

    def data_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Weighted multi-task Huber loss in standardized target space."""
        per_elem = F.huber_loss(y_pred, y_true, reduction="none", delta=self.huber_delta)  # (B, 5)
        return (per_elem * self.target_weights).mean()

    def symmetry_loss(
        self,
        model: nn.Module,
        x_scaled: torch.Tensor,
        y_pred: torch.Tensor,
        sym_fraction: float = 0.25,
    ) -> torch.Tensor:
        """Penalize violations of f(flip(x)) == flip(f(x)) on a sub-batch."""
        n_sub = max(1, int(x_scaled.shape[0] * sym_fraction))
        x_flip = self.flip_x_scaled(x_scaled[:n_sub])
        y_pred_of_flip = model(x_flip)
        y_expected_flip = self.flip_y_scaled(y_pred[:n_sub])

        per_elem = F.mse_loss(y_pred_of_flip, y_expected_flip, reduction="none")
        return (per_elem * self.target_weights).mean()

    def smoothness_loss(
        self,
        model: nn.Module,
        x_scaled: torch.Tensor,
        smooth_fraction: float = 0.25,
    ) -> torch.Tensor:
        """
        Compute exact dCL/dalpha (per deg) via Autograd in the attached regime (|alpha| <= 6 deg)
        and penalize unphysical negative or overly steep lift slopes outside [0.04, 0.16]/deg.
        """
        x_raw = (x_scaled * self.x_scale + self.x_mean).detach()  # (B, 22)
        attached_mask = x_raw[:, 18].abs() <= 6.0
        if not attached_mask.any():
            return torch.tensor(0.0, device=x_scaled.device)

        x_att = x_raw[attached_mask]
        n_sub = max(1, int(x_att.shape[0] * smooth_fraction))
        x_sub = x_att[:n_sub]  # (n_sub, 22)

        # Differentiate through alpha, sin(alpha), and cos(alpha) simultaneously
        alpha_deg = x_sub[:, 18:19].clone().requires_grad_(True)  # (n_sub, 1)
        alpha_rad = alpha_deg * (math.pi / 180.0)
        x_rebuilt = torch.cat(
            [
                x_sub[:, 0:18],
                alpha_deg,
                torch.sin(alpha_rad),
                torch.cos(alpha_rad),
                x_sub[:, 21:22],
            ],
            dim=-1,
        )  # (n_sub, 22)

        x_rebuilt_scaled = (x_rebuilt - self.x_mean) / self.x_scale
        y_out = model(x_rebuilt_scaled)
        cl_phys = y_out[:, 0] * self.y_scale[0] + self.y_mean[0]  # (n_sub,)

        dcl_dalpha = torch.autograd.grad(
            outputs=cl_phys.sum(),
            inputs=alpha_deg,
            create_graph=True,
        )[0].squeeze(-1)  # (n_sub,) in per-deg

        # Soft physical bounds around thin-airfoil 2*pi/180 ~ 0.11/deg
        low_pen = F.relu(0.04 - dcl_dalpha).pow(2)
        high_pen = F.relu(dcl_dalpha - 0.16).pow(2)
        return (low_pen + high_pen).mean()

    def forward(
        self,
        model: nn.Module,
        x_scaled: torch.Tensor,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        sym_fraction: float = 0.25,
        smooth_fraction: float = 0.25,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_data = self.data_loss(y_pred, y_true)
        l_sym = (
            self.symmetry_loss(model, x_scaled, y_pred, sym_fraction=sym_fraction)
            if self.lambda_sym > 0.0
            else torch.tensor(0.0, device=x_scaled.device)
        )
        l_smooth = (
            self.smoothness_loss(model, x_scaled, smooth_fraction=smooth_fraction)
            if self.lambda_smooth > 0.0
            else torch.tensor(0.0, device=x_scaled.device)
        )

        total = l_data + self.lambda_sym * l_sym + self.lambda_smooth * l_smooth
        metrics = {
            "total": float(total.item()),
            "data": float(l_data.item()),
            "sym": float(l_sym.item()),
            "smooth": float(l_smooth.item()),
        }
        return total, metrics


def _unit_test_losses():
    """Verify scaled flip involution, all 3 loss terms, and backward pass."""
    from src.dataset import create_dataloaders
    from src.model import AirfoilResMLP

    torch.manual_seed(42)
    train_loader, _, _ = create_dataloaders(batch_size=64, augment_train=False)
    xb, yb = next(iter(train_loader))

    model = AirfoilResMLP(in_dim=22, out_dim=5, hidden_dim=256, num_blocks=4, activation="silu")
    criterion = AeroPhysicsLoss(lambda_sym=0.15, lambda_smooth=0.05)

    # 1. Double-flip involution test in scaled tensor space
    xb_back = criterion.flip_x_scaled(criterion.flip_x_scaled(xb))
    yb_back = criterion.flip_y_scaled(criterion.flip_y_scaled(yb))
    assert torch.allclose(xb_back, xb, atol=1e-5), "Scaled X double-flip involution failed!"
    assert torch.allclose(yb_back, yb, atol=1e-5), "Scaled Y double-flip involution failed!"

    # 2. Forward + backward pass with all 3 loss terms
    y_pred = model(xb)
    loss, parts = criterion(model, xb, y_pred, yb, sym_fraction=0.25, smooth_fraction=0.25)
    loss.backward()

    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert torch.isfinite(loss) and grad_norm > 0.0, "Backward pass failed!"

    print("=" * 66)
    print("Day 15 Unit Test: AeroPhysicsLoss (Huber + Symmetry + Smoothness)")
    print("=" * 66)
    print("  Double-flip involution (X & Y) : PASSED (max err < 1e-5)")
    print(f"  Initial Data Loss (Huber)      : {parts['data']:.5f}")
    print(f"  Initial Symmetry Penalty       : {parts['sym']:.5f}")
    print(f"  Initial dCL/dalpha Smoothness  : {parts['smooth']:.5f}")
    print(f"  Total Combined Loss            : {parts['total']:.5f}")
    print(f"  Sum of parameter grad norms    : {grad_norm:.4f}")
    print("  All loss & gradient assertions : PASSED")


if __name__ == "__main__":
    _unit_test_losses()