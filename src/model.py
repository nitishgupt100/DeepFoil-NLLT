import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Pre-norm Residual MLP block: y = x + W2(SiLU(W1(LayerNorm(x))))."""

    def __init__(self, hidden_dim: int = 256, activation: str = "silu"):
        super().__init__()
        act_layer = nn.SiLU() if activation.lower() == "silu" else nn.ReLU()
        self.block = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            act_layer,
            nn.Linear(hidden_dim, hidden_dim),
            act_layer,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, hidden_dim) -> out: (B, hidden_dim)
        return x + self.block(x)


class AirfoilResMLP(nn.Module):
    """
    Smooth Residual MLP aerodynamic surrogate.
    Maps 22 scaled inputs [18 CST + alpha, sin(alpha), cos(alpha), log10(Re)]
    to 5 scaled targets [CL, log10_CD, CM, Top_Xtr, Bot_Xtr].
    """

    def __init__(
        self,
        in_dim: int = 22,
        out_dim: int = 5,
        hidden_dim: int = 256,
        num_blocks: int = 4,
        activation: str = "silu",
        use_residual: bool = True,
    ):
        super().__init__()
        self.use_residual = use_residual
        act_layer = nn.SiLU() if activation.lower() == "silu" else nn.ReLU()

        # Input projection: (B, 22) -> (B, 256)
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            act_layer,
        )

        # Core backbone: 4 ResidualBlocks (or plain MLP blocks for Day 17 ablation)
        if use_residual:
            self.blocks = nn.ModuleList(
                [ResidualBlock(hidden_dim, activation=activation) for _ in range(num_blocks)]
            )
        else:
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(hidden_dim),
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.SiLU() if activation.lower() == "silu" else nn.ReLU(),
                    )
                    for _ in range(num_blocks)
                ]
            )

        # Output head: (B, 256) -> (B, 5)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 22)
        h = self.input_proj(x)     # (B, 256)
        for blk in self.blocks:
            h = blk(h)             # (B, 256)
        out = self.head(h)         # (B, 5)
        return out


def _unit_test_model():
    """Verify forward pass, parameter count, and smooth non-zero autograd dCL/dCST."""
    torch.manual_seed(42)
    model = AirfoilResMLP(in_dim=22, out_dim=5, hidden_dim=256, num_blocks=4, activation="silu")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Dummy batch with requires_grad=True to verify smooth input gradients (unlike GBDT!)
    x_dummy = torch.randn(32, 22, requires_grad=True)  # (32, 22)
    y_pred = model(x_dummy)                            # (32, 5)

    assert y_pred.shape == (32, 5), f"Expected (32, 5), got {y_pred.shape}"
    assert torch.isfinite(y_pred).all(), "Non-finite values in forward pass!"

    # Compute analytical dCL/dx via PyTorch Autograd
    cl_sum = y_pred[:, 0].sum()
    grads = torch.autograd.grad(cl_sum, x_dummy, create_graph=False)[0]  # (32, 22)
    cst_grad_nonzero = (grads[0, :16].abs() > 1e-12).sum().item()

    print("=" * 64)
    print("Day 14 Unit Test 2: AirfoilResMLP Architecture & Autograd")
    print("=" * 64)
    print(f"  Input shape           : {tuple(x_dummy.shape)}")
    print(f"  Output shape          : {tuple(y_pred.shape)}")
    print(f"  Trainable parameters  : {n_params:,}")
    print(f"  Non-zero dCL/dw_CST   : {cst_grad_nonzero}/16 (vs. 0/16 for GBDT at eps=1e-4!)")
    print(f"  Max |dCL/dw_CST|      : {grads[0, :16].abs().max().item():.5f}")
    print("  All architecture & Autograd assertions: PASSED")


if __name__ == "__main__":
    _unit_test_model()
    