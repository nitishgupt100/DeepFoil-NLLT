import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Pre-norm residual block with smooth SiLU activations."""

    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DeepFoilMLP(nn.Module):
    """
    Smooth Residual MLP mapping:
        [wu_0..7, wl_0..7, dz_upper, dz_lower, alpha, log10_Re] (20)
        --> [CL, CD, CM] (3)
    """

    def __init__(
        self,
        in_dim: int = 20,
        out_dim: int = 3,
        hidden_dim: int = 256,
        num_blocks: int = 4,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)