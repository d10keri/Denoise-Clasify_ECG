"""
cnn1d_binary_ds_rr.py
M3 architecture: CNN1DBinaryDS (Variant B) with late-fusion causal RR features (3 scalars)
concatenated directly before the Linear classifier head (+6 params, +6 MACCs).
Does NOT modify src/models/cnn1d_binary_ds.py.
"""
import torch
import torch.nn as nn

from src.models.cnn1d_binary_ds import DS_VARIANTS, DSConvBlock, count_bn_folded_params


class CNN1DBinaryDSRR(nn.Module):
    """
    Inputs:
      x_wave: (batch, 1, 260) float32 Z-scored beat window
      x_rr:   (batch, rr_dim=3) float32 causal RR features
    Output:
      logits: (batch, 2)
    """

    def __init__(self, variant: str = "B", num_classes: int = 2, rr_dim: int = 3):
        super().__init__()
        variant = variant.upper()
        if variant not in DS_VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")

        self.variant = variant
        self.rr_dim = int(rr_dim)
        cfg = DS_VARIANTS[variant]
        stem_cfg = cfg["stem"]

        self.stem = nn.Sequential(
            nn.Conv1d(
                1,
                stem_cfg["out_ch"],
                kernel_size=stem_cfg["k"],
                padding=stem_cfg["k"] // 2,
                bias=False,
            ),
            nn.BatchNorm1d(stem_cfg["out_ch"]),
            nn.ReLU(),
            nn.MaxPool1d(stem_cfg["pool"]),
        )

        blocks = []
        last_ch = stem_cfg["out_ch"]
        for b_cfg in cfg["blocks"]:
            blocks.append(
                DSConvBlock(
                    in_channels=b_cfg["in_ch"],
                    out_channels=b_cfg["out_ch"],
                    kernel_size=b_cfg["k_dw"],
                    pool_size=b_cfg["pool"],
                    dropout=b_cfg["dropout"],
                )
            )
            last_ch = b_cfg["out_ch"]

        self.ds_blocks = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.head_dropout = nn.Dropout(cfg["head_dropout"])
        self.classifier = nn.Linear(last_ch + self.rr_dim, num_classes)

    def forward(self, x_wave: torch.Tensor, x_rr: torch.Tensor) -> torch.Tensor:
        h = self.stem(x_wave)
        h = self.ds_blocks(h)
        h = self.global_pool(h).squeeze(-1)
        h = self.head_dropout(h)
        fused = torch.cat([h, x_rr], dim=1)
        return self.classifier(fused)


if __name__ == "__main__":
    m = CNN1DBinaryDSRR(variant="B", num_classes=2, rr_dim=3)
    m.eval()
    out = m(torch.zeros(2, 1, 260), torch.zeros(2, 3))
    print("Output shape:", tuple(out.shape), "| Fused params:", count_bn_folded_params(m))
    assert out.shape == (2, 2)
    assert count_bn_folded_params(m) == DS_VARIANTS["B"]["expected_fused_params"] + 6
