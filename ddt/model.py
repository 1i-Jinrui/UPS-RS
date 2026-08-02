
import math

import torch
import torch.nn as nn
import torch_dct as dct


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1), :].unsqueeze(0)


class TransformerBlock(nn.Module):
    def __init__(
        self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop: float = 0.0
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=drop, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        attention, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attention
        return x + self.mlp(self.norm2(x))


class DualTransformerAlignedNet(nn.Module):
    """Dual-domain Transformer with spectral/DCT cross-attention."""

    def __init__(
        self,
        in_ch: int = 1,
        dim: int = 128,
        num_blocks: int = 6,
        num_heads: int = 4,
        mode: str = "spatial_main",
    ) -> None:
        super().__init__()
        self.mode = mode

        self.spatial_embed = nn.Sequential(
            nn.Conv1d(in_ch, dim, 3, padding=1), nn.GELU()
        )
        self.dct_embed = nn.Sequential(
            nn.Conv1d(in_ch, dim, 3, padding=1), nn.GELU()
        )
        self.pos_encoder_spa = PositionalEncoding(dim)
        self.pos_encoder_dct = PositionalEncoding(dim)

        self.spatial_transformer = nn.Sequential(
            *[TransformerBlock(dim, num_heads) for _ in range(num_blocks)]
        )
        self.dct_transformer = nn.Sequential(
            *[TransformerBlock(dim, num_heads) for _ in range(num_blocks)]
        )

        self.head_spatial_clean = nn.Linear(dim, in_ch)
        self.head_dct_noise = nn.Linear(dim, in_ch)

        self.cross_attn = nn.MultiheadAttention(
            dim, num_heads, batch_first=True
        )
        self.norm_fusion = nn.LayerNorm(dim)
        self.fusion_process = nn.Sequential(
            nn.Conv1d(dim * 2, dim, 1),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Conv1d(dim, dim, 3, padding=1),
        )
        self.final_head = nn.Conv1d(dim, in_ch, 3, padding=1)

    def forward(
        self, x_spatial: torch.Tensor, x_dct: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        spatial_embedded = self.spatial_embed(x_spatial)
        spatial_features = self.pos_encoder_spa(
            spatial_embedded.permute(0, 2, 1)
        )

        dct_embedded = self.dct_embed(x_dct)
        dct_features = self.pos_encoder_dct(dct_embedded.permute(0, 2, 1))

        spatial_features = self.spatial_transformer(spatial_features)
        dct_features = self.dct_transformer(dct_features)

        pred_clean_spatial = self.head_spatial_clean(spatial_features).permute(
            0, 2, 1
        )
        pred_noise_dct = self.head_dct_noise(dct_features).permute(0, 2, 1)
        monitor_clean_from_dct = x_spatial - dct.idct(
            pred_noise_dct, norm="ortho"
        )

        noise_features_spatial = dct.idct(
            dct_features.permute(0, 2, 1), norm="ortho"
        )
        clean_features_dct = (
            spatial_embedded - noise_features_spatial
        ).permute(0, 2, 1)

        if self.mode == "dct_main":
            query, key, value = (
                clean_features_dct,
                spatial_features,
                spatial_features,
            )
        else:
            query, key, value = (
                spatial_features,
                clean_features_dct,
                clean_features_dct,
            )

        attention, _ = self.cross_attn(query=query, key=key, value=value)
        fused = self.norm_fusion(query + attention).permute(0, 2, 1)
        combined = torch.cat([spatial_embedded, fused], dim=1)
        final_clean = pred_clean_spatial + self.final_head(
            self.fusion_process(combined)
        )

        return {
            "final_clean": final_clean,
            "aux_spatial": pred_clean_spatial,
            "aux_dct": pred_noise_dct,
            "monitor_dct_spatial": monitor_clean_from_dct,
        }
